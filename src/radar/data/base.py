"""Shared HTTP retry and incremental cache update base class for market data loaders."""

from __future__ import annotations

import logging
import time
from datetime import datetime, timedelta, timezone
from typing import Any, Callable, Sequence

import pandas as pd
import requests

from radar.data.config import (
    SUPPORTED_TIMEFRAMES,
    load_default_watchlist,
    normalize_symbols,
)
from radar.data.exceptions import (
    APIResponseError,
    AuthenticationError,
    DataLoaderError,
    NetworkConnectionError,
)
from radar.data.store import MarketDataStore

logger = logging.getLogger(__name__)


class _BaseMarketDataLoader:
    """Shared HTTP retry, incremental cache update, and quote formatting helpers."""

    provider_name: str = "base"
    _drop_leading_partial_1h_on_incremental: bool = False

    def __init__(
        self,
        *,
        store: MarketDataStore | None = None,
        request_delay: float = 0.25,
        max_retries: int = 3,
        retry_backoff: float = 1.0,
    ) -> None:
        self.store = store or MarketDataStore()
        self.request_delay = max(0.0, request_delay)
        self.max_retries = max(1, max_retries)
        self.retry_backoff = max(0.1, retry_backoff)

    def _execute_http_json(
        self,
        api_call: Callable[..., Any],
        *args: Any,
        provider_label: str,
        auth_hint: str,
        allow_list_payload: bool = False,
        **kwargs: Any,
    ) -> Any:
        """Execute an HTTP call returning ``requests.Response`` with retry & error mapping."""
        last_error: Exception | None = None

        for attempt in range(self.max_retries):
            try:
                response = api_call(*args, **kwargs)
            except (requests.ConnectionError, requests.Timeout, OSError) as exc:
                last_error = exc
                if attempt + 1 < self.max_retries:
                    sleep_sec = self.retry_backoff * (2**attempt)
                    logger.warning(
                        "%s network error (%s). Retrying in %.1fs (%d/%d)...",
                        provider_label,
                        exc,
                        sleep_sec,
                        attempt + 1,
                        self.max_retries,
                    )
                    time.sleep(sleep_sec)
                    continue
                raise NetworkConnectionError(
                    f"Connection to {provider_label} API failed after {self.max_retries} attempts: {exc}"
                ) from exc

            status_code = getattr(response, "status_code", None)
            if status_code in (401, 403):
                body_preview = getattr(response, "text", "")[:300]
                raise AuthenticationError(
                    f"{provider_label} API authentication rejected request (HTTP {status_code}). "
                    f"{auth_hint} Details: {body_preview}"
                )

            if status_code in (429, 500, 502, 503, 504):
                body_preview = getattr(response, "text", "")[:300]
                last_error = APIResponseError(
                    f"Transient HTTP {status_code} from {provider_label} API: {body_preview}"
                )
                if attempt + 1 < self.max_retries:
                    retry_after_raw = getattr(response, "headers", {}).get("Retry-After")
                    try:
                        sleep_sec = (
                            max(0.0, min(float(retry_after_raw), 60.0))
                            if retry_after_raw is not None
                            else self.retry_backoff * (2**attempt)
                        )
                    except (TypeError, ValueError):
                        sleep_sec = self.retry_backoff * (2**attempt)
                    logger.warning(
                        "%s transient HTTP %s. Retrying in %.1fs (%d/%d)...",
                        provider_label,
                        status_code,
                        sleep_sec,
                        attempt + 1,
                        self.max_retries,
                    )
                    time.sleep(sleep_sec)
                    continue
                raise last_error

            if status_code is not None and status_code >= 400:
                body_preview = getattr(response, "text", "")[:300]
                raise APIResponseError(
                    f"{provider_label} API returned HTTP {status_code}: {body_preview}"
                )

            try:
                payload = response.json()
            except ValueError as exc:
                raise APIResponseError(
                    f"Invalid JSON payload returned by {provider_label} API: {exc}"
                ) from exc

            expected_types = (dict, list) if allow_list_payload else (dict,)
            if not isinstance(payload, expected_types):
                raise APIResponseError(
                    f"Expected JSON object from {provider_label} API, got {type(payload).__name__}."
                )
            return payload

        raise NetworkConnectionError(f"{provider_label} API request failed: {last_error}")

    def fetch_historical_ohlcv(
        self,
        symbol: str,
        timeframe: str = "1d",
        start_dt: datetime | None = None,
        end_dt: datetime | None = None,
        extended_hours: bool = False,
    ) -> pd.DataFrame:
        raise NotImplementedError

    def update_symbol_history(
        self,
        symbol: str,
        timeframe: str = "1d",
        extended_hours: bool = False,
        force_full: bool = False,
    ) -> pd.DataFrame:
        """Load cached data for ``(symbol, timeframe)`` and fetch only missing/latest bars."""
        clean_symbol = symbol.strip().upper()
        clean_tf = timeframe.strip().lower()
        now_utc = datetime.now(timezone.utc)

        existing_df = None if force_full else self.store.load(clean_symbol, clean_tf)

        if existing_df is not None and not existing_df.empty:
            last_ts = existing_df.index.max().to_pydatetime()
            overlap_map = {
                "1d": timedelta(days=2),
                "1h": timedelta(hours=3),
                "15m": timedelta(hours=1),
            }
            overlap = overlap_map[clean_tf]
            fetch_start = last_ts - overlap

            if fetch_start >= now_utc:
                logger.info("%s [%s] cache is already up to date.", clean_symbol, clean_tf)
                return existing_df

            logger.info(
                "Incremental update %s [%s]: fetching from %s to %s",
                clean_symbol,
                clean_tf,
                fetch_start.isoformat(),
                now_utc.isoformat(),
            )
            new_df = self.fetch_historical_ohlcv(
                symbol=clean_symbol,
                timeframe=clean_tf,
                start_dt=fetch_start,
                end_dt=now_utc,
                extended_hours=extended_hours,
            )
            if self._drop_leading_partial_1h_on_incremental and clean_tf == "1h" and len(new_df) > 1:
                earliest_new_ts = new_df.index.min()
                if earliest_new_ts in existing_df.index:
                    new_df = new_df.iloc[1:]

            merged_df = self.store.merge_ohlcv(existing_df, new_df)
        else:
            logger.info(
                "Full download %s [%s] (no existing cache found).",
                clean_symbol,
                clean_tf,
            )
            merged_df = self.fetch_historical_ohlcv(
                symbol=clean_symbol,
                timeframe=clean_tf,
                end_dt=now_utc,
                extended_hours=extended_hours,
            )

        saved_path = self.store.save(clean_symbol, clean_tf, merged_df)
        logger.info(
            "Saved %d rows for %s [%s] -> %s",
            len(merged_df),
            clean_symbol,
            clean_tf,
            saved_path,
        )
        return merged_df

    def update_watchlist_history(
        self,
        symbols: Sequence[str] | None = None,
        timeframes: Sequence[str] = SUPPORTED_TIMEFRAMES,
        extended_hours: bool = False,
        force_full: bool = False,
    ) -> dict[str, dict[str, pd.DataFrame]]:
        """Update historical data for every symbol and timeframe in the watchlist."""
        results: dict[str, dict[str, pd.DataFrame]] = {}
        resolved_symbols = load_default_watchlist() if symbols is None else symbols
        unique_symbols = list(normalize_symbols(resolved_symbols))

        for symbol in unique_symbols:
            results[symbol] = {}
            for tf in timeframes:
                try:
                    results[symbol][tf] = self.update_symbol_history(
                        symbol=symbol,
                        timeframe=tf,
                        extended_hours=extended_hours,
                        force_full=force_full,
                    )
                except AuthenticationError:
                    raise
                except DataLoaderError as exc:
                    logger.error("Failed updating %s [%s]: %s", symbol, tf, exc)
                if self.request_delay > 0:
                    time.sleep(self.request_delay)

        return results
