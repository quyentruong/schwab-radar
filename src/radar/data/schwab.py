"""Charles Schwab API client authentication and market data loader."""

from __future__ import annotations

import logging
import time
from datetime import date, datetime, timedelta, timezone
from typing import Any, Callable, Sequence

import pandas as pd
import requests

from radar.data.base import _BaseMarketDataLoader
from radar.data.config import (
    DEFAULT_15M_LOOKBACK,
    DEFAULT_DAILY_LOOKBACK,
    DEFAULT_HOURLY_LOOKBACK,
    INTRADAY_CHUNK_SIZE,
    QUOTES_BATCH_SIZE,
    SUPPORTED_TIMEFRAMES,
    TIMEZONE_ET,
    MarketSession,
    SchwabConfig,
    load_config_from_env,
    load_default_watchlist,
    normalize_symbols,
)
from radar.data.exceptions import (
    AuthenticationError,
    ConfigurationError,
    NetworkConnectionError,
)
from radar.data.resampling import (
    _candles_to_dataframe,
    _empty_quotes_df,
    _ensure_utc,
    _filter_rth_bars,
    _finalize_quotes_df,
    _parse_iso_et_datetime,
    resample_30m_to_1h,
)
from radar.data.store import MarketDataStore, _empty_ohlcv_df, _normalize_ohlcv_df

logger = logging.getLogger(__name__)


def _raise_noninteractive_auth_error(_auth_url: str | None = None) -> str:
    """Abort OAuth interactive prompt immediately in headless/systemd deployments."""
    raise AuthenticationError(
        "Schwab interactive OAuth login required in non-interactive mode. "
        "Re-authenticate interactively locally and sync tokens.db before restarting."
    )


def get_refresh_token_remaining(client: Any) -> timedelta | None:
    """Return remaining TTL for Schwab's 7-day refresh token, or ``None`` if unavailable."""
    tokens_obj = getattr(client, "tokens", None)
    if tokens_obj is None:
        return None
    issued = getattr(tokens_obj, "_refresh_token_issued", None)
    timeout_sec = getattr(tokens_obj, "_refresh_token_timeout", None)
    if not isinstance(issued, datetime) or not isinstance(timeout_sec, (int, float)):
        return None
    if timeout_sec <= 0:
        return None

    issued_utc = (
        issued.replace(tzinfo=timezone.utc)
        if issued.tzinfo is None
        else issued.astimezone(timezone.utc)
    )
    if issued_utc.year <= 1900:
        return None
    expires_at = issued_utc + timedelta(seconds=float(timeout_sec))
    return expires_at - datetime.now(timezone.utc)


def create_schwab_client(
    config: SchwabConfig | None = None,
    *,
    non_interactive: bool | None = None,
) -> Any:
    """Initialize and authenticate a ``schwabdev.Client`` instance."""
    resolved_config = config or load_config_from_env()
    headless = resolved_config.non_interactive if non_interactive is None else non_interactive

    try:
        import schwabdev
    except ImportError as exc:
        raise ConfigurationError(
            "The 'schwabdev' library is not installed. Run: pip install -r requirements.txt"
        ) from exc

    client_kwargs: dict[str, Any] = {
        "app_key": resolved_config.app_key,
        "app_secret": resolved_config.app_secret,
        "callback_url": resolved_config.callback_url,
    }
    if resolved_config.tokens_db and resolved_config.tokens_db != "~/.schwabdev/tokens.db":
        client_kwargs["tokens_db"] = resolved_config.tokens_db
    if resolved_config.token_encryption:
        client_kwargs["encryption"] = resolved_config.token_encryption
    if headless:
        client_kwargs["open_browser_for_auth"] = False
        client_kwargs["call_on_auth"] = _raise_noninteractive_auth_error

    try:
        return schwabdev.Client(**client_kwargs)
    except AuthenticationError:
        raise
    except (requests.ConnectionError, requests.Timeout, OSError) as exc:
        raise NetworkConnectionError(
            f"Unable to connect to Charles Schwab authentication endpoint: {exc}"
        ) from exc
    except Exception as exc:
        raise AuthenticationError(
            "Failed to initialize or authenticate schwabdev.Client. "
            "If your 7-day refresh token expired, delete ~/.schwabdev/tokens.db "
            f"(or your local token DB) and re-authorize. Original error: {exc}"
        ) from exc


class SchwabDataLoader(_BaseMarketDataLoader):
    """Coordinates historical OHLCV caching/updating and real-time quotes via Schwab API."""

    provider_name = "schwab"
    _drop_leading_partial_1h_on_incremental = True

    def __init__(
        self,
        client: Any,
        store: MarketDataStore | None = None,
        request_delay: float = 0.25,
        max_retries: int = 3,
        retry_backoff: float = 1.0,
    ) -> None:
        super().__init__(
            store=store,
            request_delay=request_delay,
            max_retries=max_retries,
            retry_backoff=retry_backoff,
        )
        self.client = client

    def _execute_request(
        self,
        api_call: Callable[..., Any],
        *args: Any,
        **kwargs: Any,
    ) -> dict[str, Any]:
        """Execute a ``schwabdev`` request with retry, timeout, and auth error handling."""
        return self._execute_http_json(
            api_call,
            *args,
            provider_label="Schwab",
            auth_hint="Token may be expired or your app may lack 'Market Data Production' access.",
            **kwargs,
        )

    def _fetch_price_history_window(
        self,
        symbol: str,
        period_type: str,
        frequency_type: str,
        frequency: int,
        start_dt: datetime,
        end_dt: datetime,
        extended_hours: bool,
    ) -> pd.DataFrame:
        """Fetch a single window of candles from ``client.price_history``."""
        start_ms = int(_ensure_utc(start_dt).timestamp() * 1000)
        end_ms = int(_ensure_utc(end_dt).timestamp() * 1000)

        payload = self._execute_request(
            self.client.price_history,
            symbol=symbol,
            periodType=period_type,
            frequencyType=frequency_type,
            frequency=frequency,
            startDate=start_ms,
            endDate=end_ms,
            needExtendedHoursData=extended_hours,
        )
        return _candles_to_dataframe(payload)

    def _fetch_intraday_chunks(
        self,
        symbol: str,
        frequency: int,
        start_dt: datetime,
        end_dt: datetime,
        extended_hours: bool,
    ) -> pd.DataFrame:
        """Fetch intraday minute candles in 30-day chunks and merge them."""
        chunks: list[pd.DataFrame] = []
        cursor = start_dt
        while cursor < end_dt:
            chunk_end = min(cursor + INTRADAY_CHUNK_SIZE, end_dt)
            chunk_df = self._fetch_price_history_window(
                symbol=symbol,
                period_type="day",
                frequency_type="minute",
                frequency=frequency,
                start_dt=cursor,
                end_dt=chunk_end,
                extended_hours=extended_hours,
            )
            if not chunk_df.empty:
                chunks.append(chunk_df)
            cursor = chunk_end
            if cursor < end_dt and self.request_delay > 0:
                time.sleep(self.request_delay)

        if not chunks:
            return _empty_ohlcv_df()
        return _normalize_ohlcv_df(pd.concat(chunks))

    def fetch_historical_ohlcv(
        self,
        symbol: str,
        timeframe: str = "1d",
        start_dt: datetime | None = None,
        end_dt: datetime | None = None,
        extended_hours: bool = False,
    ) -> pd.DataFrame:
        """Download historical OHLCV candles for a symbol and timeframe."""
        clean_symbol = symbol.strip().upper()
        clean_tf = timeframe.strip().lower()
        if clean_tf not in SUPPORTED_TIMEFRAMES:
            raise ValueError(
                f"Unsupported timeframe '{timeframe}'. Expected one of {SUPPORTED_TIMEFRAMES}."
            )

        resolved_end = _ensure_utc(end_dt) if end_dt else datetime.now(timezone.utc)
        lookback_map = {
            "1d": DEFAULT_DAILY_LOOKBACK,
            "1h": DEFAULT_HOURLY_LOOKBACK,
            "15m": DEFAULT_15M_LOOKBACK,
        }
        resolved_start = (
            _ensure_utc(start_dt)
            if start_dt
            else resolved_end - lookback_map[clean_tf]
        )

        if resolved_start >= resolved_end:
            return _empty_ohlcv_df()

        if clean_tf == "1d":
            return self._fetch_price_history_window(
                symbol=clean_symbol,
                period_type="year",
                frequency_type="daily",
                frequency=1,
                start_dt=resolved_start,
                end_dt=resolved_end,
                extended_hours=False,
            )

        if clean_tf == "15m":
            merged_15m = self._fetch_intraday_chunks(
                symbol=clean_symbol,
                frequency=15,
                start_dt=resolved_start,
                end_dt=resolved_end,
                extended_hours=extended_hours,
            )
            if merged_15m.empty or extended_hours:
                return merged_15m
            return _normalize_ohlcv_df(_filter_rth_bars(merged_15m.tz_convert(TIMEZONE_ET)))

        merged_30m = self._fetch_intraday_chunks(
            symbol=clean_symbol,
            frequency=30,
            start_dt=resolved_start,
            end_dt=resolved_end,
            extended_hours=extended_hours,
        )
        return resample_30m_to_1h(merged_30m, extended_hours=extended_hours)

    def get_realtime_quotes(self, symbols: Sequence[str] | None = None) -> pd.DataFrame:
        """Fetch latest real-time quote snapshots for a list of symbols in batch."""
        resolved_symbols = load_default_watchlist() if symbols is None else symbols
        unique_symbols = list(normalize_symbols(resolved_symbols))
        if not unique_symbols:
            return _empty_quotes_df()

        rows: list[dict[str, Any]] = []
        for idx in range(0, len(unique_symbols), QUOTES_BATCH_SIZE):
            batch = unique_symbols[idx : idx + QUOTES_BATCH_SIZE]
            payload = self._execute_request(self.client.quotes, batch)

            errors_info = payload.get("errors")
            if errors_info:
                logger.warning("Schwab quotes API reported symbol errors: %s", errors_info)

            for symbol in batch:
                entry = payload.get(symbol)
                if not isinstance(entry, dict):
                    logger.warning("No quote data returned for symbol '%s'.", symbol)
                    continue

                quote = entry.get("quote") or {}
                regular = entry.get("regular") or {}

                raw_ts = quote.get("quoteTime") or quote.get("tradeTime") or regular.get(
                    "regularMarketTradeTime"
                )
                quote_time = (
                    pd.to_datetime(raw_ts, unit="ms", utc=True)
                    if raw_ts is not None
                    else pd.NaT
                )

                rows.append(
                    {
                        "symbol": symbol,
                        "last_price": quote.get("lastPrice")
                        if quote.get("lastPrice") is not None
                        else regular.get("regularMarketLastPrice"),
                        "bid_price": quote.get("bidPrice"),
                        "ask_price": quote.get("askPrice"),
                        "mark": quote.get("mark"),
                        "open_price": quote.get("openPrice"),
                        "high_price": quote.get("highPrice"),
                        "low_price": quote.get("lowPrice"),
                        "close_price": quote.get("closePrice"),
                        "net_change": quote.get("netChange"),
                        "net_percent_change": quote.get("netPercentChange"),
                        "total_volume": quote.get("totalVolume"),
                        "quote_time": quote_time,
                        "security_status": quote.get("securityStatus"),
                    }
                )

        return _finalize_quotes_df(rows)

    def get_equity_market_session(self, target_date: date) -> MarketSession | None:
        """Query Schwab ``market_hours`` endpoint for US equity open/close times on ``target_date``."""
        market_hours_fn = getattr(self.client, "market_hours", None)
        if not callable(market_hours_fn):
            return None

        try:
            payload = self._execute_request(
                market_hours_fn,
                symbols=["equity"],
                date=target_date.isoformat(),
            )
        except AuthenticationError:
            raise
        except Exception as exc:
            logger.debug("market_hours check unavailable: %s", exc)
            return None

        equity_block = payload.get("equity")
        if not isinstance(equity_block, dict):
            return None

        for entry in equity_block.values():
            if isinstance(entry, dict) and "isOpen" in entry:
                is_open = bool(entry["isOpen"])
                open_et: datetime | None = None
                close_et: datetime | None = None
                session_hours = entry.get("sessionHours") or {}
                regular_list = (
                    session_hours.get("regularMarket")
                    if isinstance(session_hours, dict)
                    else None
                )
                if isinstance(regular_list, list) and regular_list:
                    first = regular_list[0]
                    if isinstance(first, dict):
                        open_et = _parse_iso_et_datetime(first.get("start"))
                        close_et = _parse_iso_et_datetime(first.get("end"))
                return MarketSession(is_open=is_open, open_et=open_et, close_et=close_et)
        return None

    def get_equity_market_hours(self, target_date: date) -> bool | None:
        """Query Schwab ``market_hours`` endpoint to check if US equities trade on ``target_date``."""
        session = self.get_equity_market_session(target_date)
        return session.is_open if session is not None else None
