"""Alpaca Market Data API v2 + Paper Calendar loader."""

from __future__ import annotations

import logging
import time
from datetime import date, datetime, timezone
from typing import Any, Sequence

import pandas as pd
import requests

from radar.data.base import _BaseMarketDataLoader
from radar.data.config import (
    DEFAULT_15M_LOOKBACK,
    DEFAULT_DAILY_LOOKBACK,
    DEFAULT_HOURLY_LOOKBACK,
    QUOTES_BATCH_SIZE,
    SUPPORTED_TIMEFRAMES,
    TIMEZONE_ET,
    AlpacaConfig,
    MarketSession,
    load_default_watchlist,
    normalize_symbols,
)
from radar.data.exceptions import AuthenticationError
from radar.data.resampling import (
    _alpaca_bars_to_dataframe,
    _empty_quotes_df,
    _ensure_utc,
    _filter_rth_bars,
    _finalize_quotes_df,
    _parse_et_session_time,
    resample_30m_to_1h,
)
from radar.data.store import MarketDataStore, _empty_ohlcv_df, _normalize_ohlcv_df

logger = logging.getLogger(__name__)


class AlpacaDataLoader(_BaseMarketDataLoader):
    """Market data loader using Alpaca Data API v2 + Paper Calendar (static API keys)."""

    provider_name = "alpaca"
    _drop_leading_partial_1h_on_incremental = True

    def __init__(
        self,
        config: AlpacaConfig,
        store: MarketDataStore | None = None,
        session: requests.Session | None = None,
        request_delay: float = 0.05,
        max_retries: int = 3,
        retry_backoff: float = 1.0,
        timeout: float = 15.0,
    ) -> None:
        super().__init__(
            store=store,
            request_delay=request_delay,
            max_retries=max_retries,
            retry_backoff=retry_backoff,
        )
        self.config = config
        self.timeout = timeout
        self._owns_session = session is None
        self._session = session or requests.Session()

    def close(self) -> None:
        """Close the owned HTTP session."""
        if self._owns_session:
            close_fn = getattr(self._session, "close", None)
            if callable(close_fn):
                close_fn()

    def _headers(self) -> dict[str, str]:
        return {
            "APCA-API-KEY-ID": self.config.api_key,
            "APCA-API-SECRET-KEY": self.config.api_secret,
            "Accept": "application/json",
        }

    def _get_json(
        self,
        url: str,
        *,
        params: dict[str, Any] | None = None,
        allow_list_payload: bool = False,
    ) -> Any:
        return self._execute_http_json(
            self._session.get,
            url,
            params=params,
            headers=self._headers(),
            timeout=self.timeout,
            provider_label="Alpaca",
            auth_hint="Verify ALPACA_API_KEY and ALPACA_API_SECRET in .env.",
            allow_list_payload=allow_list_payload,
        )

    def _fetch_alpaca_bars_paginated(
        self,
        *,
        symbol: str,
        alpaca_timeframe: str,
        start_dt: datetime,
        end_dt: datetime,
    ) -> pd.DataFrame:
        url = f"{self.config.data_base_url}/v2/stocks/bars"
        all_bars: list[dict[str, Any]] = []
        page_token: str | None = None

        while True:
            params: dict[str, Any] = {
                "symbols": symbol,
                "timeframe": alpaca_timeframe,
                "start": _ensure_utc(start_dt).strftime("%Y-%m-%dT%H:%M:%SZ"),
                "end": _ensure_utc(end_dt).strftime("%Y-%m-%dT%H:%M:%SZ"),
                "limit": 10000,
                "adjustment": "split",
                "feed": self.config.feed,
                "sort": "asc",
            }
            if page_token:
                params["page_token"] = page_token

            payload = self._get_json(url, params=params)
            bars_block = payload.get("bars")
            if isinstance(bars_block, dict):
                sym_bars = bars_block.get(symbol) or []
            elif isinstance(bars_block, list):
                sym_bars = bars_block
            else:
                sym_bars = []

            if isinstance(sym_bars, list):
                all_bars.extend(sym_bars)

            page_token = payload.get("next_page_token")
            if not page_token:
                break
            if self.request_delay > 0:
                time.sleep(self.request_delay)

        return _alpaca_bars_to_dataframe(all_bars)

    def fetch_historical_ohlcv(
        self,
        symbol: str,
        timeframe: str = "1d",
        start_dt: datetime | None = None,
        end_dt: datetime | None = None,
        extended_hours: bool = False,
    ) -> pd.DataFrame:
        """Download historical OHLCV candles from Alpaca Data API v2.

        Note: For ``1h``, fetches ``30Min`` bars and resamples via ``resample_30m_to_1h()``
        so RTH candle boundaries (09:30, 10:30, ..., 15:30 ET) stay 100% aligned with
        Schwab history and ``radar.scanner`` schedules.
        """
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
            return self._fetch_alpaca_bars_paginated(
                symbol=clean_symbol,
                alpaca_timeframe="1Day",
                start_dt=resolved_start,
                end_dt=resolved_end,
            )

        if clean_tf == "15m":
            df_15m = self._fetch_alpaca_bars_paginated(
                symbol=clean_symbol,
                alpaca_timeframe="15Min",
                start_dt=resolved_start,
                end_dt=resolved_end,
            )
            if df_15m.empty or extended_hours:
                return df_15m
            return _normalize_ohlcv_df(_filter_rth_bars(df_15m.tz_convert(TIMEZONE_ET)))

        df_30m = self._fetch_alpaca_bars_paginated(
            symbol=clean_symbol,
            alpaca_timeframe="30Min",
            start_dt=resolved_start,
            end_dt=resolved_end,
        )
        return resample_30m_to_1h(df_30m, extended_hours=extended_hours)

    def get_realtime_quotes(self, symbols: Sequence[str] | None = None) -> pd.DataFrame:
        """Fetch latest snapshots from Alpaca Data API v2 for a list of symbols in batch."""
        resolved_symbols = load_default_watchlist() if symbols is None else symbols
        unique_symbols = list(normalize_symbols(resolved_symbols))
        if not unique_symbols:
            return _empty_quotes_df()

        url = f"{self.config.data_base_url}/v2/stocks/snapshots"
        rows: list[dict[str, Any]] = []
        for idx in range(0, len(unique_symbols), QUOTES_BATCH_SIZE):
            batch = unique_symbols[idx : idx + QUOTES_BATCH_SIZE]
            payload = self._get_json(
                url,
                params={"symbols": ",".join(batch), "feed": self.config.feed},
            )
            for symbol in batch:
                snap = payload.get(symbol)
                if not isinstance(snap, dict):
                    logger.warning("No Alpaca snapshot returned for symbol '%s'.", symbol)
                    continue

                trade = snap.get("latestTrade") or {}
                quote = snap.get("latestQuote") or {}
                daily = snap.get("dailyBar") or {}
                prev_daily = snap.get("prevDailyBar") or {}

                last_price = trade.get("p")
                if last_price is None:
                    last_price = daily.get("c")
                prev_close = prev_daily.get("c")

                net_change = None
                net_pct = None
                try:
                    if last_price is not None and prev_close is not None and float(prev_close) > 0:
                        lp = float(last_price)
                        pc = float(prev_close)
                        net_change = lp - pc
                        net_pct = (lp / pc - 1.0) * 100.0
                except (TypeError, ValueError):
                    pass

                raw_ts = trade.get("t") or quote.get("t") or daily.get("t")
                quote_time = (
                    pd.to_datetime(raw_ts, utc=True) if raw_ts is not None else pd.NaT
                )

                rows.append(
                    {
                        "symbol": symbol,
                        "last_price": last_price,
                        "bid_price": quote.get("bp"),
                        "ask_price": quote.get("ap"),
                        "mark": last_price,
                        "open_price": daily.get("o"),
                        "high_price": daily.get("h"),
                        "low_price": daily.get("l"),
                        "close_price": prev_close,
                        "net_change": net_change,
                        "net_percent_change": net_pct,
                        "total_volume": daily.get("v"),
                        "quote_time": quote_time,
                        "security_status": "Normal",
                    }
                )

        return _finalize_quotes_df(rows)

    def get_equity_market_session(self, target_date: date) -> MarketSession | None:
        """Query Alpaca Paper ``/v2/calendar`` endpoint for US equity holidays & early closes."""
        url = f"{self.config.trading_base_url}/v2/calendar"
        iso_date = target_date.isoformat()
        try:
            payload = self._get_json(
                url,
                params={"start": iso_date, "end": iso_date},
                allow_list_payload=True,
            )
        except AuthenticationError:
            raise
        except Exception as exc:
            logger.debug("Alpaca calendar check unavailable: %s", exc)
            return None

        if not isinstance(payload, list):
            return None

        for entry in payload:
            if isinstance(entry, dict) and entry.get("date") == iso_date:
                open_et = _parse_et_session_time(target_date, entry.get("open"))
                close_et = _parse_et_session_time(target_date, entry.get("close"))
                return MarketSession(is_open=True, open_et=open_et, close_et=close_et)
        return MarketSession(is_open=False, open_et=None, close_et=None)

    def get_equity_market_hours(self, target_date: date) -> bool | None:
        """Return True if US equities trade on ``target_date`` according to Alpaca calendar."""
        session = self.get_equity_market_session(target_date)
        return session.is_open if session is not None else None
