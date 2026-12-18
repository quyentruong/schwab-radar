"""OHLCV payload conversion, RTH filtering, 30m->1h resampling, and quote formatting."""

from __future__ import annotations

from datetime import date, datetime, time as dt_time, timezone
from typing import Any

import pandas as pd

from radar.data.config import TIMEZONE_ET
from radar.data.exceptions import APIResponseError
from radar.data.store import _empty_ohlcv_df, _normalize_ohlcv_df

QUOTE_COLUMNS: tuple[str, ...] = (
    "symbol",
    "last_price",
    "bid_price",
    "ask_price",
    "mark",
    "open_price",
    "high_price",
    "low_price",
    "close_price",
    "net_change",
    "net_percent_change",
    "total_volume",
    "quote_time",
    "security_status",
)
QUOTE_NUMERIC_COLUMNS: tuple[str, ...] = (
    "last_price",
    "bid_price",
    "ask_price",
    "mark",
    "open_price",
    "high_price",
    "low_price",
    "close_price",
    "net_change",
    "net_percent_change",
    "total_volume",
)


def _ensure_utc(dt: datetime) -> datetime:
    """Normalize naive or aware datetime to UTC (naive datetimes are treated as UTC)."""
    if dt.tzinfo is None:
        return dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


def _candles_to_dataframe(payload: dict[str, Any]) -> pd.DataFrame:
    """Convert Schwab ``price_history`` JSON payload into a UTC OHLCV DataFrame."""
    candles = payload.get("candles")
    if not candles:
        return _empty_ohlcv_df()

    raw_df = pd.DataFrame(candles)
    if "datetime" not in raw_df.columns:
        raise APIResponseError("Schwab price_history payload missing 'datetime' field in candles.")

    raw_df["timestamp"] = pd.to_datetime(raw_df["datetime"], unit="ms", utc=True)
    raw_df = raw_df.set_index("timestamp")
    return _normalize_ohlcv_df(raw_df)


def _alpaca_bars_to_dataframe(bars: list[dict[str, Any]]) -> pd.DataFrame:
    """Convert Alpaca v2 stock bar dicts into a normalized UTC OHLCV DataFrame."""
    if not bars:
        return _empty_ohlcv_df()
    rows = []
    for item in bars:
        if not isinstance(item, dict) or "t" not in item:
            continue
        rows.append(
            {
                "timestamp": item["t"],
                "open": item.get("o"),
                "high": item.get("h"),
                "low": item.get("l"),
                "close": item.get("c"),
                "volume": item.get("v"),
            }
        )
    if not rows:
        return _empty_ohlcv_df()
    raw_df = pd.DataFrame(rows)
    raw_df["timestamp"] = pd.to_datetime(raw_df["timestamp"], utc=True)
    raw_df = raw_df.set_index("timestamp")
    return _normalize_ohlcv_df(raw_df)


def _filter_rth_bars(df_et: pd.DataFrame) -> pd.DataFrame:
    """Keep only US Regular Trading Hours (09:30 <= bar_open < 16:00 ET)."""
    dt_index = (
        df_et.index
        if isinstance(df_et.index, pd.DatetimeIndex)
        else pd.DatetimeIndex(df_et.index)
    )
    times = dt_index.time
    rth_mask = (times >= datetime.strptime("09:30", "%H:%M").time()) & (
        times < datetime.strptime("16:00", "%H:%M").time()
    )
    return df_et.loc[rth_mask]


def resample_30m_to_1h(
    df_30m: pd.DataFrame,
    extended_hours: bool = False,
) -> pd.DataFrame:
    """Resample 30-minute OHLCV candles into 1-hour bars aligned to US market open.

    US regular trading hours open at 09:30 ET. Using ``origin="start_day"`` with
    ``offset="30min"`` groups ``09:30 + 10:00 -> 09:30``, ``10:30 + 11:00 -> 10:30``,
    etc., matching standard US equity hourly charts.
    """
    if df_30m is None or df_30m.empty:
        return _empty_ohlcv_df()

    df_et = _normalize_ohlcv_df(df_30m).tz_convert(TIMEZONE_ET)

    if not extended_hours:
        df_et = _filter_rth_bars(df_et)

    if df_et.empty:
        return _empty_ohlcv_df()

    resampled = (
        df_et.resample("1h", origin="start_day", offset="30min", label="left", closed="left")
        .agg(
            {
                "open": "first",
                "high": "max",
                "low": "min",
                "close": "last",
                "volume": "sum",
            }
        )
        .dropna(subset=["open", "high", "low", "close"])
    )
    return _normalize_ohlcv_df(resampled)


def _empty_quotes_df() -> pd.DataFrame:
    return pd.DataFrame(columns=list(QUOTE_COLUMNS)).set_index("symbol")


def _finalize_quotes_df(rows: list[dict[str, Any]]) -> pd.DataFrame:
    if not rows:
        return _empty_quotes_df()
    df = pd.DataFrame(rows, columns=list(QUOTE_COLUMNS)).set_index("symbol")
    for col in QUOTE_NUMERIC_COLUMNS:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    return df


def _parse_et_session_time(target_date: date, hhmm: str | None) -> datetime | None:
    if not hhmm or not isinstance(hhmm, str):
        return None
    parts = hhmm.strip().split(":")
    if len(parts) < 2:
        return None
    try:
        hour = int(parts[0])
        minute = int(parts[1])
        return datetime.combine(target_date, dt_time(hour, minute), tzinfo=TIMEZONE_ET)
    except ValueError:
        return None


def _parse_iso_et_datetime(raw_iso: str | None) -> datetime | None:
    if not raw_iso or not isinstance(raw_iso, str):
        return None
    try:
        parsed = datetime.fromisoformat(raw_iso.strip())
    except ValueError:
        return None
    if parsed.tzinfo is None:
        return parsed.replace(tzinfo=TIMEZONE_ET)
    return parsed.astimezone(TIMEZONE_ET)
