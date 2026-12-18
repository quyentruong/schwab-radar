"""US equity market hours and candle-close scheduling (America/New_York)."""

from __future__ import annotations

from datetime import date, datetime, time, timedelta, timezone

import pandas as pd

from radar.data import TIMEZONE_ET
from radar.scanner.models import (
    DEFAULT_HEARTBEAT_TIME_ET,
    MARKET_CLOSE_ET,
    MARKET_OPEN_ET,
    SUPPORTED_SCANNER_TIMEFRAMES,
)


def get_candle_close_schedule_et(timeframe: str) -> list[time]:
    """Return ordered US Regular Trading Hours candle-close times (ET) for ``timeframe``."""
    clean_tf = timeframe.strip().lower()
    if clean_tf not in SUPPORTED_SCANNER_TIMEFRAMES:
        raise ValueError(
            f"Unsupported scanner timeframe '{timeframe}'. "
            f"Expected one of {SUPPORTED_SCANNER_TIMEFRAMES}."
        )

    closes: list[time] = []
    anchor = datetime(2026, 1, 5, 9, 30, tzinfo=TIMEZONE_ET)
    end_dt = datetime(2026, 1, 5, 16, 0, tzinfo=TIMEZONE_ET)

    if clean_tf == "15m":
        cursor = anchor + timedelta(minutes=15)
        while cursor <= end_dt:
            closes.append(cursor.time())
            cursor += timedelta(minutes=15)
        return closes

    # 1h bars align to 09:30..15:30 opens (09:30+1h->10:30 ... 14:30+1h->15:30, 15:30+30m->16:00).
    cursor = anchor + timedelta(hours=1)
    while cursor < end_dt:
        closes.append(cursor.time())
        cursor += timedelta(hours=1)
    closes.append(MARKET_CLOSE_ET)
    return closes


def get_bar_close_time_utc(bar_open_ts: pd.Timestamp, timeframe: str) -> datetime:
    """Compute the UTC close timestamp of a candle stamped at its open time."""
    ts_utc = (
        bar_open_ts.tz_localize("UTC")
        if bar_open_ts.tzinfo is None
        else bar_open_ts.tz_convert("UTC")
    )
    bar_open_et = ts_utc.tz_convert(TIMEZONE_ET)
    clean_tf = timeframe.strip().lower()

    if clean_tf == "15m":
        close_et = bar_open_et + timedelta(minutes=15)
    elif clean_tf == "1h":
        if bar_open_et.hour == 15 and bar_open_et.minute == 30:
            close_et = bar_open_et + timedelta(minutes=30)
        else:
            close_et = bar_open_et + timedelta(hours=1)
    else:
        raise ValueError(f"Unsupported scanner timeframe '{timeframe}'.")

    return close_et.to_pydatetime().astimezone(timezone.utc)


def filter_closed_bars(
    df: pd.DataFrame,
    timeframe: str,
    now_utc: datetime | None = None,
) -> pd.DataFrame:
    """Exclude any incomplete in-progress candle whose close time is after ``now_utc``."""
    if df is None or df.empty:
        return df

    ref_utc = (now_utc or datetime.now(timezone.utc)).astimezone(timezone.utc)
    closed_mask = [
        get_bar_close_time_utc(ts, timeframe) <= ref_utc for ts in df.index
    ]
    return df.loc[closed_mask].copy()


def is_us_trading_weekday(dt_et: datetime) -> bool:
    """Return True for Monday (0) through Friday (4) in US Eastern time."""
    return dt_et.weekday() < 5


def is_within_market_hours_et(dt_et: datetime) -> bool:
    """Return True if ``dt_et`` falls within 09:30 - 16:00 ET on Mon-Fri."""
    if not is_us_trading_weekday(dt_et):
        return False
    t = dt_et.time()
    return MARKET_OPEN_ET <= t <= MARKET_CLOSE_ET


def next_scheduled_event(
    now_et: datetime,
    timeframe: str,
    heartbeat_sent_date: date | None = None,
    heartbeat_time: time = DEFAULT_HEARTBEAT_TIME_ET,
    settle_delay_seconds: int = 10,
    skip_dates: set[date] | None = None,
    session_close_override_et: dict[date, time] | None = None,
) -> tuple[str, datetime]:
    """Compute the next ``('heartbeat' | 'scan', target_dt_et)`` event in Eastern time."""
    local_now = (
        now_et.astimezone(TIMEZONE_ET)
        if now_et.tzinfo
        else now_et.replace(tzinfo=TIMEZONE_ET)
    )
    close_times = get_candle_close_schedule_et(timeframe)
    settle_delta = timedelta(seconds=max(0, settle_delay_seconds))
    skipped = skip_dates or set()
    close_overrides = session_close_override_et or {}

    today = local_now.date()
    if (
        is_us_trading_weekday(local_now)
        and today not in skipped
        and heartbeat_sent_date != today
        and heartbeat_time <= local_now.time() < MARKET_OPEN_ET
    ):
        return "heartbeat", local_now

    for day_offset in range(0, 15):
        candidate_date = today + timedelta(days=day_offset)
        if candidate_date.weekday() >= 5 or candidate_date in skipped:
            continue

        events: list[tuple[datetime, str]] = []
        if heartbeat_sent_date != candidate_date:
            hb_dt = datetime.combine(
                candidate_date, heartbeat_time, tzinfo=TIMEZONE_ET
            )
            if hb_dt > local_now:
                events.append((hb_dt, "heartbeat"))

        cutoff_close = close_overrides.get(candidate_date, MARKET_CLOSE_ET)
        for close_t in close_times:
            if close_t > cutoff_close:
                continue
            scan_dt = (
                datetime.combine(candidate_date, close_t, tzinfo=TIMEZONE_ET)
                + settle_delta
            )
            if scan_dt > local_now:
                events.append((scan_dt, "scan"))

        if events:
            events.sort(key=lambda item: item[0])
            target_dt, event_type = events[0]
            return event_type, target_dt

    raise RuntimeError("Unable to resolve next US market schedule event within 14 days.")
