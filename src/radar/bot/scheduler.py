"""Persistent periodic auto-tune schedules and background asyncio scheduler."""

from __future__ import annotations

import asyncio
import calendar
import json
import logging
import os
import re
import threading
import time as time_mod
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, replace
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import TYPE_CHECKING, Any, Protocol

import discord

from radar.backtest.optimizer import SUPPORTED_OBJECTIVES
from radar.bot.autodelete import parse_iso_datetime
from radar.data import (
    DEFAULT_DATA_DIR,
    SUPPORTED_TIMEFRAMES,
    TIMEZONE_ET,
    DataPaths,
    validate_symbol_token,
)
from radar.i18n import DEFAULT_LANGUAGE, normalize_language
from radar.telemetry import redact_secrets

if TYPE_CHECKING:
    from radar.bot.services import ParamsTuneCommandResult

logger = logging.getLogger(__name__)

DEFAULT_AUTOTUNE_SCHEDULE_PATH: Path = DataPaths.from_root(
    DEFAULT_DATA_DIR
).autotune_schedules
SCHEDULE_SCHEMA_VERSION = 1

SUPPORTED_SCHEDULE_FREQUENCIES: tuple[str, ...] = (
    "daily",
    "weekly",
    "biweekly",
    "monthly",
    "quarterly",
    "custom",
)
WEEKDAY_CODES: tuple[str, ...] = ("mon", "tue", "wed", "thu", "fri", "sat", "sun")
WEEKDAY_TO_INDEX: dict[str, int] = {code: idx for idx, code in enumerate(WEEKDAY_CODES)}

DEFAULT_SCHEDULE_TIME_ET = "02:00"
DEFAULT_SCHEDULE_WEEKDAY = "sun"
DEFAULT_SCHEDULE_DAY_OF_MONTH = 1
MIN_INTERVAL_DAYS = 1
MAX_INTERVAL_DAYS = 365

AUTOTUNE_SCHEDULE_CHECK_INTERVAL_SECONDS = 60
MIN_SCHEDULE_CHECK_INTERVAL_SECONDS = 5

_REQUIRED_NOTIFY_PERMS: tuple[str, ...] = (
    "view_channel",
    "send_messages",
    "embed_links",
)

_TIME_ET_RE = re.compile(r"^(\d{1,2}):(\d{2})$")


class _ParamsTuneRunner(Protocol):
    """Minimal protocol satisfied by ``ParamsService`` to keep imports acyclic."""

    def tune_params(
        self,
        symbol: str | None = None,
        timeframe: str | None = None,
        *,
        objective: str = "sharpe_dd",
        apply: bool = True,
        updated_by: str | None = None,
        lang: str = DEFAULT_LANGUAGE,
        refresh_cache: bool = False,
        preserve_manual: bool | None = None,
        exclude_open_bars: bool = True,
    ) -> ParamsTuneCommandResult: ...


def _ensure_utc(dt: datetime) -> datetime:
    if dt.tzinfo is None:
        return dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


def _parse_optional_str(raw: object) -> str | None:
    if not isinstance(raw, str) or not raw.strip():
        return None
    return raw.strip()


def _validate_timeframe(raw: str) -> str:
    clean = raw.strip().lower()
    if clean not in SUPPORTED_TIMEFRAMES:
        raise ValueError(
            f"Unsupported timeframe '{raw}'. Expected one of {SUPPORTED_TIMEFRAMES}."
        )
    return clean


def _add_months(year: int, month: int, delta_months: int) -> tuple[int, int]:
    total = (year * 12 + (month - 1)) + delta_months
    return total // 12, (total % 12) + 1


def _et_wall_to_utc(target_date: date, hour: int, minute: int) -> datetime:
    local_dt = datetime(
        target_date.year,
        target_date.month,
        target_date.day,
        hour,
        minute,
        tzinfo=TIMEZONE_ET,
    )
    return local_dt.astimezone(timezone.utc)


def _clamped_month_date(year: int, month: int, day_of_month: int) -> date:
    last_day = calendar.monthrange(year, month)[1]
    return date(year, month, min(max(1, day_of_month), last_day))


class ScheduleParseError(ValueError):
    """Structured ``ValueError`` carrying an i18n message key and format kwargs."""

    def __init__(self, message: str, *, key: str, **params: object) -> None:
        super().__init__(message)
        self.key = key
        self.params: dict[str, object] = dict(params)


def parse_time_et(raw: str) -> tuple[int, int]:
    """Parse ``HH:MM`` 24-hour clock string (America/New_York)."""
    text = (raw or "").strip()
    if not text:
        raise ScheduleParseError(
            "Time (ET) cannot be empty. Use HH:MM (24-hour), e.g. 02:00 or 18:30.",
            key="bot.err.schedule.time_empty",
        )
    match = _TIME_ET_RE.match(text)
    if match is None:
        raise ScheduleParseError(
            f"Invalid time '{raw}'. Use 24-hour HH:MM format, e.g. 02:00 or 18:30.",
            key="bot.err.schedule.time_invalid",
            raw=raw,
        )
    hour = int(match.group(1))
    minute = int(match.group(2))
    if not (0 <= hour <= 23 and 0 <= minute <= 59):
        raise ScheduleParseError(
            f"Time '{raw}' is out of range (00:00–23:59).",
            key="bot.err.schedule.time_range",
            raw=raw,
        )
    return hour, minute


def format_time_et(hour: int, minute: int) -> str:
    """Format validated ``(hour, minute)`` pair as zero-padded ``HH:MM``."""
    return f"{hour:02d}:{minute:02d}"


def normalize_frequency(raw: str) -> str:
    """Validate and normalize a schedule frequency token."""
    clean = (raw or "").strip().lower()
    if clean not in SUPPORTED_SCHEDULE_FREQUENCIES:
        raise ScheduleParseError(
            f"Unsupported frequency '{raw}'. Expected one of {SUPPORTED_SCHEDULE_FREQUENCIES}.",
            key="bot.err.schedule.freq_invalid",
            raw=raw,
        )
    return clean


def normalize_weekday(raw: str | None) -> str:
    """Validate and normalize a 3-letter weekday code (``mon``..``sun``)."""
    clean = (raw or DEFAULT_SCHEDULE_WEEKDAY).strip().lower()
    if clean not in WEEKDAY_TO_INDEX:
        raise ScheduleParseError(
            f"Invalid weekday '{raw}'. Expected one of {WEEKDAY_CODES}.",
            key="bot.err.schedule.weekday_invalid",
            raw=raw or "",
        )
    return clean


def validate_schedule_params(
    frequency: str,
    *,
    day_of_week: str | None = None,
    day_of_month: int | None = None,
    time_et: str = DEFAULT_SCHEDULE_TIME_ET,
    interval_days: int | None = None,
    objective: str = "sharpe_dd",
) -> tuple[str, str | None, int | None, str, int | None, str]:
    """Validate and normalize schedule cadence inputs."""
    clean_freq = normalize_frequency(frequency)
    hour, minute = parse_time_et(time_et)
    clean_time = format_time_et(hour, minute)

    clean_obj = (objective or "sharpe_dd").strip().lower()
    if clean_obj not in SUPPORTED_OBJECTIVES:
        raise ValueError(
            f"Unsupported objective '{objective}'. Expected one of {SUPPORTED_OBJECTIVES}."
        )

    clean_dow: str | None = None
    clean_dom: int | None = None
    clean_interval: int | None = None

    if clean_freq in ("weekly", "biweekly"):
        clean_dow = normalize_weekday(day_of_week)
    elif clean_freq in ("monthly", "quarterly"):
        dom = DEFAULT_SCHEDULE_DAY_OF_MONTH if day_of_month is None else int(day_of_month)
        if not (1 <= dom <= 31):
            raise ScheduleParseError(
                f"day_of_month ({dom}) must be between 1 and 31.",
                key="bot.err.schedule.dom_range",
                value=dom,
            )
        clean_dom = dom
    elif clean_freq == "custom":
        if interval_days is None:
            raise ScheduleParseError(
                "interval_days is required when frequency is 'custom'.",
                key="bot.err.schedule.interval_required",
            )
        days = int(interval_days)
        if not (MIN_INTERVAL_DAYS <= days <= MAX_INTERVAL_DAYS):
            raise ScheduleParseError(
                f"interval_days ({days}) must be between {MIN_INTERVAL_DAYS} and {MAX_INTERVAL_DAYS}.",
                key="bot.err.schedule.interval_range",
                value=days,
                min_days=MIN_INTERVAL_DAYS,
                max_days=MAX_INTERVAL_DAYS,
            )
        clean_interval = days

    return clean_freq, clean_dow, clean_dom, clean_time, clean_interval, clean_obj


def compute_next_run_utc(
    frequency: str,
    *,
    time_et: str = DEFAULT_SCHEDULE_TIME_ET,
    day_of_week: str | None = None,
    day_of_month: int | None = None,
    interval_days: int | None = None,
    after_utc: datetime,
    anchor_utc: datetime | None = None,
) -> datetime:
    """Compute the next UTC run timestamp strictly after ``after_utc`` (DST-safe ET)."""
    clean_freq, clean_dow, clean_dom, clean_time, clean_interval, _ = (
        validate_schedule_params(
            frequency,
            day_of_week=day_of_week,
            day_of_month=day_of_month,
            time_et=time_et,
            interval_days=interval_days,
        )
    )
    hour, minute = parse_time_et(clean_time)
    ref_utc = _ensure_utc(after_utc)
    ref_et = ref_utc.astimezone(TIMEZONE_ET)

    if clean_freq == "daily":
        candidate_date = ref_et.date()
        candidate_utc = _et_wall_to_utc(candidate_date, hour, minute)
        while candidate_utc <= ref_utc:
            candidate_date += timedelta(days=1)
            candidate_utc = _et_wall_to_utc(candidate_date, hour, minute)
        return candidate_utc

    if clean_freq == "weekly":
        assert clean_dow is not None
        target_wd = WEEKDAY_TO_INDEX[clean_dow]
        days_ahead = (target_wd - ref_et.weekday()) % 7
        candidate_date = ref_et.date() + timedelta(days=days_ahead)
        candidate_utc = _et_wall_to_utc(candidate_date, hour, minute)
        while candidate_utc <= ref_utc:
            candidate_date += timedelta(days=7)
            candidate_utc = _et_wall_to_utc(candidate_date, hour, minute)
        return candidate_utc

    if clean_freq == "biweekly":
        assert clean_dow is not None
        if anchor_utc is not None:
            candidate_date = _ensure_utc(anchor_utc).astimezone(TIMEZONE_ET).date()
            candidate_date += timedelta(days=14)
        else:
            target_wd = WEEKDAY_TO_INDEX[clean_dow]
            days_ahead = (target_wd - ref_et.weekday()) % 7
            candidate_date = ref_et.date() + timedelta(days=days_ahead)
        candidate_utc = _et_wall_to_utc(candidate_date, hour, minute)
        while candidate_utc <= ref_utc:
            candidate_date += timedelta(days=14)
            candidate_utc = _et_wall_to_utc(candidate_date, hour, minute)
        return candidate_utc

    if clean_freq == "monthly":
        assert clean_dom is not None
        year, month = ref_et.year, ref_et.month
        candidate_date = _clamped_month_date(year, month, clean_dom)
        candidate_utc = _et_wall_to_utc(candidate_date, hour, minute)
        while candidate_utc <= ref_utc:
            year, month = _add_months(year, month, 1)
            candidate_date = _clamped_month_date(year, month, clean_dom)
            candidate_utc = _et_wall_to_utc(candidate_date, hour, minute)
        return candidate_utc

    if clean_freq == "quarterly":
        assert clean_dom is not None
        if anchor_utc is not None:
            anchor_et = _ensure_utc(anchor_utc).astimezone(TIMEZONE_ET)
            year, month = _add_months(anchor_et.year, anchor_et.month, 3)
        else:
            year, month = ref_et.year, ref_et.month
        step = 3 if anchor_utc is not None else 1
        candidate_date = _clamped_month_date(year, month, clean_dom)
        candidate_utc = _et_wall_to_utc(candidate_date, hour, minute)
        while candidate_utc <= ref_utc:
            year, month = _add_months(year, month, step)
            candidate_date = _clamped_month_date(year, month, clean_dom)
            candidate_utc = _et_wall_to_utc(candidate_date, hour, minute)
        return candidate_utc

    # clean_freq == "custom"
    assert clean_interval is not None
    if clean_interval == 1:
        candidate_date = ref_et.date()
    elif anchor_utc is not None:
        candidate_date = _ensure_utc(anchor_utc).astimezone(TIMEZONE_ET).date() + timedelta(
            days=clean_interval
        )
    else:
        candidate_date = ref_et.date() + timedelta(days=clean_interval)
    candidate_utc = _et_wall_to_utc(candidate_date, hour, minute)
    while candidate_utc <= ref_utc:
        candidate_date += timedelta(days=clean_interval)
        candidate_utc = _et_wall_to_utc(candidate_date, hour, minute)
    return candidate_utc


@dataclass(frozen=True)
class AutoTuneSchedule:
    """Persistent recurring auto-tune schedule for a single timeframe."""

    schedule_id: str
    timeframe: str
    frequency: str
    time_et: str
    next_run_at_utc: str
    created_at_utc: str
    updated_at_utc: str
    day_of_week: str | None = None
    day_of_month: int | None = None
    interval_days: int | None = None
    objective: str = "sharpe_dd"
    symbols: tuple[str, ...] = ()
    channel_id: int | None = None
    apply: bool = True
    refresh_data: bool = True
    enabled: bool = True
    updated_by: str | None = None
    last_run_at_utc: str | None = None
    last_run_status: str | None = None  # "ok" | "partial" | "error"
    last_run_summary: str | None = None
    last_run_duration_sec: float | None = None
    last_error: str | None = None
    run_count: int = 0

    def to_dict(self) -> dict[str, object]:
        return {
            "schedule_id": self.schedule_id,
            "timeframe": self.timeframe,
            "frequency": self.frequency,
            "day_of_week": self.day_of_week,
            "day_of_month": self.day_of_month,
            "time_et": self.time_et,
            "interval_days": self.interval_days,
            "objective": self.objective,
            "symbols": list(self.symbols),
            "channel_id": self.channel_id,
            "apply": self.apply,
            "refresh_data": self.refresh_data,
            "enabled": self.enabled,
            "next_run_at_utc": self.next_run_at_utc,
            "created_at_utc": self.created_at_utc,
            "updated_at_utc": self.updated_at_utc,
            "updated_by": self.updated_by,
            "last_run_at_utc": self.last_run_at_utc,
            "last_run_status": self.last_run_status,
            "last_run_summary": self.last_run_summary,
            "last_run_duration_sec": self.last_run_duration_sec,
            "last_error": self.last_error,
            "run_count": self.run_count,
        }

    @classmethod
    def from_dict(cls, raw: Mapping[str, object]) -> AutoTuneSchedule:
        tf_raw = raw.get("timeframe")
        freq_raw = raw.get("frequency")
        time_raw = raw.get("time_et", DEFAULT_SCHEDULE_TIME_ET)
        next_raw = raw.get("next_run_at_utc")
        created_raw = raw.get("created_at_utc")
        updated_raw = raw.get("updated_at_utc")
        if (
            not isinstance(tf_raw, str)
            or not isinstance(freq_raw, str)
            or not isinstance(time_raw, str)
            or not isinstance(next_raw, str)
        ):
            raise ValueError("Invalid AutoTuneSchedule entry: missing required fields.")

        tf = _validate_timeframe(tf_raw)
        dow_raw = raw.get("day_of_week")
        dom_raw = raw.get("day_of_month")
        interval_raw = raw.get("interval_days")
        obj_raw = raw.get("objective", "sharpe_dd")

        clean_freq, clean_dow, clean_dom, clean_time, clean_interval, clean_obj = (
            validate_schedule_params(
                freq_raw,
                day_of_week=dow_raw if isinstance(dow_raw, str) else None,
                day_of_month=(
                    int(dom_raw)
                    if isinstance(dom_raw, (int, float)) and not isinstance(dom_raw, bool)
                    else None
                ),
                time_et=time_raw,
                interval_days=(
                    int(interval_raw)
                    if isinstance(interval_raw, (int, float))
                    and not isinstance(interval_raw, bool)
                    else None
                ),
                objective=obj_raw if isinstance(obj_raw, str) else "sharpe_dd",
            )
        )

        parsed_next = parse_iso_datetime(next_raw)
        if parsed_next is None:
            raise ValueError(f"Invalid next_run_at_utc timestamp: {next_raw!r}")

        symbols_raw = raw.get("symbols")
        symbols_list: list[str] = []
        if isinstance(symbols_raw, list):
            for tok in symbols_raw:
                if isinstance(tok, str) and tok.strip():
                    symbols_list.append(validate_symbol_token(tok))

        channel_raw = raw.get("channel_id")
        channel_id: int | None = None
        if isinstance(channel_raw, int) and not isinstance(channel_raw, bool) and channel_raw > 0:
            channel_id = channel_raw

        dur_raw = raw.get("last_run_duration_sec")
        last_dur: float | None = None
        if isinstance(dur_raw, (int, float)) and not isinstance(dur_raw, bool):
            last_dur = max(0.0, float(dur_raw))

        count_raw = raw.get("run_count", 0)
        run_count = (
            max(0, int(count_raw))
            if isinstance(count_raw, (int, float)) and not isinstance(count_raw, bool)
            else 0
        )

        now_iso = datetime.now(timezone.utc).isoformat()
        created_iso = (
            created_raw.strip()
            if isinstance(created_raw, str) and created_raw.strip()
            else now_iso
        )
        updated_iso = (
            updated_raw.strip()
            if isinstance(updated_raw, str) and updated_raw.strip()
            else created_iso
        )

        sid_raw = raw.get("schedule_id")
        schedule_id = (
            sid_raw.strip()
            if isinstance(sid_raw, str) and sid_raw.strip()
            else f"autotune:{tf}"
        )

        return cls(
            schedule_id=schedule_id,
            timeframe=tf,
            frequency=clean_freq,
            day_of_week=clean_dow,
            day_of_month=clean_dom,
            time_et=clean_time,
            interval_days=clean_interval,
            objective=clean_obj,
            symbols=tuple(dict.fromkeys(symbols_list)),
            channel_id=channel_id,
            apply=bool(raw.get("apply", True)),
            refresh_data=bool(raw.get("refresh_data", True)),
            enabled=bool(raw.get("enabled", True)),
            next_run_at_utc=parsed_next.isoformat(),
            created_at_utc=created_iso,
            updated_at_utc=updated_iso,
            updated_by=_parse_optional_str(raw.get("updated_by")),
            last_run_at_utc=_parse_optional_str(raw.get("last_run_at_utc")),
            last_run_status=_parse_optional_str(raw.get("last_run_status")),
            last_run_summary=_parse_optional_str(raw.get("last_run_summary")),
            last_run_duration_sec=last_dur,
            last_error=_parse_optional_str(raw.get("last_error")),
            run_count=run_count,
        )


@dataclass(frozen=True)
class ScheduledTuneExecution:
    """Outcome of a single scheduled or manual ``/schedule run`` auto-tune execution."""

    schedule: AutoTuneSchedule
    tune_result: ParamsTuneCommandResult | None = None
    duration_sec: float = 0.0
    dry_run: bool = False
    is_manual: bool = False
    error: str | None = None
    notified: bool = False
    notify_error: str | None = None


class AutoTuneScheduleStore:
    """Thread-safe, atomic JSON store for recurring per-timeframe auto-tune schedules."""

    def __init__(
        self, state_path: str | Path = DEFAULT_AUTOTUNE_SCHEDULE_PATH
    ) -> None:
        self.state_path = Path(state_path)
        self._lock = threading.Lock()
        self._state_stamp: tuple[int, int] | None = self._read_state_stamp()
        self._schedules: dict[str, AutoTuneSchedule] = (
            self._read_file() if self._state_stamp is not None else {}
        )

    def _read_state_stamp(self) -> tuple[int, int] | None:
        try:
            st = self.state_path.stat()
            return (st.st_mtime_ns, st.st_size)
        except OSError:
            return None

    def _read_file(self) -> dict[str, AutoTuneSchedule]:
        if not self.state_path.exists():
            return {}
        try:
            raw = json.loads(self.state_path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            logger.warning(
                "Failed reading auto-tune schedules '%s': %s", self.state_path, exc
            )
            return {}
        if not isinstance(raw, dict):
            logger.warning(
                "Invalid auto-tune schedule format in '%s'; ignoring.",
                self.state_path,
            )
            return {}
        raw_schedules = raw.get("schedules")
        if not isinstance(raw_schedules, dict):
            return {}

        parsed: dict[str, AutoTuneSchedule] = {}
        for _, item in raw_schedules.items():
            if not isinstance(item, Mapping):
                continue
            try:
                sched = AutoTuneSchedule.from_dict(item)
            except (ValueError, TypeError) as exc:
                logger.warning("Skipping invalid auto-tune schedule entry: %s", exc)
                continue
            parsed[sched.timeframe] = sched
        return parsed

    def _sync_from_disk_unlocked(self) -> None:
        current_stamp = self._read_state_stamp()
        if current_stamp == self._state_stamp:
            return
        self._state_stamp = current_stamp
        self._schedules = self._read_file() if current_stamp is not None else {}

    def _write_unlocked(self) -> None:
        payload: dict[str, object] = {
            "version": SCHEDULE_SCHEMA_VERSION,
            "schedules": {
                tf: sched.to_dict()
                for tf, sched in sorted(self._schedules.items(), key=lambda kv: kv[0])
            },
        }
        self.state_path.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = self.state_path.with_name(
            f".{self.state_path.name}.tmp.{os.getpid()}.{threading.get_ident()}"
        )
        try:
            tmp_path.write_text(
                json.dumps(payload, indent=2, ensure_ascii=False),
                encoding="utf-8",
            )
            os.replace(tmp_path, self.state_path)
            self._state_stamp = self._read_state_stamp()
        finally:
            if tmp_path.exists():
                tmp_path.unlink(missing_ok=True)

    def list_schedules(self) -> list[AutoTuneSchedule]:
        """Return all persisted schedules sorted by ``timeframe``."""
        with self._lock:
            self._sync_from_disk_unlocked()
            return [
                self._schedules[tf] for tf in sorted(self._schedules.keys())
            ]

    def get_schedule(self, timeframe: str) -> AutoTuneSchedule | None:
        """Return the schedule for ``timeframe`` if present."""
        tf = _validate_timeframe(timeframe)
        with self._lock:
            self._sync_from_disk_unlocked()
            return self._schedules.get(tf)

    def upsert_schedule(
        self,
        *,
        timeframe: str,
        frequency: str,
        day_of_week: str | None = None,
        day_of_month: int | None = None,
        time_et: str = DEFAULT_SCHEDULE_TIME_ET,
        interval_days: int | None = None,
        objective: str = "sharpe_dd",
        symbols: Sequence[str] = (),
        channel_id: int | None = None,
        apply: bool = True,
        refresh_data: bool = True,
        enabled: bool = True,
        updated_by: str | None = None,
        now_utc: datetime | None = None,
    ) -> AutoTuneSchedule:
        """Create or update the auto-tune schedule for ``timeframe`` atomically."""
        tf = _validate_timeframe(timeframe)
        clean_freq, clean_dow, clean_dom, clean_time, clean_interval, clean_obj = (
            validate_schedule_params(
                frequency,
                day_of_week=day_of_week,
                day_of_month=day_of_month,
                time_et=time_et,
                interval_days=interval_days,
                objective=objective,
            )
        )
        clean_symbols = tuple(
            dict.fromkeys(validate_symbol_token(s) for s in symbols if s.strip())
        )
        if channel_id is not None and channel_id <= 0:
            raise ValueError(f"Invalid channel_id: {channel_id}")

        ref_utc = _ensure_utc(now_utc or datetime.now(timezone.utc))
        now_iso = ref_utc.isoformat()
        next_utc = compute_next_run_utc(
            clean_freq,
            time_et=clean_time,
            day_of_week=clean_dow,
            day_of_month=clean_dom,
            interval_days=clean_interval,
            after_utc=ref_utc,
            anchor_utc=None,
        )

        with self._lock:
            self._sync_from_disk_unlocked()
            prev = self._schedules.get(tf)
            schedule = AutoTuneSchedule(
                schedule_id=f"autotune:{tf}",
                timeframe=tf,
                frequency=clean_freq,
                day_of_week=clean_dow,
                day_of_month=clean_dom,
                time_et=clean_time,
                interval_days=clean_interval,
                objective=clean_obj,
                symbols=clean_symbols,
                channel_id=channel_id,
                apply=bool(apply),
                refresh_data=bool(refresh_data),
                enabled=bool(enabled),
                next_run_at_utc=next_utc.isoformat(),
                created_at_utc=prev.created_at_utc if prev is not None else now_iso,
                updated_at_utc=now_iso,
                updated_by=updated_by,
                last_run_at_utc=prev.last_run_at_utc if prev is not None else None,
                last_run_status=prev.last_run_status if prev is not None else None,
                last_run_summary=prev.last_run_summary if prev is not None else None,
                last_run_duration_sec=(
                    prev.last_run_duration_sec if prev is not None else None
                ),
                last_error=None,
                run_count=prev.run_count if prev is not None else 0,
            )
            self._schedules[tf] = schedule
            self._write_unlocked()
            return schedule

    def set_enabled(
        self,
        timeframe: str,
        enabled: bool,
        *,
        updated_by: str | None = None,
        now_utc: datetime | None = None,
    ) -> AutoTuneSchedule | None:
        """Pause or resume an existing schedule (recomputing ``next_run_at_utc`` on resume)."""
        tf = _validate_timeframe(timeframe)
        ref_utc = _ensure_utc(now_utc or datetime.now(timezone.utc))
        now_iso = ref_utc.isoformat()
        with self._lock:
            self._sync_from_disk_unlocked()
            existing = self._schedules.get(tf)
            if existing is None:
                return None
            next_iso = existing.next_run_at_utc
            if enabled:
                current_next = parse_iso_datetime(existing.next_run_at_utc)
                if current_next is None or current_next <= ref_utc:
                    next_utc = compute_next_run_utc(
                        existing.frequency,
                        time_et=existing.time_et,
                        day_of_week=existing.day_of_week,
                        day_of_month=existing.day_of_month,
                        interval_days=existing.interval_days,
                        after_utc=ref_utc,
                        anchor_utc=None,
                    )
                    next_iso = next_utc.isoformat()
            updated = replace(
                existing,
                enabled=bool(enabled),
                next_run_at_utc=next_iso,
                updated_at_utc=now_iso,
                updated_by=updated_by or existing.updated_by,
            )
            self._schedules[tf] = updated
            self._write_unlocked()
            return updated

    def remove_schedule(self, timeframe: str) -> AutoTuneSchedule | None:
        """Delete the schedule for ``timeframe`` if present."""
        tf = _validate_timeframe(timeframe)
        with self._lock:
            self._sync_from_disk_unlocked()
            removed = self._schedules.pop(tf, None)
            if removed is not None:
                self._write_unlocked()
            return removed

    def clear_all(self) -> int:
        """Delete all persisted schedules and return the count removed."""
        with self._lock:
            self._sync_from_disk_unlocked()
            count = len(self._schedules)
            if count > 0:
                self._schedules.clear()
                self._write_unlocked()
            return count

    def record_run(
        self,
        timeframe: str,
        *,
        status: str,
        summary: str | None = None,
        duration_sec: float = 0.0,
        error: str | None = None,
        ran_at_utc: datetime | None = None,
        next_run_at_utc: datetime | None = None,
    ) -> AutoTuneSchedule | None:
        """Persist run telemetry and optional advanced ``next_run_at_utc``."""
        tf = _validate_timeframe(timeframe)
        ref_utc = _ensure_utc(ran_at_utc or datetime.now(timezone.utc))
        clean_err = (
            error.strip()[:500] if isinstance(error, str) and error.strip() else None
        )
        clean_summary = (
            summary.strip()[:300]
            if isinstance(summary, str) and summary.strip()
            else None
        )
        with self._lock:
            self._sync_from_disk_unlocked()
            existing = self._schedules.get(tf)
            if existing is None:
                return None
            updated = replace(
                existing,
                last_run_at_utc=ref_utc.isoformat(),
                last_run_status=status,
                last_run_summary=clean_summary,
                last_run_duration_sec=max(0.0, float(duration_sec)),
                last_error=clean_err,
                run_count=existing.run_count + 1,
                next_run_at_utc=(
                    _ensure_utc(next_run_at_utc).isoformat()
                    if next_run_at_utc is not None
                    else existing.next_run_at_utc
                ),
            )
            self._schedules[tf] = updated
            self._write_unlocked()
            return updated


def _default_report_embed_builder(
    execution: ScheduledTuneExecution, *, lang: str
) -> discord.Embed:
    from radar.bot.embeds import build_scheduled_tune_report_embed

    return build_scheduled_tune_report_embed(execution, lang=lang)


class AutoTuneSchedulerManager:
    """Runs due recurring auto-tune schedules inside the Discord bot event loop."""

    def __init__(
        self,
        store: AutoTuneScheduleStore,
        params_service: _ParamsTuneRunner,
        *,
        heavy_semaphore: asyncio.Semaphore | None = None,
        check_interval_seconds: int = AUTOTUNE_SCHEDULE_CHECK_INTERVAL_SECONDS,
        lang_provider: Callable[[], str] | None = None,
        report_embed_builder: Callable[..., discord.Embed] | None = None,
        secrets: Sequence[str] = (),
    ) -> None:
        if check_interval_seconds < MIN_SCHEDULE_CHECK_INTERVAL_SECONDS:
            raise ValueError(
                f"check_interval_seconds ({check_interval_seconds}) must be >= "
                f"{MIN_SCHEDULE_CHECK_INTERVAL_SECONDS}."
            )
        self.store = store
        self.params_service = params_service
        self.heavy_semaphore = heavy_semaphore or asyncio.Semaphore(1)
        self.check_interval_seconds = int(check_interval_seconds)
        self._lang_provider = lang_provider
        self._report_embed_builder = (
            report_embed_builder or _default_report_embed_builder
        )
        self.secrets = tuple(secrets)

        self._tf_locks: dict[str, asyncio.Lock] = {}
        self._stop_event: asyncio.Event | None = None
        self._task: asyncio.Task[None] | None = None

    def _lock_for(self, timeframe: str) -> asyncio.Lock:
        lock = self._tf_locks.get(timeframe)
        if lock is None:
            lock = asyncio.Lock()
            self._tf_locks[timeframe] = lock
        return lock

    def _safe_error(self, exc: BaseException) -> str:
        return redact_secrets(str(exc), self.secrets)[:400]

    def _effective_lang(self) -> str:
        if self._lang_provider is None:
            return DEFAULT_LANGUAGE
        return normalize_language(self._lang_provider())

    @staticmethod
    def check_channel_permissions(channel: Any) -> list[str]:
        """Return required Discord permission names missing in ``channel``."""
        guild = getattr(channel, "guild", None)
        perms_for = getattr(channel, "permissions_for", None)
        me = getattr(guild, "me", None) if guild is not None else None
        if me is None or not callable(perms_for):
            return []
        perms = perms_for(me)
        if perms is None:
            return []
        return [
            perm_name
            for perm_name in _REQUIRED_NOTIFY_PERMS
            if not bool(getattr(perms, perm_name, False))
        ]

    async def _resolve_channel(self, client: Any, channel_id: int) -> Any:
        channel = client.get_channel(channel_id)
        if channel is not None:
            return channel
        return await client.fetch_channel(channel_id)

    async def _send_report(
        self,
        client: Any,
        execution: ScheduledTuneExecution,
        *,
        lang: str,
    ) -> tuple[bool, str | None]:
        channel_id = execution.schedule.channel_id
        if channel_id is None:
            return False, None
        try:
            channel = await self._resolve_channel(client, channel_id)
            embed = self._report_embed_builder(execution, lang=lang)
            await channel.send(embed=embed)
            return True, None
        except (discord.NotFound, discord.Forbidden, discord.HTTPException) as exc:
            err_msg = self._safe_error(exc)
            logger.warning(
                "Auto-tune scheduler could not send report to channel %s: %s",
                channel_id,
                err_msg,
            )
            return False, err_msg
        except Exception as exc:
            err_msg = self._safe_error(exc)
            logger.warning(
                "Unexpected error sending auto-tune report to channel %s: %s",
                channel_id,
                err_msg,
            )
            return False, err_msg

    async def execute_schedule(
        self,
        client: Any,
        schedule: AutoTuneSchedule,
        *,
        dry_run: bool = False,
        is_manual: bool = False,
        notify: bool | None = None,
        lang: str | None = None,
        now_utc: datetime | None = None,
    ) -> ScheduledTuneExecution:
        """Execute a single schedule under its per-timeframe lock and ``heavy_semaphore``."""
        lock = self._lock_for(schedule.timeframe)
        eff_lang = normalize_language(lang) if lang is not None else self._effective_lang()
        should_notify = (not is_manual) if notify is None else bool(notify)

        async with lock:
            active = await asyncio.to_thread(self.store.get_schedule, schedule.timeframe)
            if not is_manual and (active is None or not active.enabled):
                return ScheduledTuneExecution(
                    schedule=active if active is not None else schedule,
                    dry_run=dry_run,
                    is_manual=is_manual,
                )
            current = active if active is not None else schedule
            start_utc = _ensure_utc(now_utc or datetime.now(timezone.utc))
            start_mono = time_mod.monotonic()

            symbol_arg = ",".join(current.symbols) if current.symbols else None
            effective_apply = False if dry_run else current.apply
            preserve_manual: bool | None = True if not current.symbols else None
            updated_by = (
                f"schedule:{current.timeframe}:manual"
                if is_manual
                else f"schedule:{current.timeframe}"
            )

            tune_result: ParamsTuneCommandResult | None = None
            error_msg: str | None = None
            try:
                async with self.heavy_semaphore:
                    tune_result = await asyncio.to_thread(
                        self.params_service.tune_params,
                        symbol_arg,
                        current.timeframe,
                        objective=current.objective,
                        apply=effective_apply,
                        updated_by=updated_by,
                        lang=eff_lang,
                        refresh_cache=current.refresh_data,
                        preserve_manual=preserve_manual,
                        exclude_open_bars=True,
                    )
            except Exception as exc:
                error_msg = self._safe_error(exc)
                logger.warning(
                    "Scheduled auto-tune failed for [%s]: %s",
                    current.timeframe,
                    error_msg,
                )

            duration_sec = max(0.0, time_mod.monotonic() - start_mono)
            completed_utc = (
                start_utc
                if now_utc is not None
                else datetime.now(timezone.utc)
            )

            if error_msg is not None:
                status = "error"
                summary = error_msg[:180]
            elif tune_result is not None:
                accepted = sum(1 for r in tune_result.results if r.accepted)
                total = len(tune_result.results)
                failed_cnt = len(tune_result.failed_symbols)
                if failed_cnt > 0 and total == 0:
                    status = "error"
                    error_msg = "; ".join(
                        f"{sym}: {err[:80]}" for sym, err in tune_result.failed_symbols[:3]
                    )
                elif failed_cnt > 0:
                    status = "partial"
                else:
                    status = "ok"
                summary = f"{accepted}/{total} accepted"
                if failed_cnt > 0:
                    summary += f", {failed_cnt} failed"
            else:
                status = "error"
                summary = "No result"

            updated_schedule = current
            if not dry_run:
                next_run_dt: datetime | None = None
                if not is_manual:
                    anchor_dt = parse_iso_datetime(current.next_run_at_utc) or start_utc
                    next_run_dt = compute_next_run_utc(
                        current.frequency,
                        time_et=current.time_et,
                        day_of_week=current.day_of_week,
                        day_of_month=current.day_of_month,
                        interval_days=current.interval_days,
                        after_utc=completed_utc,
                        anchor_utc=anchor_dt,
                    )
                recorded = await asyncio.to_thread(
                    self.store.record_run,
                    current.timeframe,
                    status=status,
                    summary=summary,
                    duration_sec=duration_sec,
                    error=error_msg,
                    ran_at_utc=completed_utc,
                    next_run_at_utc=next_run_dt,
                )
                if recorded is not None:
                    updated_schedule = recorded

            execution = ScheduledTuneExecution(
                schedule=updated_schedule,
                tune_result=tune_result,
                duration_sec=duration_sec,
                dry_run=dry_run,
                is_manual=is_manual,
                error=error_msg,
            )

            if should_notify and updated_schedule.channel_id is not None:
                notified, notify_error = await self._send_report(
                    client, execution, lang=eff_lang
                )
                execution = replace(
                    execution, notified=notified, notify_error=notify_error
                )

            return execution

    async def run_due_schedules(
        self,
        client: Any,
        *,
        now_utc: datetime | None = None,
    ) -> list[ScheduledTuneExecution]:
        """Run every enabled schedule whose ``next_run_at_utc <= now_utc`` once."""
        ref_utc = _ensure_utc(now_utc or datetime.now(timezone.utc))
        all_schedules = await asyncio.to_thread(self.store.list_schedules)
        due: list[AutoTuneSchedule] = []
        for sched in all_schedules:
            if not sched.enabled:
                continue
            next_dt = parse_iso_datetime(sched.next_run_at_utc)
            if next_dt is not None and next_dt <= ref_utc:
                due.append(sched)

        executions: list[ScheduledTuneExecution] = []
        for sched in due:
            latest = await asyncio.to_thread(self.store.get_schedule, sched.timeframe)
            if latest is None or not latest.enabled:
                continue
            latest_next = parse_iso_datetime(latest.next_run_at_utc)
            if latest_next is None or latest_next > ref_utc:
                continue
            res = await self.execute_schedule(
                client,
                latest,
                dry_run=False,
                is_manual=False,
                notify=True,
                now_utc=now_utc,
            )
            executions.append(res)
            logger.info(
                "Scheduled auto-tune [%s] completed (status=%s, duration=%.1fs, next=%s, notified=%s).",
                res.schedule.timeframe,
                res.schedule.last_run_status,
                res.duration_sec,
                res.schedule.next_run_at_utc,
                res.notified,
            )
        return executions

    async def _run_loop(self, client: Any) -> None:
        stop_event = self._stop_event
        if stop_event is None:
            return
        try:
            if callable(getattr(client, "wait_until_ready", None)):
                await client.wait_until_ready()
            while not stop_event.is_set():
                try:
                    await self.run_due_schedules(client)
                except asyncio.CancelledError:
                    raise
                except Exception as exc:
                    logger.exception(
                        "Error in auto-tune scheduler tick: %s",
                        self._safe_error(exc),
                    )
                try:
                    await asyncio.wait_for(
                        stop_event.wait(),
                        timeout=float(self.check_interval_seconds),
                    )
                except asyncio.TimeoutError:
                    continue
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            logger.exception(
                "Auto-tune scheduler background loop stopped unexpectedly: %s",
                self._safe_error(exc),
            )

    def start(self, client: Any) -> None:
        """Start the periodic background scheduler task (idempotent)."""
        if self._task is not None and not self._task.done():
            return
        self._stop_event = asyncio.Event()
        self._task = asyncio.create_task(
            self._run_loop(client),
            name="schwab-radar-autotune-scheduler",
        )
        logger.info(
            "Started auto-tune background scheduler (interval=%ds, store=%s).",
            self.check_interval_seconds,
            self.store.state_path,
        )

    async def stop(self) -> None:
        """Stop the background scheduler task cleanly."""
        if self._stop_event is not None:
            self._stop_event.set()
        task = self._task
        self._task = None
        if task is not None:
            if not task.done():
                task.cancel()
            try:
                await task
            except asyncio.CancelledError:
                pass


__all__ = [
    "AUTOTUNE_SCHEDULE_CHECK_INTERVAL_SECONDS",
    "AutoTuneSchedule",
    "AutoTuneScheduleStore",
    "AutoTuneSchedulerManager",
    "DEFAULT_AUTOTUNE_SCHEDULE_PATH",
    "DEFAULT_SCHEDULE_DAY_OF_MONTH",
    "DEFAULT_SCHEDULE_TIME_ET",
    "DEFAULT_SCHEDULE_WEEKDAY",
    "MAX_INTERVAL_DAYS",
    "MIN_INTERVAL_DAYS",
    "MIN_SCHEDULE_CHECK_INTERVAL_SECONDS",
    "SCHEDULE_SCHEMA_VERSION",
    "SUPPORTED_SCHEDULE_FREQUENCIES",
    "ScheduleParseError",
    "ScheduledTuneExecution",
    "WEEKDAY_CODES",
    "WEEKDAY_TO_INDEX",
    "compute_next_run_utc",
    "format_time_et",
    "normalize_frequency",
    "normalize_weekday",
    "parse_time_et",
    "validate_schedule_params",
]
