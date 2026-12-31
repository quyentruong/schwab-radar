"""Layer 2c: US Macro Event Calendar (FOMC/CPI/NFP/PCE) & Manual Rumor Shield."""

from __future__ import annotations

import json
import logging
import os
import re
import threading
from dataclasses import dataclass
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any

from radar.data.config import DEFAULT_DATA_DIR, TIMEZONE_ET
from radar.data.paths import DataPaths

logger = logging.getLogger(__name__)

DEFAULT_MACRO_SHIELD_PATH: Path = DataPaths.from_root(DEFAULT_DATA_DIR).macro_shield
SUPPORTED_MACRO_CATEGORIES: tuple[str, ...] = ("FOMC", "CPI", "NFP", "PCE", "CUSTOM")
SUPPORTED_MACRO_IMPACTS: tuple[str, ...] = ("HIGH", "MEDIUM")
_SCHEMA_VERSION = 1
_TIME_ET_RE = re.compile(r"^([01]\d|2[0-3]):[0-5]\d$")


def _first_friday(year: int, month: int) -> date:
    d = date(year, month, 1)
    offset = (4 - d.weekday()) % 7  # Friday == 4
    result = d + timedelta(days=offset)
    # Shift if landing on Jan 1 (New Year's Day) or Jul 3/4 Independence Day holiday
    if result.month == 1 and result.day == 1:
        return result + timedelta(days=7)
    if result.month == 7 and result.day == 4:
        return result - timedelta(days=1)
    return result


def _parse_iso_date(raw: object) -> date | None:
    if not isinstance(raw, str) or not raw.strip():
        return None
    try:
        return date.fromisoformat(raw.strip()[:10])
    except ValueError:
        return None


def _parse_iso_utc(raw: object) -> datetime | None:
    if not isinstance(raw, str) or not raw.strip():
        return None
    cleaned = raw.strip().replace("Z", "+00:00")
    try:
        dt = datetime.fromisoformat(cleaned)
    except ValueError:
        return None
    return (
        dt.replace(tzinfo=timezone.utc)
        if dt.tzinfo is None
        else dt.astimezone(timezone.utc)
    )


@dataclass(frozen=True)
class MacroEvent:
    """Single scheduled macro catalyst or user-defined sensitive market date."""

    event_date: date
    name: str
    category: str = "CUSTOM"
    impact: str = "HIGH"
    time_et: str | None = None
    source: str = "builtin"  # "builtin" | "estimated" | "custom"

    def __post_init__(self) -> None:
        cat = self.category.strip().upper()
        if cat not in SUPPORTED_MACRO_CATEGORIES:
            raise ValueError(
                f"Unsupported macro category '{self.category}'. Expected one of {SUPPORTED_MACRO_CATEGORIES}."
            )
        imp = self.impact.strip().upper()
        if imp not in SUPPORTED_MACRO_IMPACTS:
            raise ValueError(
                f"Unsupported macro impact '{self.impact}'. Expected one of {SUPPORTED_MACRO_IMPACTS}."
            )
        object.__setattr__(self, "category", cat)
        object.__setattr__(self, "impact", imp)
        object.__setattr__(self, "name", self.name.strip())
        if self.time_et is not None:
            cleaned_time = self.time_et.strip()
            if cleaned_time and not _TIME_ET_RE.match(cleaned_time):
                raise ValueError(
                    f"Invalid time_et '{self.time_et}'. Expected 24h HH:MM format (e.g. '08:30' or '14:00')."
                )
            object.__setattr__(self, "time_et", cleaned_time or None)


@dataclass(frozen=True)
class ManualShieldState:
    """Persistent manual/timed rumor shield toggle stored in ``macro_shield.json``."""

    active: bool = False
    reason: str = ""
    activated_at_utc: datetime | None = None
    expires_at_utc: datetime | None = None

    def is_effective(self, now_utc: datetime) -> bool:
        if not self.active:
            return False
        if self.expires_at_utc is not None:
            ref = (
                now_utc.replace(tzinfo=timezone.utc)
                if now_utc.tzinfo is None
                else now_utc.astimezone(timezone.utc)
            )
            if ref >= self.expires_at_utc:
                return False
        return True


@dataclass(frozen=True)
class MacroShieldStatus:
    """Evaluation snapshot returned by ``MacroShieldStore.evaluate()``."""

    is_blocked: bool
    active_events: tuple[MacroEvent, ...]
    upcoming_events: tuple[MacroEvent, ...]
    manual_shield: ManualShieldState
    reason: str | None = None


def _build_builtin_macro_calendar() -> tuple[MacroEvent, ...]:
    """Offline-safe built-in US high-impact macro schedule (2026–2027).

    Dates follow the standard Federal Reserve (FOMC 2:00 PM ET), BLS (CPI & NFP
    8:30 AM ET), and BEA (Core PCE 8:30 AM ET) release calendars. Users may add
    or override any event date via ``MacroShieldStore.add_custom_event()`` or
    Discord ``/macro add``.
    """
    events: list[MacroEvent] = []

    # FOMC Rate Decisions (2:00 PM ET, 8 scheduled meetings per year)
    fomc_dates: dict[int, tuple[str, ...]] = {
        2026: (
            "2026-01-28",
            "2026-03-18",
            "2026-04-29",
            "2026-06-17",
            "2026-07-29",
            "2026-09-16",
            "2026-10-28",
            "2026-12-09",
        ),
        2027: (
            "2027-01-27",
            "2027-03-17",
            "2027-04-28",
            "2027-06-16",
            "2027-07-28",
            "2027-09-15",
            "2027-10-27",
            "2027-12-08",
        ),
    }
    for yr, raw_list in fomc_dates.items():
        for raw_d in raw_list:
            events.append(
                MacroEvent(
                    event_date=date.fromisoformat(raw_d),
                    name=f"FOMC Rate Decision ({yr})",
                    category="FOMC",
                    impact="HIGH",
                    time_et="14:00",
                    source="builtin",
                )
            )

    # US CPI Releases (8:30 AM ET, mid-month Tue/Wed/Thu)
    cpi_dates: dict[int, tuple[str, ...]] = {
        2026: (
            "2026-01-13",
            "2026-02-11",
            "2026-03-11",
            "2026-04-14",
            "2026-05-12",
            "2026-06-10",
            "2026-07-14",
            "2026-08-12",
            "2026-09-11",
            "2026-10-14",
            "2026-11-12",
            "2026-12-10",
        ),
        2027: (
            "2027-01-13",
            "2027-02-10",
            "2027-03-10",
            "2027-04-13",
            "2027-05-12",
            "2027-06-10",
            "2027-07-13",
            "2027-08-11",
            "2027-09-14",
            "2027-10-13",
            "2027-11-10",
            "2027-12-14",
        ),
    }
    for raw_list in cpi_dates.values():
        for raw_d in raw_list:
            events.append(
                MacroEvent(
                    event_date=date.fromisoformat(raw_d),
                    name="US CPI Inflation Report",
                    category="CPI",
                    impact="HIGH",
                    time_et="08:30",
                    source="builtin",
                )
            )

    # US Core PCE Releases (8:30 AM ET, final Thursday/Friday of month)
    pce_dates: dict[int, tuple[str, ...]] = {
        2026: (
            "2026-01-30",
            "2026-02-27",
            "2026-03-27",
            "2026-04-30",
            "2026-05-29",
            "2026-06-26",
            "2026-07-31",
            "2026-08-28",
            "2026-09-25",
            "2026-10-30",
            "2026-11-25",
            "2026-12-23",
        ),
        2027: (
            "2027-01-29",
            "2027-02-26",
            "2027-03-26",
            "2027-04-30",
            "2027-05-28",
            "2027-06-25",
            "2027-07-30",
            "2027-08-27",
            "2027-09-24",
            "2027-10-29",
            "2027-11-24",
            "2027-12-23",
        ),
    }
    for raw_list in pce_dates.values():
        for raw_d in raw_list:
            events.append(
                MacroEvent(
                    event_date=date.fromisoformat(raw_d),
                    name="US Core PCE Price Index",
                    category="PCE",
                    impact="HIGH",
                    time_et="08:30",
                    source="builtin",
                )
            )

    # US Non-Farm Payrolls (NFP, 8:30 AM ET, first Friday of each month)
    for yr in (2026, 2027):
        for month in range(1, 13):
            events.append(
                MacroEvent(
                    event_date=_first_friday(yr, month),
                    name="US Non-Farm Payrolls (NFP)",
                    category="NFP",
                    impact="HIGH",
                    time_et="08:30",
                    source="builtin",
                )
            )

    events.sort(key=lambda e: (e.event_date, e.time_et or "", e.category, e.name))
    return tuple(events)


BUILTIN_MACRO_EVENTS: tuple[MacroEvent, ...] = _build_builtin_macro_calendar()
_BUILTIN_YEARS: frozenset[int] = frozenset({e.event_date.year for e in BUILTIN_MACRO_EVENTS})


def _estimate_fallback_events(start_date: date, end_date: date) -> list[MacroEvent]:
    """Generate estimated NFP dates for years outside ``BUILTIN_MACRO_EVENTS``."""
    out: list[MacroEvent] = []
    for yr in range(start_date.year, end_date.year + 1):
        if yr in _BUILTIN_YEARS:
            continue
        for month in range(1, 13):
            d = _first_friday(yr, month)
            if start_date <= d <= end_date:
                out.append(
                    MacroEvent(
                        event_date=d,
                        name="US Non-Farm Payrolls (NFP, est.)",
                        category="NFP",
                        impact="HIGH",
                        time_et="08:30",
                        source="estimated",
                    )
                )
    return out


class MacroShieldStore:
    """Thread-safe atomic JSON store for Macro Calendar & Manual Rumor Shield.

    Hot-reloads automatically whenever ``state_path`` changes on disk (via
    ``mtime_ns`` tracking) so ``SignalScanner`` and Discord ``/macro`` stay in
    sync without restarting services.
    """

    def __init__(
        self,
        state_path: Path | str = DEFAULT_MACRO_SHIELD_PATH,
        *,
        include_builtin: bool = True,
    ) -> None:
        self.state_path = Path(state_path)
        self.include_builtin = bool(include_builtin)
        self._lock = threading.RLock()
        self._last_mtime_ns: int | None = None
        self._manual = ManualShieldState()
        self._custom_events: list[MacroEvent] = []

    def _reload_if_changed(self) -> None:
        try:
            st = self.state_path.stat()
            mtime_ns = st.st_mtime_ns
        except FileNotFoundError:
            if self._last_mtime_ns is not None:
                self._manual = ManualShieldState()
                self._custom_events = []
                self._last_mtime_ns = None
            return
        except OSError as exc:
            logger.debug("Stat failed on macro shield '%s': %s", self.state_path, exc)
            return

        if self._last_mtime_ns == mtime_ns:
            return

        try:
            raw = json.loads(self.state_path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            logger.warning(
                "Failed loading macro shield '%s' (keeping previous state): %s",
                self.state_path,
                exc,
            )
            return

        manual = ManualShieldState()
        custom_events: list[MacroEvent] = []
        if isinstance(raw, dict):
            raw_manual = raw.get("manual_shield")
            if isinstance(raw_manual, dict):
                manual = ManualShieldState(
                    active=bool(raw_manual.get("active", False)),
                    reason=str(raw_manual.get("reason") or "").strip(),
                    activated_at_utc=_parse_iso_utc(raw_manual.get("activated_at_utc")),
                    expires_at_utc=_parse_iso_utc(raw_manual.get("expires_at_utc")),
                )
            raw_events = raw.get("custom_events")
            if isinstance(raw_events, list):
                for entry in raw_events:
                    if not isinstance(entry, dict):
                        continue
                    ev_date = _parse_iso_date(entry.get("date"))
                    ev_name = str(entry.get("name") or "").strip()
                    if ev_date is None or not ev_name:
                        continue
                    raw_cat = str(entry.get("category") or "CUSTOM").strip().upper()
                    if raw_cat not in SUPPORTED_MACRO_CATEGORIES:
                        raw_cat = "CUSTOM"
                    raw_imp = str(entry.get("impact") or "HIGH").strip().upper()
                    if raw_imp not in SUPPORTED_MACRO_IMPACTS:
                        raw_imp = "HIGH"
                    custom_events.append(
                        MacroEvent(
                            event_date=ev_date,
                            name=ev_name,
                            category=raw_cat,
                            impact=raw_imp,
                            time_et=(
                                str(entry["time_et"]).strip()
                                if entry.get("time_et") is not None
                                else None
                            ),
                            source="custom",
                        )
                    )

        custom_events.sort(key=lambda e: (e.event_date, e.time_et or "", e.name))
        self._manual = manual
        self._custom_events = custom_events
        self._last_mtime_ns = mtime_ns

    def _save_atomic(self) -> None:
        self.state_path.parent.mkdir(parents=True, exist_ok=True)
        payload: dict[str, Any] = {
            "version": _SCHEMA_VERSION,
            "updated_at": datetime.now(timezone.utc).isoformat(),
            "manual_shield": {
                "active": self._manual.active,
                "reason": self._manual.reason,
                "activated_at_utc": (
                    self._manual.activated_at_utc.isoformat()
                    if self._manual.activated_at_utc is not None
                    else None
                ),
                "expires_at_utc": (
                    self._manual.expires_at_utc.isoformat()
                    if self._manual.expires_at_utc is not None
                    else None
                ),
            },
            "custom_events": [
                {
                    "date": ev.event_date.isoformat(),
                    "name": ev.name,
                    "category": ev.category,
                    "impact": ev.impact,
                    "time_et": ev.time_et,
                }
                for ev in self._custom_events
            ],
        }
        tmp_path = self.state_path.with_name(
            f".{self.state_path.name}.tmp.{os.getpid()}.{threading.get_ident()}"
        )
        try:
            tmp_path.write_text(
                json.dumps(payload, indent=2, sort_keys=True),
                encoding="utf-8",
            )
            os.replace(tmp_path, self.state_path)
        except OSError:
            try:
                if tmp_path.exists():
                    tmp_path.unlink()
            except OSError:
                pass
            raise
        try:
            self._last_mtime_ns = self.state_path.stat().st_mtime_ns
        except OSError:
            self._last_mtime_ns = None

    def _all_events_in_range(
        self, start_date: date, end_date: date
    ) -> list[MacroEvent]:
        events: list[MacroEvent] = []
        if self.include_builtin:
            events.extend(
                ev for ev in BUILTIN_MACRO_EVENTS if start_date <= ev.event_date <= end_date
            )
            events.extend(_estimate_fallback_events(start_date, end_date))
        events.extend(
            ev for ev in self._custom_events if start_date <= ev.event_date <= end_date
        )
        events.sort(key=lambda e: (e.event_date, e.time_et or "", e.category, e.name))
        return events

    def list_upcoming(
        self,
        ref_date: date,
        *,
        days: int = 14,
    ) -> tuple[MacroEvent, ...]:
        """Return built-in + custom macro events in ``[ref_date, ref_date + days]``."""
        end_date = ref_date + timedelta(days=max(0, int(days)))
        with self._lock:
            self._reload_if_changed()
            return tuple(self._all_events_in_range(ref_date, end_date))

    def evaluate(
        self,
        ref_utc: datetime | None = None,
        *,
        lookahead_days: int = 1,
        include_medium: bool = False,
    ) -> MacroShieldStatus:
        """Evaluate whether today (ET) is blocked by a macro event or manual shield."""
        now_utc = (ref_utc or datetime.now(timezone.utc)).astimezone(timezone.utc)
        today_et = now_utc.astimezone(TIMEZONE_ET).date()
        end_date = today_et + timedelta(days=max(0, int(lookahead_days)))

        with self._lock:
            self._reload_if_changed()
            manual_raw = self._manual
            events = self._all_events_in_range(today_et, end_date)

        manual_effective = manual_raw.is_effective(now_utc)
        manual_state = (
            manual_raw if manual_effective else ManualShieldState(active=False)
        )

        active_events = tuple(
            ev
            for ev in events
            if ev.event_date == today_et
            and (ev.impact == "HIGH" or include_medium)
        )
        upcoming_events = tuple(
            ev for ev in events if ev.event_date > today_et
        )

        reasons: list[str] = []
        if manual_effective:
            detail = manual_state.reason or "manual_rumor_shield"
            reasons.append(f"manual_shield:{detail}")
        if active_events:
            labels = ", ".join(ev.category if ev.category != "CUSTOM" else ev.name for ev in active_events)
            reasons.append(f"macro_event:{labels}")

        is_blocked = bool(manual_effective or active_events)
        return MacroShieldStatus(
            is_blocked=is_blocked,
            active_events=active_events,
            upcoming_events=upcoming_events,
            manual_shield=manual_state,
            reason="; ".join(reasons) if reasons else None,
        )

    def set_manual_shield(
        self,
        hours: float | None = 24.0,
        reason: str = "",
        *,
        now_utc: datetime | None = None,
    ) -> ManualShieldState:
        """Enable the manual rumor shield (``hours=None`` or ``<= 0`` means until cleared)."""
        ref = (now_utc or datetime.now(timezone.utc)).astimezone(timezone.utc)
        expires = (
            ref + timedelta(hours=float(hours))
            if hours is not None and float(hours) > 0.0
            else None
        )
        state = ManualShieldState(
            active=True,
            reason=reason.strip()[:200],
            activated_at_utc=ref,
            expires_at_utc=expires,
        )
        with self._lock:
            self._reload_if_changed()
            self._manual = state
            self._save_atomic()
        return state

    def clear_manual_shield(self) -> ManualShieldState:
        """Disable any active manual rumor shield."""
        state = ManualShieldState(active=False)
        with self._lock:
            self._reload_if_changed()
            self._manual = state
            self._save_atomic()
        return state

    def add_custom_event(
        self,
        event_date: date,
        name: str,
        *,
        category: str = "CUSTOM",
        impact: str = "HIGH",
        time_et: str | None = None,
    ) -> MacroEvent:
        """Add or update a custom sensitive date in ``macro_shield.json``."""
        clean_name = name.strip()
        if not clean_name:
            raise ValueError("Custom macro event name must be non-empty.")
        ev = MacroEvent(
            event_date=event_date,
            name=clean_name[:120],
            category=category,
            impact=impact,
            time_et=time_et,
            source="custom",
        )
        with self._lock:
            self._reload_if_changed()
            self._custom_events = [
                existing
                for existing in self._custom_events
                if not (
                    existing.event_date == ev.event_date
                    and existing.name.lower() == ev.name.lower()
                )
            ]
            self._custom_events.append(ev)
            self._custom_events.sort(
                key=lambda e: (e.event_date, e.time_et or "", e.name)
            )
            self._save_atomic()
        return ev

    def remove_custom_event(
        self,
        event_date: date,
        name: str | None = None,
    ) -> int:
        """Remove custom event(s) matching ``event_date`` (and optional ``name``)."""
        name_lower = name.strip().lower() if name and name.strip() else None
        with self._lock:
            self._reload_if_changed()
            before = len(self._custom_events)
            self._custom_events = [
                ev
                for ev in self._custom_events
                if not (
                    ev.event_date == event_date
                    and (name_lower is None or ev.name.lower() == name_lower)
                )
            ]
            removed = before - len(self._custom_events)
            if removed > 0:
                self._save_atomic()
            return removed
