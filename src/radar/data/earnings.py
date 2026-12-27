"""Per-symbol Earnings Blackout calendar store with atomic JSON caching."""

from __future__ import annotations

import json
import logging
import os
import threading
import time
from dataclasses import dataclass
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Any, Callable, Sequence

import requests

from radar.data.config import DEFAULT_DATA_DIR
from radar.data.paths import DataPaths
from radar.data.regime_map import BUILTIN_SYMBOL_REGIME_MAP

logger = logging.getLogger(__name__)

DEFAULT_EARNINGS_CACHE_PATH: Path = DataPaths.from_root(DEFAULT_DATA_DIR).earnings_calendar
DEFAULT_EARNINGS_POSITIVE_TTL_SECONDS: float = 24 * 3600.0
DEFAULT_EARNINGS_NEGATIVE_TTL_SECONDS: float = 12 * 3600.0
DEFAULT_EARNINGS_LOOKUP_TIMEOUT: float = 5.0

_YAHOO_QUOTE_SUMMARY_URL = "https://query2.finance.yahoo.com/v10/finance/quoteSummary/{symbol}"
_YAHOO_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (compatible; schwab-radar/1.0; +https://github.com/schwab-radar)"
    ),
    "Accept": "application/json",
}

_KNOWN_NON_EARNINGS_ETFS: frozenset[str] = frozenset(
    {
        sym
        for sym, (mapped, desc) in BUILTIN_SYMBOL_REGIME_MAP.items()
        if sym == mapped
        or "etf" in desc.lower()
        or desc in {"Broad Market", "Nasdaq 100"}
    }
    | {
        "TLT",
        "IEF",
        "SHY",
        "HYG",
        "LQD",
        "GLD",
        "SLV",
        "USO",
        "UNG",
        "SOXX",
        "SMH",
        "XBI",
        "IBB",
        "KRE",
        "ARKK",
        "VIXY",
        "UVXY",
        "JEPI",
        "JEPQ",
        "VXUS",
        "VEA",
        "VWO",
        "EEM",
        "EFA",
    }
)


def is_likely_etf(symbol: str) -> bool:
    """Return True for known index/sector/bond/commodity ETFs without corporate earnings."""
    return symbol.strip().upper() in _KNOWN_NON_EARNINGS_ETFS


@dataclass(frozen=True)
class EarningsBlackoutStatus:
    """Outcome of checking whether a symbol falls inside its earnings blackout window."""

    symbol: str
    is_blocked: bool
    earnings_date: date | None = None
    days_delta: int | None = None  # earnings_date - ref_date
    source: str = "none"  # "cache", "yahoo", "skipped_etf", "unavailable"
    reason: str | None = None


def _parse_iso_date(raw: object) -> date | None:
    if not isinstance(raw, str) or not raw.strip():
        return None
    try:
        return date.fromisoformat(raw.strip()[:10])
    except ValueError:
        return None


def _parse_epoch_or_fmt_date(entry: object) -> date | None:
    if isinstance(entry, dict):
        fmt = entry.get("fmt")
        parsed_fmt = _parse_iso_date(fmt)
        if parsed_fmt is not None:
            return parsed_fmt
        raw_ts = entry.get("raw")
        if isinstance(raw_ts, (int, float)) and raw_ts > 0:
            try:
                return datetime.fromtimestamp(float(raw_ts), tz=timezone.utc).date()
            except (OSError, OverflowError, ValueError):
                return None
    return _parse_iso_date(entry)


def lookup_earnings_date_yahoo(
    symbol: str,
    *,
    session: requests.Session | None = None,
    timeout: float = DEFAULT_EARNINGS_LOOKUP_TIMEOUT,
) -> date | None:
    """Fetch nearest upcoming/recent earnings date from Yahoo Finance (fail-open)."""
    clean_sym = symbol.strip().upper()
    if not clean_sym or is_likely_etf(clean_sym):
        return None

    url = _YAHOO_QUOTE_SUMMARY_URL.format(symbol=clean_sym)
    http = session or requests.Session()
    owns_session = session is None
    try:
        resp = http.get(
            url,
            params={"modules": "calendarEvents"},
            headers=_YAHOO_HEADERS,
            timeout=timeout,
        )
        if resp.status_code != 200:
            logger.debug(
                "Yahoo earnings lookup for %s returned HTTP %d.",
                clean_sym,
                resp.status_code,
            )
            return None
        payload = resp.json()
    except (requests.RequestException, ValueError) as exc:
        logger.debug("Yahoo earnings lookup failed for %s: %s", clean_sym, exc)
        return None
    finally:
        if owns_session:
            close_fn = getattr(http, "close", None)
            if callable(close_fn):
                close_fn()

    if not isinstance(payload, dict):
        return None
    results = (payload.get("quoteSummary") or {}).get("result")
    if not isinstance(results, list) or not results:
        return None
    first = results[0]
    if not isinstance(first, dict):
        return None
    cal_events = first.get("calendarEvents")
    if not isinstance(cal_events, dict):
        return None
    earnings = cal_events.get("earnings")
    if not isinstance(earnings, dict):
        return None
    raw_dates = earnings.get("earningsDate")
    if not isinstance(raw_dates, list) or not raw_dates:
        return None

    parsed_dates: list[date] = []
    for item in raw_dates:
        parsed = _parse_epoch_or_fmt_date(item)
        if parsed is not None:
            parsed_dates.append(parsed)
    return min(parsed_dates) if parsed_dates else None


EarningsFetcher = Callable[[str], date | None]


class EarningsCalendarStore:
    """Thread-safe atomic cache for per-symbol earnings dates & blackout checks."""

    def __init__(
        self,
        state_path: Path | str = DEFAULT_EARNINGS_CACHE_PATH,
        *,
        positive_ttl_seconds: float = DEFAULT_EARNINGS_POSITIVE_TTL_SECONDS,
        negative_ttl_seconds: float = DEFAULT_EARNINGS_NEGATIVE_TTL_SECONDS,
        fetcher: EarningsFetcher | None = None,
        clock: Callable[[], float] | None = None,
    ) -> None:
        self.state_path = Path(state_path)
        self.positive_ttl_seconds = max(60.0, float(positive_ttl_seconds))
        self.negative_ttl_seconds = max(60.0, float(negative_ttl_seconds))
        self._fetcher: EarningsFetcher = fetcher or lookup_earnings_date_yahoo
        self._clock: Callable[[], float] = clock or time.time
        self._lock = threading.RLock()
        self._entries: dict[str, dict[str, Any]] = {}
        self._loaded = False

    def _ensure_loaded(self) -> None:
        if self._loaded:
            return
        self._loaded = True
        if not self.state_path.exists():
            return
        try:
            raw = json.loads(self.state_path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            logger.warning(
                "Failed loading earnings cache '%s' (starting fresh): %s",
                self.state_path,
                exc,
            )
            return
        if isinstance(raw, dict):
            entries = raw.get("entries", raw)
            if isinstance(entries, dict):
                self._entries = {
                    str(k).upper(): v
                    for k, v in entries.items()
                    if isinstance(v, dict)
                }

    def _save_atomic(self) -> None:
        self.state_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "version": 1,
            "updated_at": datetime.now(timezone.utc).isoformat(),
            "entries": self._entries,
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
        except OSError as exc:
            logger.warning(
                "Failed saving earnings cache '%s': %s", self.state_path, exc
            )
            try:
                if tmp_path.exists():
                    tmp_path.unlink()
            except OSError:
                pass

    def _get_or_fetch_date(
        self, symbol: str, *, allow_network: bool = True
    ) -> tuple[date | None, str]:
        now_ts = self._clock()
        with self._lock:
            self._ensure_loaded()
            cached = self._entries.get(symbol)
            if cached is not None:
                fetched_at = cached.get("fetched_at")
                cached_date = _parse_iso_date(cached.get("earnings_date"))
                ttl = (
                    self.positive_ttl_seconds
                    if cached_date is not None
                    else self.negative_ttl_seconds
                )
                if (
                    isinstance(fetched_at, (int, float))
                    and (now_ts - float(fetched_at)) < ttl
                ):
                    return cached_date, "cache"

        if not allow_network:
            return None, "unavailable"

        fetched_date: date | None = None
        try:
            fetched_date = self._fetcher(symbol)
        except Exception as exc:
            logger.warning(
                "Earnings lookup error for %s (fail-open): %s", symbol, exc
            )
            fetched_date = None

        with self._lock:
            self._ensure_loaded()
            self._entries[symbol] = {
                "earnings_date": (
                    fetched_date.isoformat() if fetched_date is not None else None
                ),
                "fetched_at": now_ts,
            }
            self._save_atomic()

        return fetched_date, ("yahoo" if fetched_date is not None else "unavailable")

    def check_blackout(
        self,
        symbol: str,
        ref_date: date,
        *,
        days_before: int = 2,
        days_after: int = 1,
        allow_network: bool = True,
    ) -> EarningsBlackoutStatus:
        """Check whether ``symbol`` is inside ``[-days_before, +days_after]`` of earnings."""
        clean_sym = symbol.strip().upper()
        if not clean_sym:
            return EarningsBlackoutStatus(symbol="", is_blocked=False, source="none")
        if is_likely_etf(clean_sym):
            return EarningsBlackoutStatus(
                symbol=clean_sym, is_blocked=False, source="skipped_etf"
            )

        earnings_date, source = self._get_or_fetch_date(
            clean_sym, allow_network=allow_network
        )
        if earnings_date is None:
            return EarningsBlackoutStatus(
                symbol=clean_sym, is_blocked=False, source=source
            )

        days_delta = (earnings_date - ref_date).days
        # Block when earnings is within next `days_before` days (0 <= delta <= days_before)
        # or occurred within last `days_after` days (-days_after <= delta < 0).
        is_blocked = (-max(0, days_after)) <= days_delta <= max(0, days_before)
        reason = None
        if is_blocked:
            if days_delta > 0:
                reason = f"earnings_in_{days_delta}d ({earnings_date.isoformat()})"
            elif days_delta == 0:
                reason = f"earnings_today ({earnings_date.isoformat()})"
            else:
                reason = f"earnings_ago_{abs(days_delta)}d ({earnings_date.isoformat()})"

        return EarningsBlackoutStatus(
            symbol=clean_sym,
            is_blocked=is_blocked,
            earnings_date=earnings_date,
            days_delta=days_delta,
            source=source,
            reason=reason,
        )

    def check_many(
        self,
        symbols: Sequence[str],
        ref_date: date,
        *,
        days_before: int = 2,
        days_after: int = 1,
        allow_network: bool = True,
    ) -> dict[str, EarningsBlackoutStatus]:
        """Evaluate earnings blackout status per symbol independently."""
        return {
            sym.strip().upper(): self.check_blackout(
                sym,
                ref_date,
                days_before=days_before,
                days_after=days_after,
                allow_network=allow_network,
            )
            for sym in symbols
            if sym and sym.strip()
        }
