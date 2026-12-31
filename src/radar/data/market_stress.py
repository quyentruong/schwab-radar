"""Layer 2d: Early Market Stress Sensor (VIX spike + TLT/SPY hawkish shock)."""

from __future__ import annotations

import json
import logging
import math
import os
import threading
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

import requests

from radar.data.config import DEFAULT_DATA_DIR
from radar.data.paths import DataPaths

logger = logging.getLogger(__name__)

DEFAULT_MARKET_STRESS_CACHE_PATH: Path = DataPaths.from_root(
    DEFAULT_DATA_DIR
).market_stress_cache
DEFAULT_MARKET_STRESS_TTL_SECONDS: float = 5 * 60.0
DEFAULT_VIX_TIMEOUT: float = 5.0

_YAHOO_VIX_CHART_URL = (
    "https://query1.finance.yahoo.com/v8/finance/chart/%5EVIX"
)
_YAHOO_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (compatible; schwab-radar/1.0; +https://github.com/schwab-radar)"
    ),
    "Accept": "application/json",
}


@dataclass(frozen=True)
class MarketStressConfig:
    """Thresholds for VIX fear spikes and hawkish bond-equity simultaneous selloffs."""

    enabled: bool = True
    vix_high_threshold: float = 25.0
    vix_daily_jump_pct: float = 12.0
    spy_drop_pct: float = 1.2
    tlt_drop_pct: float = 1.0
    cache_ttl_seconds: float = DEFAULT_MARKET_STRESS_TTL_SECONDS

    def __post_init__(self) -> None:
        if self.vix_high_threshold <= 0.0:
            raise ValueError("vix_high_threshold must be > 0.")
        if self.vix_daily_jump_pct <= 0.0:
            raise ValueError("vix_daily_jump_pct must be > 0.")
        if self.spy_drop_pct <= 0.0:
            raise ValueError("spy_drop_pct must be > 0.")
        if self.tlt_drop_pct <= 0.0:
            raise ValueError("tlt_drop_pct must be > 0.")
        if self.cache_ttl_seconds < 10.0:
            raise ValueError("cache_ttl_seconds must be >= 10.")


@dataclass(frozen=True)
class MarketStressSnapshot:
    """Point-in-time market stress evaluation combining VIX and TLT/SPY moves."""

    is_stressed: bool
    trigger_reasons: tuple[str, ...]
    vix_level: float | None
    vix_change_pct: float | None
    spy_change_pct: float | None
    tlt_change_pct: float | None
    source: str
    checked_at_utc: datetime


def _finite_float(val: object) -> float | None:
    if val is None or isinstance(val, bool):
        return None
    if isinstance(val, (int, float, str)):
        try:
            num = float(val)
        except (TypeError, ValueError):
            return None
        return num if math.isfinite(num) else None
    return None


def fetch_yahoo_vix_quote(
    *,
    session: requests.Session | None = None,
    timeout: float = DEFAULT_VIX_TIMEOUT,
) -> tuple[float | None, float | None]:
    """Fetch ``(vix_level, vix_daily_change_pct)`` from Yahoo Finance (fail-open)."""
    http = session or requests.Session()
    owns_session = session is None
    try:
        resp = http.get(
            _YAHOO_VIX_CHART_URL,
            params={"range": "2d", "interval": "1d"},
            headers=_YAHOO_HEADERS,
            timeout=timeout,
        )
        if resp.status_code != 200:
            logger.debug("Yahoo VIX fetch returned HTTP %d.", resp.status_code)
            return None, None
        payload = resp.json()
    except (requests.RequestException, ValueError) as exc:
        logger.debug("Yahoo VIX fetch failed (fail-open): %s", exc)
        return None, None
    finally:
        if owns_session:
            close_fn = getattr(http, "close", None)
            if callable(close_fn):
                close_fn()

    if not isinstance(payload, dict):
        return None, None
    chart = payload.get("chart")
    if not isinstance(chart, dict):
        return None, None
    results = chart.get("result")
    if not isinstance(results, list) or not results:
        return None, None
    first = results[0]
    if not isinstance(first, dict):
        return None, None
    meta = first.get("meta")
    if not isinstance(meta, dict):
        return None, None

    level = _finite_float(meta.get("regularMarketPrice"))
    prev_close = _finite_float(meta.get("previousClose"))

    valid_closes: list[float] = []
    indicators = first.get("indicators")
    if isinstance(indicators, dict):
        quotes = indicators.get("quote")
        if isinstance(quotes, list) and quotes and isinstance(quotes[0], dict):
            closes = quotes[0].get("close")
            if isinstance(closes, list):
                valid_closes = [
                    c for c in (_finite_float(v) for v in closes) if c is not None and c > 0
                ]
    if level is None and valid_closes:
        level = valid_closes[-1]
    if prev_close is None or prev_close <= 0.0:
        if len(valid_closes) >= 2:
            prev_close = valid_closes[-2]
        else:
            prev_close = _finite_float(meta.get("chartPreviousClose"))

    if level is None or level <= 0.0:
        return None, None
    chg_pct: float | None = None
    if prev_close is not None and prev_close > 0.0:
        chg_pct = ((level / prev_close) - 1.0) * 100.0
    return level, chg_pct


VixFetcher = Callable[[], tuple[float | None, float | None]]


class MarketStressMonitor:
    """Detects VIX spikes and simultaneous bond/equity hawkish selloffs (TLT + SPY)."""

    def __init__(
        self,
        config: MarketStressConfig | None = None,
        *,
        cache_path: Path | str = DEFAULT_MARKET_STRESS_CACHE_PATH,
        vix_fetcher: VixFetcher | None = None,
        clock: Callable[[], float] | None = None,
    ) -> None:
        self.config = config or MarketStressConfig()
        self.cache_path = Path(cache_path)
        self._vix_fetcher: VixFetcher = vix_fetcher or fetch_yahoo_vix_quote
        self._clock: Callable[[], float] = clock or time.time
        self._lock = threading.RLock()
        self._cached_vix: tuple[float | None, float | None, float] | None = None
        self._loaded = False

    def _ensure_loaded(self) -> None:
        if self._loaded:
            return
        self._loaded = True
        if not self.cache_path.exists():
            return
        try:
            raw = json.loads(self.cache_path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            logger.debug(
                "Failed loading market stress cache '%s': %s", self.cache_path, exc
            )
            return
        if isinstance(raw, dict):
            fetched_at = _finite_float(raw.get("fetched_at"))
            if fetched_at is not None:
                self._cached_vix = (
                    _finite_float(raw.get("vix_level")),
                    _finite_float(raw.get("vix_change_pct")),
                    fetched_at,
                )

    def _save_atomic(
        self,
        vix_level: float | None,
        vix_change_pct: float | None,
        fetched_at: float,
    ) -> None:
        self.cache_path.parent.mkdir(parents=True, exist_ok=True)
        payload: dict[str, Any] = {
            "version": 1,
            "fetched_at": fetched_at,
            "vix_level": vix_level,
            "vix_change_pct": vix_change_pct,
            "updated_at": datetime.now(timezone.utc).isoformat(),
        }
        tmp_path = self.cache_path.with_name(
            f".{self.cache_path.name}.tmp.{os.getpid()}.{threading.get_ident()}"
        )
        try:
            tmp_path.write_text(
                json.dumps(payload, indent=2, sort_keys=True),
                encoding="utf-8",
            )
            os.replace(tmp_path, self.cache_path)
        except OSError as exc:
            logger.debug(
                "Failed saving market stress cache '%s': %s", self.cache_path, exc
            )
            try:
                if tmp_path.exists():
                    tmp_path.unlink()
            except OSError:
                pass

    def _get_vix(
        self, *, allow_network: bool = True
    ) -> tuple[float | None, float | None, str]:
        now_ts = self._clock()
        with self._lock:
            self._ensure_loaded()
            if self._cached_vix is not None:
                lvl, chg, fetched_at = self._cached_vix
                if (now_ts - fetched_at) < self.config.cache_ttl_seconds:
                    return lvl, chg, "cache"

        if not allow_network:
            return None, None, "disabled"

        try:
            lvl, chg = self._vix_fetcher()
        except Exception as exc:
            logger.warning("VIX fetch error (fail-open): %s", exc)
            lvl, chg = None, None

        source = "yahoo_vix" if lvl is not None else "unavailable"
        with self._lock:
            self._cached_vix = (lvl, chg, now_ts)
            self._save_atomic(lvl, chg, now_ts)
        return lvl, chg, source

    def evaluate(
        self,
        now_utc: datetime | None = None,
        *,
        spy_change_pct: float | None = None,
        tlt_change_pct: float | None = None,
        allow_network: bool = True,
    ) -> MarketStressSnapshot:
        """Evaluate combined VIX & TLT/SPY hawkish shock stress signals."""
        checked_at = (now_utc or datetime.now(timezone.utc)).astimezone(timezone.utc)
        cfg = self.config
        if not cfg.enabled:
            return MarketStressSnapshot(
                is_stressed=False,
                trigger_reasons=(),
                vix_level=None,
                vix_change_pct=None,
                spy_change_pct=spy_change_pct,
                tlt_change_pct=tlt_change_pct,
                source="disabled",
                checked_at_utc=checked_at,
            )

        vix_level, vix_change_pct, vix_source = self._get_vix(
            allow_network=allow_network
        )
        reasons: list[str] = []

        if (
            vix_level is not None
            and math.isfinite(vix_level)
            and vix_level >= cfg.vix_high_threshold
        ):
            reasons.append(
                f"vix_high ({vix_level:.1f}>={cfg.vix_high_threshold:.1f})"
            )

        if (
            vix_change_pct is not None
            and math.isfinite(vix_change_pct)
            and vix_change_pct >= cfg.vix_daily_jump_pct
        ):
            reasons.append(
                f"vix_spike ({vix_change_pct:+.1f}%>={cfg.vix_daily_jump_pct:+.1f}%)"
            )

        if (
            spy_change_pct is not None
            and tlt_change_pct is not None
            and math.isfinite(spy_change_pct)
            and math.isfinite(tlt_change_pct)
            and spy_change_pct <= -cfg.spy_drop_pct
            and tlt_change_pct <= -cfg.tlt_drop_pct
        ):
            reasons.append(
                f"hawkish_bond_stock_shock (SPY={spy_change_pct:+.2f}%, TLT={tlt_change_pct:+.2f}%)"
            )

        return MarketStressSnapshot(
            is_stressed=bool(reasons),
            trigger_reasons=tuple(reasons),
            vix_level=vix_level,
            vix_change_pct=vix_change_pct,
            spy_change_pct=spy_change_pct,
            tlt_change_pct=tlt_change_pct,
            source=vix_source,
            checked_at_utc=checked_at,
        )
