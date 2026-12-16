"""Live alert-only signal scanner for US equities (09:30 - 16:00 ET).

Strict safety guarantee:
    This module is **100% alert-only**. It reads market history/quotes via
    ``SchwabDataLoader`` and dispatches notifications via Discord Webhooks.
    It never places, previews, modifies, or cancels brokerage orders.

Pipeline:
    1. Tier 1 (Regime Filter): Reuses ``HMMRegimeFilter`` on ``SPY`` closed bars
       to infer the causal market regime (0=Calm, 1=Noisy, 2=High-Vol Crash) and
       posterior probabilities.
    2. Tier 2 (Signal Generator): Reuses ``KalmanSignalGenerator`` on each
       watchlist symbol's closed bars to compute ``kalman_trend``, deviation %,
       and causal innovation ``kalman_zscore``.
    3. Alert Dispatch & Anti-Spam: Sends rich Discord Webhook Embeds when Tier 1
       allows long entries (``regime != 2``) and Tier 2 hits the entry threshold
       (``kalman_zscore <= entry_zscore``), enforcing a persistent 4-hour
       per-symbol cooldown.
    4. Morning Heartbeat: At 09:25 AM ET on trading days, verifies Schwab OAuth
       token validity and sends a health report Embed to Discord.
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import os
import signal
import time as time_mod
from dataclasses import dataclass, field
from datetime import date, datetime, time, timedelta, timezone
from pathlib import Path
from typing import Any, Callable, Sequence, SupportsFloat, SupportsIndex

import numpy as np
import pandas as pd
import requests
from dotenv import load_dotenv

from backtest_engine import (
    HMMRegimeFilter,
    KalmanSignalGenerator,
    REGIME_LABELS,
    resolve_hmm_min_train_bars,
)
from data_loader import (
    AuthenticationError,
    ConfigurationError,
    DEFAULT_DATA_DIR,
    DataLoaderError,
    MarketDataStore,
    NetworkConnectionError,
    SchwabDataLoader,
    TIMEZONE_ET,
    create_schwab_client,
    load_default_watchlist,
    normalize_symbols,
)
from scanner_logging import (
    AUTO_INFO_WATCHLIST_THRESHOLD,
    DECISION_BLOCKED_HMM_CRASH,
    DECISION_BUY_DRY_RUN,
    DECISION_BUY_SENT,
    DECISION_DELIVERY_FAILED,
    DECISION_EVAL_ERROR,
    DECISION_EXIT_DRY_RUN,
    DECISION_EXIT_SENT,
    DECISION_INSUFFICIENT_BARS,
    DECISION_MISSING_DATA,
    DECISION_NON_FINITE,
    DECISION_NO_CLOSED_BARS,
    DECISION_NO_SIGNAL,
    DECISION_SUPPRESSED_COOLDOWN,
    DEFAULT_AUDIT_LOG_NAME,
    DEFAULT_LOG_DIR,
    HeartbeatAuditRecord,
    JsonlAuditWriter,
    SymbolEvaluationRecord,
    close_scanner_logging_handlers,
    configure_scanner_logging,
    redact_secrets,
    resolve_symbol_log_level,
)

logger = logging.getLogger(__name__)

SUPPORTED_SCANNER_TIMEFRAMES: tuple[str, ...] = ("15m", "1h")
DEFAULT_COOLDOWN_PATH = Path("data/alert_cooldowns.json")

MARKET_OPEN_ET = time(9, 30)
MARKET_CLOSE_ET = time(16, 0)
DEFAULT_HEARTBEAT_TIME_ET = time(9, 25)

DISCORD_COLOR_CALM = 0x2ECC71
DISCORD_COLOR_NOISY = 0xF39C12
DISCORD_COLOR_ALERT_RED = 0xE74C3C
DISCORD_COLOR_HEARTBEAT_OK = 0x3498DB


# ---------------------------------------------------------------------------
# Configuration & Data Models
# ---------------------------------------------------------------------------


def _coerce_optional_float(value: object) -> float | None:
    """Convert a scalar quote value to a finite float, or ``None`` if missing/non-numeric."""
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, (SupportsFloat, SupportsIndex, str)):
        try:
            numeric = float(value)
        except (TypeError, ValueError):
            return None
        return numeric if math.isfinite(numeric) else None
    return None


@dataclass(frozen=True)
class ScannerConfig:
    """Configuration for the live alert-only signal scanner."""

    watchlist: tuple[str, ...] = field(default_factory=load_default_watchlist)
    regime_symbol: str = "SPY"
    timeframe: str = "1h"
    data_dir: str | Path = DEFAULT_DATA_DIR
    file_format: str = "parquet"

    # Tier 1: Causal HMM parameters (aligned with BacktestConfig defaults)
    hmm_n_states: int = 3
    hmm_vol_window: int = 20
    hmm_min_train_bars: int = 252
    hmm_retrain_interval: int = 21
    hmm_window_type: str = "expanding"
    hmm_rolling_window: int = 504
    hmm_random_state: int = 42

    # Tier 2: Causal NumPy Kalman Filter parameters
    kalman_process_var: float = 1e-4
    kalman_measurement_var: float = 1e-3
    kalman_zscore_window: int = 20
    entry_zscore: float = -1.5
    exit_zscore: float = 1.0
    alert_on_exit: bool = False

    # Alerting, Anti-Spam & Schedule
    discord_webhook_url: str = ""
    cooldown_hours: float = 4.0
    cooldown_state_path: Path = DEFAULT_COOLDOWN_PATH
    heartbeat_time_et: time = DEFAULT_HEARTBEAT_TIME_ET
    settle_delay_seconds: int = 10
    extended_hours: bool = False
    dry_run: bool = False
    audit_log_path: Path | None = None


@dataclass(frozen=True)
class RegimeSnapshot:
    """Latest causal HMM regime classification for the market regime symbol."""

    symbol: str
    bar_timestamp: pd.Timestamp
    regime: int
    label: str
    prob_calm: float
    prob_noisy: float
    prob_crash: float

    @property
    def active_probability(self) -> float:
        """Posterior probability of the currently active regime (0.0 - 1.0)."""
        probs = (self.prob_calm, self.prob_noisy, self.prob_crash)
        if 0 <= self.regime < len(probs):
            return probs[self.regime]
        return 0.0

    @property
    def allows_long(self) -> bool:
        """Tier 1 filter permits entries when not in High-Vol Crash (State 2)."""
        return self.regime in (0, 1)


@dataclass(frozen=True)
class SignalEvent:
    """Actionable trading alert evaluated on closed candle + live quote."""

    symbol: str
    signal_type: str  # "BUY" or "EXIT"
    timeframe: str
    bar_timestamp: pd.Timestamp
    current_price: float
    bar_close_price: float
    daily_change_pct: float | None
    kalman_trend: float
    kalman_zscore: float
    trend_deviation_pct: float
    entry_threshold: float
    regime: RegimeSnapshot


@dataclass(frozen=True)
class HeartbeatReport:
    """Result of the daily 09:25 AM ET Schwab token & bot health check."""

    checked_at_utc: datetime
    healthy: bool
    token_status: str
    spy_price: float | None
    api_latency_ms: float | None
    market_open_today: bool | None
    error_message: str | None = None


@dataclass(frozen=True)
class ScanSummary:
    """Outcome of a single candle-close scan cycle."""

    scanned_at_utc: datetime
    regime: RegimeSnapshot | None
    evaluated_symbols: int
    triggered_signals: tuple[SignalEvent, ...]
    suppressed_cooldown: tuple[str, ...]
    errors: tuple[str, ...]
    evaluations: tuple[SymbolEvaluationRecord, ...] = ()


@dataclass(frozen=True)
class _SymbolEvalDetail:
    """Internal result carrying Kalman metrics, decision, and optional signal."""

    decision: str
    signal_event: SignalEvent | None
    bar_timestamp_utc: pd.Timestamp | None = None
    bar_close_utc: datetime | None = None
    bar_lag_seconds: float | None = None
    bar_close: float | None = None
    live_price: float | None = None
    kalman_trend: float | None = None
    kalman_zscore: float | None = None
    trend_deviation_pct: float | None = None
    error_message: str | None = None


# ---------------------------------------------------------------------------
# Environment Loading
# ---------------------------------------------------------------------------


def load_discord_webhook_url(
    env_path: str | Path | None = None,
    required: bool = True,
) -> str:
    """Load ``DISCORD_WEBHOOK_URL`` from environment or ``.env`` file."""
    load_dotenv(dotenv_path=env_path)
    url = (os.getenv("DISCORD_WEBHOOK_URL") or "").strip()

    is_placeholder = "your_webhook_id" in url or "your_webhook_token" in url
    if not url or is_placeholder:
        if required:
            raise ConfigurationError(
                "Missing or placeholder DISCORD_WEBHOOK_URL. Set it in .env or run with --dry-run."
            )
        return ""
    if not (url.startswith("https://") or url.startswith("http://")):
        raise ConfigurationError("DISCORD_WEBHOOK_URL must be an HTTP/HTTPS URL.")
    return url


# ---------------------------------------------------------------------------
# US Market Hours & Candle Close Scheduling (America/New_York)
# ---------------------------------------------------------------------------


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
) -> tuple[str, datetime]:
    """Compute the next ``('heartbeat' | 'scan', target_dt_et)`` event in Eastern time."""
    local_now = now_et.astimezone(TIMEZONE_ET) if now_et.tzinfo else now_et.replace(tzinfo=TIMEZONE_ET)
    close_times = get_candle_close_schedule_et(timeframe)
    settle_delta = timedelta(seconds=max(0, settle_delay_seconds))

    # If started between 09:25:00 and 09:29:59 on a weekday and heartbeat hasn't run today, run now.
    today = local_now.date()
    if (
        is_us_trading_weekday(local_now)
        and heartbeat_sent_date != today
        and heartbeat_time <= local_now.time() < MARKET_OPEN_ET
    ):
        return "heartbeat", local_now

    for day_offset in range(0, 8):
        candidate_date = today + timedelta(days=day_offset)
        if candidate_date.weekday() >= 5:
            continue

        events: list[tuple[datetime, str]] = []
        if heartbeat_sent_date != candidate_date:
            hb_dt = datetime.combine(candidate_date, heartbeat_time, tzinfo=TIMEZONE_ET)
            if hb_dt > local_now:
                events.append((hb_dt, "heartbeat"))

        for close_t in close_times:
            scan_dt = datetime.combine(candidate_date, close_t, tzinfo=TIMEZONE_ET) + settle_delta
            if scan_dt > local_now:
                events.append((scan_dt, "scan"))

        if events:
            events.sort(key=lambda item: item[0])
            target_dt, event_type = events[0]
            return event_type, target_dt

    raise RuntimeError("Unable to resolve next US market schedule event within 7 days.")


# ---------------------------------------------------------------------------
# Anti-Spam Cooldown Persistence
# ---------------------------------------------------------------------------


class AlertCooldownManager:
    """Enforces a persistent per-(symbol, signal_type) anti-spam alert cooldown."""

    def __init__(
        self,
        cooldown_hours: float = 4.0,
        state_path: str | Path = DEFAULT_COOLDOWN_PATH,
    ) -> None:
        if cooldown_hours < 0:
            raise ValueError("cooldown_hours must be non-negative.")
        self.cooldown = timedelta(hours=cooldown_hours)
        self.state_path = Path(state_path)
        self._last_sent: dict[str, datetime] = self._load_state()

    @staticmethod
    def _make_key(symbol: str, signal_type: str) -> str:
        return f"{symbol.strip().upper()}:{signal_type.strip().upper()}"

    def _load_state(self) -> dict[str, datetime]:
        if not self.state_path.exists():
            return {}
        try:
            raw = json.loads(self.state_path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            logger.warning("Failed reading cooldown state '%s': %s", self.state_path, exc)
            return {}

        if not isinstance(raw, dict):
            return {}

        loaded: dict[str, datetime] = {}
        for key, iso_val in raw.items():
            if not isinstance(key, str) or not isinstance(iso_val, str):
                continue
            try:
                parsed = datetime.fromisoformat(iso_val)
                if parsed.tzinfo is None:
                    parsed = parsed.replace(tzinfo=timezone.utc)
                loaded[key] = parsed.astimezone(timezone.utc)
            except ValueError:
                continue
        return loaded

    def _save_state(self, reference_utc: datetime) -> None:
        self.state_path.parent.mkdir(parents=True, exist_ok=True)
        # Prune stale records well past the cooldown window to keep state compact.
        retention = max(self.cooldown * 2, timedelta(hours=24))
        pruned = {
            key: ts.astimezone(timezone.utc).isoformat()
            for key, ts in self._last_sent.items()
            if (reference_utc - ts) <= retention
        }
        tmp_path = self.state_path.with_name(f".{self.state_path.name}.tmp.{os.getpid()}")
        try:
            tmp_path.write_text(json.dumps(pruned, indent=2, sort_keys=True), encoding="utf-8")
            os.replace(tmp_path, self.state_path)
        finally:
            if tmp_path.exists():
                tmp_path.unlink(missing_ok=True)

    def can_alert(
        self,
        symbol: str,
        signal_type: str = "BUY",
        now_utc: datetime | None = None,
    ) -> bool:
        """Return True if no alert of ``signal_type`` for ``symbol`` fired within cooldown."""
        if self.cooldown.total_seconds() == 0:
            return True
        ref = (now_utc or datetime.now(timezone.utc)).astimezone(timezone.utc)
        key = self._make_key(symbol, signal_type)
        last_ts = self._last_sent.get(key)
        if last_ts is None:
            return True
        return (ref - last_ts) >= self.cooldown

    def remaining_cooldown(
        self,
        symbol: str,
        signal_type: str = "BUY",
        now_utc: datetime | None = None,
    ) -> timedelta:
        """Return remaining cooldown duration (``timedelta(0)`` if ready)."""
        ref = (now_utc or datetime.now(timezone.utc)).astimezone(timezone.utc)
        key = self._make_key(symbol, signal_type)
        last_ts = self._last_sent.get(key)
        if last_ts is None:
            return timedelta(0)
        elapsed = ref - last_ts
        return max(timedelta(0), self.cooldown - elapsed)

    def record_alert(
        self,
        symbol: str,
        signal_type: str = "BUY",
        now_utc: datetime | None = None,
    ) -> None:
        """Record an emitted alert timestamp and persist atomically to disk."""
        ref = (now_utc or datetime.now(timezone.utc)).astimezone(timezone.utc)
        key = self._make_key(symbol, signal_type)
        self._last_sent[key] = ref
        self._save_state(ref)


# ---------------------------------------------------------------------------
# Discord Webhook Notifier (Rich Embeds via requests)
# ---------------------------------------------------------------------------


def build_signal_embed(signal_event: SignalEvent, cooldown_hours: float = 4.0) -> dict[str, Any]:
    """Build a Discord Embed dict for a triggered Tier 1 + Tier 2 trading signal."""
    reg = signal_event.regime
    bar_et = signal_event.bar_timestamp.tz_convert(TIMEZONE_ET)

    if signal_event.signal_type == "EXIT":
        title = f"📤 EXIT SIGNAL: {signal_event.symbol}"
        color = DISCORD_COLOR_ALERT_RED
        threshold_desc = f"`{signal_event.kalman_zscore:+.2f}` (Exit >= `{signal_event.entry_threshold:+.2f}`)"
    else:
        emoji = "🟢" if reg.regime == 0 else "🟠"
        title = f"{emoji} BUY ALERT: {signal_event.symbol}"
        color = DISCORD_COLOR_CALM if reg.regime == 0 else DISCORD_COLOR_NOISY
        threshold_desc = f"`{signal_event.kalman_zscore:+.2f}` (Trigger <= `{signal_event.entry_threshold:+.2f}`)"

    change_str = (
        f" ({signal_event.daily_change_pct:+.2f}%)"
        if signal_event.daily_change_pct is not None and math.isfinite(signal_event.daily_change_pct)
        else ""
    )
    price_val = f"**${signal_event.current_price:,.2f}**{change_str}"
    if abs(signal_event.current_price - signal_event.bar_close_price) > 1e-4:
        price_val += f"\nClosed Bar: `${signal_event.bar_close_price:,.2f}`"

    regime_val = (
        f"**{reg.label}** ({reg.active_probability * 100:.1f}%)\n"
        f"Calm: `{reg.prob_calm * 100:.1f}%` | "
        f"Noisy: `{reg.prob_noisy * 100:.1f}%` | "
        f"High-Vol: `{reg.prob_crash * 100:.1f}%`"
    )

    kalman_val = (
        f"Z-score: {threshold_desc}\n"
        f"Kalman Trend: `${signal_event.kalman_trend:,.2f}`\n"
        f"Trend Deviation: `{signal_event.trend_deviation_pct:+.2f}%`"
    )

    return {
        "title": title,
        "description": (
            f"Tier 1 (`{reg.symbol}` HMM) + Tier 2 (Kalman Filter) triggered on "
            f"**{signal_event.timeframe}** candle close."
        ),
        "color": color,
        "fields": [
            {"name": "Symbol & Current Price", "value": price_val, "inline": True},
            {"name": "Closed Candle (ET)", "value": bar_et.strftime("%Y-%m-%d %H:%M %Z"), "inline": True},
            {"name": "Tier 1 — HMM Regime", "value": regime_val, "inline": False},
            {"name": "Tier 2 — Kalman Filter", "value": kalman_val, "inline": False},
        ],
        "footer": {
            "text": f"Schwab Radar • Alert-Only (No Auto-Order) • Cooldown {cooldown_hours:g}h"
        },
        "timestamp": datetime.now(timezone.utc).isoformat(),
    }


def build_heartbeat_embed(
    report: HeartbeatReport,
    watchlist: Sequence[str],
    timeframe: str,
    entry_zscore: float,
) -> dict[str, Any]:
    """Build a Discord Embed dict for the 09:25 AM ET daily health check."""
    checked_et = report.checked_at_utc.astimezone(TIMEZONE_ET)
    watchlist_str = ", ".join(watchlist)

    if report.healthy:
        market_str = (
            "Open Today"
            if report.market_open_today is True
            else ("Closed / Holiday" if report.market_open_today is False else "Regular Schedule (Check OK)")
        )
        spy_str = (
            f"`${report.spy_price:,.2f}` ({report.api_latency_ms:.0f} ms)"
            if report.spy_price is not None and report.api_latency_ms is not None
            else "OK"
        )
        return {
            "title": "💓 Schwab Radar Heartbeat — Healthy",
            "description": "Pre-market token & scanner health check passed. Ready for 09:30 AM ET open.",
            "color": DISCORD_COLOR_HEARTBEAT_OK,
            "fields": [
                {"name": "Schwab OAuth Token", "value": f"✅ {report.token_status}", "inline": True},
                {"name": "SPY Quote & Latency", "value": spy_str, "inline": True},
                {"name": "US Equity Market", "value": market_str, "inline": True},
                {
                    "name": "Scanner Config",
                    "value": (
                        f"Timeframe: `{timeframe}` | Entry Z <= `{entry_zscore:+.2f}`\n"
                        f"Watchlist: `{watchlist_str}`"
                    ),
                    "inline": False,
                },
            ],
            "footer": {"text": f"Checked at {checked_et.strftime('%Y-%m-%d %H:%M:%S %Z')} • Alert-Only"},
            "timestamp": report.checked_at_utc.isoformat(),
        }

    return {
        "title": "🚨 Schwab Radar Heartbeat — ACTION REQUIRED",
        "description": (
            "Schwab API / OAuth token health check **FAILED** before market open. "
            "If the 7-day refresh token expired, re-authenticate immediately."
        ),
        "color": DISCORD_COLOR_ALERT_RED,
        "fields": [
            {"name": "Token Status", "value": f"❌ {report.token_status}", "inline": True},
            {"name": "Checked At (ET)", "value": checked_et.strftime("%Y-%m-%d %H:%M:%S %Z"), "inline": True},
            {
                "name": "Error Details",
                "value": f"```{(report.error_message or 'Unknown error')[:900]}```",
                "inline": False,
            },
        ],
        "footer": {"text": "Schwab Radar • Alert-Only Health Monitor"},
        "timestamp": report.checked_at_utc.isoformat(),
    }


class DiscordNotifier:
    """Sends rich Embed notifications to a Discord Webhook using ``requests``."""

    def __init__(
        self,
        webhook_url: str,
        username: str = "Schwab Radar",
        timeout: float = 10.0,
        max_retries: int = 3,
        dry_run: bool = False,
        session: requests.Session | None = None,
    ) -> None:
        self.webhook_url = webhook_url.strip()
        self.username = username
        self.timeout = timeout
        self.max_retries = max(1, max_retries)
        self.dry_run = dry_run
        self._owns_session = session is None
        self._session = session or requests.Session()

    def close(self) -> None:
        """Close the underlying HTTP session if owned by this notifier."""
        if self._owns_session:
            close_fn = getattr(self._session, "close", None)
            if callable(close_fn):
                close_fn()

    def __enter__(self) -> DiscordNotifier:
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()

    def _sanitize_error(self, exc: Exception) -> str:
        """Redact Discord webhook URLs/tokens from exception messages before logging."""
        extras = (self.webhook_url,) if self.webhook_url else ()
        return redact_secrets(str(exc), extra_secrets=extras)

    def send_embed(self, embed: dict[str, Any]) -> bool:
        """Post a single Discord Embed payload with rate-limit and retry handling."""
        if self.dry_run:
            logger.info("[DRY-RUN] Discord Embed suppressed: %s", embed.get("title", "Untitled"))
            return True

        if not self.webhook_url:
            raise ConfigurationError("Discord webhook URL is empty.")

        payload = {
            "username": self.username,
            "embeds": [embed],
        }

        for attempt in range(self.max_retries):
            try:
                resp = self._session.post(
                    self.webhook_url,
                    json=payload,
                    timeout=self.timeout,
                )
            except requests.RequestException as exc:
                safe_err = self._sanitize_error(exc)
                if attempt + 1 < self.max_retries:
                    wait_sec = 1.5 * (2**attempt)
                    logger.warning("Discord request failed (%s). Retrying in %.1fs...", safe_err, wait_sec)
                    time_mod.sleep(wait_sec)
                    continue
                logger.error("Failed sending Discord webhook after %d attempts: %s", self.max_retries, safe_err)
                return False

            if 200 <= resp.status_code < 300:
                return True

            if resp.status_code == 429 and attempt + 1 < self.max_retries:
                retry_after = 2.0
                try:
                    retry_after = float(resp.json().get("retry_after", 2.0))
                except (ValueError, TypeError, AttributeError):
                    pass
                wait_sec = max(0.5, min(retry_after, 30.0))
                logger.warning("Discord rate limited (429). Sleeping %.2fs...", wait_sec)
                time_mod.sleep(wait_sec)
                continue

            if resp.status_code >= 500 and attempt + 1 < self.max_retries:
                wait_sec = 1.5 * (2**attempt)
                logger.warning("Discord server error %d. Retrying in %.1fs...", resp.status_code, wait_sec)
                time_mod.sleep(wait_sec)
                continue

            logger.error(
                "Discord webhook rejected payload (HTTP %d): %s",
                resp.status_code,
                getattr(resp, "text", "")[:300],
            )
            return False

        return False

    def send_signal_alert(self, signal_event: SignalEvent, cooldown_hours: float = 4.0) -> bool:
        """Format and send a trading signal Embed."""
        return self.send_embed(build_signal_embed(signal_event, cooldown_hours=cooldown_hours))

    def send_heartbeat(
        self,
        report: HeartbeatReport,
        watchlist: Sequence[str],
        timeframe: str,
        entry_zscore: float,
    ) -> bool:
        """Format and send the morning Heartbeat health Embed."""
        return self.send_embed(
            build_heartbeat_embed(
                report=report,
                watchlist=watchlist,
                timeframe=timeframe,
                entry_zscore=entry_zscore,
            )
        )


# ---------------------------------------------------------------------------
# Live Signal Scanner Engine
# ---------------------------------------------------------------------------


class SignalScanner:
    """Coordinates live Schwab data updates, 2-tier signal evaluation, and Discord alerts."""

    def __init__(
        self,
        config: ScannerConfig,
        loader: SchwabDataLoader,
        notifier: DiscordNotifier,
        cooldown_manager: AlertCooldownManager | None = None,
    ) -> None:
        if config.timeframe not in SUPPORTED_SCANNER_TIMEFRAMES:
            raise ValueError(
                f"Unsupported timeframe '{config.timeframe}'. "
                f"Expected one of {SUPPORTED_SCANNER_TIMEFRAMES}."
            )
        self.config = config
        self.loader = loader
        self.notifier = notifier
        self.cooldown_manager = cooldown_manager or AlertCooldownManager(
            cooldown_hours=config.cooldown_hours,
            state_path=config.cooldown_state_path,
        )
        self.audit_writer = (
            JsonlAuditWriter(config.audit_log_path)
            if config.audit_log_path is not None
            else None
        )

    def evaluate_spy_regime(self, spy_df: pd.DataFrame) -> RegimeSnapshot:
        """Run Tier 1 causal HMM on closed ``SPY`` bars and return latest regime snapshot."""
        if spy_df is None or spy_df.empty:
            raise ValueError(f"Empty OHLCV history for regime symbol '{self.config.regime_symbol}'.")

        resolved_min_train = resolve_hmm_min_train_bars(
            requested_min_train=self.config.hmm_min_train_bars,
            total_bars=len(spy_df),
            vol_window=self.config.hmm_vol_window,
            min_eval_bars=1,
        )
        hmm_filter = HMMRegimeFilter(
            n_states=self.config.hmm_n_states,
            vol_window=self.config.hmm_vol_window,
            min_train_bars=resolved_min_train,
            retrain_interval=self.config.hmm_retrain_interval,
            window_type=self.config.hmm_window_type,
            rolling_window=self.config.hmm_rolling_window,
            random_state=self.config.hmm_random_state,
        )
        hmm_out = hmm_filter.transform_causal(spy_df["close"])

        valid_out = hmm_out[hmm_out["regime"] >= 0]
        if valid_out.empty:
            raise ValueError("HMM produced no valid regime states after warm-up.")

        last_row = valid_out.iloc[-1]
        last_ts = valid_out.index[-1]
        regime = int(last_row["regime"])
        label = REGIME_LABELS.get(regime, f"State {regime}")

        return RegimeSnapshot(
            symbol=self.config.regime_symbol,
            bar_timestamp=last_ts,
            regime=regime,
            label=label,
            prob_calm=float(last_row["prob_calm"]),
            prob_noisy=float(last_row["prob_noisy"]),
            prob_crash=float(last_row["prob_crash"]),
        )

    def _evaluate_symbol_detail(
        self,
        symbol: str,
        symbol_df: pd.DataFrame,
        regime: RegimeSnapshot,
        live_price: float | None = None,
        daily_change_pct: float | None = None,
        ref_utc: datetime | None = None,
    ) -> _SymbolEvalDetail:
        """Compute Tier 2 Kalman metrics, bar freshness, and decision for ``symbol``."""
        if symbol_df is None or len(symbol_df) < max(10, self.config.kalman_zscore_window):
            count = 0 if symbol_df is None else len(symbol_df)
            logger.warning("Skipping %s: insufficient closed bars (%d).", symbol, count)
            return _SymbolEvalDetail(
                decision=DECISION_INSUFFICIENT_BARS,
                signal_event=None,
                live_price=live_price,
                error_message=f"Insufficient closed bars ({count}).",
            )

        kalman_gen = KalmanSignalGenerator(
            process_var=self.config.kalman_process_var,
            measurement_var=self.config.kalman_measurement_var,
            zscore_window=self.config.kalman_zscore_window,
        )
        kalman_out = kalman_gen.transform_causal(symbol_df["close"])

        last_row = kalman_out.iloc[-1]
        zscore = float(last_row["kalman_zscore"])
        trend = float(last_row["kalman_trend"])
        bar_close = float(symbol_df["close"].iloc[-1])
        bar_ts = symbol_df.index[-1]
        bar_close_utc = get_bar_close_time_utc(bar_ts, self.config.timeframe)
        bar_lag_seconds = (
            max(0.0, (ref_utc - bar_close_utc).total_seconds())
            if ref_utc is not None
            else None
        )

        resolved_price = (
            float(live_price)
            if live_price is not None and math.isfinite(live_price) and live_price > 0
            else bar_close
        )

        if not (math.isfinite(zscore) and math.isfinite(trend) and trend > 0):
            return _SymbolEvalDetail(
                decision=DECISION_NON_FINITE,
                signal_event=None,
                bar_timestamp_utc=bar_ts,
                bar_close_utc=bar_close_utc,
                bar_lag_seconds=bar_lag_seconds,
                bar_close=bar_close,
                live_price=live_price,
                error_message="Non-finite Kalman output or non-positive trend.",
            )

        deviation_pct = (resolved_price / trend - 1.0) * 100.0

        if zscore <= self.config.entry_zscore and regime.allows_long:
            event = SignalEvent(
                symbol=symbol,
                signal_type="BUY",
                timeframe=self.config.timeframe,
                bar_timestamp=bar_ts,
                current_price=resolved_price,
                bar_close_price=bar_close,
                daily_change_pct=daily_change_pct,
                kalman_trend=trend,
                kalman_zscore=zscore,
                trend_deviation_pct=deviation_pct,
                entry_threshold=self.config.entry_zscore,
                regime=regime,
            )
            return _SymbolEvalDetail(
                decision=DECISION_BUY_SENT,
                signal_event=event,
                bar_timestamp_utc=bar_ts,
                bar_close_utc=bar_close_utc,
                bar_lag_seconds=bar_lag_seconds,
                bar_close=bar_close,
                live_price=live_price,
                kalman_trend=trend,
                kalman_zscore=zscore,
                trend_deviation_pct=deviation_pct,
            )

        if zscore <= self.config.entry_zscore and not regime.allows_long:
            logger.info(
                "Blocked BUY on %s (Z=%.2f <= %.2f): SPY HMM in High-Vol Regime 2 (%.1f%%).",
                symbol,
                zscore,
                self.config.entry_zscore,
                regime.prob_crash * 100.0,
            )
            return _SymbolEvalDetail(
                decision=DECISION_BLOCKED_HMM_CRASH,
                signal_event=None,
                bar_timestamp_utc=bar_ts,
                bar_close_utc=bar_close_utc,
                bar_lag_seconds=bar_lag_seconds,
                bar_close=bar_close,
                live_price=live_price,
                kalman_trend=trend,
                kalman_zscore=zscore,
                trend_deviation_pct=deviation_pct,
            )

        if self.config.alert_on_exit and zscore >= self.config.exit_zscore:
            event = SignalEvent(
                symbol=symbol,
                signal_type="EXIT",
                timeframe=self.config.timeframe,
                bar_timestamp=bar_ts,
                current_price=resolved_price,
                bar_close_price=bar_close,
                daily_change_pct=daily_change_pct,
                kalman_trend=trend,
                kalman_zscore=zscore,
                trend_deviation_pct=deviation_pct,
                entry_threshold=self.config.exit_zscore,
                regime=regime,
            )
            return _SymbolEvalDetail(
                decision=DECISION_EXIT_SENT,
                signal_event=event,
                bar_timestamp_utc=bar_ts,
                bar_close_utc=bar_close_utc,
                bar_lag_seconds=bar_lag_seconds,
                bar_close=bar_close,
                live_price=live_price,
                kalman_trend=trend,
                kalman_zscore=zscore,
                trend_deviation_pct=deviation_pct,
            )

        return _SymbolEvalDetail(
            decision=DECISION_NO_SIGNAL,
            signal_event=None,
            bar_timestamp_utc=bar_ts,
            bar_close_utc=bar_close_utc,
            bar_lag_seconds=bar_lag_seconds,
            bar_close=bar_close,
            live_price=live_price,
            kalman_trend=trend,
            kalman_zscore=zscore,
            trend_deviation_pct=deviation_pct,
        )

    def evaluate_symbol_signal(
        self,
        symbol: str,
        symbol_df: pd.DataFrame,
        regime: RegimeSnapshot,
        live_price: float | None = None,
        daily_change_pct: float | None = None,
    ) -> SignalEvent | None:
        """Run Tier 2 causal Kalman Filter on ``symbol_df`` and check Tier 1 + Tier 2 triggers."""
        return self._evaluate_symbol_detail(
            symbol=symbol,
            symbol_df=symbol_df,
            regime=regime,
            live_price=live_price,
            daily_change_pct=daily_change_pct,
        ).signal_event

    def _fetch_live_quotes_map(self, symbols: Sequence[str]) -> dict[str, tuple[float | None, float | None]]:
        """Fetch latest quote price and daily % change per symbol without failing the scan."""
        quote_map: dict[str, tuple[float | None, float | None]] = {}
        try:
            quotes_df = self.loader.get_realtime_quotes(symbols)
        except AuthenticationError:
            raise
        except DataLoaderError as exc:
            logger.warning("Failed fetching live quotes (falling back to bar close): %s", exc)
            return quote_map

        if quotes_df is None or quotes_df.empty:
            return quote_map

        for sym, row in quotes_df.iterrows():
            resolved_p = _coerce_optional_float(row.get("last_price"))
            resolved_pct = _coerce_optional_float(row.get("net_percent_change"))
            quote_map[str(sym).upper()] = (resolved_p, resolved_pct)
        return quote_map

    def _notify_auth_failure(self, exc: Exception, now_utc: datetime) -> None:
        report = HeartbeatReport(
            checked_at_utc=now_utc,
            healthy=False,
            token_status="Authentication Failed / Expired",
            spy_price=None,
            api_latency_ms=None,
            market_open_today=None,
            error_message=str(exc),
        )
        self.notifier.send_heartbeat(
            report=report,
            watchlist=self.config.watchlist,
            timeframe=self.config.timeframe,
            entry_zscore=self.config.entry_zscore,
        )

    def _emit_audit_record(self, record: SymbolEvaluationRecord | HeartbeatAuditRecord) -> None:
        """Persist structured audit record when ``audit_log_path`` is configured."""
        if self.audit_writer is not None:
            self.audit_writer.write_record(record)

    def _build_symbol_record(
        self,
        *,
        cycle_id: str,
        ref_utc: datetime,
        symbol: str,
        closed_bars: int,
        regime: RegimeSnapshot,
        detail: _SymbolEvalDetail | None = None,
        decision: str | None = None,
        signal_type: str | None = None,
        daily_change_pct: float | None = None,
        cooldown_remaining_seconds: float | None = None,
        error_message: str | None = None,
    ) -> SymbolEvaluationRecord:
        """Assemble an immutable ``SymbolEvaluationRecord`` for audit logging."""
        resolved_decision = decision or (detail.decision if detail else DECISION_EVAL_ERROR)
        resolved_error = error_message if error_message is not None else (detail.error_message if detail else None)
        return SymbolEvaluationRecord(
            cycle_id=cycle_id,
            scanned_at_utc=ref_utc,
            timeframe=self.config.timeframe,
            symbol=symbol,
            dry_run=self.config.dry_run,
            closed_bars=closed_bars,
            bar_timestamp_utc=detail.bar_timestamp_utc if detail else None,
            bar_close_utc=detail.bar_close_utc if detail else None,
            bar_lag_seconds=detail.bar_lag_seconds if detail else None,
            bar_close=detail.bar_close if detail else None,
            live_price=detail.live_price if detail else None,
            daily_change_pct=daily_change_pct,
            regime_symbol=regime.symbol,
            regime_bar_timestamp_utc=regime.bar_timestamp,
            regime=regime.regime,
            regime_label=regime.label,
            prob_calm=regime.prob_calm,
            prob_noisy=regime.prob_noisy,
            prob_crash=regime.prob_crash,
            regime_allows_long=regime.allows_long,
            kalman_trend=detail.kalman_trend if detail else None,
            kalman_zscore=detail.kalman_zscore if detail else None,
            trend_deviation_pct=detail.trend_deviation_pct if detail else None,
            entry_zscore=self.config.entry_zscore,
            exit_zscore=self.config.exit_zscore,
            alert_on_exit=self.config.alert_on_exit,
            decision=resolved_decision,
            signal_type=signal_type,
            cooldown_hours=self.config.cooldown_hours,
            cooldown_remaining_seconds=cooldown_remaining_seconds,
            error_message=resolved_error,
        )

    def _log_symbol_evaluation(self, record: SymbolEvaluationRecord, watchlist_size: int) -> None:
        """Log a concise per-symbol evaluation line using watchlist-aware verbosity."""
        level = resolve_symbol_log_level(record.decision, watchlist_size)
        if not logger.isEnabledFor(level):
            return

        if record.kalman_zscore is not None and record.bar_timestamp_utc is not None:
            bar_et = record.bar_timestamp_utc.tz_convert(TIMEZONE_ET).strftime("%Y-%m-%d %H:%M %Z")
            live_str = f"{record.live_price:.2f}" if record.live_price is not None else "n/a"
            close_str = f"{record.bar_close:.2f}" if record.bar_close is not None else "n/a"
            trend_str = f"{record.kalman_trend:.2f}" if record.kalman_trend is not None else "n/a"
            dev_str = f"{record.trend_deviation_pct:+.2f}%" if record.trend_deviation_pct is not None else "n/a"
            lag_str = f"{record.bar_lag_seconds:.0f}s" if record.bar_lag_seconds is not None else "n/a"
            extra = ""
            if record.cooldown_remaining_seconds is not None:
                extra = f" cd_rem={record.cooldown_remaining_seconds:.0f}s"
            logger.log(
                level,
                "[%s] %s @ %s | close=%s live=%s trend=%s dev=%s Z=%.2f (<= %.2f) | bars=%d lag=%s | decision=%s%s",
                record.timeframe,
                record.symbol,
                bar_et,
                close_str,
                live_str,
                trend_str,
                dev_str,
                record.kalman_zscore,
                record.entry_zscore,
                record.closed_bars,
                lag_str,
                record.decision,
                extra,
            )
            return

        logger.log(
            level,
            "[%s] %s | bars=%d | decision=%s | detail=%s",
            record.timeframe,
            record.symbol,
            record.closed_bars,
            record.decision,
            record.error_message or "n/a",
        )

    def _record_evaluation(
        self,
        rec: SymbolEvaluationRecord,
        evaluations: list[SymbolEvaluationRecord],
        watchlist_size: int,
    ) -> None:
        """Append, audit-write, and text-log a single symbol evaluation record."""
        evaluations.append(rec)
        self._emit_audit_record(rec)
        self._log_symbol_evaluation(rec, watchlist_size)

    def _scan_single_symbol(
        self,
        *,
        sym: str,
        raw_df: pd.DataFrame | None,
        quotes_map: dict[str, tuple[float | None, float | None]],
        regime_snapshot: RegimeSnapshot,
        cycle_id: str,
        ref_utc: datetime,
        watchlist_size: int,
        errors: list[str],
        triggered: list[SignalEvent],
        suppressed: list[str],
        evaluations: list[SymbolEvaluationRecord],
    ) -> bool:
        """Evaluate one symbol in a scan cycle. Returns ``True`` if closed bars were evaluated."""
        if raw_df is None or raw_df.empty:
            msg = f"Missing {self.config.timeframe} data for {sym}."
            errors.append(msg)
            rec = self._build_symbol_record(
                cycle_id=cycle_id,
                ref_utc=ref_utc,
                symbol=sym,
                closed_bars=0,
                regime=regime_snapshot,
                decision=DECISION_MISSING_DATA,
                error_message=msg,
            )
            self._record_evaluation(rec, evaluations, watchlist_size)
            return False

        closed_df = filter_closed_bars(raw_df, self.config.timeframe, now_utc=ref_utc)
        if closed_df.empty:
            msg = f"No closed {self.config.timeframe} bars for {sym}."
            errors.append(msg)
            rec = self._build_symbol_record(
                cycle_id=cycle_id,
                ref_utc=ref_utc,
                symbol=sym,
                closed_bars=0,
                regime=regime_snapshot,
                decision=DECISION_NO_CLOSED_BARS,
                error_message=msg,
            )
            self._record_evaluation(rec, evaluations, watchlist_size)
            return False

        live_price, daily_pct = quotes_map.get(sym, (None, None))
        closed_count = len(closed_df)

        try:
            detail = self._evaluate_symbol_detail(
                symbol=sym,
                symbol_df=closed_df,
                regime=regime_snapshot,
                live_price=live_price,
                daily_change_pct=daily_pct,
                ref_utc=ref_utc,
            )
        except Exception as exc:
            err = f"Error evaluating {sym}: {exc}"
            logger.exception(err)
            errors.append(err)
            rec = self._build_symbol_record(
                cycle_id=cycle_id,
                ref_utc=ref_utc,
                symbol=sym,
                closed_bars=closed_count,
                regime=regime_snapshot,
                decision=DECISION_EVAL_ERROR,
                daily_change_pct=daily_pct,
                error_message=err,
            )
            self._record_evaluation(rec, evaluations, watchlist_size)
            return True

        signal_event = detail.signal_event
        if signal_event is None:
            rec = self._build_symbol_record(
                cycle_id=cycle_id,
                ref_utc=ref_utc,
                symbol=sym,
                closed_bars=closed_count,
                regime=regime_snapshot,
                detail=detail,
                daily_change_pct=daily_pct,
            )
            self._record_evaluation(rec, evaluations, watchlist_size)
            return True

        if not self.cooldown_manager.can_alert(sym, signal_event.signal_type, now_utc=ref_utc):
            rem = self.cooldown_manager.remaining_cooldown(sym, signal_event.signal_type, now_utc=ref_utc)
            logger.info(
                "Suppressed duplicate %s alert for %s (cooldown remaining: %s).",
                signal_event.signal_type,
                sym,
                str(rem).split(".")[0],
            )
            suppressed.append(sym)
            rec = self._build_symbol_record(
                cycle_id=cycle_id,
                ref_utc=ref_utc,
                symbol=sym,
                closed_bars=closed_count,
                regime=regime_snapshot,
                detail=detail,
                decision=DECISION_SUPPRESSED_COOLDOWN,
                signal_type=signal_event.signal_type,
                daily_change_pct=daily_pct,
                cooldown_remaining_seconds=rem.total_seconds(),
            )
            self._record_evaluation(rec, evaluations, watchlist_size)
            return True

        sent = self.notifier.send_signal_alert(
            signal_event, cooldown_hours=self.config.cooldown_hours
        )
        if sent:
            if not self.config.dry_run:
                self.cooldown_manager.record_alert(sym, signal_event.signal_type, now_utc=ref_utc)
            triggered.append(signal_event)
            if signal_event.signal_type == "BUY":
                final_decision = DECISION_BUY_DRY_RUN if self.config.dry_run else DECISION_BUY_SENT
            else:
                final_decision = DECISION_EXIT_DRY_RUN if self.config.dry_run else DECISION_EXIT_SENT
            logger.info(
                "Sent %s alert for %s @ $%.2f (Z=%.2f, Regime=%d).",
                signal_event.signal_type,
                sym,
                signal_event.current_price,
                signal_event.kalman_zscore,
                regime_snapshot.regime,
            )
            rec = self._build_symbol_record(
                cycle_id=cycle_id,
                ref_utc=ref_utc,
                symbol=sym,
                closed_bars=closed_count,
                regime=regime_snapshot,
                detail=detail,
                decision=final_decision,
                signal_type=signal_event.signal_type,
                daily_change_pct=daily_pct,
            )
        else:
            delivery_err = f"Discord delivery failed for {sym} {signal_event.signal_type}."
            errors.append(delivery_err)
            rec = self._build_symbol_record(
                cycle_id=cycle_id,
                ref_utc=ref_utc,
                symbol=sym,
                closed_bars=closed_count,
                regime=regime_snapshot,
                detail=detail,
                decision=DECISION_DELIVERY_FAILED,
                signal_type=signal_event.signal_type,
                daily_change_pct=daily_pct,
                error_message=delivery_err,
            )

        self._record_evaluation(rec, evaluations, watchlist_size)
        return True

    def run_scan_cycle(self, now_utc: datetime | None = None) -> ScanSummary:
        """Fetch latest closed candles, update HMM + Kalman signals, and send Discord alerts."""
        ref_utc = (now_utc or datetime.now(timezone.utc)).astimezone(timezone.utc)
        cycle_id = ref_utc.strftime("%Y-%m-%dT%H:%M:%SZ")
        regime_sym = self.config.regime_symbol.strip().upper()
        watchlist = normalize_symbols(self.config.watchlist)
        all_symbols = normalize_symbols((regime_sym, *watchlist))

        errors: list[str] = []
        triggered: list[SignalEvent] = []
        suppressed: list[str] = []
        evaluations: list[SymbolEvaluationRecord] = []

        try:
            history = self.loader.update_watchlist_history(
                symbols=all_symbols,
                timeframes=(self.config.timeframe,),
                extended_hours=self.config.extended_hours,
            )
            quotes_map = self._fetch_live_quotes_map(all_symbols)
        except AuthenticationError as exc:
            logger.error("Schwab authentication error during scan: %s", exc)
            self._notify_auth_failure(exc, ref_utc)
            return ScanSummary(
                scanned_at_utc=ref_utc,
                regime=None,
                evaluated_symbols=0,
                triggered_signals=(),
                suppressed_cooldown=(),
                errors=(str(exc),),
            )

        spy_raw = (history.get(regime_sym) or {}).get(self.config.timeframe)
        spy_closed = filter_closed_bars(spy_raw, self.config.timeframe, now_utc=ref_utc) if spy_raw is not None else None
        if spy_closed is None or spy_closed.empty:
            msg = f"No closed {self.config.timeframe} bars available for {regime_sym}."
            logger.error(msg)
            return ScanSummary(
                scanned_at_utc=ref_utc,
                regime=None,
                evaluated_symbols=0,
                triggered_signals=(),
                suppressed_cooldown=(),
                errors=(msg,),
            )

        try:
            regime_snapshot = self.evaluate_spy_regime(spy_closed)
        except Exception as exc:
            msg = f"Failed evaluating HMM regime on {regime_sym}: {exc}"
            logger.exception(msg)
            return ScanSummary(
                scanned_at_utc=ref_utc,
                regime=None,
                evaluated_symbols=0,
                triggered_signals=(),
                suppressed_cooldown=(),
                errors=(msg,),
            )

        logger.info(
            "Tier 1 [%s @ %s]: %s (Calm=%.1f%%, Noisy=%.1f%%, HighVol=%.1f%%)",
            regime_snapshot.symbol,
            regime_snapshot.bar_timestamp.tz_convert(TIMEZONE_ET).strftime("%Y-%m-%d %H:%M %Z"),
            regime_snapshot.label,
            regime_snapshot.prob_calm * 100.0,
            regime_snapshot.prob_noisy * 100.0,
            regime_snapshot.prob_crash * 100.0,
        )

        evaluated_count = 0
        watchlist_size = len(watchlist)
        for sym in watchlist:
            raw_df = (history.get(sym) or {}).get(self.config.timeframe)
            if self._scan_single_symbol(
                sym=sym,
                raw_df=raw_df,
                quotes_map=quotes_map,
                regime_snapshot=regime_snapshot,
                cycle_id=cycle_id,
                ref_utc=ref_utc,
                watchlist_size=watchlist_size,
                errors=errors,
                triggered=triggered,
                suppressed=suppressed,
                evaluations=evaluations,
            ):
                evaluated_count += 1

        if watchlist_size > AUTO_INFO_WATCHLIST_THRESHOLD:
            ranked = sorted(
                (r for r in evaluations if r.kalman_zscore is not None),
                key=lambda r: float(r.kalman_zscore),  # type: ignore[arg-type]
            )[:3]
            if ranked:
                lowest_summary = ", ".join(f"{r.symbol}={r.kalman_zscore:.2f}" for r in ranked)
                logger.info("Lowest Z-scores [%s]: %s", self.config.timeframe, lowest_summary)

        return ScanSummary(
            scanned_at_utc=ref_utc,
            regime=regime_snapshot,
            evaluated_symbols=evaluated_count,
            triggered_signals=tuple(triggered),
            suppressed_cooldown=tuple(suppressed),
            errors=tuple(errors),
            evaluations=tuple(evaluations),
        )

    def _check_equity_market_open(self, date_et: date) -> bool | None:
        """Query Schwab market_hours read-only endpoint to detect market holidays."""
        return self.loader.get_equity_market_hours(date_et)

    def run_heartbeat(self, now_utc: datetime | None = None) -> HeartbeatReport:
        """Verify Schwab token health via SPY quote & market hours, then notify Discord."""
        ref_utc = (now_utc or datetime.now(timezone.utc)).astimezone(timezone.utc)
        today_et = ref_utc.astimezone(TIMEZONE_ET).date()
        started = time_mod.perf_counter()

        try:
            quotes_df = self.loader.get_realtime_quotes([self.config.regime_symbol])
            latency_ms = (time_mod.perf_counter() - started) * 1000.0

            if quotes_df.empty or self.config.regime_symbol not in quotes_df.index:
                raise DataLoaderError(
                    f"Empty quote response for {self.config.regime_symbol} during heartbeat."
                )

            spy_price = _coerce_optional_float(
                quotes_df.loc[self.config.regime_symbol, "last_price"]
            )
            if spy_price is None:
                spy_price = _coerce_optional_float(
                    quotes_df.loc[self.config.regime_symbol, "close_price"]
                )

            market_open = self._check_equity_market_open(today_et)
            report = HeartbeatReport(
                checked_at_utc=ref_utc,
                healthy=True,
                token_status="Valid (Refresh & Access OK)",
                spy_price=spy_price,
                api_latency_ms=latency_ms,
                market_open_today=market_open,
            )
        except (AuthenticationError, NetworkConnectionError, DataLoaderError) as exc:
            logger.error("Heartbeat check FAILED: %s", exc)
            report = HeartbeatReport(
                checked_at_utc=ref_utc,
                healthy=False,
                token_status="Expired or Unreachable",
                spy_price=None,
                api_latency_ms=None,
                market_open_today=None,
                error_message=str(exc),
            )
        except Exception as exc:
            logger.exception("Unexpected error during heartbeat check: %s", exc)
            report = HeartbeatReport(
                checked_at_utc=ref_utc,
                healthy=False,
                token_status="Unexpected Error",
                spy_price=None,
                api_latency_ms=None,
                market_open_today=None,
                error_message=str(exc),
            )

        self.notifier.send_heartbeat(
            report=report,
            watchlist=self.config.watchlist,
            timeframe=self.config.timeframe,
            entry_zscore=self.config.entry_zscore,
        )
        self._emit_audit_record(
            HeartbeatAuditRecord(
                checked_at_utc=report.checked_at_utc,
                healthy=report.healthy,
                token_status=report.token_status,
                spy_price=report.spy_price,
                api_latency_ms=report.api_latency_ms,
                market_open_today=report.market_open_today,
                timeframe=self.config.timeframe,
                dry_run=self.config.dry_run,
                error_message=report.error_message,
            )
        )
        return report

    def run_forever(
        self,
        stop_check: Callable[[], bool] | None = None,
        sleep_fn: Callable[[float], None] = time_mod.sleep,
        now_fn: Callable[[], datetime] | None = None,
    ) -> None:
        """Run continuous US market-hours scheduler for 09:25 ET heartbeat and candle scans."""
        get_now = now_fn or (lambda: datetime.now(TIMEZONE_ET))
        heartbeat_sent_date: date | None = None

        stop_requested = False

        def _handle_sig(_signum: int, _frame: Any) -> None:
            nonlocal stop_requested
            stop_requested = True

        prev_sigint = signal.getsignal(signal.SIGINT)
        prev_sigterm = signal.getsignal(signal.SIGTERM)
        try:
            signal.signal(signal.SIGINT, _handle_sig)
            signal.signal(signal.SIGTERM, _handle_sig)
        except ValueError:
            # Non-main thread (e.g., tests) cannot register OS signal handlers.
            pass

        def should_stop() -> bool:
            return stop_requested or (stop_check() if stop_check else False)

        logger.info(
            "Starting Schwab Radar live scanner (ALERT-ONLY) | Timeframe=%s | Watchlist=%s | Cooldown=%.1fh",
            self.config.timeframe,
            ",".join(self.config.watchlist),
            self.config.cooldown_hours,
        )

        try:
            while not should_stop():
                now_et = get_now()
                if now_et.tzinfo is None:
                    now_et = now_et.replace(tzinfo=TIMEZONE_ET)
                else:
                    now_et = now_et.astimezone(TIMEZONE_ET)

                event_type, target_et = next_scheduled_event(
                    now_et=now_et,
                    timeframe=self.config.timeframe,
                    heartbeat_sent_date=heartbeat_sent_date,
                    heartbeat_time=self.config.heartbeat_time_et,
                    settle_delay_seconds=self.config.settle_delay_seconds,
                )

                wait_seconds = (target_et - now_et).total_seconds()
                if wait_seconds > 0:
                    logger.info(
                        "Next scheduled %s at %s (sleeping %.0fs).",
                        event_type,
                        target_et.strftime("%Y-%m-%d %H:%M:%S %Z"),
                        wait_seconds,
                    )
                    # Sleep in short increments so Ctrl+C / SIGTERM exits promptly.
                    while not should_stop():
                        now_check = get_now()
                        now_check = (
                            now_check.replace(tzinfo=TIMEZONE_ET)
                            if now_check.tzinfo is None
                            else now_check.astimezone(TIMEZONE_ET)
                        )
                        remaining = (target_et - now_check).total_seconds()
                        if remaining <= 0:
                            break
                        sleep_fn(min(remaining, 30.0))

                if should_stop():
                    break

                exec_et = get_now()
                exec_et = (
                    exec_et.replace(tzinfo=TIMEZONE_ET)
                    if exec_et.tzinfo is None
                    else exec_et.astimezone(TIMEZONE_ET)
                )
                exec_utc = exec_et.astimezone(timezone.utc)

                if event_type == "heartbeat":
                    report = self.run_heartbeat(now_utc=exec_utc)
                    heartbeat_sent_date = exec_et.date()
                    logger.info(
                        "Heartbeat completed (healthy=%s, market_open=%s).",
                        report.healthy,
                        report.market_open_today,
                    )
                else:
                    summary = self.run_scan_cycle(now_utc=exec_utc)
                    logger.info(
                        "Scan cycle complete: evaluated=%d, alerts=%d, cooldown_suppressed=%d, errors=%d",
                        summary.evaluated_symbols,
                        len(summary.triggered_signals),
                        len(summary.suppressed_cooldown),
                        len(summary.errors),
                    )
        finally:
            try:
                signal.signal(signal.SIGINT, prev_sigint)
                signal.signal(signal.SIGTERM, prev_sigterm)
            except ValueError:
                pass
            logger.info("Schwab Radar scanner stopped cleanly.")


# ---------------------------------------------------------------------------
# CLI Entrypoint
# ---------------------------------------------------------------------------


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """Parse CLI options for the live signal scanner."""
    parser = argparse.ArgumentParser(
        description="Alert-only live market scanner (Tier 1 SPY HMM + Tier 2 Kalman Filter -> Discord)."
    )
    parser.add_argument(
        "--timeframe",
        default="1h",
        choices=SUPPORTED_SCANNER_TIMEFRAMES,
        help="Candle close interval to scan (default: 1h)",
    )
    default_watchlist = list(load_default_watchlist())
    parser.add_argument(
        "--symbols",
        nargs="+",
        default=default_watchlist,
        help=(
            "Watchlist ticker symbols "
            f"(default from DEFAULT_WATCHLIST env: {' '.join(default_watchlist)})"
        ),
    )
    parser.add_argument(
        "--regime-symbol",
        default="SPY",
        help="Market regime ticker for Tier 1 HMM (default: SPY)",
    )
    parser.add_argument(
        "--entry-z",
        type=float,
        default=-1.5,
        help="Kalman Z-score BUY alert threshold (default: -1.5)",
    )
    parser.add_argument(
        "--exit-z",
        type=float,
        default=1.0,
        help="Kalman Z-score EXIT alert threshold if --alert-on-exit is set (default: 1.0)",
    )
    parser.add_argument(
        "--alert-on-exit",
        action="store_true",
        help="Also send Discord alerts when Z-score >= --exit-z",
    )
    parser.add_argument(
        "--cooldown-hours",
        type=float,
        default=4.0,
        help="Anti-spam cooldown hours per symbol & signal (default: 4.0)",
    )
    parser.add_argument(
        "--settle-seconds",
        type=int,
        default=10,
        help="Seconds to wait after candle close before querying Schwab (default: 10)",
    )
    parser.add_argument(
        "--data-dir",
        default=str(DEFAULT_DATA_DIR),
        help="Directory for OHLCV cache and cooldown state (default: data)",
    )
    parser.add_argument(
        "--format",
        default="parquet",
        choices=("parquet", "csv"),
        help="Local cache file format (default: parquet)",
    )
    parser.add_argument(
        "--run-once",
        action="store_true",
        help="Run a single scan cycle immediately and exit",
    )
    parser.add_argument(
        "--test-heartbeat",
        action="store_true",
        help="Run the 09:25 AM ET heartbeat check immediately and exit",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Evaluate models and log alerts without sending Discord webhooks or updating cooldown",
    )
    parser.add_argument(
        "--log-dir",
        default=str(DEFAULT_LOG_DIR),
        help="Directory for rotating text log and JSONL audit log (default: logs)",
    )
    parser.add_argument(
        "--log-level",
        default="INFO",
        choices=("DEBUG", "INFO", "WARNING", "ERROR"),
        help="Minimum logging severity for console and text log file (default: INFO)",
    )
    parser.add_argument(
        "--log-retention-days",
        type=int,
        default=30,
        help="Number of daily rotated text log backups to keep (default: 30)",
    )
    parser.add_argument(
        "--no-file-log",
        action="store_true",
        help="Disable writing logs/signal_scanner.log and logs/scanner_evaluations.jsonl",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> None:
    """Initialize Schwab client, Discord notifier, and run the alert-only scanner."""
    args = parse_args(argv)
    log_dir = Path(args.log_dir)
    configure_scanner_logging(
        log_dir=log_dir,
        log_level=args.log_level,
        retention_days=args.log_retention_days,
        enable_file_log=not args.no_file_log,
    )

    try:
        webhook_url = load_discord_webhook_url(required=not args.dry_run)
        client = create_schwab_client()
    except (ConfigurationError, AuthenticationError, NetworkConnectionError) as exc:
        logger.error("Startup failed: %s", exc)
        close_scanner_logging_handlers()
        raise SystemExit(1) from exc

    data_dir = Path(args.data_dir)
    audit_log_path = None if args.no_file_log else log_dir / DEFAULT_AUDIT_LOG_NAME
    config = ScannerConfig(
        watchlist=normalize_symbols(args.symbols),
        regime_symbol=args.regime_symbol.strip().upper(),
        timeframe=args.timeframe,
        data_dir=data_dir,
        file_format=args.format,
        entry_zscore=args.entry_z,
        exit_zscore=args.exit_z,
        alert_on_exit=args.alert_on_exit,
        discord_webhook_url=webhook_url,
        cooldown_hours=args.cooldown_hours,
        cooldown_state_path=data_dir / "alert_cooldowns.json",
        settle_delay_seconds=args.settle_seconds,
        dry_run=args.dry_run,
        audit_log_path=audit_log_path,
    )

    store = MarketDataStore(data_dir=config.data_dir, file_format=config.file_format)
    loader = SchwabDataLoader(client=client, store=store)
    notifier = DiscordNotifier(webhook_url=config.discord_webhook_url, dry_run=config.dry_run)
    scanner = SignalScanner(config=config, loader=loader, notifier=notifier)

    try:
        if args.test_heartbeat:
            report = scanner.run_heartbeat()
            if not report.healthy:
                raise SystemExit(1)
            return

        if args.run_once:
            summary = scanner.run_scan_cycle()
            print(
                f"Scan complete | Evaluated: {summary.evaluated_symbols} | "
                f"Triggered: {len(summary.triggered_signals)} | "
                f"Cooldown suppressed: {len(summary.suppressed_cooldown)} | "
                f"Errors: {len(summary.errors)}"
            )
            return

        scanner.run_forever()
    finally:
        notifier.close()
        close_scanner_logging_handlers()


if __name__ == "__main__":
    main()
