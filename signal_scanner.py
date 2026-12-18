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
import contextlib
import json
import logging
import math
import os
import signal
import time as time_mod
from dataclasses import dataclass, field
from datetime import date, datetime, time, timedelta, timezone
from pathlib import Path
from typing import Any, Callable, Iterator, Sequence, SupportsFloat, SupportsIndex

try:
    import fcntl
except ImportError:  # pragma: no cover - non-POSIX fallback
    fcntl = None  # type: ignore[assignment]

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
    MarketSession,
    NetworkConnectionError,
    SUPPORTED_PROVIDERS,
    TIMEZONE_ET,
    create_data_loader,
    get_refresh_token_remaining,
    load_alpaca_config_from_env,
    load_default_watchlist,
    normalize_symbols,
    resolve_data_provider,
    _parse_env_bool,
)
from paper_trader import (
    AlpacaPaperTrader,
    DEFAULT_FIXED_ORDER_NOTIONAL,
    DEFAULT_MAX_OPEN_POSITIONS,
    PaperAccountSnapshot,
    PaperTradingConfig,
    SUPPORTED_CRASH_EXIT_POLICIES,
    TradeExecutionResult,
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
    DECISION_STALE_DATA,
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
DEFAULT_MAX_BAR_LAG_SECONDS = 900.0
DEFAULT_TOKEN_WARN_HOURS = 48.0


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
    provider: str = "schwab"
    discord_webhook_url: str = ""
    cooldown_hours: float = 4.0
    cooldown_state_path: Path = DEFAULT_COOLDOWN_PATH
    heartbeat_time_et: time = DEFAULT_HEARTBEAT_TIME_ET
    settle_delay_seconds: int = 10
    extended_hours: bool = False
    dry_run: bool = False
    max_bar_lag_seconds: float | None = None
    token_warn_hours: float = DEFAULT_TOKEN_WARN_HOURS
    audit_log_path: Path | None = None
    audit_monthly_rotation: bool = False
    audit_retention_months: int = 12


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
    """Result of the daily 09:25 AM ET provider token, calendar & bot health check."""

    checked_at_utc: datetime
    healthy: bool
    token_status: str
    spy_price: float | None
    api_latency_ms: float | None
    market_open_today: bool | None
    error_message: str | None = None
    provider: str = "schwab"
    refresh_token_remaining_hours: float | None = None
    token_expiring_soon: bool = False
    session_close_et: time | None = None
    paper_snapshot: PaperAccountSnapshot | None = None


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
    trade_executions: tuple[TradeExecutionResult, ...] = ()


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
    skip_dates: set[date] | None = None,
    session_close_override_et: dict[date, time] | None = None,
) -> tuple[str, datetime]:
    """Compute the next ``('heartbeat' | 'scan', target_dt_et)`` event in Eastern time."""
    local_now = now_et.astimezone(TIMEZONE_ET) if now_et.tzinfo else now_et.replace(tzinfo=TIMEZONE_ET)
    close_times = get_candle_close_schedule_et(timeframe)
    settle_delta = timedelta(seconds=max(0, settle_delay_seconds))
    skipped = skip_dates or set()
    close_overrides = session_close_override_et or {}

    # If started between 09:25:00 and 09:29:59 on a trading weekday and heartbeat hasn't run today, run now.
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
            hb_dt = datetime.combine(candidate_date, heartbeat_time, tzinfo=TIMEZONE_ET)
            if hb_dt > local_now:
                events.append((hb_dt, "heartbeat"))

        cutoff_close = close_overrides.get(candidate_date, MARKET_CLOSE_ET)
        for close_t in close_times:
            if close_t > cutoff_close:
                continue
            scan_dt = datetime.combine(candidate_date, close_t, tzinfo=TIMEZONE_ET) + settle_delta
            if scan_dt > local_now:
                events.append((scan_dt, "scan"))

        if events:
            events.sort(key=lambda item: item[0])
            target_dt, event_type = events[0]
            return event_type, target_dt

    raise RuntimeError("Unable to resolve next US market schedule event within 14 days.")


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
        self._state_stamp: tuple[int, int] | None = self._read_state_stamp()
        self._last_sent: dict[str, datetime] = self._load_state()

    def _read_state_stamp(self) -> tuple[int, int] | None:
        try:
            st = self.state_path.stat()
            return (st.st_mtime_ns, st.st_size)
        except OSError:
            return None

    def _sync_from_disk(self) -> None:
        """Reload cooldown state when another process (e.g. discord_bot) updates the JSON file."""
        current_stamp = self._read_state_stamp()
        if current_stamp == self._state_stamp:
            return
        self._state_stamp = current_stamp
        self._last_sent = self._load_state() if current_stamp is not None else {}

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
            self._state_stamp = self._read_state_stamp()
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
        self._sync_from_disk()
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
        self._sync_from_disk()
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
        self._sync_from_disk()
        ref = (now_utc or datetime.now(timezone.utc)).astimezone(timezone.utc)
        key = self._make_key(symbol, signal_type)
        self._last_sent[key] = ref
        self._save_state(ref)

    def list_active(
        self,
        now_utc: datetime | None = None,
    ) -> list[tuple[str, str, timedelta]]:
        """Return active ``(symbol, signal_type, remaining)`` cooldown entries."""
        if self.cooldown.total_seconds() == 0:
            return []
        self._sync_from_disk()
        ref = (now_utc or datetime.now(timezone.utc)).astimezone(timezone.utc)
        active: list[tuple[str, str, timedelta]] = []
        for key, last_ts in sorted(self._last_sent.items()):
            remaining = self.cooldown - (ref - last_ts)
            if remaining.total_seconds() > 0:
                symbol, _, signal_type = key.partition(":")
                active.append((symbol, signal_type or "BUY", remaining))
        return active

    def clear_cooldown(
        self,
        symbol: str | None = None,
        signal_type: str | None = None,
        now_utc: datetime | None = None,
    ) -> int:
        """Clear matching cooldown entries (all if ``symbol`` is None) and persist atomically."""
        self._sync_from_disk()
        ref = (now_utc or datetime.now(timezone.utc)).astimezone(timezone.utc)
        target_sym = symbol.strip().upper() if symbol is not None and symbol.strip() else None
        target_sig = (
            signal_type.strip().upper()
            if signal_type is not None and signal_type.strip()
            else None
        )
        removed = 0
        for key in list(self._last_sent.keys()):
            sym_part, _, sig_part = key.partition(":")
            if target_sym is not None and sym_part != target_sym:
                continue
            if target_sig is not None and sig_part != target_sig:
                continue
            del self._last_sent[key]
            removed += 1
        if removed > 0:
            self._save_state(ref)
        return removed


# ---------------------------------------------------------------------------
# Discord Webhook Notifier (Rich Embeds via requests)
# ---------------------------------------------------------------------------


def _format_trade_result_field(trade_result: TradeExecutionResult) -> dict[str, Any]:
    """Format an Alpaca Paper order/skip/fail outcome into a Discord Embed field."""
    lines: list[str] = [f"Action: **{trade_result.action}**"]
    if trade_result.order_id:
        lines.append(f"Order ID: `{trade_result.order_id[:16]}` (`{trade_result.status or 'accepted'}`)")
    if trade_result.notional is not None:
        lines.append(f"Notional: `${trade_result.notional:,.2f}`")
    if trade_result.qty is not None:
        lines.append(f"Qty: `{trade_result.qty:g}` sh")
    if trade_result.unrealized_pl is not None:
        pct_str = (
            f" ({trade_result.unrealized_plpc * 100:+.2f}%)"
            if trade_result.unrealized_plpc is not None
            else ""
        )
        lines.append(f"Est. P&L: `${trade_result.unrealized_pl:+,.2f}`{pct_str}")
    if trade_result.reason:
        lines.append(f"Detail: {trade_result.reason}")
    if trade_result.account_equity is not None and trade_result.account_cash is not None:
        pos_str = (
            f" | Positions: `{trade_result.open_positions_count}`"
            if trade_result.open_positions_count is not None
            else ""
        )
        lines.append(
            f"Paper Equity: `${trade_result.account_equity:,.2f}` | "
            f"Cash: `${trade_result.account_cash:,.2f}`{pos_str}"
        )
    return {"name": "Alpaca Paper Execution", "value": "\n".join(lines)[:1024], "inline": False}


def build_signal_embed(
    signal_event: SignalEvent,
    cooldown_hours: float = 4.0,
    trade_result: TradeExecutionResult | None = None,
) -> dict[str, Any]:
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

    fields: list[dict[str, Any]] = [
        {"name": "Symbol & Current Price", "value": price_val, "inline": True},
        {"name": "Closed Candle (ET)", "value": bar_et.strftime("%Y-%m-%d %H:%M %Z"), "inline": True},
        {"name": "Tier 1 — HMM Regime", "value": regime_val, "inline": False},
        {"name": "Tier 2 — Kalman Filter", "value": kalman_val, "inline": False},
    ]
    if trade_result is not None:
        fields.append(_format_trade_result_field(trade_result))
        mode_tag = "Paper Auto-Trade"
    else:
        mode_tag = "Alert-Only (No Auto-Order)"

    return {
        "title": title,
        "description": (
            f"Tier 1 (`{reg.symbol}` HMM) + Tier 2 (Kalman Filter) triggered on "
            f"**{signal_event.timeframe}** candle close."
        ),
        "color": color,
        "fields": fields,
        "footer": {
            "text": f"Schwab Radar • {mode_tag} • Cooldown {cooldown_hours:g}h"
        },
        "timestamp": datetime.now(timezone.utc).isoformat(),
    }


def build_trade_execution_embed(
    trade_result: TradeExecutionResult,
    regime: RegimeSnapshot,
) -> dict[str, Any]:
    """Build a Discord Embed reporting an automated Paper position exit (e.g. Crash Take-Profit)."""
    bar_et = regime.bar_timestamp.tz_convert(TIMEZONE_ET)
    emoji = "💰" if trade_result.executed else "⚠️"
    color = DISCORD_COLOR_NOISY if trade_result.executed else DISCORD_COLOR_ALERT_RED
    return {
        "title": f"{emoji} PAPER {trade_result.action}: {trade_result.symbol}",
        "description": (
            f"Tier 1 (`{regime.symbol}` HMM) entered **{regime.label}** "
            f"(High-Vol prob `{regime.prob_crash * 100:.1f}%`)."
        ),
        "color": color,
        "fields": [
            {"name": "Closed Candle (ET)", "value": bar_et.strftime("%Y-%m-%d %H:%M %Z"), "inline": True},
            _format_trade_result_field(trade_result),
        ],
        "footer": {"text": "Schwab Radar • Alpaca Paper Auto-Trade"},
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
    provider_label = report.provider.upper()

    if report.healthy:
        if report.market_open_today is True:
            if report.session_close_et is not None and report.session_close_et < MARKET_CLOSE_ET:
                market_str = f"Early Close ({report.session_close_et.strftime('%H:%M')} ET)"
            else:
                market_str = "Open Today"
        elif report.market_open_today is False:
            market_str = "Closed / Holiday"
        else:
            market_str = "Regular Schedule (Check OK)"

        spy_str = (
            f"`${report.spy_price:,.2f}` ({report.api_latency_ms:.0f} ms)"
            if report.spy_price is not None and report.api_latency_ms is not None
            else "OK"
        )
        color = DISCORD_COLOR_NOISY if report.token_expiring_soon else DISCORD_COLOR_HEARTBEAT_OK
        title = (
            f"⚠️ {provider_label} Radar Heartbeat — Token Expiring Soon"
            if report.token_expiring_soon
            else f"💓 {provider_label} Radar Heartbeat — Healthy"
        )
        token_icon = "⚠️" if report.token_expiring_soon else "✅"

        fields: list[dict[str, Any]] = [
            {"name": f"{provider_label} Auth", "value": f"{token_icon} {report.token_status}", "inline": True},
            {"name": "SPY Quote & Latency", "value": spy_str, "inline": True},
            {"name": "US Equity Market", "value": market_str, "inline": True},
        ]
        if report.paper_snapshot is not None:
            ps = report.paper_snapshot
            pos_summary = (
                ", ".join(
                    f"{sym} (`${p.unrealized_pl:+,.0f}`)"
                    for sym, p in sorted(ps.positions.items())
                )
                if ps.positions
                else "None"
            )
            fields.append(
                {
                    "name": "Alpaca Paper Portfolio",
                    "value": (
                        f"Equity: `${ps.equity:,.2f}` | Cash: `${ps.cash:,.2f}`\n"
                        f"Daily P&L: `${ps.daily_pnl:+,.2f}` (`{ps.daily_pnl_pct:+.2f}%`)\n"
                        f"Open Positions ({len(ps.positions)}): {pos_summary}"
                    )[:1024],
                    "inline": False,
                }
            )
        fields.append(
            {
                "name": "Scanner Config",
                "value": (
                    f"Provider: `{report.provider}` | Timeframe: `{timeframe}` | Entry Z <= `{entry_zscore:+.2f}`\n"
                    f"Watchlist: `{watchlist_str}`"
                ),
                "inline": False,
            }
        )
        mode_footer = "Paper Auto-Trade" if report.paper_snapshot is not None else "Alert-Only"
        return {
            "title": title,
            "description": "Pre-market health & calendar check passed. Ready for 09:30 AM ET open.",
            "color": color,
            "fields": fields,
            "footer": {"text": f"Checked at {checked_et.strftime('%Y-%m-%d %H:%M:%S %Z')} • {mode_footer}"},
            "timestamp": report.checked_at_utc.isoformat(),
        }

    return {
        "title": f"🚨 {provider_label} Radar Heartbeat — ACTION REQUIRED",
        "description": (
            f"{provider_label} API / authentication health check **FAILED** before market open."
        ),
        "color": DISCORD_COLOR_ALERT_RED,
        "fields": [
            {"name": "Auth Status", "value": f"❌ {report.token_status}", "inline": True},
            {"name": "Checked At (ET)", "value": checked_et.strftime("%Y-%m-%d %H:%M:%S %Z"), "inline": True},
            {
                "name": "Error Details",
                "value": f"```{(report.error_message or 'Unknown error')[:900]}```",
                "inline": False,
            },
        ],
        "footer": {"text": "Schwab Radar • Health Monitor"},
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

    def send_signal_alert(
        self,
        signal_event: SignalEvent,
        cooldown_hours: float = 4.0,
        trade_result: TradeExecutionResult | None = None,
    ) -> bool:
        """Format and send a trading signal Embed (with optional paper execution result)."""
        return self.send_embed(
            build_signal_embed(
                signal_event,
                cooldown_hours=cooldown_hours,
                trade_result=trade_result,
            )
        )

    def send_trade_execution(
        self,
        trade_result: TradeExecutionResult,
        regime: RegimeSnapshot,
    ) -> bool:
        """Format and send a standalone paper trade execution Embed (e.g. crash take-profit)."""
        return self.send_embed(build_trade_execution_embed(trade_result, regime))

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


def evaluate_causal_regime(
    spy_df: pd.DataFrame,
    *,
    regime_symbol: str = "SPY",
    n_states: int = 3,
    vol_window: int = 20,
    min_train_bars: int = 252,
    retrain_interval: int = 21,
    window_type: str = "expanding",
    rolling_window: int = 504,
    random_state: int = 42,
) -> tuple[RegimeSnapshot, pd.DataFrame]:
    """Run Tier 1 causal HMM on closed regime bars and return ``(snapshot, hmm_out)``."""
    if spy_df is None or spy_df.empty:
        raise ValueError(f"Empty OHLCV history for regime symbol '{regime_symbol}'.")

    resolved_min_train = resolve_hmm_min_train_bars(
        requested_min_train=min_train_bars,
        total_bars=len(spy_df),
        vol_window=vol_window,
        min_eval_bars=1,
    )
    hmm_filter = HMMRegimeFilter(
        n_states=n_states,
        vol_window=vol_window,
        min_train_bars=resolved_min_train,
        retrain_interval=retrain_interval,
        window_type=window_type,
        rolling_window=rolling_window,
        random_state=random_state,
    )
    hmm_out = hmm_filter.transform_causal(spy_df["close"])

    valid_out = hmm_out[hmm_out["regime"] >= 0]
    if valid_out.empty:
        raise ValueError("HMM produced no valid regime states after warm-up.")

    last_row = valid_out.iloc[-1]
    last_ts = valid_out.index[-1]
    regime = int(last_row["regime"])
    label = REGIME_LABELS.get(regime, f"State {regime}")

    snapshot = RegimeSnapshot(
        symbol=regime_symbol,
        bar_timestamp=last_ts,
        regime=regime,
        label=label,
        prob_calm=float(last_row["prob_calm"]),
        prob_noisy=float(last_row["prob_noisy"]),
        prob_crash=float(last_row["prob_crash"]),
    )
    return snapshot, hmm_out


class SignalScanner:
    """Coordinates live market data updates, 2-tier signal evaluation, Discord alerts, and optional paper trading."""

    def __init__(
        self,
        config: ScannerConfig,
        loader: Any,
        notifier: DiscordNotifier,
        cooldown_manager: AlertCooldownManager | None = None,
        paper_trader: AlpacaPaperTrader | None = None,
    ) -> None:
        if config.timeframe not in SUPPORTED_SCANNER_TIMEFRAMES:
            raise ValueError(
                f"Unsupported timeframe '{config.timeframe}'. "
                f"Expected one of {SUPPORTED_SCANNER_TIMEFRAMES}."
            )
        self.config = config
        self.loader = loader
        self.notifier = notifier
        self.paper_trader = paper_trader
        self.cooldown_manager = cooldown_manager or AlertCooldownManager(
            cooldown_hours=config.cooldown_hours,
            state_path=config.cooldown_state_path,
        )
        self.audit_writer = (
            JsonlAuditWriter(
                config.audit_log_path,
                monthly_rotation=config.audit_monthly_rotation,
                retention_months=config.audit_retention_months,
            )
            if config.audit_log_path is not None
            else None
        )

    def evaluate_spy_regime(self, spy_df: pd.DataFrame) -> RegimeSnapshot:
        """Run Tier 1 causal HMM on closed ``SPY`` bars and return latest regime snapshot."""
        snapshot, _ = evaluate_causal_regime(
            spy_df,
            regime_symbol=self.config.regime_symbol,
            n_states=self.config.hmm_n_states,
            vol_window=self.config.hmm_vol_window,
            min_train_bars=self.config.hmm_min_train_bars,
            retrain_interval=self.config.hmm_retrain_interval,
            window_type=self.config.hmm_window_type,
            rolling_window=self.config.hmm_rolling_window,
            random_state=self.config.hmm_random_state,
        )
        return snapshot

    def _evaluate_symbol_detail(
        self,
        symbol: str,
        symbol_df: pd.DataFrame,
        regime: RegimeSnapshot,
        live_price: float | None = None,
        daily_change_pct: float | None = None,
        ref_utc: datetime | None = None,
        has_open_paper_position: bool = False,
        regime_stale: bool = False,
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

        max_lag = self.config.max_bar_lag_seconds
        symbol_stale = (
            max_lag is not None
            and max_lag > 0
            and bar_lag_seconds is not None
            and bar_lag_seconds > max_lag
        )
        if regime_stale or symbol_stale:
            stale_reason = (
                f"Stale closed bar (lag={bar_lag_seconds:.0f}s > {max_lag:.0f}s)"
                if symbol_stale and bar_lag_seconds is not None and max_lag is not None
                else f"Stale regime bar on {regime.symbol}"
            )
            logger.warning("Blocked signal/trade on %s: %s.", symbol, stale_reason)
            return _SymbolEvalDetail(
                decision=DECISION_STALE_DATA,
                signal_event=None,
                bar_timestamp_utc=bar_ts,
                bar_close_utc=bar_close_utc,
                bar_lag_seconds=bar_lag_seconds,
                bar_close=bar_close,
                live_price=live_price,
                kalman_trend=trend,
                kalman_zscore=zscore,
                trend_deviation_pct=deviation_pct,
                error_message=stale_reason,
            )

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

        if (self.config.alert_on_exit or has_open_paper_position) and zscore >= self.config.exit_zscore:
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
            provider=self.config.provider,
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
        trade_result: TradeExecutionResult | None = None,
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
            trade_action=trade_result.action if trade_result else None,
            order_id=trade_result.order_id if trade_result else None,
            order_status=trade_result.status if trade_result else None,
            order_notional=trade_result.notional if trade_result else None,
            order_qty=trade_result.qty if trade_result else None,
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

    @staticmethod
    def _apply_trade_to_snapshot(
        snapshot: PaperAccountSnapshot | None,
        trade_result: TradeExecutionResult | None,
    ) -> PaperAccountSnapshot | None:
        """Keep in-memory paper portfolio snapshot consistent within a multi-symbol scan cycle."""
        if snapshot is None or trade_result is None or not trade_result.executed:
            return snapshot
        sym = trade_result.symbol
        updated_positions = dict(snapshot.positions)
        updated_orders = set(snapshot.open_order_symbols)
        new_cash = snapshot.cash

        if trade_result.side == "BUY":
            spent = trade_result.notional or 0.0
            new_cash = max(0.0, snapshot.cash - spent)
            updated_orders.add(sym)
        elif trade_result.side == "SELL":
            pos = updated_positions.pop(sym, None)
            if pos is not None:
                new_cash = snapshot.cash + pos.market_value
            updated_orders.add(sym)

        return PaperAccountSnapshot(
            equity=snapshot.equity,
            cash=new_cash,
            buying_power=max(0.0, snapshot.buying_power),
            last_equity=snapshot.last_equity,
            daily_pnl=snapshot.daily_pnl,
            daily_pnl_pct=snapshot.daily_pnl_pct,
            positions=updated_positions,
            open_order_symbols=frozenset(updated_orders),
        )

    def _scan_single_symbol(
        self,
        *,
        sym: str,
        raw_df: pd.DataFrame | None,
        quotes_map: dict[str, tuple[float | None, float | None]],
        regime_snapshot: RegimeSnapshot,
        regime_stale: bool,
        cycle_id: str,
        ref_utc: datetime,
        watchlist_size: int,
        errors: list[str],
        triggered: list[SignalEvent],
        suppressed: list[str],
        evaluations: list[SymbolEvaluationRecord],
        paper_snapshot: PaperAccountSnapshot | None = None,
        trade_executions: list[TradeExecutionResult] | None = None,
        crash_exit_by_symbol: dict[str, TradeExecutionResult] | None = None,
    ) -> tuple[bool, PaperAccountSnapshot | None]:
        """Evaluate one symbol in a scan cycle. Returns ``(evaluated_ok, updated_paper_snapshot)``."""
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
            return False, paper_snapshot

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
            return False, paper_snapshot

        live_price, daily_pct = quotes_map.get(sym, (None, None))
        closed_count = len(closed_df)
        has_open_pos = bool(paper_snapshot and sym in paper_snapshot.positions)

        try:
            detail = self._evaluate_symbol_detail(
                symbol=sym,
                symbol_df=closed_df,
                regime=regime_snapshot,
                live_price=live_price,
                daily_change_pct=daily_pct,
                ref_utc=ref_utc,
                has_open_paper_position=has_open_pos,
                regime_stale=regime_stale,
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
            return True, paper_snapshot

        crash_trade = (crash_exit_by_symbol or {}).get(sym)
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
                trade_result=crash_trade,
            )
            self._record_evaluation(rec, evaluations, watchlist_size)
            return True, paper_snapshot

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
                trade_result=crash_trade,
            )
            self._record_evaluation(rec, evaluations, watchlist_size)
            return True, paper_snapshot

        trade_result: TradeExecutionResult | None = None
        if self.paper_trader is not None:
            if signal_event.signal_type == "BUY":
                trade_result = self.paper_trader.execute_buy(
                    symbol=sym,
                    bar_timestamp=signal_event.bar_timestamp,
                    reference_price=signal_event.current_price,
                    snapshot=paper_snapshot,
                )
            elif signal_event.signal_type == "EXIT" and has_open_pos:
                trade_result = self.paper_trader.execute_exit(
                    symbol=sym,
                    bar_timestamp=signal_event.bar_timestamp,
                    reason=f"Kalman Z={signal_event.kalman_zscore:+.2f} >= {self.config.exit_zscore:+.2f}",
                    snapshot=paper_snapshot,
                )
            if trade_result is not None:
                if trade_executions is not None:
                    trade_executions.append(trade_result)
                paper_snapshot = self._apply_trade_to_snapshot(paper_snapshot, trade_result)
                if trade_result.action == "FAILED" and trade_result.reason:
                    errors.append(f"Paper {signal_event.signal_type} failed for {sym}: {trade_result.reason}")

        sent = self.notifier.send_signal_alert(
            signal_event,
            cooldown_hours=self.config.cooldown_hours,
            trade_result=trade_result,
        )
        if not self.config.dry_run and (sent or (trade_result is not None and trade_result.executed)):
            self.cooldown_manager.record_alert(sym, signal_event.signal_type, now_utc=ref_utc)

        if sent:
            triggered.append(signal_event)
            if signal_event.signal_type == "BUY":
                final_decision = DECISION_BUY_DRY_RUN if self.config.dry_run else DECISION_BUY_SENT
            else:
                final_decision = DECISION_EXIT_DRY_RUN if self.config.dry_run else DECISION_EXIT_SENT
            logger.info(
                "Sent %s alert for %s @ $%.2f (Z=%.2f, Regime=%d%s).",
                signal_event.signal_type,
                sym,
                signal_event.current_price,
                signal_event.kalman_zscore,
                regime_snapshot.regime,
                f", Paper={trade_result.action}" if trade_result else "",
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
                trade_result=trade_result,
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
                trade_result=trade_result,
            )

        self._record_evaluation(rec, evaluations, watchlist_size)
        return True, paper_snapshot

    def run_scan_cycle(self, now_utc: datetime | None = None) -> ScanSummary:
        """Fetch latest closed candles, update HMM + Kalman signals, execute paper trades & alerts."""
        ref_utc = (now_utc or datetime.now(timezone.utc)).astimezone(timezone.utc)
        cycle_id = ref_utc.strftime("%Y-%m-%dT%H:%M:%SZ")
        regime_sym = self.config.regime_symbol.strip().upper()
        watchlist = normalize_symbols(self.config.watchlist)
        all_symbols = normalize_symbols((regime_sym, *watchlist))

        errors: list[str] = []
        triggered: list[SignalEvent] = []
        suppressed: list[str] = []
        evaluations: list[SymbolEvaluationRecord] = []
        trade_executions: list[TradeExecutionResult] = []

        try:
            history = self.loader.update_watchlist_history(
                symbols=all_symbols,
                timeframes=(self.config.timeframe,),
                extended_hours=self.config.extended_hours,
            )
            quotes_map = self._fetch_live_quotes_map(all_symbols)
        except AuthenticationError as exc:
            logger.error("Market data authentication error during scan: %s", exc)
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

        regime_close_utc = get_bar_close_time_utc(regime_snapshot.bar_timestamp, self.config.timeframe)
        regime_lag_seconds = max(0.0, (ref_utc - regime_close_utc).total_seconds())
        max_lag = self.config.max_bar_lag_seconds
        regime_stale = bool(max_lag is not None and max_lag > 0 and regime_lag_seconds > max_lag)
        if regime_stale:
            logger.warning(
                "Regime symbol %s closed bar is stale (lag=%.0fs > %.0fs); signals & trades blocked.",
                regime_sym,
                regime_lag_seconds,
                max_lag,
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

        paper_snapshot: PaperAccountSnapshot | None = None
        crash_exit_by_symbol: dict[str, TradeExecutionResult] = {}
        if self.paper_trader is not None:
            try:
                paper_snapshot = self.paper_trader.get_account_snapshot(include_open_orders=True)
            except Exception as exc:
                err = f"Failed reading Alpaca Paper account snapshot: {exc}"
                logger.warning(err)
                errors.append(err)

            if paper_snapshot is not None and not regime_snapshot.allows_long and not regime_stale:
                crash_results = self.paper_trader.handle_crash_regime(
                    watchlist=watchlist,
                    bar_timestamp=regime_snapshot.bar_timestamp,
                    snapshot=paper_snapshot,
                )
                for res in crash_results:
                    trade_executions.append(res)
                    crash_exit_by_symbol[res.symbol] = res
                    paper_snapshot = self._apply_trade_to_snapshot(paper_snapshot, res)
                    self.notifier.send_trade_execution(res, regime_snapshot)
                    if res.action == "FAILED" and res.reason:
                        errors.append(f"Paper crash exit failed for {res.symbol}: {res.reason}")

        evaluated_count = 0
        watchlist_size = len(watchlist)
        for sym in watchlist:
            raw_df = (history.get(sym) or {}).get(self.config.timeframe)
            ok, paper_snapshot = self._scan_single_symbol(
                sym=sym,
                raw_df=raw_df,
                quotes_map=quotes_map,
                regime_snapshot=regime_snapshot,
                regime_stale=regime_stale,
                cycle_id=cycle_id,
                ref_utc=ref_utc,
                watchlist_size=watchlist_size,
                errors=errors,
                triggered=triggered,
                suppressed=suppressed,
                evaluations=evaluations,
                paper_snapshot=paper_snapshot,
                trade_executions=trade_executions,
                crash_exit_by_symbol=crash_exit_by_symbol,
            )
            if ok:
                evaluated_count += 1

        if watchlist_size > AUTO_INFO_WATCHLIST_THRESHOLD:
            ranked = sorted(
                (r for r in evaluations if r.kalman_zscore is not None),
                key=lambda r: r.kalman_zscore if r.kalman_zscore is not None else float("inf"),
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
            trade_executions=tuple(trade_executions),
        )

    def _check_equity_market_session(self, date_et: date) -> MarketSession | None:
        """Query market calendar/hours read-only endpoint for holidays and early closes."""
        session_fn = getattr(self.loader, "get_equity_market_session", None)
        if callable(session_fn):
            session_obj = session_fn(date_et)
            if isinstance(session_obj, MarketSession):
                return session_obj
        hours_fn = getattr(self.loader, "get_equity_market_hours", None)
        if callable(hours_fn):
            is_open = hours_fn(date_et)
            if isinstance(is_open, bool):
                return MarketSession(is_open=is_open, open_et=None, close_et=None)
        return None

    def _check_equity_market_open(self, date_et: date) -> bool | None:
        """Backward-compatible wrapper returning whether US equities trade on ``date_et``."""
        session = self._check_equity_market_session(date_et)
        return session.is_open if session is not None else None

    def run_heartbeat(self, now_utc: datetime | None = None) -> HeartbeatReport:
        """Verify provider auth, market calendar, optional paper portfolio, and notify Discord."""
        ref_utc = (now_utc or datetime.now(timezone.utc)).astimezone(timezone.utc)
        today_et = ref_utc.astimezone(TIMEZONE_ET).date()
        started = time_mod.perf_counter()
        provider = (
            getattr(self.loader, "provider_name", None) or self.config.provider
        ).strip().lower()
        if provider not in SUPPORTED_PROVIDERS:
            provider = self.config.provider

        token_remaining_hours: float | None = None
        token_expiring_soon = False
        session_close_et: time | None = None
        paper_snapshot: PaperAccountSnapshot | None = None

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

            session_info = self._check_equity_market_session(today_et)
            market_open = session_info.is_open if session_info is not None else None
            if session_info is not None and session_info.close_et is not None:
                session_close_et = session_info.close_et.time()

            token_status = "Static API Key (No Expiry)" if provider == "alpaca" else "Valid (Refresh & Access OK)"
            if provider == "schwab":
                client_obj = getattr(self.loader, "client", None)
                remaining_td = get_refresh_token_remaining(client_obj)
                if remaining_td is not None:
                    token_remaining_hours = max(0.0, remaining_td.total_seconds() / 3600.0)
                    if token_remaining_hours < self.config.token_warn_hours:
                        token_expiring_soon = True
                        token_status = (
                            f"EXPIRING SOON ({token_remaining_hours:.1f}h left — re-auth soon)"
                        )
                    else:
                        token_status = f"Valid ({token_remaining_hours / 24.0:.1f}d refresh left)"

            if self.paper_trader is not None:
                try:
                    paper_snapshot = self.paper_trader.get_account_snapshot(include_open_orders=False)
                except Exception as exc:
                    logger.warning("Heartbeat could not read Alpaca Paper account: %s", exc)

            report = HeartbeatReport(
                checked_at_utc=ref_utc,
                healthy=True,
                token_status=token_status,
                spy_price=spy_price,
                api_latency_ms=latency_ms,
                market_open_today=market_open,
                provider=provider,
                refresh_token_remaining_hours=token_remaining_hours,
                token_expiring_soon=token_expiring_soon,
                session_close_et=session_close_et,
                paper_snapshot=paper_snapshot,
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
                provider=provider,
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
                provider=provider,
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
                provider=report.provider,
                refresh_token_remaining_hours=report.refresh_token_remaining_hours,
                paper_equity=report.paper_snapshot.equity if report.paper_snapshot else None,
                paper_open_positions=len(report.paper_snapshot.positions) if report.paper_snapshot else None,
            )
        )
        return report

    def _send_system_error_alert(
        self,
        *,
        title: str,
        exc: Exception,
        now_utc: datetime,
    ) -> None:
        embed = {
            "title": title,
            "description": "Unhandled exception caught inside scanner loop; daemon remains alive.",
            "color": DISCORD_COLOR_ALERT_RED,
            "fields": [
                {
                    "name": "Error Details",
                    "value": f"```{redact_secrets(str(exc))[:900]}```",
                    "inline": False,
                }
            ],
            "footer": {"text": "Schwab Radar • Runtime Guard"},
            "timestamp": now_utc.isoformat(),
        }
        try:
            self.notifier.send_embed(embed)
        except Exception:
            pass

    def run_forever(
        self,
        stop_check: Callable[[], bool] | None = None,
        sleep_fn: Callable[[float], None] = time_mod.sleep,
        now_fn: Callable[[], datetime] | None = None,
    ) -> None:
        """Run continuous US market-hours scheduler for 09:25 ET heartbeat and candle scans."""
        get_now = now_fn or (lambda: datetime.now(TIMEZONE_ET))
        heartbeat_sent_date: date | None = None
        skip_dates: set[date] = set()
        session_close_override_et: dict[date, time] = {}
        calendar_checked_dates: set[date] = set()
        last_system_alert_utc: datetime | None = None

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

        mode_desc = "PAPER AUTO-TRADE" if self.paper_trader is not None else "ALERT-ONLY"
        logger.info(
            "Starting Schwab Radar live scanner (%s | provider=%s) | Timeframe=%s | Watchlist=%s | Cooldown=%.1fh",
            mode_desc,
            self.config.provider,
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

                today_et = now_et.date()
                if (
                    is_us_trading_weekday(now_et)
                    and today_et not in calendar_checked_dates
                    and now_et.time() >= MARKET_OPEN_ET
                ):
                    calendar_checked_dates.add(today_et)
                    try:
                        session_info = self._check_equity_market_session(today_et)
                    except Exception as exc:
                        logger.debug("Mid-day market calendar check failed: %s", exc)
                        session_info = None
                    if session_info is not None:
                        if session_info.is_open is False:
                            logger.info("US Equity Market closed on %s (holiday). Skipping today's scans.", today_et)
                            skip_dates.add(today_et)
                        elif session_info.close_et is not None and session_info.close_et.time() < MARKET_CLOSE_ET:
                            close_t = session_info.close_et.time()
                            logger.info("Early close detected on %s at %s ET.", today_et, close_t.strftime("%H:%M"))
                            session_close_override_et[today_et] = close_t

                event_type, target_et = next_scheduled_event(
                    now_et=now_et,
                    timeframe=self.config.timeframe,
                    heartbeat_sent_date=heartbeat_sent_date,
                    heartbeat_time=self.config.heartbeat_time_et,
                    settle_delay_seconds=self.config.settle_delay_seconds,
                    skip_dates=skip_dates,
                    session_close_override_et=session_close_override_et,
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
                exec_date = exec_et.date()

                if event_type == "heartbeat":
                    heartbeat_sent_date = exec_date
                    calendar_checked_dates.add(exec_date)
                    try:
                        report = self.run_heartbeat(now_utc=exec_utc)
                        if report.market_open_today is False:
                            logger.info("US Equity Market closed on %s (holiday). Skipping today's scans.", exec_date)
                            skip_dates.add(exec_date)
                        elif report.session_close_et is not None and report.session_close_et < MARKET_CLOSE_ET:
                            logger.info(
                                "Early close detected on %s at %s ET.",
                                exec_date,
                                report.session_close_et.strftime("%H:%M"),
                            )
                            session_close_override_et[exec_date] = report.session_close_et
                        logger.info(
                            "Heartbeat completed (healthy=%s, market_open=%s).",
                            report.healthy,
                            report.market_open_today,
                        )
                    except Exception as exc:
                        logger.exception("Unhandled error in heartbeat cycle: %s", exc)
                        if last_system_alert_utc is None or (exec_utc - last_system_alert_utc) >= timedelta(hours=1):
                            self._send_system_error_alert(
                                title="🚨 Schwab Radar — Heartbeat Loop Error",
                                exc=exc,
                                now_utc=exec_utc,
                            )
                            last_system_alert_utc = exec_utc
                else:
                    try:
                        summary = self.run_scan_cycle(now_utc=exec_utc)
                        logger.info(
                            "Scan cycle complete: evaluated=%d, alerts=%d, trades=%d, cooldown_suppressed=%d, errors=%d",
                            summary.evaluated_symbols,
                            len(summary.triggered_signals),
                            len(summary.trade_executions),
                            len(summary.suppressed_cooldown),
                            len(summary.errors),
                        )
                    except Exception as exc:
                        logger.exception("Unhandled error in scan cycle: %s", exc)
                        if last_system_alert_utc is None or (exec_utc - last_system_alert_utc) >= timedelta(hours=1):
                            self._send_system_error_alert(
                                title="🚨 Schwab Radar — Scan Cycle Error",
                                exc=exc,
                                now_utc=exec_utc,
                            )
                            last_system_alert_utc = exec_utc
        finally:
            try:
                signal.signal(signal.SIGINT, prev_sigint)
                signal.signal(signal.SIGTERM, prev_sigterm)
            except ValueError:
                pass
            logger.info("Schwab Radar scanner stopped cleanly.")


# ---------------------------------------------------------------------------
# Process Lock, Preflight Check & CLI Entrypoint
# ---------------------------------------------------------------------------


@contextlib.contextmanager
def _acquire_instance_lock(lock_path: Path) -> Iterator[None]:
    """Ensure only one daemon instance runs per lock file via non-blocking ``flock``."""
    if fcntl is None:  # pragma: no cover
        yield
        return

    lock_path.parent.mkdir(parents=True, exist_ok=True)
    fh = lock_path.open("a+", encoding="utf-8")
    try:
        try:
            fcntl.flock(fh.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            raise RuntimeError(
                f"Another scanner instance is already running (lock held: '{lock_path}')."
            ) from exc
        fh.seek(0)
        fh.truncate(0)
        fh.write(f"{os.getpid()}\n")
        fh.flush()
        yield
    finally:
        try:
            fcntl.flock(fh.fileno(), fcntl.LOCK_UN)
        except OSError:
            pass
        fh.close()


def _collect_env_secrets(extra: Sequence[str] = ()) -> tuple[str, ...]:
    secrets = list(extra)
    for var_name in (
        "APP_KEY",
        "APP_SECRET",
        "ALPACA_API_KEY",
        "ALPACA_API_SECRET",
        "DISCORD_WEBHOOK_URL",
        "DISCORD_BOT_TOKEN",
    ):
        val = (os.getenv(var_name) or "").strip()
        if val:
            secrets.append(val)
    return tuple(dict.fromkeys(s for s in secrets if s))


def run_preflight_checks(
    *,
    config: ScannerConfig,
    loader: Any,
    paper_trader: AlpacaPaperTrader | None,
) -> bool:
    """Validate environment, permissions, timezone, API connectivity, and cache readiness."""
    checks: list[tuple[str, str, str]] = []
    all_ok = True

    def add(status: str, name: str, detail: str) -> None:
        nonlocal all_ok
        if status == "FAIL":
            all_ok = False
        checks.append((status, name, detail))

    # 1. Directory write permissions
    for label, path in (("data_dir", Path(config.data_dir)), ("log_dir", config.audit_log_path.parent if config.audit_log_path else DEFAULT_LOG_DIR)):
        try:
            path.mkdir(parents=True, exist_ok=True)
            probe = path / f".preflight.{os.getpid()}"
            probe.write_text("ok", encoding="utf-8")
            probe.unlink(missing_ok=True)
            add("PASS", f"Writable {label}", str(path))
        except Exception as exc:
            add("FAIL", f"Writable {label}", f"{path}: {exc}")

    # 2. Timezone data
    try:
        now_et = datetime.now(TIMEZONE_ET)
        add("PASS", "Timezone America/New_York", now_et.strftime("%Y-%m-%d %H:%M:%S %Z"))
    except Exception as exc:
        add("FAIL", "Timezone America/New_York", str(exc))

    # 3. Discord webhook
    if config.discord_webhook_url:
        add("PASS", "Discord Webhook", "Configured")
    elif config.dry_run:
        add("WARN", "Discord Webhook", "Not set (allowed in --dry-run)")
    else:
        add("FAIL", "Discord Webhook", "Missing DISCORD_WEBHOOK_URL")

    # 4. Market Data API & Auth
    try:
        quotes = loader.get_realtime_quotes([config.regime_symbol])
        if quotes is None or quotes.empty:
            add("FAIL", f"{config.provider.upper()} Quotes", f"Empty quote for {config.regime_symbol}")
        else:
            last_p = quotes.iloc[0].get("last_price")
            add("PASS", f"{config.provider.upper()} Quotes", f"{config.regime_symbol}=${last_p}")

        if config.provider == "schwab":
            rem = get_refresh_token_remaining(getattr(loader, "client", None))
            if rem is not None:
                rem_h = rem.total_seconds() / 3600.0
                if rem_h <= 0:
                    add("FAIL", "Schwab 7-Day Token", "Refresh token expired")
                elif rem_h < config.token_warn_hours:
                    add("WARN", "Schwab 7-Day Token", f"{rem_h:.1f}h remaining (< {config.token_warn_hours:.0f}h)")
                else:
                    add("PASS", "Schwab 7-Day Token", f"{rem_h / 24.0:.1f} days remaining")
    except Exception as exc:
        add("FAIL", f"{config.provider.upper()} Auth/API", redact_secrets(str(exc)))

    # 5. Paper Trading Account
    if paper_trader is not None:
        try:
            snap = paper_trader.get_account_snapshot(include_open_orders=False)
            add(
                "PASS",
                "Alpaca Paper Account",
                f"Equity=${snap.equity:,.2f}, Cash=${snap.cash:,.2f}, Positions={len(snap.positions)}",
            )
        except Exception as exc:
            add("FAIL", "Alpaca Paper Account", redact_secrets(str(exc)))

    # 6. Cache readiness
    store = MarketDataStore(data_dir=config.data_dir, file_format=config.file_format)
    spy_cached = store.load(config.regime_symbol, config.timeframe)
    if spy_cached is not None and len(spy_cached) >= config.hmm_min_train_bars:
        add("PASS", f"Cache {config.regime_symbol} [{config.timeframe}]", f"{len(spy_cached)} bars ready")
    else:
        count = 0 if spy_cached is None else len(spy_cached)
        add(
            "WARN",
            f"Cache {config.regime_symbol} [{config.timeframe}]",
            f"{count} bars cached (will auto-download on first scan)",
        )

    print("\n=== SCHWAB RADAR PREFLIGHT CHECK ===")
    for status, name, detail in checks:
        print(f"[{status:4s}] {name:<28s} : {detail}")
    print(f"Result: {'PASS' if all_ok else 'FAIL'}\n")
    return all_ok


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """Parse CLI options for the live signal scanner."""
    parser = argparse.ArgumentParser(
        description="Live market scanner & Alpaca Paper auto-trader (Tier 1 SPY HMM + Tier 2 Kalman -> Discord)."
    )
    parser.add_argument(
        "--provider",
        default=None,
        choices=SUPPORTED_PROVIDERS,
        help="Market data provider ('alpaca' or 'schwab'; default: DATA_PROVIDER from .env)",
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
    # Tier 1 HMM & Tier 2 Kalman parity parameters (aligned with backtest_engine.py)
    parser.add_argument(
        "--window-type",
        default="expanding",
        choices=("expanding", "rolling"),
        help="HMM training window mode (default: expanding)",
    )
    parser.add_argument(
        "--rolling-window",
        type=int,
        default=504,
        help="Lookback bars when --window-type rolling (default: 504)",
    )
    parser.add_argument(
        "--min-train-bars",
        type=int,
        default=252,
        help="Minimum bars before first HMM fit (default: 252)",
    )
    parser.add_argument(
        "--retrain-interval",
        type=int,
        default=21,
        help="Bars between causal HMM refits (default: 21)",
    )
    parser.add_argument(
        "--kalman-q",
        type=float,
        default=1e-4,
        help="Kalman process variance Q (default: 1e-4)",
    )
    parser.add_argument(
        "--kalman-r",
        type=float,
        default=1e-3,
        help="Kalman measurement variance R (default: 1e-3)",
    )
    parser.add_argument(
        "--kalman-window",
        type=int,
        default=20,
        help="Rolling window for causal Kalman Z-score (default: 20)",
    )
    parser.add_argument(
        "--entry-z",
        type=float,
        default=-1.5,
        help="Kalman Z-score BUY alert/order threshold (default: -1.5)",
    )
    parser.add_argument(
        "--exit-z",
        type=float,
        default=1.0,
        help="Kalman Z-score EXIT alert/order threshold (default: 1.0)",
    )
    parser.add_argument(
        "--alert-on-exit",
        action="store_true",
        help="Also send Discord alerts when Z-score >= --exit-z",
    )
    # Alpaca Paper Auto-Trading options (opt-in)
    parser.add_argument(
        "--enable-paper-trade",
        action="store_true",
        default=None,
        help="Enable Alpaca Paper auto-trading (or set ALPACA_PAPER_TRADE=true in .env)",
    )
    parser.add_argument(
        "--order-notional",
        type=float,
        default=DEFAULT_FIXED_ORDER_NOTIONAL,
        help=f"Fixed dollar notional per Paper BUY order (default: {DEFAULT_FIXED_ORDER_NOTIONAL:.0f})",
    )
    parser.add_argument(
        "--position-pct",
        type=float,
        default=None,
        help="Optional equity fraction per order (overrides --order-notional if provided, e.g. 0.10)",
    )
    parser.add_argument(
        "--max-open-positions",
        type=int,
        default=DEFAULT_MAX_OPEN_POSITIONS,
        help=f"Maximum concurrent Paper positions (default: {DEFAULT_MAX_OPEN_POSITIONS})",
    )
    parser.add_argument(
        "--min-cash-reserve-pct",
        type=float,
        default=0.05,
        help="Minimum equity %% kept as cash reserve (default: 0.05)",
    )
    parser.add_argument(
        "--crash-exit-policy",
        default="profitable",
        choices=SUPPORTED_CRASH_EXIT_POLICIES,
        help="Action on open Paper positions when SPY HMM enters State 2 (default: profitable)",
    )
    parser.add_argument(
        "--exit-on-crash",
        action="store_true",
        help="Shortcut for --crash-exit-policy all (liquidate all positions on State 2)",
    )
    # Operational safety, scheduling & logging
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
        help="Seconds to wait after candle close before querying market data (default: 10)",
    )
    parser.add_argument(
        "--max-bar-lag",
        type=float,
        default=DEFAULT_MAX_BAR_LAG_SECONDS,
        help=f"Max closed-bar lag seconds before blocking stale signals/trades; 0 disables (default: {DEFAULT_MAX_BAR_LAG_SECONDS:.0f})",
    )
    parser.add_argument(
        "--token-warn-hours",
        type=float,
        default=DEFAULT_TOKEN_WARN_HOURS,
        help=f"Warn in Schwab Heartbeat when refresh token TTL < hours (default: {DEFAULT_TOKEN_WARN_HOURS:.0f})",
    )
    parser.add_argument(
        "--non-interactive",
        action="store_true",
        help="Fail-fast if Schwab OAuth requires browser login (recommended for systemd/servers)",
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
        "--preflight",
        action="store_true",
        help="Verify config, timezone, market data, and paper account connectivity, then exit",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Evaluate models and log alerts/trades without sending Discord webhooks, orders, or cooldown",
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
        "--audit-retention-months",
        type=int,
        default=12,
        help="Number of monthly JSONL audit files to retain (default: 12)",
    )
    parser.add_argument(
        "--no-file-log",
        action="store_true",
        help="Disable writing logs/signal_scanner.log and logs/scanner_evaluations*.jsonl",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> None:
    """Initialize data provider, Discord notifier, optional paper trader, and run scanner."""
    args = parse_args(argv)
    load_dotenv()

    log_dir = Path(args.log_dir)
    initial_secrets = _collect_env_secrets()
    configure_scanner_logging(
        log_dir=log_dir,
        log_level=args.log_level,
        retention_days=args.log_retention_days,
        enable_file_log=not args.no_file_log,
        extra_secrets=initial_secrets,
    )

    data_dir = Path(args.data_dir)
    store = MarketDataStore(data_dir=data_dir, file_format=args.format)
    webhook_url = ""
    provider = "schwab"
    loader: Any = None
    paper_trader: AlpacaPaperTrader | None = None

    try:
        webhook_url = load_discord_webhook_url(required=not (args.dry_run or args.preflight))
        if webhook_url and webhook_url not in initial_secrets:
            configure_scanner_logging(
                log_dir=log_dir,
                log_level=args.log_level,
                retention_days=args.log_retention_days,
                enable_file_log=not args.no_file_log,
                extra_secrets=_collect_env_secrets((webhook_url,)),
            )

        provider = resolve_data_provider(provider=args.provider)
        non_interactive = args.non_interactive or _parse_env_bool(
            os.getenv("SCHWAB_NON_INTERACTIVE"),
            default=False,
        )
        loader = create_data_loader(
            provider=provider,
            store=store,
            non_interactive=non_interactive,
        )

        paper_enabled = (
            args.enable_paper_trade
            if args.enable_paper_trade is not None
            else _parse_env_bool(os.getenv("ALPACA_PAPER_TRADE"), default=False)
        )
        if paper_enabled:
            alpaca_cfg = load_alpaca_config_from_env()
            crash_policy = "all" if args.exit_on_crash else args.crash_exit_policy
            trading_cfg = PaperTradingConfig(
                enabled=True,
                fixed_notional=None if args.position_pct is not None else args.order_notional,
                position_pct=args.position_pct,
                max_open_positions=args.max_open_positions,
                min_cash_reserve_pct=args.min_cash_reserve_pct,
                crash_exit_policy=crash_policy,
                dry_run=args.dry_run,
            )
            paper_trader = AlpacaPaperTrader(alpaca_config=alpaca_cfg, trading_config=trading_cfg)
    except (ConfigurationError, AuthenticationError, NetworkConnectionError, ValueError) as exc:
        logger.error("Startup failed: %s", exc)
        if webhook_url and not args.dry_run and not args.preflight:
            with DiscordNotifier(webhook_url=webhook_url, dry_run=False) as err_notifier:
                err_notifier.send_embed(
                    {
                        "title": "🚨 Schwab Radar — Startup Failed",
                        "description": "Scanner failed to initialize during startup.",
                        "color": DISCORD_COLOR_ALERT_RED,
                        "fields": [
                            {
                                "name": "Error Details",
                                "value": f"```{redact_secrets(str(exc))[:900]}```",
                                "inline": False,
                            }
                        ],
                        "timestamp": datetime.now(timezone.utc).isoformat(),
                    }
                )
        close_scanner_logging_handlers()
        raise SystemExit(1) from exc

    audit_log_path = None if args.no_file_log else log_dir / DEFAULT_AUDIT_LOG_NAME
    max_bar_lag = args.max_bar_lag if args.max_bar_lag and args.max_bar_lag > 0 else None
    config = ScannerConfig(
        watchlist=normalize_symbols(args.symbols),
        regime_symbol=args.regime_symbol.strip().upper(),
        timeframe=args.timeframe,
        data_dir=data_dir,
        file_format=args.format,
        hmm_min_train_bars=args.min_train_bars,
        hmm_retrain_interval=args.retrain_interval,
        hmm_window_type=args.window_type,
        hmm_rolling_window=args.rolling_window,
        kalman_process_var=args.kalman_q,
        kalman_measurement_var=args.kalman_r,
        kalman_zscore_window=args.kalman_window,
        entry_zscore=args.entry_z,
        exit_zscore=args.exit_z,
        alert_on_exit=args.alert_on_exit,
        provider=provider,
        discord_webhook_url=webhook_url,
        cooldown_hours=args.cooldown_hours,
        cooldown_state_path=data_dir / "alert_cooldowns.json",
        settle_delay_seconds=args.settle_seconds,
        dry_run=args.dry_run,
        max_bar_lag_seconds=max_bar_lag,
        token_warn_hours=args.token_warn_hours,
        audit_log_path=audit_log_path,
        audit_monthly_rotation=True,
        audit_retention_months=args.audit_retention_months,
    )

    notifier = DiscordNotifier(webhook_url=config.discord_webhook_url, dry_run=config.dry_run)
    scanner = SignalScanner(
        config=config,
        loader=loader,
        notifier=notifier,
        paper_trader=paper_trader,
    )

    try:
        if args.preflight:
            ok = run_preflight_checks(config=config, loader=loader, paper_trader=paper_trader)
            if not ok:
                raise SystemExit(1)
            return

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
                f"Trades: {len(summary.trade_executions)} | "
                f"Cooldown suppressed: {len(summary.suppressed_cooldown)} | "
                f"Errors: {len(summary.errors)}"
            )
            return

        lock_path = data_dir / f".scanner_{config.timeframe}.lock"
        with _acquire_instance_lock(lock_path):
            scanner.run_forever()
    except RuntimeError as exc:
        logger.error("%s", exc)
        raise SystemExit(1) from exc
    finally:
        notifier.close()
        if paper_trader is not None:
            paper_trader.close()
        loader_close = getattr(loader, "close", None)
        if callable(loader_close):
            loader_close()
        close_scanner_logging_handlers()


if __name__ == "__main__":
    main()
