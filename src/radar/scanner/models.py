"""Configuration, state snapshots, and signal models for the live scanner."""

from __future__ import annotations

import math
import os
from dataclasses import dataclass, field
from datetime import datetime, time
from pathlib import Path
from typing import SupportsFloat, SupportsIndex

import pandas as pd
from dotenv import load_dotenv

from radar.data import (
    DEFAULT_DATA_DIR,
    DEFAULT_REGIME_MODE,
    ConfigurationError,
    DataPaths,
    MacroShieldStatus,
    MarketStressConfig,
    MarketStressSnapshot,
    load_default_watchlist,
    normalize_regime_mode,
)
from radar.execution import PaperAccountSnapshot, TradeExecutionResult
from radar.i18n import DEFAULT_LANGUAGE_MODE
from radar.quant import BullExitConfig, CrashGuardConfig
from radar.telemetry import SymbolEvaluationRecord

SUPPORTED_SCANNER_TIMEFRAMES: tuple[str, ...] = ("15m", "1h")
DEFAULT_COOLDOWN_PATH = DataPaths.from_root(DEFAULT_DATA_DIR).alert_cooldowns

MARKET_OPEN_ET = time(9, 30)
MARKET_CLOSE_ET = time(16, 0)
DEFAULT_HEARTBEAT_TIME_ET = time(9, 25)

DISCORD_COLOR_CALM = 0x2ECC71
DISCORD_COLOR_NOISY = 0xF39C12
DISCORD_COLOR_ALERT_RED = 0xE74C3C
DISCORD_COLOR_HEARTBEAT_OK = 0x3498DB
DEFAULT_MAX_BAR_LAG_SECONDS = 900.0
DEFAULT_TOKEN_WARN_HOURS = 48.0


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


@dataclass(frozen=True)
class ScannerConfig:
    """Configuration for the live alert-only signal scanner."""

    watchlist: tuple[str, ...] = field(default_factory=load_default_watchlist)
    watchlist_state_path: Path | None = None
    regime_symbol: str = "SPY"
    regime_mode: str = DEFAULT_REGIME_MODE
    regime_map_path: Path | None = None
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
    alert_on_crash_exit: bool = True

    # Crash & Event Risk Shields (Layer 1, 2a, 2b) + Bull Dynamic Exit
    crash_guard: CrashGuardConfig = field(default_factory=CrashGuardConfig)
    bull_exit: BullExitConfig = field(default_factory=BullExitConfig)
    bull_max_news_score: int = 1
    holdings_state_path: Path | None = None
    held_symbols: tuple[str, ...] = ()
    earnings_blackout_enabled: bool = True
    earnings_blackout_days_before: int = 2
    earnings_blackout_days_after: int = 1
    earnings_cache_path: Path | None = None
    news_guard_enabled: bool = True
    news_lookback_hours: float = 12.0
    news_severity_threshold: int = 3
    news_exit_price_drop_pct: float = 2.0
    news_cache_path: Path | None = None
    macro_shield_enabled: bool = True
    macro_shield_state_path: Path | None = None
    market_stress: MarketStressConfig = field(default_factory=MarketStressConfig)
    market_stress_cache_path: Path | None = None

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
    language_mode: str = DEFAULT_LANGUAGE_MODE
    language_state_path: Path | None = None
    symbol_params_path: Path | None = None
    use_symbol_params: bool = True

    def __post_init__(self) -> None:
        normalized_mode = normalize_regime_mode(self.regime_mode)
        object.__setattr__(self, "regime_mode", normalized_mode)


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
    param_source: str = "default"
    exit_reason: str | None = None
    base_exit_threshold: float | None = None
    bull_exit_active: bool = False
    kalman_prior_trend: float | None = None
    kalman_trend_slope_pct: float | None = None
    kalman_zscore_window: int | None = None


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
    macro_status: MacroShieldStatus | None = None
    market_stress: MarketStressSnapshot | None = None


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
    regimes: dict[str, RegimeSnapshot] = field(default_factory=dict)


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
    entry_zscore: float | None = None
    exit_zscore: float | None = None
    base_exit_zscore: float | None = None
    bull_exit_active: bool = False
    is_owned_position: bool = False
    param_source: str = "default"
    guard_reason: str | None = None
    bad_news_headline: str | None = None
    earnings_date: str | None = None
    macro_event: str | None = None
