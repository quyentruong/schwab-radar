"""Configuration, authorization guard, and formatting helpers for the Discord Bot."""

from __future__ import annotations

import math
import os
import re
from dataclasses import dataclass, field
from datetime import timedelta
from pathlib import Path

from dotenv import dotenv_values, load_dotenv

from radar.bot.autodelete import (
    AUTODELETE_SWEEP_INTERVAL_SECONDS,
    DEFAULT_AUTODELETE_PATH,
    MIN_SWEEP_INTERVAL_SECONDS,
)
from radar.bot.scheduler import (
    AUTOTUNE_SCHEDULE_CHECK_INTERVAL_SECONDS,
    DEFAULT_AUTOTUNE_SCHEDULE_PATH,
    MIN_SCHEDULE_CHECK_INTERVAL_SECONDS,
)
from radar.data import (
    DEFAULT_DATA_DIR,
    DEFAULT_REGIME_MODE,
    DataPaths,
    MarketStressConfig,
    SUPPORTED_FORMATS,
    SUPPORTED_REGIME_MODES,
    SUPPORTED_TIMEFRAMES,
    ConfigurationError,
    load_default_watchlist,
    load_regime_mode_from_env,
    normalize_regime_mode,
    parse_symbol_tokens,
)
from radar.i18n import (
    DEFAULT_LANGUAGE,
    DEFAULT_LANGUAGE_MODE,
    SUPPORTED_LANGUAGE_MODES,
    load_language_mode_from_env,
    normalize_language_mode,
    t,
)
from radar.quant import BullExitConfig, CrashGuardConfig
from radar.scanner import (
    DEFAULT_COOLDOWN_PATH,
    DISCORD_COLOR_ALERT_RED,
    DISCORD_COLOR_CALM,
    DISCORD_COLOR_NOISY,
)
from radar.telemetry import DEFAULT_LOG_DIR

DEFAULT_SERVICE_NAME = "schwab-radar"
SUPPORTED_SYSTEMD_MODES: tuple[str, ...] = ("user", "system")
SUPPORTED_WINDOW_TYPES: tuple[str, ...] = ("expanding", "rolling")
SUPPORTED_LOG_FILTERS: tuple[str, ...] = ("all", "error", "signal")
SUPPORTED_LOG_SOURCES: tuple[str, ...] = ("journal", "file")
MAX_DISCORD_INLINE_CHARS = 1750
MAX_DISCORD_ATTACHMENT_PREVIEW_CHARS = 1500
MAX_LOG_LINES = 100
DEFAULT_LOG_LINES = 30
MAX_CHART_BARS = 160


def _parse_int_set(raw: str | None, var_name: str) -> frozenset[int]:
    """Parse a comma/space-separated list of positive integer Discord IDs."""
    if raw is None or not raw.strip():
        return frozenset()
    tokens = [tok.strip() for tok in re.split(r"[,\s]+", raw.strip()) if tok.strip()]
    ids: set[int] = set()
    for tok in tokens:
        if not tok.isdigit() or int(tok) <= 0:
            raise ConfigurationError(f"Invalid Discord ID '{tok}' in {var_name}.")
        ids.add(int(tok))
    return frozenset(ids)


def _parse_optional_int(raw: str | None, var_name: str) -> int | None:
    if raw is None or not raw.strip():
        return None
    val = raw.strip()
    if not val.isdigit() or int(val) <= 0:
        raise ConfigurationError(f"Invalid Discord ID '{val}' in {var_name}.")
    return int(val)


def _normalize_ephemeral_mode(raw: str | None) -> str:
    clean = (raw or "auto").strip().lower()
    if clean in {"auto", "true", "false"}:
        return clean
    if clean in {"1", "yes", "on"}:
        return "true"
    if clean in {"0", "no", "off"}:
        return "false"
    raise ConfigurationError(
        f"Invalid DISCORD_BOT_EPHEMERAL '{raw}'. Expected 'auto', 'true', or 'false'."
    )


def format_duration_compact(delta: timedelta) -> str:
    """Format a non-negative duration as ``Xd Xh Xm`` or ``Xh Xm``."""
    total_seconds = max(0, int(delta.total_seconds()))
    days, rem = divmod(total_seconds, 86400)
    hours, rem = divmod(rem, 3600)
    minutes, secs = divmod(rem, 60)
    if days > 0:
        return f"{days}d {hours:02d}h {minutes:02d}m"
    if hours > 0:
        return f"{hours}h {minutes:02d}m"
    if minutes > 0:
        return f"{minutes}m {secs:02d}s"
    return f"{secs}s"


def format_bytes_human(num_bytes: int | None) -> str:
    """Format byte count into human-readable MB/GB string."""
    if num_bytes is None or num_bytes < 0:
        return "N/A"
    if num_bytes >= 1024**3:
        return f"{num_bytes / (1024**3):.2f} GB"
    return f"{num_bytes / (1024**2):.1f} MB"


def _regime_color(regime: int) -> int:
    if regime == 0:
        return DISCORD_COLOR_CALM
    if regime == 1:
        return DISCORD_COLOR_NOISY
    return DISCORD_COLOR_ALERT_RED


@dataclass(frozen=True)
class BotConfig:
    """Configuration for the Discord Gateway Bot."""

    bot_token: str
    allowed_user_ids: frozenset[int]
    guild_id: int | None = None
    allowed_channel_ids: frozenset[int] = frozenset()
    ephemeral_mode: str = "auto"  # "auto" | "true" | "false"
    service_name: str = DEFAULT_SERVICE_NAME
    systemd_mode: str = "user"  # "user" | "system"
    timeframe: str = "1h"
    regime_symbol: str = "SPY"
    regime_mode: str = DEFAULT_REGIME_MODE
    regime_map_path: Path | None = None
    watchlist: tuple[str, ...] = field(default_factory=load_default_watchlist)
    data_dir: Path = DEFAULT_DATA_DIR
    file_format: str = "parquet"
    log_dir: Path = DEFAULT_LOG_DIR
    cooldown_path: Path = DEFAULT_COOLDOWN_PATH
    watchlist_path: Path | None = None
    cooldown_hours: float = 4.0
    hmm_n_states: int = 3
    hmm_vol_window: int = 20
    hmm_min_train_bars: int = 252
    hmm_retrain_interval: int = 21
    hmm_window_type: str = "expanding"
    hmm_rolling_window: int = 504
    hmm_random_state: int = 42
    kalman_process_var: float = 1e-4
    kalman_measurement_var: float = 1e-3
    kalman_zscore_window: int = 20
    entry_zscore: float = -1.5
    exit_zscore: float = 1.0
    auto_fetch_missing_cache: bool = True
    radar_live_quotes: bool = True
    crash_guard: CrashGuardConfig = field(default_factory=CrashGuardConfig)
    bull_exit: BullExitConfig = field(default_factory=BullExitConfig)
    bull_max_news_score: int = 1
    holdings_path: Path | None = None
    earnings_blackout_enabled: bool = True
    earnings_blackout_days_before: int = 2
    earnings_blackout_days_after: int = 1
    earnings_cache_path: Path | None = None
    news_guard_enabled: bool = True
    news_lookback_hours: float = 12.0
    news_severity_threshold: int = 3
    news_cache_path: Path | None = None
    macro_shield_enabled: bool = True
    macro_shield_path: Path | None = None
    market_stress: MarketStressConfig = field(default_factory=MarketStressConfig)
    market_stress_cache_path: Path | None = None
    language_mode: str = DEFAULT_LANGUAGE_MODE
    language_path: Path | None = None
    symbol_params_path: Path | None = None
    use_symbol_params: bool = True
    autodelete_path: Path = DEFAULT_AUTODELETE_PATH
    autodelete_sweep_interval_seconds: int = AUTODELETE_SWEEP_INTERVAL_SECONDS
    autotune_schedule_path: Path = DEFAULT_AUTOTUNE_SCHEDULE_PATH
    autotune_schedule_check_interval_seconds: int = (
        AUTOTUNE_SCHEDULE_CHECK_INTERVAL_SECONDS
    )

    def __post_init__(self) -> None:
        if self.systemd_mode not in SUPPORTED_SYSTEMD_MODES:
            raise ValueError(
                f"Unsupported systemd_mode '{self.systemd_mode}'. "
                f"Expected one of {SUPPORTED_SYSTEMD_MODES}."
            )
        if self.timeframe not in SUPPORTED_TIMEFRAMES:
            raise ValueError(
                f"Unsupported timeframe '{self.timeframe}'. "
                f"Expected one of {SUPPORTED_TIMEFRAMES}."
            )
        if self.file_format not in SUPPORTED_FORMATS:
            raise ValueError(
                f"Unsupported file_format '{self.file_format}'. "
                f"Expected one of {SUPPORTED_FORMATS}."
            )
        if self.hmm_window_type not in SUPPORTED_WINDOW_TYPES:
            raise ValueError(
                f"Unsupported hmm_window_type '{self.hmm_window_type}'. "
                f"Expected one of {SUPPORTED_WINDOW_TYPES}."
            )
        if self.language_mode not in SUPPORTED_LANGUAGE_MODES:
            raise ValueError(
                f"Unsupported language_mode '{self.language_mode}'. "
                f"Expected one of {SUPPORTED_LANGUAGE_MODES}."
            )
        if self.regime_mode not in SUPPORTED_REGIME_MODES:
            raise ValueError(
                f"Unsupported regime_mode '{self.regime_mode}'. "
                f"Expected one of {SUPPORTED_REGIME_MODES}."
            )
        if self.autodelete_sweep_interval_seconds < MIN_SWEEP_INTERVAL_SECONDS:
            raise ValueError(
                f"autodelete_sweep_interval_seconds ({self.autodelete_sweep_interval_seconds}) "
                f"must be >= {MIN_SWEEP_INTERVAL_SECONDS}."
            )
        if (
            self.autotune_schedule_check_interval_seconds
            < MIN_SCHEDULE_CHECK_INTERVAL_SECONDS
        ):
            raise ValueError(
                "autotune_schedule_check_interval_seconds "
                f"({self.autotune_schedule_check_interval_seconds}) "
                f"must be >= {MIN_SCHEDULE_CHECK_INTERVAL_SECONDS}."
            )

    def resolve_ephemeral(self, *, is_ops: bool) -> bool:
        """Resolve whether a slash command response should be ephemeral."""
        if self.ephemeral_mode == "true":
            return True
        if self.ephemeral_mode == "false":
            return False
        return is_ops


def _validate_single_symbol(raw: str, field_name: str = "regime_symbol") -> str:
    """Validate and normalize a single ticker symbol token (rejects flags/syntax errors)."""
    valid, invalid = parse_symbol_tokens(raw)
    if invalid or len(valid) != 1:
        raise ValueError(f"Invalid {field_name} '{raw}'.")
    return valid[0]


@dataclass(frozen=True)
class QuantOverrides:
    """Optional per-command overrides for Tier 1 HMM and Tier 2 Kalman parameters."""

    regime_symbol: str | None = None
    window_type: str | None = None
    rolling_window: int | None = None
    min_train_bars: int | None = None
    retrain_interval: int | None = None
    kalman_process_var: float | None = None
    kalman_measurement_var: float | None = None
    kalman_zscore_window: int | None = None
    entry_zscore: float | None = None
    exit_zscore: float | None = None

    def is_empty(self) -> bool:
        """Return True when no override fields are set."""
        return all(
            value is None
            for value in (
                self.regime_symbol,
                self.window_type,
                self.rolling_window,
                self.min_train_bars,
                self.retrain_interval,
                self.kalman_process_var,
                self.kalman_measurement_var,
                self.kalman_zscore_window,
                self.entry_zscore,
                self.exit_zscore,
            )
        )


@dataclass(frozen=True)
class ResolvedQuantParams:
    """Validated effective HMM + Kalman parameters resolved from ``BotConfig`` and overrides."""

    regime_symbol: str
    window_type: str
    rolling_window: int
    min_train_bars: int
    retrain_interval: int
    kalman_process_var: float
    kalman_measurement_var: float
    kalman_zscore_window: int
    entry_zscore: float
    exit_zscore: float

    @classmethod
    def from_config(
        cls,
        config: BotConfig,
        overrides: QuantOverrides | None = None,
    ) -> ResolvedQuantParams:
        """Merge optional overrides on top of ``config`` and validate bounds."""
        ov = overrides or QuantOverrides()
        return cls.from_values(
            regime_symbol=ov.regime_symbol if ov.regime_symbol is not None else config.regime_symbol,
            window_type=ov.window_type if ov.window_type is not None else config.hmm_window_type,
            rolling_window=ov.rolling_window if ov.rolling_window is not None else config.hmm_rolling_window,
            min_train_bars=ov.min_train_bars if ov.min_train_bars is not None else config.hmm_min_train_bars,
            retrain_interval=ov.retrain_interval if ov.retrain_interval is not None else config.hmm_retrain_interval,
            kalman_process_var=ov.kalman_process_var if ov.kalman_process_var is not None else config.kalman_process_var,
            kalman_measurement_var=ov.kalman_measurement_var if ov.kalman_measurement_var is not None else config.kalman_measurement_var,
            kalman_zscore_window=ov.kalman_zscore_window if ov.kalman_zscore_window is not None else config.kalman_zscore_window,
            entry_zscore=ov.entry_zscore if ov.entry_zscore is not None else config.entry_zscore,
            exit_zscore=ov.exit_zscore if ov.exit_zscore is not None else config.exit_zscore,
        )

    @classmethod
    def from_defaults(
        cls,
        overrides: QuantOverrides | None = None,
    ) -> ResolvedQuantParams:
        """Merge optional overrides on top of standard strategy defaults and validate bounds."""
        ov = overrides or QuantOverrides()
        return cls.from_values(
            regime_symbol=ov.regime_symbol if ov.regime_symbol is not None else "SPY",
            window_type=ov.window_type if ov.window_type is not None else "expanding",
            rolling_window=ov.rolling_window if ov.rolling_window is not None else 504,
            min_train_bars=ov.min_train_bars if ov.min_train_bars is not None else 252,
            retrain_interval=ov.retrain_interval if ov.retrain_interval is not None else 21,
            kalman_process_var=ov.kalman_process_var if ov.kalman_process_var is not None else 1e-4,
            kalman_measurement_var=ov.kalman_measurement_var if ov.kalman_measurement_var is not None else 1e-3,
            kalman_zscore_window=ov.kalman_zscore_window if ov.kalman_zscore_window is not None else 20,
            entry_zscore=ov.entry_zscore if ov.entry_zscore is not None else -1.5,
            exit_zscore=ov.exit_zscore if ov.exit_zscore is not None else 1.0,
        )

    @classmethod
    def from_values(
        cls,
        *,
        regime_symbol: str,
        window_type: str,
        rolling_window: int,
        min_train_bars: int,
        retrain_interval: int,
        kalman_process_var: float,
        kalman_measurement_var: float,
        kalman_zscore_window: int,
        entry_zscore: float,
        exit_zscore: float,
    ) -> ResolvedQuantParams:
        """Validate concrete HMM + Kalman parameter values."""
        clean_regime = _validate_single_symbol(regime_symbol, "regime_symbol")
        clean_window = window_type.strip().lower()
        if clean_window not in SUPPORTED_WINDOW_TYPES:
            raise ValueError(
                f"Unsupported window_type '{clean_window}'. "
                f"Expected one of {SUPPORTED_WINDOW_TYPES}."
            )

        q_val = float(kalman_process_var)
        r_val = float(kalman_measurement_var)
        ez = float(entry_zscore)
        xz = float(exit_zscore)

        if rolling_window < 30:
            raise ValueError(f"rolling_window ({rolling_window}) must be >= 30.")
        if min_train_bars < 30:
            raise ValueError(f"min_train_bars ({min_train_bars}) must be >= 30.")
        if retrain_interval < 1:
            raise ValueError(f"retrain_interval ({retrain_interval}) must be >= 1.")
        if not math.isfinite(q_val) or q_val <= 0:
            raise ValueError(f"kalman_q ({q_val}) must be finite and > 0.")
        if not math.isfinite(r_val) or r_val <= 0:
            raise ValueError(f"kalman_r ({r_val}) must be finite and > 0.")
        if kalman_zscore_window < 5:
            raise ValueError(f"kalman_window ({kalman_zscore_window}) must be >= 5.")
        if not math.isfinite(ez) or not math.isfinite(xz):
            raise ValueError("entry_z and exit_z must be finite numbers.")
        if ez >= xz:
            raise ValueError(
                f"entry_z ({ez}) must be strictly less than exit_z ({xz})."
            )

        return cls(
            regime_symbol=clean_regime,
            window_type=clean_window,
            rolling_window=rolling_window,
            min_train_bars=min_train_bars,
            retrain_interval=retrain_interval,
            kalman_process_var=q_val,
            kalman_measurement_var=r_val,
            kalman_zscore_window=kalman_zscore_window,
            entry_zscore=ez,
            exit_zscore=xz,
        )

    def to_cli_args(self) -> list[str]:
        """Serialize validated quant parameters as ``main.py scan`` CLI flags."""
        return [
            "--regime-symbol",
            self.regime_symbol,
            "--window-type",
            self.window_type,
            "--rolling-window",
            str(self.rolling_window),
            "--min-train-bars",
            str(self.min_train_bars),
            "--retrain-interval",
            str(self.retrain_interval),
            "--kalman-q",
            str(self.kalman_process_var),
            "--kalman-r",
            str(self.kalman_measurement_var),
            "--kalman-window",
            str(self.kalman_zscore_window),
            "--entry-z",
            str(self.entry_zscore),
            "--exit-z",
            str(self.exit_zscore),
        ]


def load_bot_config_from_env(
    env_path: str | Path | None = None,
    *,
    service_name: str = DEFAULT_SERVICE_NAME,
    systemd_mode: str = "user",
    timeframe: str = "1h",
    regime_symbol: str = "SPY",
    regime_mode: str | None = None,
    file_format: str = "parquet",
    data_dir: str | Path = DEFAULT_DATA_DIR,
    log_dir: str | Path = DEFAULT_LOG_DIR,
    cooldown_hours: float = 4.0,
    hmm_window_type: str = "expanding",
    hmm_rolling_window: int = 504,
    hmm_min_train_bars: int = 252,
    hmm_retrain_interval: int = 21,
    kalman_process_var: float = 1e-4,
    kalman_measurement_var: float = 1e-3,
    kalman_zscore_window: int = 20,
    entry_zscore: float = -1.5,
    exit_zscore: float = 1.0,
    language_mode: str | None = None,
) -> BotConfig:
    """Load and validate Discord Gateway Bot configuration from environment / ``.env``."""
    if env_path is not None:
        env_values = {k: (v or "") for k, v in dotenv_values(dotenv_path=env_path).items()}

        def get_val(name: str) -> str | None:
            env_val = os.getenv(name)
            return env_val if env_val is not None else env_values.get(name)
    else:
        load_dotenv()

        def get_val(name: str) -> str | None:
            return os.getenv(name)

    bot_token = (get_val("DISCORD_BOT_TOKEN") or "").strip()
    if not bot_token or bot_token in {"your_bot_token_here", "your_discord_bot_token_here"}:
        raise ConfigurationError(
            "Missing or placeholder DISCORD_BOT_TOKEN. Set it in .env before starting the bot."
        )

    allowed_users = _parse_int_set(
        get_val("DISCORD_ALLOWED_USER_IDS"), "DISCORD_ALLOWED_USER_IDS"
    )
    if not allowed_users:
        raise ConfigurationError(
            "DISCORD_ALLOWED_USER_IDS is required (fail-closed) and must contain at least one Discord User ID."
        )

    guild_id = _parse_optional_int(get_val("DISCORD_GUILD_ID"), "DISCORD_GUILD_ID")
    allowed_channels = _parse_int_set(
        get_val("DISCORD_ALLOWED_CHANNEL_IDS"),
        "DISCORD_ALLOWED_CHANNEL_IDS",
    )
    ephemeral_mode = _normalize_ephemeral_mode(get_val("DISCORD_BOT_EPHEMERAL"))
    resolved_data_dir = Path(data_dir)
    data_paths = DataPaths.from_root(resolved_data_dir)
    resolved_log_dir = Path(log_dir)
    resolved_lang_mode = (
        normalize_language_mode(language_mode)
        if language_mode is not None
        else load_language_mode_from_env(env_path=env_path)
    )
    resolved_lang_path = None if language_mode is not None else data_paths.language

    resolved_regime = _validate_single_symbol(regime_symbol, "regime_symbol")
    resolved_regime_mode = (
        normalize_regime_mode(regime_mode)
        if regime_mode is not None
        else load_regime_mode_from_env(env_path=env_path)
    )
    if not math.isfinite(cooldown_hours) or cooldown_hours < 0:
        raise ValueError(f"cooldown_hours ({cooldown_hours}) must be finite and >= 0.")

    config = BotConfig(
        bot_token=bot_token,
        allowed_user_ids=allowed_users,
        guild_id=guild_id,
        allowed_channel_ids=allowed_channels,
        ephemeral_mode=ephemeral_mode,
        service_name=service_name.strip() or DEFAULT_SERVICE_NAME,
        systemd_mode=systemd_mode,
        timeframe=timeframe,
        regime_symbol=resolved_regime,
        regime_mode=resolved_regime_mode,
        regime_map_path=data_paths.regime_map,
        watchlist=load_default_watchlist(env_path=env_path),
        data_dir=resolved_data_dir,
        file_format=file_format,
        log_dir=resolved_log_dir,
        cooldown_path=data_paths.alert_cooldowns,
        watchlist_path=data_paths.watchlist,
        cooldown_hours=cooldown_hours,
        hmm_min_train_bars=hmm_min_train_bars,
        hmm_retrain_interval=hmm_retrain_interval,
        hmm_window_type=hmm_window_type,
        hmm_rolling_window=hmm_rolling_window,
        kalman_process_var=kalman_process_var,
        kalman_measurement_var=kalman_measurement_var,
        kalman_zscore_window=kalman_zscore_window,
        entry_zscore=entry_zscore,
        exit_zscore=exit_zscore,
        language_mode=resolved_lang_mode,
        language_path=resolved_lang_path,
        symbol_params_path=data_paths.symbol_params,
        use_symbol_params=True,
        autodelete_path=data_paths.autodelete,
        autotune_schedule_path=data_paths.autotune_schedules,
        macro_shield_path=data_paths.macro_shield,
        market_stress_cache_path=data_paths.market_stress_cache,
    )
    ResolvedQuantParams.from_config(config)
    return config


class AuthorizationGuard:
    """Fail-closed Discord user and optional channel authorization guard."""

    def __init__(
        self,
        allowed_user_ids: frozenset[int],
        allowed_channel_ids: frozenset[int] = frozenset(),
    ) -> None:
        self.allowed_user_ids = allowed_user_ids
        self.allowed_channel_ids = allowed_channel_ids

    def is_authorized(self, user_id: int | None, channel_id: int | None) -> bool:
        """Return True iff ``user_id`` is allowlisted and channel matches (if restricted)."""
        if user_id is None or user_id not in self.allowed_user_ids:
            return False
        if self.allowed_channel_ids and (
            channel_id is None or channel_id not in self.allowed_channel_ids
        ):
            return False
        return True

    def denial_reason(
        self,
        user_id: int | None,
        channel_id: int | None,
        *,
        lang: str = DEFAULT_LANGUAGE,
    ) -> str:
        if user_id is None or user_id not in self.allowed_user_ids:
            return t("bot.auth.denied_user", lang=lang)
        return t("bot.auth.denied_channel", lang=lang)
