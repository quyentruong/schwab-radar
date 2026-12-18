"""Configuration, authorization guard, and formatting helpers for the Discord Bot."""

from __future__ import annotations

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
from radar.data import (
    DEFAULT_DATA_DIR,
    SUPPORTED_TIMEFRAMES,
    ConfigurationError,
    load_default_watchlist,
)
from radar.i18n import (
    DEFAULT_LANGUAGE,
    DEFAULT_LANGUAGE_MODE,
    SUPPORTED_LANGUAGE_MODES,
    load_language_mode_from_env,
    normalize_language_mode,
    t,
)
from radar.scanner import (
    DEFAULT_COOLDOWN_PATH,
    DISCORD_COLOR_ALERT_RED,
    DISCORD_COLOR_CALM,
    DISCORD_COLOR_NOISY,
)
from radar.telemetry import DEFAULT_LOG_DIR

DEFAULT_SERVICE_NAME = "schwab-radar"
SUPPORTED_SYSTEMD_MODES: tuple[str, ...] = ("user", "system")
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
    language_mode: str = DEFAULT_LANGUAGE_MODE
    language_path: Path | None = None
    autodelete_path: Path = DEFAULT_AUTODELETE_PATH
    autodelete_sweep_interval_seconds: int = AUTODELETE_SWEEP_INTERVAL_SECONDS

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
        if self.language_mode not in SUPPORTED_LANGUAGE_MODES:
            raise ValueError(
                f"Unsupported language_mode '{self.language_mode}'. "
                f"Expected one of {SUPPORTED_LANGUAGE_MODES}."
            )
        if self.autodelete_sweep_interval_seconds < MIN_SWEEP_INTERVAL_SECONDS:
            raise ValueError(
                f"autodelete_sweep_interval_seconds ({self.autodelete_sweep_interval_seconds}) "
                f"must be >= {MIN_SWEEP_INTERVAL_SECONDS}."
            )

    def resolve_ephemeral(self, *, is_ops: bool) -> bool:
        """Resolve whether a slash command response should be ephemeral."""
        if self.ephemeral_mode == "true":
            return True
        if self.ephemeral_mode == "false":
            return False
        return is_ops


def load_bot_config_from_env(
    env_path: str | Path | None = None,
    *,
    service_name: str = DEFAULT_SERVICE_NAME,
    systemd_mode: str = "user",
    timeframe: str = "1h",
    data_dir: str | Path = DEFAULT_DATA_DIR,
    log_dir: str | Path = DEFAULT_LOG_DIR,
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
    resolved_log_dir = Path(log_dir)
    resolved_lang_mode = (
        normalize_language_mode(language_mode)
        if language_mode is not None
        else load_language_mode_from_env(env_path=env_path)
    )
    resolved_lang_path = None if language_mode is not None else resolved_data_dir / "language.json"

    return BotConfig(
        bot_token=bot_token,
        allowed_user_ids=allowed_users,
        guild_id=guild_id,
        allowed_channel_ids=allowed_channels,
        ephemeral_mode=ephemeral_mode,
        service_name=service_name.strip() or DEFAULT_SERVICE_NAME,
        systemd_mode=systemd_mode,
        timeframe=timeframe,
        watchlist=load_default_watchlist(env_path=env_path),
        data_dir=resolved_data_dir,
        log_dir=resolved_log_dir,
        cooldown_path=resolved_data_dir / "alert_cooldowns.json",
        watchlist_path=resolved_data_dir / "watchlist.json",
        language_mode=resolved_lang_mode,
        language_path=resolved_lang_path,
        autodelete_path=resolved_data_dir / "autodelete.json",
    )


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
