"""Live US market-hours signal scanner, cooldowns, and Discord Webhook notifier."""

from __future__ import annotations

from radar.scanner.cli import main, parse_args
from radar.scanner.cooldown import AlertCooldownManager
from radar.scanner.engine import SignalScanner, evaluate_causal_regime
from radar.scanner.models import (
    DEFAULT_COOLDOWN_PATH,
    DEFAULT_HEARTBEAT_TIME_ET,
    DEFAULT_MAX_BAR_LAG_SECONDS,
    DEFAULT_TOKEN_WARN_HOURS,
    DISCORD_COLOR_ALERT_RED,
    DISCORD_COLOR_CALM,
    DISCORD_COLOR_HEARTBEAT_OK,
    DISCORD_COLOR_NOISY,
    MARKET_CLOSE_ET,
    MARKET_OPEN_ET,
    SUPPORTED_SCANNER_TIMEFRAMES,
    HeartbeatReport,
    RegimeSnapshot,
    ScannerConfig,
    ScanSummary,
    SignalEvent,
    _coerce_optional_float,
    _SymbolEvalDetail,
    load_discord_webhook_url,
)
from radar.scanner.notifier import (
    DiscordNotifier,
    _format_trade_result_field,
    build_heartbeat_embed,
    build_signal_embed,
    build_trade_execution_embed,
)
from radar.scanner.preflight import (
    _acquire_instance_lock,
    _collect_env_secrets,
    run_preflight_checks,
)
from radar.scanner.schedule import (
    filter_closed_bars,
    get_bar_close_time_utc,
    get_candle_close_schedule_et,
    is_us_trading_weekday,
    is_within_market_hours_et,
    next_scheduled_event,
)

__all__ = [
    "AlertCooldownManager",
    "DEFAULT_COOLDOWN_PATH",
    "DEFAULT_HEARTBEAT_TIME_ET",
    "DEFAULT_MAX_BAR_LAG_SECONDS",
    "DEFAULT_TOKEN_WARN_HOURS",
    "DISCORD_COLOR_ALERT_RED",
    "DISCORD_COLOR_CALM",
    "DISCORD_COLOR_HEARTBEAT_OK",
    "DISCORD_COLOR_NOISY",
    "DiscordNotifier",
    "HeartbeatReport",
    "MARKET_CLOSE_ET",
    "MARKET_OPEN_ET",
    "RegimeSnapshot",
    "SUPPORTED_SCANNER_TIMEFRAMES",
    "ScanSummary",
    "ScannerConfig",
    "SignalEvent",
    "SignalScanner",
    "_SymbolEvalDetail",
    "_acquire_instance_lock",
    "_coerce_optional_float",
    "_collect_env_secrets",
    "_format_trade_result_field",
    "build_heartbeat_embed",
    "build_signal_embed",
    "build_trade_execution_embed",
    "evaluate_causal_regime",
    "filter_closed_bars",
    "get_bar_close_time_utc",
    "get_candle_close_schedule_et",
    "is_us_trading_weekday",
    "is_within_market_hours_et",
    "load_discord_webhook_url",
    "main",
    "next_scheduled_event",
    "parse_args",
    "run_preflight_checks",
]
