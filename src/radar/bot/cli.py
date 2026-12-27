"""CLI parser, preflight check, and async runner for the Discord Gateway Bot."""

from __future__ import annotations

import argparse
import asyncio
import logging
import signal
from typing import Sequence

from dotenv import load_dotenv

from radar.bot.client import SchwabRadarBot, configure_bot_logging
from radar.bot.config import (
    DEFAULT_SERVICE_NAME,
    SUPPORTED_SYSTEMD_MODES,
    SUPPORTED_WINDOW_TYPES,
    BotConfig,
    load_bot_config_from_env,
)
from radar.data import (
    DEFAULT_DATA_DIR,
    SUPPORTED_FORMATS,
    SUPPORTED_REGIME_MODES,
    SUPPORTED_TIMEFRAMES,
    ConfigurationError,
    migrate_legacy_data_layout,
)
from radar.i18n import SUPPORTED_LANGUAGE_MODES
from radar.scanner import _collect_env_secrets
from radar.telemetry import DEFAULT_LOG_DIR

logger = logging.getLogger(__name__)


def run_preflight_checks(config: BotConfig) -> bool:
    """Validate Discord Bot config and local paths without opening a Gateway socket."""
    print(
        f"[PASS] Bot Config: service={config.service_name}.service ({config.systemd_mode} mode) | "
        f"timeframe={config.timeframe} | allowed_users={len(config.allowed_user_ids)}"
    )
    if config.guild_id is not None:
        print(f"[PASS] Instant Guild Sync: DISCORD_GUILD_ID={config.guild_id}")
    else:
        print(
            "[WARN] DISCORD_GUILD_ID unset: Slash commands will use global sync (~1h propagation)."
        )
    return True


def configure_parser(parser: argparse.ArgumentParser) -> argparse.ArgumentParser:
    """Register CLI flags for the ``bot`` subcommand."""
    parser.add_argument(
        "--service-name",
        default=DEFAULT_SERVICE_NAME,
        help=f"Target systemd service name to inspect/restart (default: {DEFAULT_SERVICE_NAME})",
    )
    parser.add_argument(
        "--systemd-mode",
        default="user",
        choices=SUPPORTED_SYSTEMD_MODES,
        help="systemd scope for systemctl/journalctl calls (default: user)",
    )
    parser.add_argument(
        "--timeframe",
        default="1h",
        choices=SUPPORTED_TIMEFRAMES,
        help="Default candle timeframe for /radar, /chart, and /scan-now (default: 1h)",
    )
    parser.add_argument(
        "--regime-symbol",
        default=None,
        help="Default market regime ticker (or fallback in auto mode) for Tier 1 HMM (default: SPY)",
    )
    parser.add_argument(
        "--regime-mode",
        default=None,
        choices=SUPPORTED_REGIME_MODES,
        help="Tier 1 regime mapping mode: 'auto' (sector ETF per symbol) or 'fixed' (default: REGIME_MODE from .env, 'auto')",
    )
    parser.add_argument(
        "--format",
        default="parquet",
        choices=SUPPORTED_FORMATS,
        help="Local OHLCV cache file format (default: parquet)",
    )
    parser.add_argument(
        "--window-type",
        default="expanding",
        choices=SUPPORTED_WINDOW_TYPES,
        help="Default HMM training window mode (default: expanding)",
    )
    parser.add_argument(
        "--rolling-window",
        type=int,
        default=504,
        help="Default lookback bars when --window-type rolling (default: 504)",
    )
    parser.add_argument(
        "--min-train-bars",
        type=int,
        default=252,
        help="Default minimum bars before first HMM fit (default: 252)",
    )
    parser.add_argument(
        "--retrain-interval",
        type=int,
        default=21,
        help="Default bars between causal HMM refits (default: 21)",
    )
    parser.add_argument(
        "--kalman-q",
        type=float,
        default=1e-4,
        help="Default Kalman process variance Q (default: 1e-4)",
    )
    parser.add_argument(
        "--kalman-r",
        type=float,
        default=1e-3,
        help="Default Kalman measurement variance R (default: 1e-3)",
    )
    parser.add_argument(
        "--kalman-window",
        type=int,
        default=20,
        help="Default rolling window for causal Kalman Z-score (default: 20)",
    )
    parser.add_argument(
        "--entry-z",
        type=float,
        default=-1.5,
        help="Default Kalman Z-score long entry threshold (default: -1.5)",
    )
    parser.add_argument(
        "--exit-z",
        type=float,
        default=1.0,
        help="Default Kalman Z-score exit threshold (default: 1.0)",
    )
    parser.add_argument(
        "--cooldown-hours",
        type=float,
        default=4.0,
        help="Cooldown window in hours shown by /status and /cooldowns (default: 4.0)",
    )
    parser.add_argument(
        "--data-dir",
        default=str(DEFAULT_DATA_DIR),
        help="Cached OHLCV directory",
    )
    parser.add_argument(
        "--log-dir",
        default=str(DEFAULT_LOG_DIR),
        help="Scanner logs directory",
    )
    parser.add_argument(
        "--log-level",
        default="INFO",
        choices=("DEBUG", "INFO", "WARNING", "ERROR"),
        help="Console logging severity (default: INFO)",
    )
    parser.add_argument(
        "--preflight",
        action="store_true",
        help="Validate bot environment variables and exit without connecting to Discord",
    )
    parser.add_argument(
        "--lang",
        default=None,
        choices=SUPPORTED_LANGUAGE_MODES,
        help="Discord message language mode override ('auto', 'en', or 'vi'; default: data/state/language.json / RADAR_LANG)",
    )
    return parser


def build_parser() -> argparse.ArgumentParser:
    """Build standalone parser for ``radar.bot.cli``."""
    parser = argparse.ArgumentParser(
        description="Discord Gateway Bot (2-way Slash Commands) for schwab-radar."
    )
    return configure_parser(parser)


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments for the ``schwab-radar`` Discord Gateway Bot."""
    return build_parser().parse_args(argv)


async def _run_bot_async(bot: SchwabRadarBot) -> None:
    """Run ``SchwabRadarBot`` with clean SIGINT/SIGTERM shutdown."""
    loop = asyncio.get_running_loop()
    stop_event = asyncio.Event()

    for sig in (signal.SIGINT, signal.SIGTERM):
        try:
            loop.add_signal_handler(sig, stop_event.set)
        except NotImplementedError:  # pragma: no cover - non-POSIX fallback
            pass

    async with bot:
        bot_task = asyncio.create_task(bot.start(bot.config.bot_token, reconnect=True))
        stop_task = asyncio.create_task(stop_event.wait())
        done, pending = await asyncio.wait(
            {bot_task, stop_task},
            return_when=asyncio.FIRST_COMPLETED,
        )
        if stop_task in done and not bot_task.done():
            logger.info(
                "Shutdown signal received; closing Discord Gateway connection..."
            )
            await bot.close()
        for task in pending:
            task.cancel()
            try:
                await task
            except asyncio.CancelledError:
                pass
        if bot_task in done:
            await bot_task


def run_from_args(args: argparse.Namespace) -> int:
    """Initialize config, logging, and start the Discord Gateway Bot."""
    load_dotenv()
    initial_secrets = _collect_env_secrets()
    configure_bot_logging(log_level=args.log_level, extra_secrets=initial_secrets)

    try:
        migrate_legacy_data_layout(args.data_dir, dry_run=False)
        explicit_regime_symbol = args.regime_symbol
        resolved_regime_symbol = explicit_regime_symbol or "SPY"
        resolved_regime_mode = (
            args.regime_mode
            if args.regime_mode is not None
            else ("fixed" if explicit_regime_symbol is not None else None)
        )
        config = load_bot_config_from_env(
            service_name=args.service_name,
            systemd_mode=args.systemd_mode,
            timeframe=args.timeframe,
            regime_symbol=resolved_regime_symbol,
            regime_mode=resolved_regime_mode,
            file_format=args.format,
            data_dir=args.data_dir,
            log_dir=args.log_dir,
            cooldown_hours=args.cooldown_hours,
            hmm_window_type=args.window_type,
            hmm_rolling_window=args.rolling_window,
            hmm_min_train_bars=args.min_train_bars,
            hmm_retrain_interval=args.retrain_interval,
            kalman_process_var=args.kalman_q,
            kalman_measurement_var=args.kalman_r,
            kalman_zscore_window=args.kalman_window,
            entry_zscore=args.entry_z,
            exit_zscore=args.exit_z,
            language_mode=args.lang,
        )
    except (ConfigurationError, ValueError) as exc:
        logger.error("Bot startup configuration error: %s", exc)
        raise SystemExit(1) from exc

    all_secrets = _collect_env_secrets((config.bot_token,))
    configure_bot_logging(log_level=args.log_level, extra_secrets=all_secrets)

    if args.preflight:
        ok = run_preflight_checks(config)
        raise SystemExit(0 if ok else 1)

    bot = SchwabRadarBot(config=config, secrets=all_secrets)
    try:
        asyncio.run(_run_bot_async(bot))
    except KeyboardInterrupt:
        pass
    return 0


def main(argv: Sequence[str] | None = None) -> None:
    """Run ``bot`` CLI entrypoint."""
    args = parse_args(argv)
    run_from_args(args)
