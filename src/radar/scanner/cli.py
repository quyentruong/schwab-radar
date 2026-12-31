"""CLI parser and runner for the live signal scanner & optional paper trader."""

from __future__ import annotations

import argparse
import logging
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence

from dotenv import load_dotenv

from radar.data import (
    DEFAULT_DATA_DIR,
    SUPPORTED_PROVIDERS,
    SUPPORTED_REGIME_MODES,
    AuthenticationError,
    ConfigurationError,
    DataPaths,
    MarketDataStore,
    MarketStressConfig,
    NetworkConnectionError,
    _parse_env_bool,
    create_data_loader,
    load_alpaca_config_from_env,
    load_default_watchlist,
    load_regime_mode_from_env,
    migrate_legacy_data_layout,
    normalize_symbols,
    resolve_data_provider,
)
from radar.execution import (
    DEFAULT_FIXED_ORDER_NOTIONAL,
    DEFAULT_MAX_OPEN_POSITIONS,
    SUPPORTED_CRASH_EXIT_POLICIES,
    AlpacaPaperTrader,
    PaperTradingConfig,
)
from radar.i18n import (
    DEFAULT_LANGUAGE,
    SUPPORTED_LANGUAGE_MODES,
    LanguageStore,
    load_language_mode_from_env,
    resolve_effective_language,
    t,
)
from radar.quant import BullExitConfig, CrashGuardConfig
from radar.scanner.engine import SignalScanner
from radar.scanner.models import (
    DEFAULT_MAX_BAR_LAG_SECONDS,
    DEFAULT_TOKEN_WARN_HOURS,
    DISCORD_COLOR_ALERT_RED,
    SUPPORTED_SCANNER_TIMEFRAMES,
    ScannerConfig,
    load_discord_webhook_url,
)
from radar.scanner.notifier import DiscordNotifier
from radar.scanner.preflight import (
    _acquire_instance_lock,
    _collect_env_secrets,
    run_preflight_checks,
)
from radar.telemetry import (
    DEFAULT_AUDIT_LOG_NAME,
    DEFAULT_LOG_DIR,
    close_scanner_logging_handlers,
    configure_scanner_logging,
    redact_secrets,
)

logger = logging.getLogger(__name__)


def configure_parser(parser: argparse.ArgumentParser) -> argparse.ArgumentParser:
    """Register CLI flags for the ``scan`` subcommand."""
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
        default=None,
        help=(
            "Watchlist ticker symbols override "
            f"(default: data/state/watchlist.json overlay over DEFAULT_WATCHLIST: {' '.join(default_watchlist)})"
        ),
    )
    parser.add_argument(
        "--regime-symbol",
        default=None,
        help="Market regime ticker (or fallback in auto mode) for Tier 1 HMM (default: SPY)",
    )
    parser.add_argument(
        "--regime-mode",
        default=None,
        choices=SUPPORTED_REGIME_MODES,
        help="Tier 1 regime mapping mode: 'auto' (sector ETF per symbol) or 'fixed' (single regime symbol); default: REGIME_MODE from .env ('auto')",
    )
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
        default=None,
        help="Kalman process variance Q override (default: saved profile or 1e-4)",
    )
    parser.add_argument(
        "--kalman-r",
        type=float,
        default=None,
        help="Kalman measurement variance R override (default: saved profile or 1e-3)",
    )
    parser.add_argument(
        "--kalman-window",
        type=int,
        default=None,
        help="Rolling window for causal Kalman Z-score override (default: saved profile or 20)",
    )
    parser.add_argument(
        "--entry-z",
        type=float,
        default=None,
        help="Kalman Z-score BUY alert/order threshold override (default: saved profile or -1.5)",
    )
    parser.add_argument(
        "--exit-z",
        type=float,
        default=None,
        help="Kalman Z-score EXIT alert/order threshold override (default: saved profile or 1.0)",
    )
    params_group = parser.add_mutually_exclusive_group()
    params_group.add_argument(
        "--no-symbol-params",
        action="store_true",
        help="Disable hot-reloading per-symbol tuned parameters from data/state/symbol_params.json",
    )
    params_group.add_argument(
        "--symbol-params",
        action="store_true",
        help="Keep loading data/state/symbol_params.json even when baseline Kalman flags are supplied",
    )
    parser.add_argument(
        "--alert-on-exit",
        action="store_true",
        help="Also send Discord alerts when Z-score >= --exit-z",
    )
    parser.add_argument(
        "--no-crash-guard",
        action="store_true",
        help="Disable Layer 1 causal Crash Guard (soft prob_crash, shock cooldown, Z floor)",
    )
    parser.add_argument(
        "--no-earnings-blackout",
        action="store_true",
        help="Disable Layer 2a per-symbol Earnings Blackout calendar check",
    )
    parser.add_argument(
        "--no-news-guard",
        action="store_true",
        help="Disable Layer 2b live Bad-News Radar (Alpaca News / Yahoo RSS)",
    )
    parser.add_argument(
        "--no-crash-exit-alerts",
        action="store_true",
        help="Disable emergency EXIT alerts on HMM crash, shock, or confirmed critical bad news",
    )
    parser.add_argument(
        "--crash-prob-threshold",
        type=float,
        default=0.40,
        help="Soft HMM prob_crash threshold to block BUY (default: 0.40)",
    )
    parser.add_argument(
        "--min-entry-z",
        type=float,
        default=-3.5,
        help="Falling-knife Z-score floor below which BUY is blocked (default: -3.5)",
    )
    parser.add_argument(
        "--news-lookback-hours",
        type=float,
        default=12.0,
        help="Lookback hours for live bad-news scanning (default: 12.0)",
    )
    parser.add_argument(
        "--no-macro-shield",
        action="store_true",
        help="Disable Layer 2c US Macro Event Calendar & Manual Rumor Shield",
    )
    parser.add_argument(
        "--no-market-stress",
        action="store_true",
        help="Disable Layer 2d VIX & TLT/SPY hawkish Market Stress sensor",
    )
    parser.add_argument(
        "--vix-threshold",
        type=float,
        default=MarketStressConfig.vix_high_threshold,
        help=(
            "Absolute VIX level threshold triggering Market Stress "
            f"(default: {MarketStressConfig.vix_high_threshold})"
        ),
    )
    parser.add_argument(
        "--vix-jump-pct",
        type=float,
        default=MarketStressConfig.vix_daily_jump_pct,
        help=(
            "Daily VIX %% jump triggering Market Stress "
            f"(default: {MarketStressConfig.vix_daily_jump_pct})"
        ),
    )
    parser.add_argument(
        "--macro-shield-path",
        default=None,
        help="Optional override path for macro_shield.json (default: data/state/macro_shield.json)",
    )
    parser.add_argument(
        "--no-bull-exit",
        action="store_true",
        help="Disable Bull-Regime Dynamic Exit Z-score expansion & Profit-Ride lock for owned stocks",
    )
    parser.add_argument(
        "--bull-exit-boost",
        type=float,
        default=0.75,
        help="Exit Z-score boost added for owned stocks during confirmed Bull Regime with clean news (default: 0.75)",
    )
    parser.add_argument(
        "--held-symbols",
        nargs="+",
        default=None,
        help="Optional manually held ticker symbols to monitor for EXIT & Bull Profit-Ride (merged with data/state/holdings.json)",
    )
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
        help=(
            f"Max closed-bar lag seconds before blocking stale signals/trades; 0 disables "
            f"(default: {DEFAULT_MAX_BAR_LAG_SECONDS:.0f})"
        ),
    )
    parser.add_argument(
        "--token-warn-hours",
        type=float,
        default=DEFAULT_TOKEN_WARN_HOURS,
        help=(
            f"Warn in Schwab Heartbeat when refresh token TTL < hours "
            f"(default: {DEFAULT_TOKEN_WARN_HOURS:.0f})"
        ),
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
    parser.add_argument(
        "--lang",
        default=None,
        choices=SUPPORTED_LANGUAGE_MODES,
        help="Discord message language mode override ('auto', 'en', or 'vi'; default: data/state/language.json / RADAR_LANG)",
    )
    return parser


def build_parser() -> argparse.ArgumentParser:
    """Build standalone parser for ``radar.scanner.cli``."""
    parser = argparse.ArgumentParser(
        description="Live market scanner & Alpaca Paper auto-trader (Tier 1 SPY HMM + Tier 2 Kalman -> Discord)."
    )
    return configure_parser(parser)


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """Parse CLI options for the live signal scanner."""
    return build_parser().parse_args(argv)


def run_from_args(args: argparse.Namespace) -> int:
    """Initialize data provider, Discord notifier, optional paper trader, and run scanner."""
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
    migrate_legacy_data_layout(data_dir, dry_run=False)
    data_paths = DataPaths.from_root(data_dir)
    store = MarketDataStore(data_dir=data_dir, file_format=args.format)
    webhook_url = ""
    provider = "schwab"
    loader: Any = None
    paper_trader: AlpacaPaperTrader | None = None
    startup_lang_mode: str = "auto"
    startup_lang: str = DEFAULT_LANGUAGE

    try:
        startup_lang_mode = (
            args.lang
            if args.lang is not None
            else LanguageStore(
                state_path=data_paths.language,
                base_mode=load_language_mode_from_env(),
            ).get_mode()
        )
        startup_lang = resolve_effective_language(startup_lang_mode)
        webhook_url = load_discord_webhook_url(
            required=not (args.dry_run or args.preflight)
        )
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
                fixed_notional=(
                    None if args.position_pct is not None else args.order_notional
                ),
                position_pct=args.position_pct,
                max_open_positions=args.max_open_positions,
                min_cash_reserve_pct=args.min_cash_reserve_pct,
                crash_exit_policy=crash_policy,
                dry_run=args.dry_run,
            )
            paper_trader = AlpacaPaperTrader(
                alpaca_config=alpaca_cfg, trading_config=trading_cfg
            )
    except (
        ConfigurationError,
        AuthenticationError,
        NetworkConnectionError,
        ValueError,
    ) as exc:
        logger.error("Startup failed: %s", exc)
        if webhook_url and not args.dry_run and not args.preflight:
            with DiscordNotifier(
                webhook_url=webhook_url, dry_run=False, language=startup_lang
            ) as err_notifier:
                err_notifier.send_embed(
                    {
                        "title": t("scanner.startup.title", lang=startup_lang),
                        "description": t("scanner.startup.description", lang=startup_lang),
                        "color": DISCORD_COLOR_ALERT_RED,
                        "fields": [
                            {
                                "name": t("scanner.hb.field_error", lang=startup_lang),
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
    max_bar_lag = (
        args.max_bar_lag if args.max_bar_lag and args.max_bar_lag > 0 else None
    )
    if args.symbols is not None:
        initial_watchlist = normalize_symbols(args.symbols)
        watchlist_state_path: Path | None = None
    else:
        watchlist_state_path = data_paths.watchlist
        initial_watchlist = load_default_watchlist()

    if args.lang is not None:
        language_mode = args.lang
        language_state_path: Path | None = None
    else:
        language_mode = load_language_mode_from_env()
        language_state_path = data_paths.language

    explicit_regime_symbol = args.regime_symbol
    resolved_regime_symbol = (explicit_regime_symbol or "SPY").strip().upper()
    if args.regime_mode is not None:
        regime_mode = args.regime_mode
    elif explicit_regime_symbol is not None:
        regime_mode = "fixed"
    else:
        regime_mode = load_regime_mode_from_env()
    regime_map_path = data_paths.regime_map if regime_mode == "auto" else None

    kalman_q = 1e-4 if args.kalman_q is None else float(args.kalman_q)
    kalman_r = 1e-3 if args.kalman_r is None else float(args.kalman_r)
    kalman_window = 20 if args.kalman_window is None else int(args.kalman_window)
    entry_z = -1.5 if args.entry_z is None else float(args.entry_z)
    exit_z = 1.0 if args.exit_z is None else float(args.exit_z)
    has_explicit_kalman_override = any(
        val is not None
        for val in (
            args.kalman_q,
            args.kalman_r,
            args.kalman_window,
            args.entry_z,
            args.exit_z,
        )
    )
    if args.no_symbol_params:
        use_symbol_params = False
    elif args.symbol_params:
        use_symbol_params = True
    elif has_explicit_kalman_override:
        use_symbol_params = False
        logger.info(
            "Explicit CLI Kalman override detected; ignoring data/state/symbol_params.json for this run."
        )
    else:
        use_symbol_params = True

    crash_guard_cfg = CrashGuardConfig(
        enabled=not args.no_crash_guard,
        hmm_crash_prob_threshold=float(args.crash_prob_threshold),
        min_entry_zscore=(float(args.min_entry_z) if args.min_entry_z is not None else None),
    )
    bull_exit_cfg = BullExitConfig(
        enabled=not bool(getattr(args, "no_bull_exit", False)),
        exit_z_boost=float(getattr(args, "bull_exit_boost", 0.75)),
    )
    held_cli_symbols = (
        normalize_symbols(args.held_symbols)
        if getattr(args, "held_symbols", None)
        else ()
    )
    earnings_enabled = not args.no_earnings_blackout
    news_enabled = not args.no_news_guard
    macro_enabled = not bool(getattr(args, "no_macro_shield", False))
    stress_enabled = not bool(getattr(args, "no_market_stress", False))
    macro_shield_path = (
        Path(args.macro_shield_path)
        if getattr(args, "macro_shield_path", None)
        else data_paths.macro_shield
    )
    market_stress_cfg = MarketStressConfig(
        enabled=stress_enabled,
        vix_high_threshold=float(
            getattr(args, "vix_threshold", MarketStressConfig.vix_high_threshold)
        ),
        vix_daily_jump_pct=float(
            getattr(args, "vix_jump_pct", MarketStressConfig.vix_daily_jump_pct)
        ),
    )

    config = ScannerConfig(
        watchlist=initial_watchlist,
        watchlist_state_path=watchlist_state_path,
        regime_symbol=resolved_regime_symbol,
        regime_mode=regime_mode,
        regime_map_path=regime_map_path,
        timeframe=args.timeframe,
        data_dir=data_dir,
        file_format=args.format,
        hmm_min_train_bars=args.min_train_bars,
        hmm_retrain_interval=args.retrain_interval,
        hmm_window_type=args.window_type,
        hmm_rolling_window=args.rolling_window,
        kalman_process_var=kalman_q,
        kalman_measurement_var=kalman_r,
        kalman_zscore_window=kalman_window,
        entry_zscore=entry_z,
        exit_zscore=exit_z,
        alert_on_exit=args.alert_on_exit,
        alert_on_crash_exit=not args.no_crash_exit_alerts,
        crash_guard=crash_guard_cfg,
        bull_exit=bull_exit_cfg,
        holdings_state_path=data_paths.holdings,
        held_symbols=held_cli_symbols,
        earnings_blackout_enabled=earnings_enabled,
        earnings_cache_path=(data_paths.earnings_calendar if earnings_enabled else None),
        news_guard_enabled=news_enabled,
        news_lookback_hours=float(args.news_lookback_hours),
        news_cache_path=(data_paths.news_cache if news_enabled else None),
        macro_shield_enabled=macro_enabled,
        macro_shield_state_path=(macro_shield_path if macro_enabled else None),
        market_stress=market_stress_cfg,
        market_stress_cache_path=(
            data_paths.market_stress_cache if stress_enabled else None
        ),
        provider=provider,
        discord_webhook_url=webhook_url,
        cooldown_hours=args.cooldown_hours,
        cooldown_state_path=data_paths.alert_cooldowns,
        settle_delay_seconds=args.settle_seconds,
        dry_run=args.dry_run,
        max_bar_lag_seconds=max_bar_lag,
        token_warn_hours=args.token_warn_hours,
        audit_log_path=audit_log_path,
        audit_monthly_rotation=True,
        audit_retention_months=args.audit_retention_months,
        language_mode=language_mode,
        language_state_path=language_state_path,
        symbol_params_path=(
            data_paths.symbol_params if use_symbol_params else None
        ),
        use_symbol_params=use_symbol_params,
    )

    notifier = DiscordNotifier(
        webhook_url=config.discord_webhook_url,
        dry_run=config.dry_run,
        language=resolve_effective_language(startup_lang_mode),
    )
    scanner = SignalScanner(
        config=config,
        loader=loader,
        notifier=notifier,
        paper_trader=paper_trader,
    )

    try:
        if args.preflight:
            ok = run_preflight_checks(
                config=config, loader=loader, paper_trader=paper_trader
            )
            if not ok:
                raise SystemExit(1)
            return 0

        if args.test_heartbeat:
            report = scanner.run_heartbeat()
            if not report.healthy:
                raise SystemExit(1)
            return 0

        if args.run_once:
            summary = scanner.run_scan_cycle()
            print(
                f"Scan complete | Evaluated: {summary.evaluated_symbols} | "
                f"Triggered: {len(summary.triggered_signals)} | "
                f"Trades: {len(summary.trade_executions)} | "
                f"Cooldown suppressed: {len(summary.suppressed_cooldown)} | "
                f"Errors: {len(summary.errors)}"
            )
            return 0

        lock_path = data_dir / f".scanner_{config.timeframe}.lock"
        with _acquire_instance_lock(lock_path):
            scanner.run_forever()
        return 0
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


def main(argv: Sequence[str] | None = None) -> None:
    """Run ``scan`` CLI entrypoint."""
    args = parse_args(argv)
    run_from_args(args)
