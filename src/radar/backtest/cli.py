"""CLI parser and runner for the 2-tier causal A/B backtest engine."""

from __future__ import annotations

import argparse
import logging
from pathlib import Path
from typing import Sequence

from radar.backtest.engine import run_ab_comparison
from radar.backtest.models import ABComparisonResult, BacktestConfig
from radar.backtest.plotting import plot_backtest_results
from radar.backtest.reporting import format_ab_report, format_watchlist_summary
from radar.data import (
    DEFAULT_DATA_DIR,
    SUPPORTED_TIMEFRAMES,
    DataPaths,
    KalmanParamSet,
    RegimeMapStore,
    SymbolParamsStore,
    load_default_watchlist,
    load_regime_mode_from_env,
    migrate_legacy_data_layout,
    normalize_symbols,
    parse_watchlist,
)
from radar.quant import BullExitConfig, CrashGuardConfig

logger = logging.getLogger(__name__)


def resolve_target_symbols(
    symbol: str | None = None,
    symbols: Sequence[str] | None = None,
    env_path: str | Path | None = None,
) -> tuple[str, ...]:
    """Resolve backtest target symbols from CLI options or ``DEFAULT_WATCHLIST``."""
    if symbol is not None and symbols is not None:
        raise ValueError("Specify either 'symbol' or 'symbols', not both.")

    if symbol is not None:
        normalized = normalize_symbols([symbol])
        if not normalized:
            raise ValueError("Target --symbol cannot be empty.")
        return normalized

    if symbols is not None:
        normalized = parse_watchlist(" ".join(symbols), fallback=())
        if not normalized:
            raise ValueError("Target --symbols cannot be empty.")
        return normalized

    return load_default_watchlist(env_path=env_path)


def _resolve_plot_output_path(
    output_arg: str | None,
    symbol: str,
    timeframe: str,
    multi_symbol: bool,
) -> str | Path | None:
    """Resolve per-symbol PNG output path without overwriting in multi-symbol runs."""
    if output_arg is None or not multi_symbol:
        return output_arg

    path = Path(output_arg)
    if path.is_dir() or output_arg.endswith(("/", "\\")):
        return path / f"backtest_{symbol}_{timeframe}.png"

    suffix = path.suffix or ".png"
    return path.with_name(f"{path.stem}_{symbol}{suffix}")


def _resolve_backtest_regime_symbol(
    raw_regime: str | None,
    symbol: str,
    *,
    regime_store: RegimeMapStore | None = None,
    default_regime: str = "SPY",
) -> str:
    """Resolve effective regime symbol for ``symbol`` (supports ``auto`` sector mapping)."""
    clean_raw = (raw_regime or "").strip()
    if not clean_raw:
        mode = load_regime_mode_from_env()
        if mode != "auto":
            return default_regime
    elif clean_raw.lower() != "auto":
        return clean_raw.upper()

    if regime_store is None:
        return default_regime
    return regime_store.resolve(
        symbol,
        default_regime=default_regime,
        regime_mode="auto",
        auto_discover=True,
    ).regime_symbol


def _build_backtest_config(
    args: argparse.Namespace,
    symbol: str,
    *,
    regime_store: RegimeMapStore | None = None,
    params_store: SymbolParamsStore | None = None,
) -> BacktestConfig:
    """Construct a ``BacktestConfig`` for a single target symbol from parsed CLI args."""
    resolved_regime = _resolve_backtest_regime_symbol(
        args.regime_symbol, symbol, regime_store=regime_store
    )
    kalman_q = getattr(args, "kalman_q", None)
    kalman_r = getattr(args, "kalman_r", None)
    kalman_window = getattr(args, "kalman_window", None)
    entry_z = getattr(args, "entry_z", None)
    exit_z = getattr(args, "exit_z", None)
    no_saved_params = bool(getattr(args, "no_saved_params", False))

    default_kalman = KalmanParamSet()
    overrides = {
        "kalman_process_var": kalman_q,
        "kalman_measurement_var": kalman_r,
        "kalman_zscore_window": kalman_window,
        "entry_zscore": entry_z,
        "exit_zscore": exit_z,
    }
    if params_store is not None and not no_saved_params:
        resolved_k = params_store.resolve(
            symbol,
            args.timeframe,
            default_kalman,
            overrides=overrides,
            use_stored=True,
        ).params
    else:
        resolved_k = KalmanParamSet(
            kalman_process_var=float(kalman_q) if kalman_q is not None else default_kalman.kalman_process_var,
            kalman_measurement_var=float(kalman_r) if kalman_r is not None else default_kalman.kalman_measurement_var,
            kalman_zscore_window=int(kalman_window) if kalman_window is not None else default_kalman.kalman_zscore_window,
            entry_zscore=float(entry_z) if entry_z is not None else default_kalman.entry_zscore,
            exit_zscore=float(exit_z) if exit_z is not None else default_kalman.exit_zscore,
        )

    no_crash_guard = bool(getattr(args, "no_crash_guard", False))
    crash_prob = getattr(args, "crash_prob_threshold", 0.40)
    min_entry_z = getattr(args, "min_entry_z", -3.5)
    stop_loss_atr = getattr(args, "stop_loss_atr", 3.0)
    shock_cooldown = getattr(args, "shock_cooldown_bars", 3)
    crash_guard_cfg = CrashGuardConfig(
        enabled=not no_crash_guard,
        hmm_crash_prob_threshold=float(crash_prob),
        min_entry_zscore=(float(min_entry_z) if min_entry_z is not None else None),
        stop_loss_atr_mult=(float(stop_loss_atr) if stop_loss_atr is not None and stop_loss_atr > 0 else None),
        shock_cooldown_bars=int(shock_cooldown),
    )
    no_bull_exit = bool(getattr(args, "no_bull_exit", False))
    bull_exit_boost = float(getattr(args, "bull_exit_boost", 0.75))
    bull_exit_cfg = BullExitConfig(
        enabled=not no_bull_exit,
        exit_z_boost=bull_exit_boost,
    )

    return BacktestConfig(
        target_symbol=symbol,
        regime_symbol=resolved_regime,
        timeframe=args.timeframe,
        data_dir=args.data_dir,
        file_format=args.format,
        hmm_min_train_bars=args.min_train_bars,
        hmm_retrain_interval=args.retrain_interval,
        hmm_window_type=args.window_type,
        hmm_rolling_window=args.rolling_window,
        kalman_process_var=resolved_k.kalman_process_var,
        kalman_measurement_var=resolved_k.kalman_measurement_var,
        kalman_zscore_window=resolved_k.kalman_zscore_window,
        entry_zscore=resolved_k.entry_zscore,
        exit_zscore=resolved_k.exit_zscore,
        slippage_rate=args.slippage_bps / 10_000.0,
        exit_on_crash_regime=args.exit_on_crash,
        crash_guard=crash_guard_cfg,
        bull_exit=bull_exit_cfg,
    )


def configure_parser(parser: argparse.ArgumentParser) -> argparse.ArgumentParser:
    """Register CLI flags for the ``backtest`` subcommand."""
    default_watchlist = " ".join(load_default_watchlist())
    symbol_group = parser.add_mutually_exclusive_group()
    symbol_group.add_argument(
        "--symbol",
        default=None,
        help="Single target symbol to backtest (default: run DEFAULT_WATCHLIST)",
    )
    symbol_group.add_argument(
        "--symbols",
        nargs="+",
        default=None,
        help=f"Target symbols to backtest (default from DEFAULT_WATCHLIST env: {default_watchlist})",
    )
    parser.add_argument(
        "--regime-symbol",
        default=None,
        help="Market regime symbol, or 'auto' for per-symbol sector ETF mapping (default: follows REGIME_MODE, 'auto')",
    )
    parser.add_argument(
        "--timeframe", default="1d", choices=SUPPORTED_TIMEFRAMES, help="Bar timeframe"
    )
    parser.add_argument(
        "--data-dir", default=str(DEFAULT_DATA_DIR), help="Cached data directory"
    )
    parser.add_argument(
        "--format",
        default="parquet",
        choices=("parquet", "csv"),
        help="Cache file format",
    )
    parser.add_argument(
        "--window-type",
        default="expanding",
        choices=("expanding", "rolling"),
        help="HMM fit window mode",
    )
    parser.add_argument(
        "--rolling-window", type=int, default=504, help="HMM rolling window size"
    )
    parser.add_argument(
        "--min-train-bars",
        type=int,
        default=252,
        help="Minimum bars before first HMM fit",
    )
    parser.add_argument(
        "--retrain-interval", type=int, default=21, help="Bars between HMM refits"
    )
    parser.add_argument(
        "--kalman-q",
        type=float,
        default=None,
        help="Override Kalman process variance Q (default: saved profile or 1e-4)",
    )
    parser.add_argument(
        "--kalman-r",
        type=float,
        default=None,
        help="Override Kalman measurement variance R (default: saved profile or 1e-3)",
    )
    parser.add_argument(
        "--kalman-window",
        type=int,
        default=None,
        help="Override Kalman rolling Z-score window (default: saved profile or 20)",
    )
    parser.add_argument(
        "--entry-z",
        type=float,
        default=None,
        help="Override Kalman Z-score long entry threshold (default: saved profile or -1.5)",
    )
    parser.add_argument(
        "--exit-z",
        type=float,
        default=None,
        help="Override Kalman Z-score exit threshold (default: saved profile or 1.0)",
    )
    parser.add_argument(
        "--no-saved-params",
        action="store_true",
        help="Ignore saved per-symbol profiles in data/state/symbol_params.json",
    )
    parser.add_argument(
        "--slippage-bps",
        type=float,
        default=5.0,
        help="One-way slippage in bps (default: 5.0 = 0.05%%)",
    )
    parser.add_argument(
        "--exit-on-crash",
        action="store_true",
        help="Force exit open long in Scenario B if HMM hits State 2",
    )
    parser.add_argument(
        "--no-crash-guard",
        action="store_true",
        help="Disable Layer 1 Crash Guard (soft prob_crash, shock cooldown, Z floor, ATR stop) in Scenario B",
    )
    parser.add_argument(
        "--crash-prob-threshold",
        type=float,
        default=0.40,
        help="Soft HMM prob_crash threshold to block BUY in Scenario B (default: 0.40)",
    )
    parser.add_argument(
        "--min-entry-z",
        type=float,
        default=-3.5,
        help="Falling-knife Z-score floor below which BUY is blocked (default: -3.5)",
    )
    parser.add_argument(
        "--stop-loss-atr",
        type=float,
        default=3.0,
        help="Causal ATR trailing stop multiplier; 0 disables (default: 3.0)",
    )
    parser.add_argument(
        "--shock-cooldown-bars",
        type=int,
        default=3,
        help="Bars to block BUY after a stock or market shock (default: 3)",
    )
    parser.add_argument(
        "--no-bull-exit",
        action="store_true",
        help="Disable Bull-Regime Dynamic Exit Z-score expansion & Profit-Ride lock in Scenario B",
    )
    parser.add_argument(
        "--bull-exit-boost",
        type=float,
        default=0.75,
        help="Exit Z-score boost added during confirmed Bull Regime in Scenario B (default: 0.75)",
    )
    parser.add_argument(
        "--output",
        default=None,
        help="Optional custom output PNG path (or directory in multi-symbol runs)",
    )
    parser.add_argument("--show", action="store_true", help="Display plot interactively")
    return parser


def build_parser() -> argparse.ArgumentParser:
    """Build standalone parser for ``radar.backtest.cli``."""
    parser = argparse.ArgumentParser(
        description="Two-tier causal backtest engine (SPY HMM Regime Filter + Kalman Filter)."
    )
    return configure_parser(parser)


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments for running the 2-tier causal backtest."""
    return build_parser().parse_args(argv)


def run_from_args(args: argparse.Namespace) -> int:
    """Run A/B backtest comparison and export visualization."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s - %(message)s",
    )
    migrate_legacy_data_layout(args.data_dir, dry_run=False)
    data_paths = DataPaths.from_root(args.data_dir)
    target_symbols = resolve_target_symbols(symbol=args.symbol, symbols=args.symbols)
    multi_symbol = len(target_symbols) > 1
    regime_store = RegimeMapStore(state_path=data_paths.regime_map)
    params_store = SymbolParamsStore(state_path=data_paths.symbol_params)

    results: list[ABComparisonResult] = []
    failed_symbols: list[tuple[str, Exception]] = []

    for sym in target_symbols:
        config = _build_backtest_config(
            args, sym, regime_store=regime_store, params_store=params_store
        )
        try:
            result = run_ab_comparison(config)
        except (FileNotFoundError, ValueError) as exc:
            if not multi_symbol:
                raise
            logger.error("Backtest failed for %s [%s]: %s", sym, config.timeframe, exc)
            failed_symbols.append((sym, exc))
            continue

        results.append(result)
        print(format_ab_report(result))
        out_path = _resolve_plot_output_path(
            args.output,
            symbol=sym,
            timeframe=config.timeframe,
            multi_symbol=multi_symbol,
        )
        plot_path = plot_backtest_results(result, output_path=out_path, show=args.show)
        print(f"\nSaved backtest chart -> {plot_path}")

    if multi_symbol and results:
        print(format_watchlist_summary(results))

    if failed_symbols:
        failed_list = ", ".join(sym for sym, _ in failed_symbols)
        raise SystemExit(f"Backtest failed for symbol(s): {failed_list}")
    return 0


def main(argv: Sequence[str] | None = None) -> None:
    """Run ``backtest`` CLI entrypoint."""
    args = parse_args(argv)
    run_from_args(args)
