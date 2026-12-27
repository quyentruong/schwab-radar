"""CLI parser and runner for per-symbol causal Kalman auto-tuning."""

from __future__ import annotations

import argparse
import logging
from pathlib import Path
from typing import Sequence

from radar.backtest.cli import resolve_target_symbols
from radar.backtest.optimizer import (
    SUPPORTED_OBJECTIVES,
    AutoTuneConfig,
    format_tune_report,
    format_tune_summary,
    tune_watchlist_params,
)
from radar.data import (
    DEFAULT_DATA_DIR,
    SUPPORTED_TIMEFRAMES,
    DataPaths,
    RegimeMapStore,
    SymbolParamsStore,
    WatchlistStore,
    load_default_watchlist,
    migrate_legacy_data_layout,
)
from radar.quant import BullExitConfig

logger = logging.getLogger(__name__)


def configure_parser(parser: argparse.ArgumentParser) -> argparse.ArgumentParser:
    """Register CLI flags for the ``tune`` subcommand."""
    default_watchlist = " ".join(load_default_watchlist())
    symbol_group = parser.add_mutually_exclusive_group()
    symbol_group.add_argument(
        "--symbol",
        default=None,
        help="Single symbol to tune (default: active watchlist)",
    )
    symbol_group.add_argument(
        "--symbols",
        nargs="+",
        default=None,
        help=f"Target symbols to tune (default: watchlist.json overlay over {default_watchlist})",
    )
    parser.add_argument(
        "--timeframe",
        default="1h",
        choices=SUPPORTED_TIMEFRAMES,
        help="Bar timeframe to optimize (default: 1h)",
    )
    parser.add_argument(
        "--regime-symbol",
        default=None,
        help="Market regime symbol or 'auto' for per-symbol sector ETF mapping (default: auto)",
    )
    parser.add_argument(
        "--objective",
        default="sharpe_dd",
        choices=SUPPORTED_OBJECTIVES,
        help="Optimization objective (default: sharpe_dd)",
    )
    parser.add_argument(
        "--train-ratio",
        type=float,
        default=0.70,
        help="Fraction of OOS bars used for Train selection; remainder is Holdout Val (default: 0.70)",
    )
    parser.add_argument(
        "--min-train-bars",
        type=int,
        default=120,
        help="Minimum bars in Train selection window (default: 120)",
    )
    parser.add_argument(
        "--min-val-bars",
        type=int,
        default=60,
        help="Minimum bars in Holdout Validation window (default: 60)",
    )
    parser.add_argument(
        "--min-train-trades",
        type=int,
        default=4,
        help="Minimum round-trip trades in Train window (default: 4)",
    )
    parser.add_argument(
        "--min-val-trades",
        type=int,
        default=2,
        help="Minimum round-trip trades in Holdout Validation window (default: 2)",
    )
    parser.add_argument(
        "--min-improvement",
        type=float,
        default=0.10,
        help="Minimum Validation score improvement over Baseline Default to accept (default: 0.10)",
    )
    parser.add_argument(
        "--max-val-dd",
        type=float,
        default=25.0,
        help="Maximum allowed absolute drawdown %% on Holdout Validation (default: 25.0)",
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
        help="Force exit open long during tuning if HMM enters State 2",
    )
    parser.add_argument(
        "--no-bull-exit",
        action="store_true",
        help="Disable Bull-Regime Dynamic Exit Z-score expansion during auto-tuning",
    )
    parser.add_argument(
        "--bull-exit-boost",
        type=float,
        default=0.75,
        help="Exit Z-score boost added during confirmed Bull Regime (default: 0.75)",
    )
    parser.add_argument(
        "--data-dir",
        default=str(DEFAULT_DATA_DIR),
        help="Cached OHLCV and state JSON directory (default: data)",
    )
    parser.add_argument(
        "--format",
        default="parquet",
        choices=("parquet", "csv"),
        help="Cache file format (default: parquet)",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Overwrite manually pinned ('manual') profiles during batch tune runs",
    )
    action_group = parser.add_mutually_exclusive_group()
    action_group.add_argument(
        "--apply",
        action="store_true",
        help="Persist tune outcomes to data/state/symbol_params.json (default when not --dry-run)",
    )
    action_group.add_argument(
        "--dry-run",
        action="store_true",
        help="Preview auto-tune results without modifying data/state/symbol_params.json",
    )
    action_group.add_argument(
        "--list",
        action="store_true",
        help="Display all saved profiles currently stored in data/state/symbol_params.json",
    )
    action_group.add_argument(
        "--reset",
        action="store_true",
        help="Delete saved profile(s) for --symbol/--symbols (or all for --timeframe)",
    )
    return parser


def _print_saved_profiles(store: SymbolParamsStore, timeframe: str | None = None) -> None:
    profiles = store.list_profiles(timeframe=timeframe)
    if not profiles:
        print(f"No saved symbol parameter profiles in {store.state_path}.")
        return
    header = (
        f"{'Symbol':<8} {'TF':<4} {'Source':<17} {'Active':<7} "
        f"{'Q':>8} {'R':>8} {'W':>3} {'Entry':>6} {'Exit':>5} {'Updated':<20}"
    )
    sep = "-" * len(header)
    print(f"Saved profiles ({store.state_path}):")
    print(sep)
    print(header)
    print(sep)
    for (_, _), prof in sorted(profiles.items()):
        p = prof.params
        print(
            f"{prof.symbol:<8} {prof.timeframe:<4} {prof.source:<17} "
            f"{('yes' if prof.is_active else 'no'):<7} "
            f"{p.kalman_process_var:>8.1e} {p.kalman_measurement_var:>8.1e} "
            f"{p.kalman_zscore_window:>3d} {p.entry_zscore:>+6.2f} {p.exit_zscore:>+5.2f} "
            f"{prof.updated_at_utc[:19]:<20}"
        )
    print(sep)


def run_from_args(args: argparse.Namespace) -> int:
    """Execute ``tune`` CLI workflow."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s - %(message)s",
    )
    data_dir = Path(args.data_dir)
    migrate_legacy_data_layout(data_dir, dry_run=False)
    data_paths = DataPaths.from_root(data_dir)
    params_store = SymbolParamsStore(state_path=data_paths.symbol_params)

    if args.list:
        _print_saved_profiles(params_store, timeframe=args.timeframe)
        return 0

    if args.reset:
        if args.symbol is not None or args.symbols is not None:
            targets = resolve_target_symbols(symbol=args.symbol, symbols=args.symbols)
            removed = sum(
                params_store.delete_profile(sym, timeframe=args.timeframe)
                for sym in targets
            )
            print(
                f"Removed {removed} saved profile(s) for {', '.join(targets)} [{args.timeframe}]."
            )
        else:
            removed = params_store.clear_all(timeframe=args.timeframe)
            print(f"Removed {removed} saved profile(s) for timeframe [{args.timeframe}].")
        return 0

    if args.symbol is not None or args.symbols is not None:
        target_symbols = resolve_target_symbols(symbol=args.symbol, symbols=args.symbols)
    else:
        wl_store = WatchlistStore(
            state_path=data_paths.watchlist,
            base_watchlist=load_default_watchlist(),
        )
        target_symbols = wl_store.load()

    apply_changes = not bool(args.dry_run)
    bull_cfg = BullExitConfig(
        enabled=not bool(getattr(args, "no_bull_exit", False)),
        exit_z_boost=float(getattr(args, "bull_exit_boost", 0.75)),
    )
    cfg = AutoTuneConfig(
        timeframe=args.timeframe,
        data_dir=data_dir,
        file_format=args.format,
        objective=args.objective,
        train_ratio=args.train_ratio,
        min_train_bars=args.min_train_bars,
        min_val_bars=args.min_val_bars,
        min_train_trades=args.min_train_trades,
        min_val_trades=args.min_val_trades,
        min_val_improvement=args.min_improvement,
        max_val_drawdown_pct=args.max_val_dd,
        slippage_rate=args.slippage_bps / 10_000.0,
        exit_on_crash_regime=args.exit_on_crash,
        bull_exit=bull_cfg,
    )
    regime_store = RegimeMapStore(state_path=data_paths.regime_map)
    results, failed = tune_watchlist_params(
        target_symbols,
        config=cfg,
        regime_store=regime_store,
        regime_override=args.regime_symbol,
        params_store=params_store,
        apply=apply_changes,
        preserve_manual=(not bool(args.force) and len(target_symbols) > 1),
        updated_by="cli:tune",
    )

    for res in results:
        print(format_tune_report(res))
    if len(results) > 1:
        print(format_tune_summary(results))

    if apply_changes and results:
        accepted_cnt = sum(1 for r in results if r.accepted)
        print(
            f"\nSaved {len(results)} profile(s) ({accepted_cnt} accepted, "
            f"{len(results) - accepted_cnt} fallback default) -> {params_store.state_path}"
        )
    elif args.dry_run:
        print("\n[DRY-RUN] No profiles were written to disk.")

    if failed:
        for sym, reason in failed:
            logger.error("Failed tuning %s [%s]: %s", sym, args.timeframe, reason)
        if not results:
            raise SystemExit(1)
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Auto-tune per-symbol Tier 2 Kalman parameters with OOS Validation Gate."
    )
    return configure_parser(parser)


def main(argv: Sequence[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    run_from_args(args)
