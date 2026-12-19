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
    RegimeMapStore,
    load_default_watchlist,
    load_regime_mode_from_env,
    normalize_symbols,
    parse_watchlist,
)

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
) -> BacktestConfig:
    """Construct a ``BacktestConfig`` for a single target symbol from parsed CLI args."""
    resolved_regime = _resolve_backtest_regime_symbol(
        args.regime_symbol, symbol, regime_store=regime_store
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
        entry_zscore=args.entry_z,
        exit_zscore=args.exit_z,
        slippage_rate=args.slippage_bps / 10_000.0,
        exit_on_crash_regime=args.exit_on_crash,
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
        "--timeframe", default="1d", choices=("1d", "1h"), help="Bar timeframe"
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
        "--entry-z",
        type=float,
        default=-1.5,
        help="Kalman Z-score long entry threshold",
    )
    parser.add_argument(
        "--exit-z", type=float, default=1.0, help="Kalman Z-score exit threshold"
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
    target_symbols = resolve_target_symbols(symbol=args.symbol, symbols=args.symbols)
    multi_symbol = len(target_symbols) > 1
    regime_store = RegimeMapStore(state_path=Path(args.data_dir) / "regime_map.json")

    results: list[ABComparisonResult] = []
    failed_symbols: list[tuple[str, Exception]] = []

    for sym in target_symbols:
        config = _build_backtest_config(args, sym, regime_store=regime_store)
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
