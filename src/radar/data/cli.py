"""CLI entrypoint for downloading OHLCV history and checking real-time quotes."""

from __future__ import annotations

import argparse
import logging
from pathlib import Path
from typing import Sequence

from radar.data.config import (
    DEFAULT_DATA_DIR,
    SUPPORTED_FORMATS,
    SUPPORTED_PROVIDERS,
    SUPPORTED_TIMEFRAMES,
    parse_watchlist,
)
from radar.data.exceptions import DataLoaderError
from radar.data.factory import create_data_loader
from radar.data.holdings import HoldingsStore
from radar.data.paths import DataPaths, migrate_legacy_data_layout
from radar.data.regime_map import RegimeMapStore
from radar.data.store import MarketDataStore
from radar.data.watchlist import WatchlistStore

logger = logging.getLogger(__name__)


def configure_parser(parser: argparse.ArgumentParser) -> argparse.ArgumentParser:
    """Register CLI flags for the ``data`` subcommand."""
    parser.add_argument(
        "--provider",
        choices=SUPPORTED_PROVIDERS,
        default=None,
        help="Market data provider override (default: DATA_PROVIDER in .env)",
    )
    parser.add_argument(
        "--symbols",
        nargs="+",
        default=None,
        help="Ticker symbols to update (default: DEFAULT_WATCHLIST from .env)",
    )
    parser.add_argument(
        "--timeframes",
        nargs="+",
        default=["1d", "1h"],
        choices=SUPPORTED_TIMEFRAMES,
        help="Timeframes to sync (default: 1d 1h)",
    )
    parser.add_argument(
        "--data-dir",
        default=str(DEFAULT_DATA_DIR),
        help="Local OHLCV cache directory (default: data)",
    )
    parser.add_argument(
        "--format",
        default="parquet",
        choices=SUPPORTED_FORMATS,
        help="Cache storage format (default: parquet)",
    )
    parser.add_argument(
        "--force-full",
        action="store_true",
        help="Re-download full history instead of incremental cache update",
    )
    parser.add_argument(
        "--skip-quotes",
        action="store_true",
        help="Skip fetching real-time quotes after updating history",
    )
    parser.add_argument(
        "--migrate",
        action="store_true",
        help="Migrate flat legacy files under --data-dir into state/ and cache/ layout",
    )
    parser.add_argument(
        "--prune",
        action="store_true",
        help="Prune unused OHLCV cache files older than --prune-days (protects watchlist, holdings, and regime ETFs)",
    )
    parser.add_argument(
        "--prune-days",
        type=int,
        default=30,
        help="Minimum age in days before unused OHLCV cache files are pruned (default: 30; 0 removes immediately)",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Preview --migrate or --prune actions without modifying files",
    )
    return parser


def build_parser() -> argparse.ArgumentParser:
    """Build standalone parser for ``radar.data.cli``."""
    parser = argparse.ArgumentParser(
        description="Sync OHLCV cache and fetch real-time quotes via Alpaca or Schwab."
    )
    return configure_parser(parser)


def _run_migrate(data_dir: Path, *, dry_run: bool) -> int:
    result = migrate_legacy_data_layout(data_dir, dry_run=dry_run)
    prefix = "[DRY-RUN] " if dry_run else ""
    if not result.moved and not result.skipped and not result.errors:
        print(f"{prefix}No legacy flat files found under '{data_dir}'.")
        return 0
    for src, dst in result.moved:
        print(f"{prefix}MOVE: {src} -> {dst}")
    for src, dst in result.skipped:
        print(f"{prefix}SKIP (destination exists): {src} -> {dst}")
    for src, err in result.errors:
        print(f"{prefix}ERROR: {src} ({err})")
    print(
        f"{prefix}Summary: moved={len(result.moved)}, skipped={len(result.skipped)}, errors={len(result.errors)}"
    )
    return 1 if result.errors else 0


def _run_prune(
    data_dir: Path,
    *,
    file_format: str,
    max_age_days: int,
    dry_run: bool,
) -> int:
    paths = DataPaths.from_root(data_dir)
    watchlist = WatchlistStore(state_path=paths.watchlist).load()
    holdings = tuple(HoldingsStore(state_path=paths.holdings).list_holdings().keys())
    regime_store = RegimeMapStore(state_path=paths.regime_map)
    regime_etfs: set[str] = {"SPY"}
    for sym in (*watchlist, *holdings):
        try:
            regime_etfs.add(regime_store.resolve(sym, auto_discover=False).regime_symbol)
        except Exception:
            continue
    keep_symbols = set(watchlist) | set(holdings) | regime_etfs

    store = MarketDataStore(data_dir=data_dir, file_format=file_format)
    result = store.prune_unused(keep_symbols, max_age_days=max_age_days, dry_run=dry_run)
    prefix = "[DRY-RUN] " if dry_run else ""
    for path in result.removed:
        print(f"{prefix}PRUNE: {path}")
    for path, err in result.errors:
        print(f"{prefix}ERROR: {path} ({err})")
    print(
        f"{prefix}Summary: removed={len(result.removed)}, kept={result.kept}, "
        f"protected_symbols={len(keep_symbols)}, errors={len(result.errors)}"
    )
    return 1 if result.errors else 0


def run_from_args(args: argparse.Namespace) -> int:
    """Execute the ``data`` workflow from parsed arguments."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s - %(message)s",
    )
    data_dir = Path(args.data_dir)
    paths = DataPaths.from_root(data_dir)

    if args.migrate or args.prune:
        if args.prune and int(args.prune_days) < 0:
            logger.error("--prune-days must be >= 0, got %s.", args.prune_days)
            raise SystemExit(2)
        exit_code = 0
        if args.migrate:
            exit_code = max(exit_code, _run_migrate(data_dir, dry_run=bool(args.dry_run)))
        elif not args.dry_run:
            migrate_legacy_data_layout(data_dir, dry_run=False)
        if args.prune:
            exit_code = max(
                exit_code,
                _run_prune(
                    data_dir,
                    file_format=args.format,
                    max_age_days=int(args.prune_days),
                    dry_run=bool(args.dry_run),
                ),
            )
        if exit_code != 0:
            raise SystemExit(exit_code)
        return 0

    migrate_legacy_data_layout(data_dir, dry_run=False)

    loader = None
    try:
        store = MarketDataStore(data_dir=data_dir, file_format=args.format)
        loader = create_data_loader(provider=args.provider, store=store)
        logger.info("Using market data provider: %s", loader.provider_name)

        if args.symbols:
            watchlist = parse_watchlist(" ".join(args.symbols), fallback=())
            if not watchlist:
                raise ValueError("Target --symbols cannot be empty.")
        else:
            watchlist = WatchlistStore(state_path=paths.watchlist).load()
        logger.info("Updating historical OHLCV for watchlist: %s", watchlist)
        history = loader.update_watchlist_history(
            symbols=watchlist,
            timeframes=tuple(args.timeframes),
            force_full=bool(args.force_full),
        )
        for sym, frames in history.items():
            summary = ", ".join(f"{tf}: {len(df)} bars" for tf, df in frames.items())
            print(f"{sym} -> {summary}")

        if not args.skip_quotes:
            logger.info("Fetching latest real-time quotes...")
            quotes_df = loader.get_realtime_quotes(watchlist)
            print("\nReal-time Quotes:")
            print(
                quotes_df[
                    ["last_price", "bid_price", "ask_price", "net_percent_change", "total_volume"]
                ]
            )
        return 0
    except DataLoaderError as exc:
        logger.error("Data loader aborted: %s", exc)
        raise SystemExit(1) from exc
    finally:
        close_fn = getattr(loader, "close", None)
        if callable(close_fn):
            close_fn()


def main(argv: Sequence[str] | None = None) -> None:
    """Run ``data`` CLI entrypoint."""
    args = build_parser().parse_args(argv)
    run_from_args(args)
