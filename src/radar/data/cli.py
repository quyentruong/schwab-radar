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
    return parser


def build_parser() -> argparse.ArgumentParser:
    """Build standalone parser for ``radar.data.cli``."""
    parser = argparse.ArgumentParser(
        description="Sync OHLCV cache and fetch real-time quotes via Alpaca or Schwab."
    )
    return configure_parser(parser)


def run_from_args(args: argparse.Namespace) -> int:
    """Execute the ``data`` workflow from parsed arguments."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s - %(message)s",
    )
    loader = None
    try:
        store = MarketDataStore(data_dir=Path(args.data_dir), file_format=args.format)
        loader = create_data_loader(provider=args.provider, store=store)
        logger.info("Using market data provider: %s", loader.provider_name)

        if args.symbols:
            watchlist = parse_watchlist(" ".join(args.symbols), fallback=())
            if not watchlist:
                raise ValueError("Target --symbols cannot be empty.")
        else:
            watchlist = WatchlistStore(
                state_path=Path(args.data_dir) / "watchlist.json"
            ).load()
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
