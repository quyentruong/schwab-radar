"""Unified CLI router for schwab-radar."""

from __future__ import annotations

import argparse
from typing import Callable, Sequence

from radar.backtest import cli as backtest_cli
from radar.backtest import tune_cli
from radar.bot import cli as bot_cli
from radar.data import cli as data_cli
from radar.scanner import cli as scanner_cli
from radar.telemetry import cli as telemetry_cli

_EXAMPLES_EPILOG = """examples:
  .venv/bin/python main.py data                             # Sync OHLCV cache & check quotes
  .venv/bin/python main.py backtest --symbol NVDA           # Run A/B backtest & save PNG chart
  .venv/bin/python main.py tune --timeframe 1h --dry-run    # Auto-tune per-symbol Kalman params (OOS gate)
  .venv/bin/python main.py scan --run-once --dry-run        # Dry-run 1 live scanner cycle safely
  .venv/bin/python main.py scan --timeframe 1h              # Start live scanner daemon
  .venv/bin/python main.py bot --timeframe 1h               # Start Discord Gateway Bot
  .venv/bin/python main.py logs --with-outcomes             # Analyze scanner JSONL audit logs
"""


def build_parser() -> argparse.ArgumentParser:
    """Construct the root CLI parser with subcommands for every subsystem."""
    parser = argparse.ArgumentParser(
        prog="main.py",
        description=(
            "schwab-radar — Two-tier causal HMM + Kalman market radar, "
            "backtester, live scanner, and Discord bot."
        ),
        epilog=_EXAMPLES_EPILOG,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    subparsers = parser.add_subparsers(
        dest="command",
        title="available commands",
        metavar="<command>",
    )

    scan_parser = subparsers.add_parser(
        "scan",
        help="Run the live US RTH signal scanner (and optional Alpaca Paper auto-trader)",
        description="Live market scanner & Alpaca Paper auto-trader (Tier 1 SPY HMM + Tier 2 Kalman -> Discord).",
    )
    scanner_cli.configure_parser(scan_parser)
    scan_parser.set_defaults(_runner=scanner_cli.run_from_args)

    bot_parser = subparsers.add_parser(
        "bot",
        help="Run the 2-way Discord Gateway Bot (/status, /logs, /radar, /chart, /backtest, ...)",
        description="Discord Gateway Bot (2-way Slash Commands) for schwab-radar.",
    )
    bot_cli.configure_parser(bot_parser)
    bot_parser.set_defaults(_runner=bot_cli.run_from_args)

    backtest_parser = subparsers.add_parser(
        "backtest",
        help="Run causal 2-tier A/B backtest on cached OHLCV data and generate PNG charts",
        description="Two-tier causal backtest engine (SPY HMM Regime Filter + Kalman Filter).",
    )
    backtest_cli.configure_parser(backtest_parser)
    backtest_parser.set_defaults(_runner=backtest_cli.run_from_args)

    tune_parser = subparsers.add_parser(
        "tune",
        help="Auto-tune per-symbol Tier 2 Kalman parameters with Holdout Validation Gate",
        description="Causal per-symbol Kalman auto-tuner with Train/Holdout Validation Gate.",
    )
    tune_cli.configure_parser(tune_parser)
    tune_parser.set_defaults(_runner=tune_cli.run_from_args)

    data_parser = subparsers.add_parser(
        "data",
        help="Download/update OHLCV cache and fetch real-time quotes",
        description="Sync OHLCV cache and fetch real-time quotes via Alpaca or Schwab.",
    )
    data_cli.configure_parser(data_parser)
    data_parser.set_defaults(_runner=data_cli.run_from_args)

    logs_parser = subparsers.add_parser(
        "logs",
        help="Analyze structured scanner JSONL audit logs, near-misses, and forward returns",
        description="Analyze schwab-radar signal scanner JSONL audit logs for strategy tuning.",
    )
    telemetry_cli.configure_parser(logs_parser)
    logs_parser.set_defaults(_runner=telemetry_cli.run_from_args)

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Parse arguments and dispatch to the selected subcommand."""
    parser = build_parser()
    arg_list = list(argv) if argv is not None else None
    if arg_list is not None and len(arg_list) == 0:
        parser.print_help()
        return 0

    args = parser.parse_args(arg_list)
    runner: Callable[[argparse.Namespace], int] | None = getattr(args, "_runner", None)
    if runner is None:
        parser.print_help()
        return 0
    return int(runner(args) or 0)
