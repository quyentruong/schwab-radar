"""CLI entrypoint for analyzing structured scanner JSONL audit logs."""

from __future__ import annotations

import argparse
import logging
from typing import Sequence

from radar.data import DEFAULT_DATA_DIR
from radar.telemetry.analyzer import (
    DEFAULT_AUDIT_LOG_PATH,
    _bool_col,
    compare_symbols,
    evaluate_forward_outcomes,
    find_near_misses,
    load_audit_events,
    summarize_data_freshness,
    summarize_decisions,
)


def configure_parser(parser: argparse.ArgumentParser) -> argparse.ArgumentParser:
    """Register CLI flags for the ``logs`` subcommand."""
    parser.add_argument(
        "--log-file",
        default=str(DEFAULT_AUDIT_LOG_PATH),
        help="Path to scanner_evaluations.jsonl (default: logs/scanner_evaluations.jsonl)",
    )
    parser.add_argument(
        "--data-dir",
        default=str(DEFAULT_DATA_DIR),
        help="Directory containing local OHLCV cache for forward outcomes (default: data)",
    )
    parser.add_argument(
        "--format",
        default="parquet",
        choices=("parquet", "csv"),
        help="Cache file format for --with-outcomes (default: parquet)",
    )
    parser.add_argument(
        "--symbols",
        nargs="+",
        default=None,
        help="Optional symbol filter (e.g. --symbols QQQI QNDX)",
    )
    parser.add_argument(
        "--timeframe",
        default=None,
        choices=("15m", "1h"),
        help="Optional timeframe filter",
    )
    parser.add_argument(
        "--from-date",
        default=None,
        help="Start market date in ET (YYYY-MM-DD)",
    )
    parser.add_argument(
        "--to-date",
        default=None,
        help="End market date in ET (YYYY-MM-DD)",
    )
    parser.add_argument(
        "--include-dry-run",
        action="store_true",
        help="Include dry-run evaluations (excluded by default)",
    )
    parser.add_argument(
        "--near-miss-margin",
        type=float,
        default=0.3,
        help="Z-score margin above entry_zscore for near-miss detection (default: 0.3)",
    )
    parser.add_argument(
        "--compare",
        nargs=2,
        metavar=("SYM_A", "SYM_B"),
        default=None,
        help="Compare two symbols side-by-side across scan cycles (e.g. --compare QQQI QNDX)",
    )
    parser.add_argument(
        "--with-outcomes",
        action="store_true",
        help="Join signal/blocked events with local OHLCV cache to compute forward returns",
    )
    parser.add_argument(
        "--horizons",
        nargs="+",
        type=int,
        default=[1, 4, 7],
        help="Forward bar horizons for --with-outcomes (default: 1 4 7)",
    )
    parser.add_argument(
        "--top",
        type=int,
        default=20,
        help="Maximum detail rows to display per section (default: 20)",
    )
    return parser


def build_parser() -> argparse.ArgumentParser:
    """Build standalone parser for ``radar.telemetry.cli``."""
    parser = argparse.ArgumentParser(
        description="Analyze schwab-radar signal scanner JSONL audit logs for strategy tuning."
    )
    return configure_parser(parser)


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """Parse CLI options for analyzing structured scanner audit logs."""
    return build_parser().parse_args(argv)


def run_from_args(args: argparse.Namespace) -> int:
    """Load scanner audit logs and print a structured strategy diagnostic report."""
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s: %(message)s")

    try:
        eval_df, hb_df = load_audit_events(
            log_path=args.log_file,
            include_dry_run=args.include_dry_run,
            symbols=args.symbols,
            timeframe=args.timeframe,
            from_date=args.from_date,
            to_date=args.to_date,
        )
    except FileNotFoundError as exc:
        print(f"Error: {exc}")
        raise SystemExit(1) from exc

    if eval_df.empty and hb_df.empty:
        print("No matching audit records found.")
        return 0

    print("=" * 80)
    print(f"SCHWAB RADAR LOG ANALYSIS | File: {args.log_file}")
    print(
        f"Evaluations: {len(eval_df)} | Heartbeats: {len(hb_df)} | "
        f"Include dry-run: {args.include_dry_run}"
    )
    print("=" * 80)

    if not eval_df.empty:
        print("\n[1] Decision Summary by Symbol")
        print(summarize_decisions(eval_df).to_string())

        if "trade_action" in eval_df.columns and eval_df["trade_action"].notna().any():
            trade_counts = eval_df["trade_action"].dropna().value_counts()
            print("\n[1b] Paper Trade Execution Summary")
            print(trade_counts.to_string())

        print("\n[2] Data Freshness & Bar Lag Summary")
        print(summarize_data_freshness(eval_df).to_string(index=False))

        near_df = find_near_misses(eval_df, margin=args.near_miss_margin)
        print(f"\n[3] Near-Misses (entry_z < Z <= entry_z + {args.near_miss_margin:.2f})")
        if near_df.empty:
            print("None")
        else:
            cols = [
                c
                for c in (
                    "scanned_at_utc",
                    "symbol",
                    "timeframe",
                    "bar_close",
                    "kalman_zscore",
                    "entry_zscore",
                    "gap_to_entry",
                    "regime",
                )
                if c in near_df.columns
            ]
            print(near_df[cols].head(args.top).to_string(index=False))

        if args.compare:
            sym_a, sym_b = args.compare
            cmp_df = compare_symbols(eval_df, sym_a, sym_b)
            print(f"\n[4] Pairwise Comparison: {sym_a.upper()} vs {sym_b.upper()}")
            if cmp_df.empty:
                print("No overlapping scan cycles for both symbols.")
            else:
                a = sym_a.strip().upper()
                b = sym_b.strip().upper()
                cols = [
                    c
                    for c in (
                        "cycle_id",
                        f"bar_close_{a}",
                        f"bar_close_{b}",
                        f"kalman_zscore_{a}",
                        f"kalman_zscore_{b}",
                        "z_diff",
                        f"decision_{a}",
                        f"decision_{b}",
                        "decision_diff",
                    )
                    if c in cmp_df.columns
                ]
                print(cmp_df[cols].tail(args.top).to_string(index=False))

        if args.with_outcomes:
            detail_df, outcome_summary = evaluate_forward_outcomes(
                eval_df,
                data_dir=args.data_dir,
                file_format=args.format,
                horizons=args.horizons,
            )
            print("\n[5] Causal Forward Outcomes by Decision")
            if outcome_summary.empty:
                print("No signal/blocked events with future bars available yet.")
            else:
                print(outcome_summary.to_string(index=False))
                if not detail_df.empty:
                    print("\nRecent Event Outcomes:")
                    print(detail_df.tail(args.top).to_string(index=False))

    if not hb_df.empty:
        unhealthy = int((~_bool_col(hb_df, "healthy")).sum())
        print(f"\n[Heartbeat] Total: {len(hb_df)} | Unhealthy: {unhealthy}")

    return 0


def main(argv: Sequence[str] | None = None) -> None:
    """Run ``logs`` CLI entrypoint."""
    args = parse_args(argv)
    run_from_args(args)
