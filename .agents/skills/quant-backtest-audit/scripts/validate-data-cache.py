#!/usr/bin/env python3
"""Validate cached OHLCV parquet/csv files in data/ against schwab-radar invariants.

Usage:
    .venv/bin/python .agents/skills/quant-backtest-audit/scripts/validate-data-cache.py [paths...]
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd

OHLCV_COLUMNS: tuple[str, ...] = ("open", "high", "low", "close", "volume")
FILENAME_PATTERN = re.compile(r"^[A-Z0-9.\-]+_(1d|1h|15m)\.(parquet|csv)$")
DEFAULT_MIN_BARS = 252


def _collect_data_files(targets: Iterable[str]) -> list[Path]:
    files: list[Path] = []
    for raw in targets:
        path = Path(raw)
        if not path.exists():
            print(f"[ERROR] Path does not exist: {path}")
            continue
        if path.is_file():
            if path.suffix.lower() in {".parquet", ".csv"}:
                files.append(path)
        elif path.is_dir():
            files.extend(sorted(path.rglob("*.parquet")))
            files.extend(sorted(path.rglob("*.csv")))
    return sorted(set(files))


def _load_dataframe(path: Path) -> pd.DataFrame:
    if path.suffix.lower() == ".parquet":
        return pd.read_parquet(path)
    df = pd.read_csv(path)
    if "timestamp" in df.columns:
        df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True, errors="raise")
        df = df.set_index("timestamp")
    else:
        df.index = pd.to_datetime(df.index, utc=True, errors="raise")
    return df


def validate_file(path: Path, min_bars: int = DEFAULT_MIN_BARS) -> tuple[list[str], list[str], str]:
    """Validate a single OHLCV file and return (errors, warnings, summary)."""
    errors: list[str] = []
    warnings: list[str] = []

    if not FILENAME_PATTERN.match(path.name):
        warnings.append(
            f"Filename '{path.name}' does not match canonical '{{SYMBOL}}_{{1d|1h|15m}}.{{parquet|csv}}'."
        )

    try:
        df = _load_dataframe(path)
    except Exception as exc:
        return [f"Failed to load file: {exc}"], warnings, "unreadable"

    if df.empty:
        return ["DataFrame is empty (0 bars)."], warnings, "0 bars"

    if not isinstance(df.index, pd.DatetimeIndex):
        errors.append(f"Index must be pd.DatetimeIndex, got {type(df.index).__name__}.")
    else:
        if df.index.tz is None:
            errors.append("DatetimeIndex is timezone-naive (expected UTC).")
        elif str(df.index.tz) != "UTC":
            warnings.append(f"DatetimeIndex timezone is '{df.index.tz}' (expected 'UTC').")

        if df.index.isna().any():
            errors.append(f"DatetimeIndex contains {int(df.index.isna().sum())} NaT values.")
        if df.index.duplicated().any():
            errors.append(f"DatetimeIndex contains {int(df.index.duplicated().sum())} duplicate timestamps.")
        if not df.index.is_monotonic_increasing:
            errors.append("DatetimeIndex is not monotonically increasing.")

    missing_cols = [col for col in OHLCV_COLUMNS if col not in df.columns]
    if missing_cols:
        errors.append(f"Missing required OHLCV columns: {missing_cols}.")
        return errors, warnings, f"{len(df)} bars"

    ohlcv = df[list(OHLCV_COLUMNS)]
    for col in OHLCV_COLUMNS:
        series = pd.to_numeric(ohlcv[col], errors="coerce")
        nan_count = int(series.isna().sum())
        if nan_count > 0:
            errors.append(f"Column '{col}' has {nan_count} NaN/non-numeric value(s).")
            continue

        arr = series.to_numpy(dtype=float)
        if not np.all(np.isfinite(arr)):
            errors.append(f"Column '{col}' contains non-finite (+/-inf) values.")
        if col == "volume":
            if np.any(arr < 0):
                errors.append(f"Column 'volume' has {int(np.sum(arr < 0))} negative value(s).")
        elif np.any(arr <= 0):
            errors.append(f"Column '{col}' has {int(np.sum(arr <= 0))} non-positive (<= 0) value(s).")

    if not errors:
        o = ohlcv["open"].to_numpy(dtype=float)
        h = ohlcv["high"].to_numpy(dtype=float)
        l = ohlcv["low"].to_numpy(dtype=float)
        c = ohlcv["close"].to_numpy(dtype=float)

        bad_hl = int(np.sum(h < l))
        bad_ho = int(np.sum(h < o))
        bad_hc = int(np.sum(h < c))
        bad_lo = int(np.sum(l > o))
        bad_lc = int(np.sum(l > c))
        if any(x > 0 for x in (bad_hl, bad_ho, bad_hc, bad_lo, bad_lc)):
            errors.append(
                "OHLC consistency violation "
                f"(high<low={bad_hl}, high<open={bad_ho}, high<close={bad_hc}, "
                f"low>open={bad_lo}, low>close={bad_lc})."
            )

    if len(df) < min_bars:
        warnings.append(
            f"Only {len(df)} bars (< {min_bars} default hmm_min_train_bars); "
            "HMM regime filter will not emit out-of-sample states unless min_train_bars is lowered."
        )

    if isinstance(df.index, pd.DatetimeIndex) and len(df) > 0:
        summary = f"{len(df)} bars ({df.index.min().isoformat()} -> {df.index.max().isoformat()})"
    else:
        summary = f"{len(df)} bars"

    return errors, warnings, summary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Validate OHLCV cache files (.parquet/.csv) for schwab-radar."
    )
    parser.add_argument(
        "targets",
        nargs="*",
        default=["data"],
        help="Files or directories containing OHLCV cache files (default: data).",
    )
    parser.add_argument(
        "--min-bars",
        type=int,
        default=DEFAULT_MIN_BARS,
        help=f"Minimum bars warning threshold (default: {DEFAULT_MIN_BARS}).",
    )
    args = parser.parse_args(argv)

    missing_targets = [t for t in args.targets if not Path(t).exists()]
    files = _collect_data_files(args.targets)

    if missing_targets and not files:
        return 1

    if not files:
        print("[WARN] No .parquet or .csv OHLCV files found in target path(s).")
        return 0

    total_errors = 0
    total_warnings = 0

    for path in files:
        errors, warnings, summary = validate_file(path, min_bars=args.min_bars)
        status = "ERROR" if errors else ("WARN" if warnings else "OK")
        print(f"[{status}] {path}: {summary}")
        for err in errors:
            total_errors += 1
            print(f"  - ERROR: {err}")
        for warn in warnings:
            total_warnings += 1
            print(f"  - WARN: {warn}")

    print(
        f"\nValidated {len(files)} file(s): "
        f"{total_errors} error(s), {total_warnings} warning(s)."
    )
    return 1 if (total_errors > 0 or missing_targets) else 0


if __name__ == "__main__":
    sys.exit(main())
