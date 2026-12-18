"""CLI strategy analyzer for structured ``signal_scanner.py`` JSONL audit logs.

Reads ``logs/scanner_evaluations.jsonl`` (and optionally local OHLCV cache in
``data/``) to analyze scanner decisions, near-miss Z-scores, bar lag/data
freshness, pairwise symbol divergences (e.g. ``QQQI`` vs ``QNDX``), and
causal forward returns after signals or HMM blocks.
"""

from __future__ import annotations

import argparse
import json
import logging
from datetime import date
from pathlib import Path
from typing import Any, Sequence

import pandas as pd

from data_loader import DEFAULT_DATA_DIR, MarketDataStore, TIMEZONE_ET, normalize_symbols
from scanner_logging import (
    DECISION_BLOCKED_HMM_CRASH,
    DECISION_BUY_DRY_RUN,
    DECISION_BUY_SENT,
    DECISION_INSUFFICIENT_BARS,
    DECISION_MISSING_DATA,
    DECISION_NO_CLOSED_BARS,
    DECISION_NO_SIGNAL,
    DECISION_STALE_DATA,
    DECISION_SUPPRESSED_COOLDOWN,
    DEFAULT_AUDIT_LOG_NAME,
    DEFAULT_LOG_DIR,
)

logger = logging.getLogger(__name__)

DEFAULT_AUDIT_LOG_PATH = DEFAULT_LOG_DIR / DEFAULT_AUDIT_LOG_NAME
DEFAULT_OUTCOME_DECISIONS: tuple[str, ...] = (
    DECISION_BUY_SENT,
    DECISION_BUY_DRY_RUN,
    DECISION_BLOCKED_HMM_CRASH,
    DECISION_SUPPRESSED_COOLDOWN,
)
_DATA_ISSUE_DECISIONS = frozenset(
    {
        DECISION_MISSING_DATA,
        DECISION_NO_CLOSED_BARS,
        DECISION_INSUFFICIENT_BARS,
        DECISION_STALE_DATA,
    }
)


def _bool_col(df: pd.DataFrame, col: str) -> pd.Series:
    """Return a clean boolean Series for ``col`` even when JSONL contains ``null``."""
    if col not in df.columns:
        return pd.Series(False, index=df.index, dtype=bool)
    return pd.Series(
        [bool(val) if pd.notna(val) else False for val in df[col]],
        index=df.index,
        dtype=bool,
    )


def _numeric_col(df: pd.DataFrame, col: str) -> pd.Series:
    """Return a coerced numeric Series for ``col`` (all-NaN when column is absent)."""
    if col not in df.columns:
        return pd.Series(float("nan"), index=df.index, dtype=float)
    return pd.to_numeric(df[col], errors="coerce")


def _parse_iso_date(value: str | date | None) -> date | None:
    if value is None:
        return None
    if isinstance(value, date):
        return value
    return date.fromisoformat(value.strip())


def _filter_by_et_date(
    df: pd.DataFrame,
    ts_col: str,
    from_d: date | None,
    to_d: date | None,
) -> pd.DataFrame:
    if df.empty or ts_col not in df.columns or (from_d is None and to_d is None):
        return df
    et_dates = df[ts_col].dt.tz_convert(TIMEZONE_ET).dt.date
    mask = pd.Series(True, index=df.index)
    if from_d is not None:
        mask &= et_dates >= from_d
    if to_d is not None:
        mask &= et_dates <= to_d
    return df.loc[mask].copy()


def _resolve_audit_files(log_path: str | Path) -> list[Path]:
    """Resolve explicit JSONL file, directory, or monthly rotated ``*_YYYY-MM.jsonl`` files."""
    path = Path(log_path)
    files: list[Path]
    if path.is_dir():
        files = sorted(path.glob("scanner_evaluations*.jsonl"))
        if not files:
            raise FileNotFoundError(f"No scanner_evaluations*.jsonl files found in directory: {path}")
        return files

    files = []
    if path.exists():
        files.append(path)
    if path.parent.exists():
        rotated = sorted(
            path.parent.glob(f"{path.stem}_[0-9][0-9][0-9][0-9]-[0-9][0-9]{path.suffix}")
        )
        for item in rotated:
            if item not in files:
                files.append(item)

    if not files:
        raise FileNotFoundError(f"Audit log file not found: {path}")
    return files


def load_audit_events(
    log_path: str | Path = DEFAULT_AUDIT_LOG_PATH,
    *,
    include_dry_run: bool = False,
    symbols: Sequence[str] | None = None,
    timeframe: str | None = None,
    from_date: str | date | None = None,
    to_date: str | date | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load and filter ``(evaluations_df, heartbeats_df)`` from JSONL audit log(s)."""
    audit_files = _resolve_audit_files(log_path)

    eval_rows: list[dict[str, Any]] = []
    hb_rows: list[dict[str, Any]] = []

    for current_path in audit_files:
        with current_path.open("r", encoding="utf-8") as fh:
            for line_no, raw_line in enumerate(fh, start=1):
                stripped = raw_line.strip()
                if not stripped:
                    continue
                try:
                    obj = json.loads(stripped)
                except json.JSONDecodeError as exc:
                    logger.warning("Skipping malformed JSONL line %d in '%s': %s", line_no, current_path, exc)
                    continue
                if not isinstance(obj, dict):
                    continue
                event_type = obj.get("event_type", "symbol_evaluation")
                if event_type == "heartbeat":
                    hb_rows.append(obj)
                else:
                    eval_rows.append(obj)

    eval_df = pd.DataFrame(eval_rows)
    hb_df = pd.DataFrame(hb_rows)

    from_d = _parse_iso_date(from_date)
    to_d = _parse_iso_date(to_date)

    if not eval_df.empty:
        for col in ("scanned_at_utc", "bar_timestamp_utc", "bar_close_utc", "regime_bar_timestamp_utc"):
            if col in eval_df.columns:
                eval_df[col] = pd.to_datetime(eval_df[col], utc=True, errors="coerce")

        if not include_dry_run and "dry_run" in eval_df.columns:
            eval_df = eval_df[~_bool_col(eval_df, "dry_run")].copy()

        if symbols and "symbol" in eval_df.columns:
            target_syms = set(normalize_symbols(symbols))
            eval_df = eval_df[eval_df["symbol"].astype(str).str.upper().isin(target_syms)].copy()

        if timeframe and "timeframe" in eval_df.columns:
            clean_tf = timeframe.strip().lower()
            eval_df = eval_df[eval_df["timeframe"].astype(str).str.lower() == clean_tf].copy()

        eval_df = _filter_by_et_date(eval_df, "scanned_at_utc", from_d, to_d)
        if not eval_df.empty and "scanned_at_utc" in eval_df.columns:
            eval_df = eval_df.sort_values(["scanned_at_utc", "symbol"], kind="mergesort").reset_index(drop=True)

    if not hb_df.empty:
        if "checked_at_utc" in hb_df.columns:
            hb_df["checked_at_utc"] = pd.to_datetime(hb_df["checked_at_utc"], utc=True, errors="coerce")
        if not include_dry_run and "dry_run" in hb_df.columns:
            hb_df = hb_df[~_bool_col(hb_df, "dry_run")].copy()
        if timeframe and "timeframe" in hb_df.columns:
            clean_tf = timeframe.strip().lower()
            hb_df = hb_df[hb_df["timeframe"].astype(str).str.lower() == clean_tf].copy()
        hb_df = _filter_by_et_date(hb_df, "checked_at_utc", from_d, to_d)
        if not hb_df.empty and "checked_at_utc" in hb_df.columns:
            hb_df = hb_df.sort_values("checked_at_utc", kind="mergesort").reset_index(drop=True)

    return eval_df, hb_df


def summarize_decisions(eval_df: pd.DataFrame) -> pd.DataFrame:
    """Return per-symbol counts across all observed scanner decisions."""
    if eval_df.empty:
        return pd.DataFrame()
    table = pd.crosstab(eval_df["symbol"], eval_df["decision"])
    table["total"] = table.sum(axis=1)
    return table.sort_values(["total", "symbol"], ascending=[False, True])


def find_near_misses(eval_df: pd.DataFrame, margin: float = 0.3) -> pd.DataFrame:
    """Return ``NO_SIGNAL`` evaluations whose Z-score came within ``margin`` of ``entry_zscore``."""
    if eval_df.empty or margin < 0:
        return pd.DataFrame()

    z_col = _numeric_col(eval_df, "kalman_zscore")
    entry_col = _numeric_col(eval_df, "entry_zscore")
    mask = (
        (eval_df["decision"] == DECISION_NO_SIGNAL)
        & z_col.notna()
        & entry_col.notna()
        & (z_col > entry_col)
        & (z_col <= entry_col + margin)
    )
    subset = eval_df.loc[mask].copy()
    if subset.empty:
        return subset
    subset["gap_to_entry"] = pd.to_numeric(subset["kalman_zscore"]) - pd.to_numeric(subset["entry_zscore"])
    return subset.sort_values(["gap_to_entry", "scanned_at_utc"], ascending=[True, False]).reset_index(drop=True)


def summarize_data_freshness(eval_df: pd.DataFrame) -> pd.DataFrame:
    """Summarize closed bar counts, bar lag seconds, and missing-data occurrences per symbol."""
    if eval_df.empty:
        return pd.DataFrame()

    rows: list[dict[str, Any]] = []
    for sym, grp in eval_df.groupby("symbol", sort=True):
        lag_series = _numeric_col(grp, "bar_lag_seconds").dropna()
        bars_series = _numeric_col(grp, "closed_bars").dropna()
        issue_count = int(grp["decision"].isin(_DATA_ISSUE_DECISIONS).sum())
        rows.append(
            {
                "symbol": sym,
                "scans": int(len(grp)),
                "data_issues": issue_count,
                "min_bars": int(bars_series.min()) if not bars_series.empty else 0,
                "max_bars": int(bars_series.max()) if not bars_series.empty else 0,
                "median_lag_s": round(float(lag_series.median()), 1) if not lag_series.empty else None,
                "max_lag_s": round(float(lag_series.max()), 1) if not lag_series.empty else None,
            }
        )
    return pd.DataFrame(rows).sort_values(["data_issues", "symbol"], ascending=[False, True]).reset_index(drop=True)


def compare_symbols(eval_df: pd.DataFrame, sym_a: str, sym_b: str) -> pd.DataFrame:
    """Pairwise compare two symbols across shared scan cycles (e.g. ``QQQI`` vs ``QNDX``)."""
    if eval_df.empty:
        return pd.DataFrame()

    a = sym_a.strip().upper()
    b = sym_b.strip().upper()
    cols = [
        "cycle_id",
        "timeframe",
        "scanned_at_utc",
        "bar_timestamp_utc",
        "bar_close",
        "kalman_zscore",
        "trend_deviation_pct",
        "closed_bars",
        "decision",
    ]
    available_cols = [c for c in cols if c in eval_df.columns]
    df_a = eval_df[eval_df["symbol"] == a][available_cols].drop_duplicates(
        subset=["cycle_id", "timeframe"], keep="last"
    ).copy()
    df_b = eval_df[eval_df["symbol"] == b][available_cols].drop_duplicates(
        subset=["cycle_id", "timeframe"], keep="last"
    ).copy()
    if df_a.empty or df_b.empty:
        return pd.DataFrame()

    merged = df_a.merge(
        df_b,
        on=["cycle_id", "timeframe"],
        suffixes=(f"_{a}", f"_{b}"),
        how="inner",
    )
    if merged.empty:
        return merged

    merged["scanned_at_utc"] = merged[f"scanned_at_utc_{a}"]
    merged["z_diff"] = pd.to_numeric(merged[f"kalman_zscore_{a}"], errors="coerce") - pd.to_numeric(
        merged[f"kalman_zscore_{b}"], errors="coerce"
    )
    merged["dev_diff_pct"] = pd.to_numeric(
        merged[f"trend_deviation_pct_{a}"], errors="coerce"
    ) - pd.to_numeric(merged[f"trend_deviation_pct_{b}"], errors="coerce")
    merged["decision_diff"] = merged[f"decision_{a}"] != merged[f"decision_{b}"]
    return merged.sort_values("scanned_at_utc").reset_index(drop=True)


def evaluate_forward_outcomes(
    eval_df: pd.DataFrame,
    data_dir: str | Path = DEFAULT_DATA_DIR,
    file_format: str = "parquet",
    horizons: Sequence[int] = (1, 4, 7),
    decisions: Sequence[str] = DEFAULT_OUTCOME_DECISIONS,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Compute strictly causal post-signal forward returns from local OHLCV cache.

    Only bars strictly after ``bar_timestamp_utc`` are used to measure outcomes.
    Returns ``(detail_df, summary_by_decision_df)``.
    """
    clean_horizons = sorted({int(h) for h in horizons if int(h) >= 1})
    if eval_df.empty or not clean_horizons:
        return pd.DataFrame(), pd.DataFrame()

    target_decisions = set(decisions)
    candidates = eval_df[eval_df["decision"].isin(target_decisions)].copy()
    if candidates.empty or "bar_timestamp_utc" not in candidates.columns:
        return pd.DataFrame(), pd.DataFrame()

    candidates["_bar_ts"] = pd.to_datetime(candidates["bar_timestamp_utc"], utc=True, errors="coerce")
    candidates["_bar_close"] = _numeric_col(candidates, "bar_close")

    store = MarketDataStore(data_dir=data_dir, file_format=file_format)
    cache: dict[tuple[str, str], pd.DataFrame | None] = {}
    detail_rows: list[dict[str, Any]] = []

    for row in candidates.to_dict("records"):
        sym = str(row["symbol"]).upper()
        tf = str(row["timeframe"]).lower()
        bar_ts = row["_bar_ts"]
        if bar_ts is None or pd.isna(bar_ts):
            continue

        key = (sym, tf)
        if key not in cache:
            cache[key] = store.load(sym, tf)
        ohlcv = cache[key]
        if ohlcv is None or ohlcv.empty:
            continue

        raw_close = row["_bar_close"]
        entry_price: float | None = None
        if raw_close is not None and pd.notna(raw_close):
            candidate_price = float(raw_close)
            if candidate_price > 0:
                entry_price = candidate_price

        if entry_price is None and bar_ts in ohlcv.index:
            matched_close = ohlcv.loc[bar_ts, "close"]
            if isinstance(matched_close, pd.Series):
                matched_close = matched_close.iloc[-1]
            candidate_price = float(matched_close)
            if candidate_price > 0:
                entry_price = candidate_price

        if entry_price is None:
            continue

        # Strict causality: inspect only bars strictly after the evaluated bar.
        future_bars = ohlcv.loc[ohlcv.index > bar_ts]
        record: dict[str, Any] = {
            "scanned_at_utc": row.get("scanned_at_utc"),
            "bar_timestamp_utc": bar_ts,
            "symbol": sym,
            "timeframe": tf,
            "decision": row["decision"],
            "kalman_zscore": row.get("kalman_zscore"),
            "regime": row.get("regime"),
            "entry_bar_close": entry_price,
        }
        for h in clean_horizons:
            col_name = f"fwd_ret_{h}b_pct"
            if len(future_bars) >= h:
                future_close = float(future_bars["close"].iloc[h - 1])
                record[col_name] = (future_close / entry_price - 1.0) * 100.0
            else:
                record[col_name] = None
        detail_rows.append(record)

    detail_df = pd.DataFrame(detail_rows)
    if detail_df.empty:
        return detail_df, pd.DataFrame()

    summary_rows: list[dict[str, Any]] = []
    for decision_name, grp in detail_df.groupby("decision", sort=True):
        s_row: dict[str, Any] = {"decision": decision_name, "events": int(len(grp))}
        for h in clean_horizons:
            col_name = f"fwd_ret_{h}b_pct"
            valid = pd.to_numeric(grp[col_name], errors="coerce").dropna()
            s_row[f"n_{h}b"] = int(len(valid))
            s_row[f"avg_ret_{h}b_pct"] = round(float(valid.mean()), 3) if not valid.empty else None
            s_row[f"win_rate_{h}b_pct"] = (
                round(float((valid > 0).mean() * 100.0), 1) if not valid.empty else None
            )
        summary_rows.append(s_row)

    summary_df = pd.DataFrame(summary_rows).sort_values("events", ascending=False).reset_index(drop=True)
    return detail_df, summary_df


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """Parse CLI options for analyzing structured scanner audit logs."""
    parser = argparse.ArgumentParser(
        description="Analyze schwab-radar signal_scanner JSONL audit logs for strategy tuning."
    )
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
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> None:
    """Load scanner audit logs and print a structured strategy diagnostic report."""
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s: %(message)s")
    args = parse_args(argv)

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
        return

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


if __name__ == "__main__":
    main()
