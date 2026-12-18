"""Strategy diagnostic analyzer for structured scanner JSONL audit logs."""

from __future__ import annotations

import json
import logging
from datetime import date
from pathlib import Path
from typing import Any, Sequence

import pandas as pd

from radar.data import DEFAULT_DATA_DIR, MarketDataStore, TIMEZONE_ET, normalize_symbols
from radar.telemetry.logging import (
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
            raise FileNotFoundError(
                f"No scanner_evaluations*.jsonl files found in directory: {path}"
            )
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
                    logger.warning(
                        "Skipping malformed JSONL line %d in '%s': %s",
                        line_no,
                        current_path,
                        exc,
                    )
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
        for col in (
            "scanned_at_utc",
            "bar_timestamp_utc",
            "bar_close_utc",
            "regime_bar_timestamp_utc",
        ):
            if col in eval_df.columns:
                eval_df[col] = pd.to_datetime(eval_df[col], utc=True, errors="coerce")

        if not include_dry_run and "dry_run" in eval_df.columns:
            eval_df = eval_df[~_bool_col(eval_df, "dry_run")].copy()

        if symbols and "symbol" in eval_df.columns:
            target_syms = set(normalize_symbols(symbols))
            eval_df = eval_df[
                eval_df["symbol"].astype(str).str.upper().isin(target_syms)
            ].copy()

        if timeframe and "timeframe" in eval_df.columns:
            clean_tf = timeframe.strip().lower()
            eval_df = eval_df[
                eval_df["timeframe"].astype(str).str.lower() == clean_tf
            ].copy()

        eval_df = _filter_by_et_date(eval_df, "scanned_at_utc", from_d, to_d)
        if not eval_df.empty and "scanned_at_utc" in eval_df.columns:
            eval_df = eval_df.sort_values(
                ["scanned_at_utc", "symbol"], kind="mergesort"
            ).reset_index(drop=True)

    if not hb_df.empty:
        if "checked_at_utc" in hb_df.columns:
            hb_df["checked_at_utc"] = pd.to_datetime(
                hb_df["checked_at_utc"], utc=True, errors="coerce"
            )
        if not include_dry_run and "dry_run" in hb_df.columns:
            hb_df = hb_df[~_bool_col(hb_df, "dry_run")].copy()
        if timeframe and "timeframe" in hb_df.columns:
            clean_tf = timeframe.strip().lower()
            hb_df = hb_df[hb_df["timeframe"].astype(str).str.lower() == clean_tf].copy()
        hb_df = _filter_by_et_date(hb_df, "checked_at_utc", from_d, to_d)
        if not hb_df.empty and "checked_at_utc" in hb_df.columns:
            hb_df = hb_df.sort_values("checked_at_utc", kind="mergesort").reset_index(
                drop=True
            )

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
    subset["gap_to_entry"] = pd.to_numeric(subset["kalman_zscore"]) - pd.to_numeric(
        subset["entry_zscore"]
    )
    return subset.sort_values(
        ["gap_to_entry", "scanned_at_utc"], ascending=[True, False]
    ).reset_index(drop=True)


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
                "median_lag_s": round(float(lag_series.median()), 1)
                if not lag_series.empty
                else None,
                "max_lag_s": round(float(lag_series.max()), 1)
                if not lag_series.empty
                else None,
            }
        )
    return (
        pd.DataFrame(rows)
        .sort_values(["data_issues", "symbol"], ascending=[False, True])
        .reset_index(drop=True)
    )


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
    df_a = (
        eval_df[eval_df["symbol"] == a][available_cols]
        .drop_duplicates(subset=["cycle_id", "timeframe"], keep="last")
        .copy()
    )
    df_b = (
        eval_df[eval_df["symbol"] == b][available_cols]
        .drop_duplicates(subset=["cycle_id", "timeframe"], keep="last")
        .copy()
    )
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
    merged["z_diff"] = pd.to_numeric(
        merged[f"kalman_zscore_{a}"], errors="coerce"
    ) - pd.to_numeric(merged[f"kalman_zscore_{b}"], errors="coerce")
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
    """Compute strictly causal post-signal forward returns from local OHLCV cache."""
    clean_horizons = sorted({int(h) for h in horizons if int(h) >= 1})
    if eval_df.empty or not clean_horizons:
        return pd.DataFrame(), pd.DataFrame()

    target_decisions = set(decisions)
    candidates = eval_df[eval_df["decision"].isin(target_decisions)].copy()
    if candidates.empty or "bar_timestamp_utc" not in candidates.columns:
        return pd.DataFrame(), pd.DataFrame()

    candidates["_bar_ts"] = pd.to_datetime(
        candidates["bar_timestamp_utc"], utc=True, errors="coerce"
    )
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
            s_row[f"avg_ret_{h}b_pct"] = (
                round(float(valid.mean()), 3) if not valid.empty else None
            )
            s_row[f"win_rate_{h}b_pct"] = (
                round(float((valid > 0).mean() * 100.0), 1)
                if not valid.empty
                else None
            )
        summary_rows.append(s_row)

    summary_df = (
        pd.DataFrame(summary_rows)
        .sort_values("events", ascending=False)
        .reset_index(drop=True)
    )
    return detail_df, summary_df
