"""Unit tests for analyze_logs.py CLI strategy analyzer."""

from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pandas as pd

import analyze_logs as al
from data_loader import MarketDataStore
import scanner_logging as sl


def _write_jsonl(path: Path, records: list[dict]) -> None:
    lines = [json.dumps(r) for r in records]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _sample_eval(
    *,
    cycle_id: str,
    scanned_at: str,
    bar_ts: str,
    symbol: str,
    zscore: float | None,
    decision: str,
    bar_close: float | None = 50.0,
    closed_bars: int = 800,
    lag_s: float | None = 10.0,
    dry_run: bool = False,
    regime: int = 1,
) -> dict:
    return {
        "schema_version": 1,
        "event_type": "symbol_evaluation",
        "cycle_id": cycle_id,
        "scanned_at_utc": scanned_at,
        "timeframe": "1h",
        "symbol": symbol,
        "dry_run": dry_run,
        "closed_bars": closed_bars,
        "bar_timestamp_utc": bar_ts,
        "bar_close_utc": scanned_at,
        "bar_lag_seconds": lag_s,
        "bar_close": bar_close,
        "live_price": bar_close,
        "daily_change_pct": -1.0,
        "regime_symbol": "SPY",
        "regime_bar_timestamp_utc": bar_ts,
        "regime": regime,
        "regime_label": "State 1",
        "prob_calm": 0.0,
        "prob_noisy": 0.99,
        "prob_crash": 0.01,
        "regime_allows_long": regime != 2,
        "kalman_trend": 51.0,
        "kalman_zscore": zscore,
        "trend_deviation_pct": -1.5,
        "entry_zscore": -1.5,
        "exit_zscore": 1.0,
        "alert_on_exit": False,
        "decision": decision,
        "signal_type": "BUY" if decision in (sl.DECISION_BUY_SENT, sl.DECISION_SUPPRESSED_COOLDOWN) else None,
        "cooldown_hours": 4.0,
        "cooldown_remaining_seconds": 3600.0 if decision == sl.DECISION_SUPPRESSED_COOLDOWN else None,
        "error_message": None,
    }


def test_load_summarize_near_miss_and_compare(tmp_path: Path) -> None:
    log_path = tmp_path / "scanner_evaluations.jsonl"
    records = [
        _sample_eval(
            cycle_id="2026-12-16T15:30:10Z",
            scanned_at="2026-12-16T15:30:10+00:00",
            bar_ts="2026-12-16T14:30:00+00:00",
            symbol="QQQI",
            zscore=-1.35,
            decision=sl.DECISION_NO_SIGNAL,
            bar_close=47.15,
            closed_bars=895,
        ),
        _sample_eval(
            cycle_id="2026-12-16T15:30:10Z",
            scanned_at="2026-12-16T15:30:10+00:00",
            bar_ts="2026-12-16T14:30:00+00:00",
            symbol="QNDX",
            zscore=1.17,
            decision=sl.DECISION_NO_SIGNAL,
            bar_close=21.49,
            closed_bars=860,
        ),
        _sample_eval(
            cycle_id="2026-12-16T16:30:10Z",
            scanned_at="2026-12-16T16:30:10+00:00",
            bar_ts="2026-12-16T15:30:00+00:00",
            symbol="QQQI",
            zscore=-1.67,
            decision=sl.DECISION_BUY_SENT,
            bar_close=46.82,
            closed_bars=896,
        ),
        _sample_eval(
            cycle_id="2026-12-16T16:30:10Z",
            scanned_at="2026-12-16T16:30:10+00:00",
            bar_ts="2026-12-16T15:30:00+00:00",
            symbol="QNDX",
            zscore=-0.39,
            decision=sl.DECISION_NO_SIGNAL,
            bar_close=21.31,
            closed_bars=861,
        ),
        _sample_eval(
            cycle_id="2026-12-16T17:30:10Z",
            scanned_at="2026-12-16T17:30:10+00:00",
            bar_ts="2026-12-16T16:30:00+00:00",
            symbol="QQQI",
            zscore=-1.80,
            decision=sl.DECISION_BUY_DRY_RUN,
            dry_run=True,
        ),
        {
            "event_type": "heartbeat",
            "checked_at_utc": "2026-12-16T14:25:00+00:00",
            "healthy": True,
            "dry_run": False,
            "timeframe": "1h",
        },
    ]
    _write_jsonl(log_path, records)

    # Dry-run excluded by default
    eval_df, hb_df = al.load_audit_events(log_path)
    assert len(eval_df) == 4
    assert len(hb_df) == 1

    # Include dry-run
    eval_all, _ = al.load_audit_events(log_path, include_dry_run=True)
    assert len(eval_all) == 5

    summary = al.summarize_decisions(eval_df)
    assert summary.loc["QQQI", sl.DECISION_BUY_SENT] == 1
    assert summary.loc["QQQI", sl.DECISION_NO_SIGNAL] == 1
    assert summary.loc["QNDX", sl.DECISION_NO_SIGNAL] == 2

    near_df = al.find_near_misses(eval_df, margin=0.3)
    assert len(near_df) == 1
    assert near_df.iloc[0]["symbol"] == "QQQI"
    assert abs(near_df.iloc[0]["gap_to_entry"] - 0.15) < 1e-9

    fresh_df = al.summarize_data_freshness(eval_df)
    assert set(fresh_df["symbol"]) == {"QQQI", "QNDX"}
    assert fresh_df.loc[fresh_df["symbol"] == "QNDX", "min_bars"].iloc[0] == 860

    cmp_df = al.compare_symbols(eval_df, "QQQI", "QNDX")
    assert len(cmp_df) == 2
    divergent = cmp_df[cmp_df["decision_diff"]]
    assert len(divergent) == 1
    assert divergent.iloc[0]["cycle_id"] == "2026-12-16T16:30:10Z"
    assert abs(divergent.iloc[0]["z_diff"] - (-1.67 - (-0.39))) < 1e-9


def test_evaluate_forward_outcomes_uses_strictly_future_bars(tmp_path: Path) -> None:
    store = MarketDataStore(data_dir=tmp_path, file_format="parquet")
    base = datetime(2026, 12, 16, 14, 30, tzinfo=timezone.utc)
    idx = pd.DatetimeIndex([base + timedelta(hours=i) for i in range(6)], name="timestamp")
    closes = [100.0, 102.0, 104.0, 101.0, 106.0, 108.0]
    ohlcv = pd.DataFrame(
        {
            "open": closes,
            "high": closes,
            "low": closes,
            "close": closes,
            "volume": [1000] * len(closes),
        },
        index=idx,
    )
    store.save("QQQI", "1h", ohlcv)

    eval_df = pd.DataFrame(
        [
            {
                "scanned_at_utc": base + timedelta(hours=1, seconds=10),
                "bar_timestamp_utc": idx[0],
                "symbol": "QQQI",
                "timeframe": "1h",
                "decision": sl.DECISION_BUY_SENT,
                "kalman_zscore": -1.7,
                "regime": 1,
                "bar_close": 100.0,
            },
            {
                "scanned_at_utc": base + timedelta(hours=2, seconds=10),
                "bar_timestamp_utc": idx[1],
                "symbol": "QQQI",
                "timeframe": "1h",
                "decision": sl.DECISION_BLOCKED_HMM_CRASH,
                "kalman_zscore": -1.9,
                "regime": 2,
                "bar_close": 102.0,
            },
        ]
    )

    detail_df, summary_df = al.evaluate_forward_outcomes(
        eval_df,
        data_dir=tmp_path,
        file_format="parquet",
        horizons=(1, 2, 4),
    )
    assert len(detail_df) == 2

    buy_row = detail_df[detail_df["decision"] == sl.DECISION_BUY_SENT].iloc[0]
    # Future bars after idx[0] (100.0): +1b=102.0 (+2%), +2b=104.0 (+4%), +4b=106.0 (+6%)
    assert abs(buy_row["fwd_ret_1b_pct"] - 2.0) < 1e-9
    assert abs(buy_row["fwd_ret_2b_pct"] - 4.0) < 1e-9
    assert abs(buy_row["fwd_ret_4b_pct"] - 6.0) < 1e-9

    blocked_row = detail_df[detail_df["decision"] == sl.DECISION_BLOCKED_HMM_CRASH].iloc[0]
    # Future bars after idx[1] (102.0): +1b=104.0, +2b=101.0, +4b=108.0
    assert abs(blocked_row["fwd_ret_1b_pct"] - ((104.0 / 102.0 - 1.0) * 100.0)) < 1e-9
    assert abs(blocked_row["fwd_ret_2b_pct"] - ((101.0 / 102.0 - 1.0) * 100.0)) < 1e-9
    assert abs(blocked_row["fwd_ret_4b_pct"] - ((108.0 / 102.0 - 1.0) * 100.0)) < 1e-9

    assert set(summary_df["decision"]) == {sl.DECISION_BUY_SENT, sl.DECISION_BLOCKED_HMM_CRASH}

    # Also verify string bar_timestamp_utc is safely coerced when passed directly
    str_eval_df = eval_df.iloc[[0]].copy()
    str_eval_df["bar_timestamp_utc"] = [idx[0].isoformat()]
    detail_str, _ = al.evaluate_forward_outcomes(
        str_eval_df,
        data_dir=tmp_path,
        file_format="parquet",
        horizons=(1,),
    )
    assert len(detail_str) == 1
    assert abs(detail_str.iloc[0]["fwd_ret_1b_pct"] - 2.0) < 1e-9


def test_load_audit_events_handles_null_booleans_malformed_lines_and_dedup_compare(
    tmp_path: Path,
) -> None:
    log_path = tmp_path / "edge_cases.jsonl"
    raw_lines = [
        "{bad json line",
        json.dumps(
            {
                "cycle_id": "2026-12-16T15:30:10Z",
                "scanned_at_utc": "2026-12-16T15:30:10Z",
                "timeframe": "1h",
                "symbol": "QQQI",
                "dry_run": None,
                "kalman_zscore": -1.2,
                "trend_deviation_pct": -0.5,
                "decision": sl.DECISION_NO_SIGNAL,
            }
        ),
        json.dumps(
            {
                "cycle_id": "2026-12-16T15:30:10Z",
                "scanned_at_utc": "2026-12-16T15:30:10Z",
                "timeframe": "1h",
                "symbol": "QQQI",
                "dry_run": False,
                "kalman_zscore": -1.6,
                "trend_deviation_pct": -1.0,
                "decision": sl.DECISION_BUY_SENT,
            }
        ),
        json.dumps(
            {
                "cycle_id": "2026-12-16T15:30:10Z",
                "scanned_at_utc": "2026-12-16T15:30:10Z",
                "timeframe": "1h",
                "symbol": "QNDX",
                "dry_run": None,
                "kalman_zscore": -0.4,
                "trend_deviation_pct": -0.2,
                "decision": sl.DECISION_NO_SIGNAL,
            }
        ),
        json.dumps(
            {
                "cycle_id": "2026-12-16T16:30:10Z",
                "scanned_at_utc": "2026-12-16T16:30:10Z",
                "timeframe": "1h",
                "symbol": "QQQI",
                "dry_run": True,
                "decision": sl.DECISION_BUY_DRY_RUN,
            }
        ),
        json.dumps(
            {
                "event_type": "heartbeat",
                "checked_at_utc": "2026-12-16T14:25:00Z",
                "healthy": None,
                "dry_run": None,
                "timeframe": "1h",
            }
        ),
    ]
    log_path.write_text("\n".join(raw_lines) + "\n", encoding="utf-8")

    eval_df, hb_df = al.load_audit_events(log_path, include_dry_run=False)
    assert len(eval_df) == 3
    assert len(hb_df) == 1
    assert int((~al._bool_col(hb_df, "healthy")).sum()) == 1

    # Duplicate (cycle_id, timeframe) for QQQI should deduplicate cleanly to 1 row
    cmp_df = al.compare_symbols(eval_df, "QQQI", "QNDX")
    assert len(cmp_df) == 1
    assert cmp_df.loc[0, "decision_QQQI"] == sl.DECISION_BUY_SENT
    assert bool(cmp_df.loc[0, "decision_diff"]) is True


def test_load_audit_events_merges_monthly_rotated_files(tmp_path: Path) -> None:
    f1 = tmp_path / "scanner_evaluations_2026-11.jsonl"
    f2 = tmp_path / "scanner_evaluations_2026-12.jsonl"
    _write_jsonl(
        f1,
        [
            _sample_eval(
                cycle_id="2026-11-30T15:30:10Z",
                scanned_at="2026-11-30T15:30:10+00:00",
                bar_ts="2026-11-30T14:30:00+00:00",
                symbol="NVDA",
                zscore=-1.2,
                decision=sl.DECISION_STALE_DATA,
                lag_s=1500.0,
            )
        ],
    )
    _write_jsonl(
        f2,
        [
            _sample_eval(
                cycle_id="2026-12-01T15:30:10Z",
                scanned_at="2026-12-01T15:30:10+00:00",
                bar_ts="2026-12-01T14:30:00+00:00",
                symbol="NVDA",
                zscore=-1.6,
                decision=sl.DECISION_BUY_SENT,
                lag_s=10.0,
            )
        ],
    )

    eval_df, _ = al.load_audit_events(tmp_path / "scanner_evaluations.jsonl")
    assert len(eval_df) == 2
    freshness = al.summarize_data_freshness(eval_df)
    assert freshness.loc[0, "data_issues"] == 1
