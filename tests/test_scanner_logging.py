"""Unit tests for scanner_logging (rotating file logs, redaction, JSONL audit)."""

from __future__ import annotations

import logging
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

import radar.telemetry as sl


def test_secret_redaction_and_rotating_file_logging(tmp_path: Path) -> None:
    secret_url = "https://discord.com/api/webhooks/123456789/secret_token_abc"
    try:
        log_path = sl.configure_scanner_logging(
            log_dir=tmp_path,
            log_level="INFO",
            retention_days=7,
            enable_file_log=True,
        )
        # Re-configuring should remain idempotent (no duplicate lines).
        log_path = sl.configure_scanner_logging(
            log_dir=tmp_path,
            log_level="INFO",
            retention_days=7,
            enable_file_log=True,
        )
        assert log_path == tmp_path / sl.DEFAULT_TEXT_LOG_NAME

        test_logger = logging.getLogger("test_scanner_logging")
        test_logger.info("Webhook failure on %s", secret_url)
    finally:
        sl.close_scanner_logging_handlers()

    assert log_path is not None and log_path.exists()
    lines = log_path.read_text(encoding="utf-8").splitlines()
    matching = [line for line in lines if "Webhook failure on" in line]
    assert len(matching) == 1
    assert "secret_token_abc" not in matching[0]
    assert "<redacted-webhook-url>" in matching[0]


def test_configure_logging_no_file_log(tmp_path: Path) -> None:
    try:
        log_path = sl.configure_scanner_logging(
            log_dir=tmp_path,
            log_level="INFO",
            enable_file_log=False,
        )
        assert log_path is None
        assert not (tmp_path / sl.DEFAULT_TEXT_LOG_NAME).exists()
    finally:
        sl.close_scanner_logging_handlers()


def test_resolve_symbol_log_level_auto_switches_by_watchlist_size() -> None:
    # Small watchlist (<= 15): NO_SIGNAL is logged at INFO
    assert sl.resolve_symbol_log_level(sl.DECISION_NO_SIGNAL, watchlist_size=6) == logging.INFO
    assert sl.resolve_symbol_log_level(sl.DECISION_NO_SIGNAL, watchlist_size=15) == logging.INFO

    # Larger watchlist (> 15): NO_SIGNAL drops to DEBUG, actionable decisions stay INFO
    assert sl.resolve_symbol_log_level(sl.DECISION_NO_SIGNAL, watchlist_size=16) == logging.DEBUG
    assert sl.resolve_symbol_log_level(sl.DECISION_BUY_SENT, watchlist_size=30) == logging.INFO
    assert sl.resolve_symbol_log_level(sl.DECISION_BLOCKED_HMM_CRASH, watchlist_size=30) == logging.INFO
    assert sl.resolve_symbol_log_level(sl.DECISION_SUPPRESSED_COOLDOWN, watchlist_size=30) == logging.INFO
    assert sl.resolve_symbol_log_level(sl.DECISION_MISSING_DATA, watchlist_size=30) == logging.WARNING


def test_jsonl_audit_writer_handles_nan_and_io_errors(tmp_path: Path) -> None:
    audit_path = tmp_path / "nested" / "scanner_evaluations.jsonl"
    writer = sl.JsonlAuditWriter(audit_path)

    rec = sl.SymbolEvaluationRecord(
        cycle_id="2026-12-16T16:30:10Z",
        scanned_at_utc=datetime(2026, 12, 16, 16, 30, 10, tzinfo=timezone.utc),
        timeframe="1h",
        symbol="QQQI",
        dry_run=False,
        closed_bars=896,
        bar_timestamp_utc=pd.Timestamp("2026-12-16T15:30:00Z"),
        bar_close_utc=datetime(2026, 12, 16, 16, 30, 0, tzinfo=timezone.utc),
        bar_lag_seconds=10.0,
        bar_close=46.815,
        live_price=float("nan"),  # should serialize cleanly as null
        daily_change_pct=float("inf"),  # should serialize cleanly as null
        regime_symbol="SPY",
        regime_bar_timestamp_utc=pd.Timestamp("2026-12-16T15:30:00Z"),
        regime=1,
        regime_label="State 1: Di ngang nhieu loan (Noisy)",
        prob_calm=0.0,
        prob_noisy=0.999,
        prob_crash=0.001,
        regime_allows_long=True,
        kalman_trend=47.2556,
        kalman_zscore=-1.6747,
        trend_deviation_pct=-0.93,
        entry_zscore=-1.5,
        exit_zscore=1.0,
        alert_on_exit=False,
        decision=sl.DECISION_BUY_SENT,
        signal_type="BUY",
        cooldown_hours=4.0,
        cooldown_remaining_seconds=None,
        error_message="https://discord.com/api/webhooks/1/secret",
    )
    assert writer.write_record(rec) is True

    df = pd.read_json(audit_path, lines=True)
    assert len(df) == 1
    assert df.iloc[0]["symbol"] == "QQQI"
    assert df.iloc[0]["decision"] == sl.DECISION_BUY_SENT
    assert bool(pd.isna(df.iloc[0]["live_price"]))
    assert bool(pd.isna(df.iloc[0]["daily_change_pct"]))
    assert "<redacted-webhook-url>" in str(df.iloc[0]["error_message"])

    # Pointing writer at a directory path should fail gracefully without raising.
    bad_dir = tmp_path / "is_a_dir"
    bad_dir.mkdir()
    bad_writer = sl.JsonlAuditWriter(bad_dir)
    assert bad_writer.write_record(rec) is False


def test_jsonl_monthly_rotation_and_retention(tmp_path: Path) -> None:
    base_path = tmp_path / "scanner_evaluations.jsonl"
    writer = sl.JsonlAuditWriter(base_path, monthly_rotation=True, retention_months=2)

    for month in (9, 10, 11):
        hb = sl.HeartbeatAuditRecord(
            checked_at_utc=datetime(2026, month, 15, 14, 25, tzinfo=timezone.utc),
            healthy=True,
            token_status="OK",
            spy_price=500.0,
            api_latency_ms=50.0,
            market_open_today=True,
            timeframe="1h",
            dry_run=False,
            provider="alpaca",
        )
        assert writer.write_record(hb) is True

    files = sorted(p.name for p in tmp_path.glob("scanner_evaluations_*.jsonl"))
    assert files == ["scanner_evaluations_2026-10.jsonl", "scanner_evaluations_2026-11.jsonl"]
