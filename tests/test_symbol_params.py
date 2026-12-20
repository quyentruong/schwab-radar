"""Unit tests for atomic per-symbol Kalman parameter store and precedence rules."""

from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

from radar.data import (
    KalmanParamSet,
    SymbolParamProfile,
    SymbolParamsStore,
    TuneMetricsSnapshot,
)


def _sample_metrics() -> TuneMetricsSnapshot:
    return TuneMetricsSnapshot(
        objective="sharpe_dd",
        train_score=1.4,
        train_sharpe=1.5,
        train_return_pct=12.0,
        train_max_dd_pct=-6.0,
        train_trades=8,
        val_score=0.9,
        val_sharpe=1.0,
        val_return_pct=5.5,
        val_max_dd_pct=-4.2,
        val_trades=4,
        baseline_val_score=0.3,
        baseline_val_sharpe=0.35,
        baseline_val_return_pct=1.8,
        baseline_val_max_dd_pct=-5.1,
        baseline_val_trades=3,
        total_bars=800,
        train_bars=380,
        val_bars=168,
    )


def test_kalman_param_set_validation() -> None:
    p = KalmanParamSet(
        kalman_process_var=5e-5,
        kalman_measurement_var=1e-3,
        kalman_zscore_window=15,
        entry_zscore=-2.0,
        exit_zscore=0.75,
    )
    assert p.qr_ratio == pytest.approx(0.05)

    with pytest.raises(ValueError):
        KalmanParamSet(kalman_process_var=0.0)
    with pytest.raises(ValueError):
        KalmanParamSet(kalman_measurement_var=-1e-3)
    with pytest.raises(ValueError):
        KalmanParamSet(kalman_zscore_window=4)
    with pytest.raises(ValueError):
        KalmanParamSet(entry_zscore=1.0, exit_zscore=0.5)
    with pytest.raises(ValueError):
        KalmanParamSet(entry_zscore=1.0, exit_zscore=1.0)


def test_store_persist_hot_reload_and_precedence(tmp_path: Path) -> None:
    state_path = tmp_path / "symbol_params.json"
    writer = SymbolParamsStore(state_path=state_path)
    reader = SymbolParamsStore(state_path=state_path)

    defaults = KalmanParamSet()
    assert reader.resolve("NVDA", "1h", defaults).source == "default"

    tuned_params = KalmanParamSet(
        kalman_process_var=2.5e-4,
        kalman_measurement_var=1e-3,
        kalman_zscore_window=15,
        entry_zscore=-1.75,
        exit_zscore=1.25,
    )
    now = datetime.now(timezone.utc)
    writer.save_profile(
        SymbolParamProfile(
            symbol="NVDA",
            timeframe="1h",
            params=tuned_params,
            source="auto_tuned",
            accepted=True,
            updated_at_utc=now.isoformat(),
            reason="Accepted in test",
            regime_symbol="XLK",
            metrics=_sample_metrics(),
        )
    )

    # Hot-reload without creating a new store instance
    resolved = reader.resolve("nvda", "1h", defaults, now_utc=now)
    assert resolved.source == "auto_tuned"
    assert resolved.params == tuned_params
    assert not resolved.is_stale
    assert resolved.profile is not None
    assert resolved.profile.metrics is not None
    assert resolved.profile.metrics.val_trades == 4

    # Different timeframe must remain isolated
    assert reader.resolve("NVDA", "1d", defaults).source == "default"

    # Explicit command override takes precedence over auto_tuned
    overridden = reader.resolve(
        "NVDA",
        "1h",
        defaults,
        overrides={"entry_zscore": -2.25},
        now_utc=now,
    )
    assert overridden.source == "override"
    assert overridden.params.entry_zscore == pytest.approx(-2.25)
    assert overridden.params.kalman_process_var == pytest.approx(2.5e-4)

    # Manual profile takes precedence over auto_tuned
    manual_params = KalmanParamSet(
        kalman_process_var=5e-5,
        kalman_measurement_var=1e-3,
        kalman_zscore_window=30,
        entry_zscore=-2.0,
        exit_zscore=0.5,
    )
    writer.set_manual("NVDA", "1h", manual_params, updated_by="discord:123")
    manual_res = reader.resolve("NVDA", "1h", defaults, now_utc=now)
    assert manual_res.source == "manual"
    assert manual_res.params == manual_params

    # Fallback profile keeps default params active
    writer.save_profile(
        SymbolParamProfile(
            symbol="FIS",
            timeframe="1h",
            params=tuned_params,
            source="fallback_default",
            accepted=False,
            updated_at_utc=now.isoformat(),
            reason="Rejected by OOS gate",
        )
    )
    fb_res = reader.resolve("FIS", "1h", defaults, now_utc=now)
    assert fb_res.source == "fallback_default"
    assert fb_res.params == defaults


def test_store_staleness_detection_and_delete(tmp_path: Path) -> None:
    state_path = tmp_path / "symbol_params.json"
    store = SymbolParamsStore(state_path=state_path)
    old_ts = (datetime.now(timezone.utc) - timedelta(days=45)).isoformat()
    store.save_profile(
        SymbolParamProfile(
            symbol="AAPL",
            timeframe="1h",
            params=KalmanParamSet(entry_zscore=-1.75),
            source="auto_tuned",
            accepted=True,
            updated_at_utc=old_ts,
        )
    )
    resolved = store.resolve("AAPL", "1h", KalmanParamSet(), stale_after_days=30.0)
    assert resolved.is_stale
    assert resolved.age_days is not None and resolved.age_days >= 44.0

    # Delete removes profile and cleans up JSON file when empty
    assert store.delete_profile("AAPL", timeframe="1h") == 1
    assert not state_path.exists()


def test_store_ignores_corrupted_json(tmp_path: Path) -> None:
    state_path = tmp_path / "symbol_params.json"
    state_path.write_text("{not valid json", encoding="utf-8")
    store = SymbolParamsStore(state_path=state_path)
    assert store.list_profiles() == {}
    assert store.resolve("NVDA", "1h", KalmanParamSet()).source == "default"

    state_path.write_text(
        json.dumps({"profiles": {"BAD": {"symbol": "BAD", "timeframe": "1h"}}}),
        encoding="utf-8",
    )
    assert store.list_profiles() == {}
