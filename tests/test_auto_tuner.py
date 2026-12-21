"""Unit tests for causal per-symbol Kalman auto-tuner and Validation Gate."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from radar.backtest import (
    AutoTuneConfig,
    BacktestConfig,
    compute_objective_score,
    format_tune_report,
    format_tune_summary,
    run_backtest,
    tune_symbol_params,
    tune_watchlist_params,
)
from radar.backtest.tune_cli import main as tune_main
from radar.data import KalmanParamSet, MarketDataStore, SymbolParamsStore
from radar.quant import CrashGuardConfig, KalmanSignalGenerator


def _make_ohlcv_df(closes: np.ndarray, start: str = "2025-01-02") -> pd.DataFrame:
    idx = pd.date_range(start=start, periods=len(closes), freq="h", tz="UTC")
    opens = np.concatenate([[closes[0]], closes[:-1]])
    highs = np.maximum(opens, closes) * 1.002
    lows = np.minimum(opens, closes) * 0.998
    return pd.DataFrame(
        {
            "open": opens,
            "high": highs,
            "low": lows,
            "close": closes,
            "volume": np.full(len(closes), 100_000.0),
        },
        index=idx,
    )


def _make_synthetic_mean_reverting(n_bars: int = 600, seed: int = 7) -> tuple[pd.DataFrame, pd.DataFrame]:
    rng = np.random.default_rng(seed)
    t = np.arange(n_bars, dtype=float)
    # Mildly trending low-vol regime benchmark so HMM mostly stays in State 0/1
    spy_log_ret = 0.0002 + rng.normal(0.0, 0.003, size=n_bars)
    spy_close = 400.0 * np.exp(np.cumsum(spy_log_ret))
    # Smooth upward trend with sharp 1-bar dips that snap back over the next few bars
    base = 0.0008 * t
    shocks = np.zeros(n_bars, dtype=float)
    for idx in range(25, n_bars - 5, 22):
        shocks[idx] = -0.055
        shocks[idx + 1] = -0.015
        shocks[idx + 2] = -0.005
    target_close = 100.0 * np.exp(base + shocks)
    return _make_ohlcv_df(spy_close), _make_ohlcv_df(target_close)


def test_run_backtest_eval_end_idx_matches_truncated_frame() -> None:
    _, target_df = _make_synthetic_mean_reverting(n_bars=260, seed=3)
    kalman_out = KalmanSignalGenerator().transform_causal(target_df["close"])
    market_df = target_df[["open", "close"]].copy()
    market_df["kalman_zscore"] = kalman_out["kalman_zscore"]
    market_df["regime"] = 0

    cfg = BacktestConfig(timeframe="1h", slippage_rate=0.0005)
    sliced = run_backtest(
        market_df,
        eval_start_idx=40,
        eval_end_idx=180,
        config=cfg,
        use_hmm_filter=True,
        scenario_name="sliced",
    )
    truncated = run_backtest(
        market_df.iloc[:180],
        eval_start_idx=40,
        config=cfg,
        use_hmm_filter=True,
        scenario_name="truncated",
    )
    assert sliced.metrics == truncated.metrics
    assert len(sliced.equity_curve) == 140


def test_compute_objective_score_penalizes_overtrading() -> None:
    low_tr = {"sharpe_ratio": 1.2, "total_return_pct": 10.0, "max_drawdown_pct": -5.0, "num_trades": 5.0}
    high_tr = {"sharpe_ratio": 1.2, "total_return_pct": 10.0, "max_drawdown_pct": -5.0, "num_trades": 80.0}
    assert compute_objective_score(low_tr, objective="sharpe_dd", eval_bars=150) > compute_objective_score(
        high_tr, objective="sharpe_dd", eval_bars=150
    )


def test_auto_tuner_rejects_flat_no_signal_series() -> None:
    n_bars = 500
    spy_df = _make_ohlcv_df(np.linspace(400.0, 410.0, n_bars) + np.sin(np.arange(n_bars) * 0.2) * 0.5)
    flat_df = _make_ohlcv_df(np.full(n_bars, 100.0))
    hmm_out = pd.DataFrame(
        {
            "regime": np.zeros(n_bars, dtype=int),
            "prob_calm": np.ones(n_bars),
            "prob_noisy": np.zeros(n_bars),
            "prob_crash": np.zeros(n_bars),
        },
        index=spy_df.index,
    )
    cfg = AutoTuneConfig(
        timeframe="1h",
        min_train_bars=120,
        min_val_bars=60,
        kalman_process_vars=(5e-5, 1e-4),
        kalman_zscore_windows=(15, 20),
        entry_zscores=(-1.75, -1.5),
        exit_zscores=(0.75, 1.0),
    )
    res = tune_symbol_params(
        "FLAT",
        regime_symbol="SPY",
        config=cfg,
        regime_df=spy_df,
        target_df=flat_df,
        hmm_out=hmm_out,
    )
    assert not res.accepted
    assert res.profile.source == "fallback_default"
    assert res.profile.params == cfg.baseline_params
    assert "min_train_trades" in res.reason


def test_auto_tuner_accepts_strong_oos_candidate_and_formats_report() -> None:
    spy_df, target_df = _make_synthetic_mean_reverting(n_bars=560, seed=11)
    hmm_out = pd.DataFrame(
        {
            "regime": np.zeros(len(spy_df), dtype=int),
            "prob_calm": np.ones(len(spy_df)),
            "prob_noisy": np.zeros(len(spy_df)),
            "prob_crash": np.zeros(len(spy_df)),
        },
        index=spy_df.index,
    )
    # Intentionally weak baseline so a responsive tuned candidate cleanly clears the gate.
    weak_baseline = KalmanParamSet(
        kalman_process_var=1e-5,
        kalman_measurement_var=1e-3,
        kalman_zscore_window=40,
        entry_zscore=-3.0,
        exit_zscore=2.5,
    )
    cfg = AutoTuneConfig(
        timeframe="1h",
        min_train_bars=150,
        min_val_bars=100,
        min_train_trades=3,
        min_val_trades=2,
        min_val_improvement=0.05,
        kalman_process_vars=(5e-5, 1e-4, 2.5e-4),
        kalman_zscore_windows=(15, 20),
        entry_zscores=(-1.5, -1.25),
        exit_zscores=(0.75, 1.0),
        baseline_params=weak_baseline,
        crash_guard=CrashGuardConfig(enabled=False),
    )
    res = tune_symbol_params(
        "SYNTH",
        regime_symbol="SPY",
        config=cfg,
        regime_df=spy_df,
        target_df=target_df,
        hmm_out=hmm_out,
        updated_by="pytest",
    )
    assert res.accepted
    assert res.profile.source == "auto_tuned"
    assert res.profile.accepted
    assert res.profile.metrics is not None
    assert res.profile.metrics.val_score > res.profile.metrics.baseline_val_score
    assert "ACCEPTED (auto_tuned)" in format_tune_report(res)
    assert "SYNTH" in format_tune_summary([res])


def test_tune_watchlist_and_cli_dry_run_vs_apply(tmp_path: Path) -> None:
    spy_df, nvda_df = _make_synthetic_mean_reverting(n_bars=560, seed=5)
    store = MarketDataStore(data_dir=tmp_path, file_format="parquet")
    store.save("SPY", "1h", spy_df)
    store.save("XLK", "1h", spy_df)
    store.save("NVDA", "1h", nvda_df)

    params_store = SymbolParamsStore(state_path=tmp_path / "symbol_params.json")
    cfg = AutoTuneConfig(
        timeframe="1h",
        data_dir=tmp_path,
        file_format="parquet",
        min_train_bars=100,
        min_val_bars=60,
        min_train_trades=2,
        min_val_trades=1,
        kalman_process_vars=(5e-5, 1e-4),
        kalman_zscore_windows=(15, 20),
        entry_zscores=(-1.5, -1.25),
        exit_zscores=(0.75, 1.0),
    )
    results, failed = tune_watchlist_params(
        ("NVDA", "MISSING"),
        config=cfg,
        params_store=params_store,
        apply=True,
        updated_by="pytest",
    )
    assert len(results) == 1
    assert len(failed) == 1 and failed[0][0] == "MISSING"
    assert (tmp_path / "symbol_params.json").exists()

    # CLI --list and --reset
    tune_main(["--data-dir", str(tmp_path), "--timeframe", "1h", "--list"])
    tune_main(["--data-dir", str(tmp_path), "--timeframe", "1h", "--symbol", "NVDA", "--reset"])
    assert not (tmp_path / "symbol_params.json").exists()

    # CLI --dry-run must not write symbol_params.json
    tune_main(
        [
            "--data-dir",
            str(tmp_path),
            "--timeframe",
            "1h",
            "--symbol",
            "NVDA",
            "--min-train-bars",
            "100",
            "--min-val-bars",
            "60",
            "--dry-run",
        ]
    )
    assert not (tmp_path / "symbol_params.json").exists()


def test_auto_tune_config_validation() -> None:
    with pytest.raises(ValueError):
        AutoTuneConfig(objective="invalid")
    with pytest.raises(ValueError):
        AutoTuneConfig(train_ratio=0.95)
    with pytest.raises(ValueError):
        AutoTuneConfig(min_train_bars=10)


def test_auto_tuner_train_scores_invariant_to_validation_perturbation() -> None:
    spy_df, target_df = _make_synthetic_mean_reverting(n_bars=560, seed=19)
    hmm_out = pd.DataFrame(
        {
            "regime": np.zeros(len(spy_df), dtype=int),
            "prob_calm": np.ones(len(spy_df)),
            "prob_noisy": np.zeros(len(spy_df)),
            "prob_crash": np.zeros(len(spy_df)),
        },
        index=spy_df.index,
    )
    cfg = AutoTuneConfig(
        timeframe="1h",
        min_train_bars=150,
        min_val_bars=100,
        min_train_trades=3,
        min_val_trades=2,
        kalman_process_vars=(5e-5, 1e-4, 2.5e-4),
        kalman_zscore_windows=(15, 20),
        entry_zscores=(-1.5, -1.25),
        exit_zscores=(0.75, 1.0),
        crash_guard=CrashGuardConfig(enabled=False),
    )
    res_orig = tune_symbol_params(
        "LEAK",
        regime_symbol="SPY",
        config=cfg,
        regime_df=spy_df,
        target_df=target_df,
        hmm_out=hmm_out,
    )
    # Perturb only the holdout validation tail (last 120 bars < val_bars=168).
    perturbed_target = target_df.copy()
    scale = np.ones(len(perturbed_target), dtype=float)
    scale[-120:] = 0.72
    for col in ("open", "high", "low", "close"):
        perturbed_target[col] = perturbed_target[col].to_numpy(dtype=float) * scale

    res_pert = tune_symbol_params(
        "LEAK",
        regime_symbol="SPY",
        config=cfg,
        regime_df=spy_df,
        target_df=perturbed_target,
        hmm_out=hmm_out,
    )
    assert res_orig.best_candidate is not None
    assert res_pert.best_candidate is not None
    # Train-side metrics for any matching candidate selected in both runs must match identically.
    orig_by_params = {c.params: c for c in res_orig.top_candidates}
    pert_by_params = {c.params: c for c in res_pert.top_candidates}
    common = set(orig_by_params) & set(pert_by_params)
    assert common, "Expected overlapping Train-selected shortlist across val perturbation."
    for key in common:
        assert orig_by_params[key].train_score == pytest.approx(pert_by_params[key].train_score)
        assert orig_by_params[key].plateau_score == pytest.approx(pert_by_params[key].plateau_score)


def test_tune_watchlist_preserves_manual_and_falls_back_to_spy(tmp_path: Path) -> None:
    spy_df, nvda_df = _make_synthetic_mean_reverting(n_bars=560, seed=23)
    store = MarketDataStore(data_dir=tmp_path, file_format="parquet")
    # Save ONLY SPY (no XLK) so auto regime resolution must fall back cleanly to SPY.
    store.save("SPY", "1h", spy_df)
    store.save("NVDA", "1h", nvda_df)

    params_store = SymbolParamsStore(state_path=tmp_path / "symbol_params.json")
    pinned = KalmanParamSet(
        kalman_process_var=5e-5,
        kalman_measurement_var=1e-3,
        kalman_zscore_window=25,
        entry_zscore=-2.4,
        exit_zscore=1.3,
    )
    params_store.set_manual("NVDA", "1h", pinned, updated_by="pytest")

    cfg = AutoTuneConfig(
        timeframe="1h",
        data_dir=tmp_path,
        file_format="parquet",
        min_train_bars=100,
        min_val_bars=60,
        min_train_trades=2,
        min_val_trades=1,
        kalman_process_vars=(5e-5, 1e-4),
        kalman_zscore_windows=(15, 20),
        entry_zscores=(-1.5, -1.25),
        exit_zscores=(0.75, 1.0),
    )
    results, failed = tune_watchlist_params(
        ("NVDA", "SPY"),
        config=cfg,
        default_regime="SPY",
        params_store=params_store,
        apply=True,
        preserve_manual=True,
    )
    assert not failed
    assert len(results) == 2
    nvda_res = next(r for r in results if r.symbol == "NVDA")
    assert nvda_res.regime_symbol == "SPY"
    # Manual profile must remain untouched when preserve_manual=True
    nvda_saved = params_store.get_profile("NVDA", "1h")
    assert nvda_saved is not None
    assert nvda_saved.source == "manual"
    assert nvda_saved.params == pinned

    # With preserve_manual=False (--force), manual profile gets replaced
    tune_watchlist_params(
        ("NVDA",),
        config=cfg,
        default_regime="SPY",
        params_store=params_store,
        apply=True,
        preserve_manual=False,
    )
    nvda_after = params_store.get_profile("NVDA", "1h")
    assert nvda_after is not None
    assert nvda_after.source != "manual"

