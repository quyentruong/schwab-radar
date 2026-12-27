"""Unit tests for backtest_engine.py verifying causality, metrics, A/B gating, and plotting."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import radar.backtest as be
from radar.data import MarketDataStore


def _make_ohlcv(closes: np.ndarray, opens: np.ndarray | None = None, start: str = "2023-01-02") -> pd.DataFrame:
    """Build a synthetic UTC-indexed OHLCV DataFrame."""
    idx = pd.date_range(start=start, periods=len(closes), freq="B", tz="UTC", name="timestamp")
    open_arr = closes.copy() if opens is None else opens.copy()
    high_arr = np.maximum(open_arr, closes) * 1.005
    low_arr = np.minimum(open_arr, closes) * 0.995
    vol_arr = np.full(len(closes), 1_000_000.0)
    return pd.DataFrame(
        {
            "open": open_arr,
            "high": high_arr,
            "low": low_arr,
            "close": closes,
            "volume": vol_arr,
        },
        index=idx,
    )


def _generate_three_regime_prices(seed: int = 7) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Generate synthetic SPY & target prices spanning calm, noisy, and high-vol regimes."""
    rng = np.random.default_rng(seed)
    # 120 calm bull + 120 noisy sideways + 100 high-vol crash + 60 calm recovery = 400 bars
    r_calm_1 = rng.normal(0.0008, 0.005, size=120)
    r_noisy = rng.normal(0.0000, 0.015, size=120)
    r_crash = rng.normal(-0.0040, 0.035, size=100)
    r_calm_2 = rng.normal(0.0008, 0.005, size=60)
    spy_rets = np.concatenate([r_calm_1, r_noisy, r_crash, r_calm_2])
    spy_close = 400.0 * np.exp(np.cumsum(spy_rets))

    target_rets = 1.4 * spy_rets + rng.normal(0.0002, 0.012, size=len(spy_rets))
    target_close = 100.0 * np.exp(np.cumsum(target_rets))
    target_open = np.roll(target_close, 1) * (1.0 + rng.normal(0.0, 0.002, size=len(spy_rets)))
    target_open[0] = 100.0

    return _make_ohlcv(spy_close), _make_ohlcv(target_close, opens=target_open)


# ---------------------------------------------------------------------------
# Anti-Look-Ahead Bias (Causality) Tests
# ---------------------------------------------------------------------------


def test_truncation_invariance_zero_lookahead_bias() -> None:
    """Truncating future bars must NOT alter any past HMM, Kalman, or equity outputs."""
    spy_df, target_df = _generate_three_regime_prices(seed=11)
    cutoff = 310

    cfg = be.BacktestConfig(
        hmm_vol_window=15,
        hmm_min_train_bars=120,
        hmm_retrain_interval=20,
        hmm_window_type="expanding",
        kalman_zscore_window=15,
    )

    full_res = be.run_ab_comparison(cfg, regime_df=spy_df, target_df=target_df)
    trunc_res = be.run_ab_comparison(
        cfg,
        regime_df=spy_df.iloc[:cutoff],
        target_df=target_df.iloc[:cutoff],
    )

    assert full_res.eval_start_idx == trunc_res.eval_start_idx

    full_prefix = full_res.aligned_df.iloc[:cutoff]
    trunc_df = trunc_res.aligned_df

    np.testing.assert_array_equal(full_prefix["regime"].to_numpy(), trunc_df["regime"].to_numpy())
    np.testing.assert_allclose(
        full_prefix["kalman_trend"].to_numpy(),
        trunc_df["kalman_trend"].to_numpy(),
        rtol=1e-12,
        atol=1e-12,
    )
    np.testing.assert_allclose(
        full_prefix["kalman_zscore"].to_numpy(),
        trunc_df["kalman_zscore"].to_numpy(),
        rtol=1e-12,
        atol=1e-12,
        equal_nan=True,
    )

    eval_len = cutoff - trunc_res.eval_start_idx
    np.testing.assert_allclose(
        full_res.scenario_a.equity_curve.iloc[:eval_len].to_numpy(),
        trunc_res.scenario_a.equity_curve.to_numpy(),
        rtol=1e-12,
    )
    np.testing.assert_allclose(
        full_res.scenario_b.equity_curve.iloc[:eval_len].to_numpy(),
        trunc_res.scenario_b.equity_curve.to_numpy(),
        rtol=1e-12,
    )


def test_rolling_hmm_truncation_invariance() -> None:
    """Rolling-window HMM mode must also remain strictly truncation-invariant."""
    spy_df, _ = _generate_three_regime_prices(seed=23)
    cutoff = 320

    hmm = be.HMMRegimeFilter(
        vol_window=15,
        min_train_bars=100,
        retrain_interval=15,
        window_type="rolling",
        rolling_window=150,
    )
    out_full = hmm.transform_causal(spy_df["close"]).iloc[:cutoff]
    out_trunc = hmm.transform_causal(spy_df["close"].iloc[:cutoff])

    np.testing.assert_array_equal(out_full["regime"].to_numpy(), out_trunc["regime"].to_numpy())
    np.testing.assert_allclose(
        out_full["prob_crash"].to_numpy(),
        out_trunc["prob_crash"].to_numpy(),
        rtol=1e-12,
        equal_nan=True,
    )


def test_signal_uses_t_minus_1_and_executes_at_open_t() -> None:
    """Changing close[t] must NOT change whether an order is triggered at open[t]."""
    idx = pd.date_range("2025-01-01", periods=6, freq="B", tz="UTC", name="timestamp")
    base_df = pd.DataFrame(
        {
            "open": [100.0, 100.0, 100.0, 105.0, 110.0, 112.0],
            "high": [101.0, 101.0, 101.0, 106.0, 111.0, 113.0],
            "low": [99.0, 99.0, 99.0, 104.0, 109.0, 111.0],
            "close": [100.0, 100.0, 100.0, 106.0, 111.0, 112.0],
            "kalman_zscore": [0.0, -2.0, 0.0, 1.5, 0.0, 0.0],
            "regime": [0, 0, 0, 0, 0, 0],
        },
        index=idx,
    )
    perturbed_df = base_df.copy()
    # Perturb close[2] (same bar as BUY fill at open[2]) and zscore[2]
    perturbed_df.loc[idx[2], "close"] = 130.0
    perturbed_df.loc[idx[2], "kalman_zscore"] = 5.0

    cfg = be.BacktestConfig(slippage_rate=0.0005, initial_capital=10_000.0)
    res_base = be.run_backtest(base_df, eval_start_idx=2, config=cfg, use_hmm_filter=False, scenario_name="A")
    res_pert = be.run_backtest(perturbed_df, eval_start_idx=2, config=cfg, use_hmm_filter=False, scenario_name="A")

    assert res_base.signals.iloc[0]["action"] == "BUY"
    assert res_pert.signals.iloc[0]["action"] == "BUY"
    assert res_base.signals.iloc[0]["fill_price"] == pytest.approx(res_pert.signals.iloc[0]["fill_price"])


# ---------------------------------------------------------------------------
# Tier 1 & Tier 2 Component Tests
# ---------------------------------------------------------------------------


def test_hmm_canonical_state_ordering() -> None:
    """High-volatility crash segment should map to State 2 and calm segment to State 0."""
    spy_df, _ = _generate_three_regime_prices(seed=5)
    hmm = be.HMMRegimeFilter(
        vol_window=15,
        min_train_bars=120,
        retrain_interval=20,
        window_type="expanding",
    )
    out = hmm.transform_causal(spy_df["close"])

    # In the synthetic generator: bars 240..339 are high-vol crash, bars 360..399 are calm recovery.
    crash_regimes = out["regime"].iloc[265:335]
    calm_regimes = out["regime"].iloc[370:400]

    assert (crash_regimes == 2).mean() >= 0.75
    assert (calm_regimes == 0).mean() >= 0.60


def test_kalman_filter_validation_and_outputs() -> None:
    """KalmanSignalGenerator produces positive trends and rejects non-positive prices."""
    gen = be.KalmanSignalGenerator(process_var=1e-4, measurement_var=1e-3, zscore_window=10)
    prices = pd.Series(
        [100.0, 101.0, 102.0, 98.0, 97.0, 99.0, 103.0, 105.0],
        index=pd.date_range("2025-01-01", periods=8, freq="B", tz="UTC"),
    )
    out = gen.transform_causal(prices)
    assert np.all(out["kalman_trend"] > 0)
    assert np.isnan(out["kalman_zscore"].iloc[0])
    assert np.all(np.isfinite(out["kalman_zscore"].iloc[1:]))

    bad_prices = prices.copy()
    bad_prices.iloc[3] = 0.0
    with pytest.raises(ValueError):
        gen.transform_causal(bad_prices)


# ---------------------------------------------------------------------------
# Slippage, Metrics, and A/B Gating Tests
# ---------------------------------------------------------------------------


def test_slippage_and_metrics_exact_calculation() -> None:
    """Verify exact 0.05% two-way slippage, Total Return, MaxDD, and Win Rate."""
    idx = pd.date_range("2025-01-01", periods=6, freq="B", tz="UTC", name="timestamp")
    # Signal at t-1=1 (z=-2.0) -> BUY at open[2]=100 -> fill = 100.05
    # Signal at t-1=3 (z=+1.5) -> SELL at open[4]=110 -> fill = 110 * 0.9995 = 109.945
    market_df = pd.DataFrame(
        {
            "open": [100.0, 100.0, 100.0, 95.0, 110.0, 110.0],
            "high": [100.0, 100.0, 100.0, 95.0, 110.0, 110.0],
            "low": [100.0, 100.0, 95.0, 95.0, 110.0, 110.0],
            "close": [100.0, 100.0, 95.0, 105.0, 110.0, 110.0],
            "kalman_zscore": [0.0, -2.0, 0.0, 1.5, 0.0, 0.0],
            "regime": [0, 0, 0, 0, 0, 0],
        },
        index=idx,
    )

    cfg = be.BacktestConfig(
        entry_zscore=-1.5,
        exit_zscore=1.0,
        slippage_rate=0.0005,
        initial_capital=10_000.0,
    )
    res = be.run_backtest(
        market_df=market_df,
        eval_start_idx=2,
        config=cfg,
        use_hmm_filter=False,
        scenario_name="ExactTest",
    )

    assert len(res.trades) == 1
    trade = res.trades[0]
    expected_entry = 100.0 * 1.0005
    expected_exit = 110.0 * 0.9995
    expected_final = 10_000.0 * (expected_exit / expected_entry)
    expected_ret_pct = (expected_final / 10_000.0 - 1.0) * 100.0

    # At bar 2 close=95.0, equity = 10_000 * (95.0 / 100.05) -> drawdown from initial peak 10_000
    expected_dd_pct = ((95.0 / expected_entry) - 1.0) * 100.0

    assert trade.entry_price == pytest.approx(expected_entry)
    assert trade.exit_price == pytest.approx(expected_exit)
    assert res.metrics["final_equity"] == pytest.approx(expected_final)
    assert res.metrics["total_return_pct"] == pytest.approx(expected_ret_pct)
    assert res.metrics["max_drawdown_pct"] == pytest.approx(expected_dd_pct)
    assert res.metrics["win_rate_pct"] == pytest.approx(100.0)
    assert math.isfinite(res.metrics["sharpe_ratio"])


def test_ab_gating_blocks_buy_in_regime_2_and_optional_crash_exit() -> None:
    """Scenario B blocks BUY when regime[t-1]==2 whereas Scenario A buys normally."""
    idx = pd.date_range("2025-01-01", periods=6, freq="B", tz="UTC", name="timestamp")
    market_df = pd.DataFrame(
        {
            "open": [100.0, 100.0, 100.0, 90.0, 85.0, 95.0],
            "high": [100.0, 100.0, 100.0, 90.0, 85.0, 95.0],
            "low": [100.0, 100.0, 90.0, 85.0, 85.0, 95.0],
            "close": [100.0, 100.0, 90.0, 85.0, 95.0, 95.0],
            "kalman_zscore": [0.0, -2.0, 0.0, 0.0, 1.5, 0.0],
            "regime": [2, 2, 2, 0, 0, 0],
        },
        index=idx,
    )

    cfg = be.BacktestConfig(slippage_rate=0.0005, initial_capital=10_000.0)
    res_a = be.run_backtest(market_df, eval_start_idx=2, config=cfg, use_hmm_filter=False, scenario_name="A")
    res_b = be.run_backtest(market_df, eval_start_idx=2, config=cfg, use_hmm_filter=True, scenario_name="B")

    assert len(res_a.trades) == 1
    assert len(res_b.trades) == 0
    assert (res_b.signals["action"] == "BLOCKED_BUY").sum() == 1
    assert res_b.metrics["final_equity"] == pytest.approx(10_000.0)

    # Also test exit_on_crash_regime=True exits an open position when regime switches to 2
    crash_exit_df = market_df.copy()
    crash_exit_df["regime"] = [0, 0, 2, 2, 0, 0]  # Buy at t=2 (regime[1]=0), crash at t=2 -> exit at t=3
    cfg_exit = be.BacktestConfig(slippage_rate=0.0005, initial_capital=10_000.0, exit_on_crash_regime=True)
    res_b_exit = be.run_backtest(crash_exit_df, eval_start_idx=2, config=cfg_exit, use_hmm_filter=True, scenario_name="B-Exit")
    assert len(res_b_exit.trades) == 1
    assert res_b_exit.trades[0].exit_reason == "hmm_crash_exit"


def test_plotting_creates_output_png(tmp_path: Path) -> None:
    """plot_backtest_results writes a valid non-empty PNG chart."""
    spy_df, target_df = _generate_three_regime_prices(seed=19)
    cfg = be.BacktestConfig(
        target_symbol="TEST",
        regime_symbol="SPY",
        hmm_vol_window=15,
        hmm_min_train_bars=120,
        hmm_retrain_interval=20,
        output_dir=tmp_path,
    )
    result = be.run_ab_comparison(cfg, regime_df=spy_df, target_df=target_df)
    out_file = be.plot_backtest_results(result)
    out_file_vi = be.plot_backtest_results(
        result, output_path=tmp_path / "backtest_vi.png", lang="vi"
    )

    assert out_file.exists()
    assert out_file.stat().st_size > 10_000
    assert out_file_vi.exists()
    assert out_file_vi.stat().st_size > 10_000
    report = be.format_ab_report(result)
    assert "Scenario A (Kalman Only)" in report
    assert "Scenario B (HMM + Kalman)" in report


def test_resolve_hmm_min_train_bars_adapts_safely() -> None:
    assert be.resolve_hmm_min_train_bars(252, total_bars=500, vol_window=20, min_eval_bars=20) == 252
    assert be.resolve_hmm_min_train_bars(252, total_bars=150, vol_window=20, min_eval_bars=1) == 128
    with pytest.raises(ValueError, match="Insufficient bars"):
        be.resolve_hmm_min_train_bars(252, total_bars=40, vol_window=20, min_eval_bars=1)


def test_resolve_target_symbols_and_cli_args(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """CLI symbol resolution supports --symbol, --symbols, and DEFAULT_WATCHLIST."""
    assert be.resolve_target_symbols(symbol=" nvda ") == ("NVDA",)
    assert be.resolve_target_symbols(symbols=["qqq", "NVDA", "qqq"]) == ("QQQ", "NVDA")
    assert be.resolve_target_symbols(symbols=["qqq,nvda", "AAPL"]) == ("QQQ", "NVDA", "AAPL")

    with pytest.raises(ValueError, match="cannot be empty"):
        be.resolve_target_symbols(symbols=[" , "])

    with pytest.raises(ValueError, match="not both"):
        be.resolve_target_symbols(symbol="NVDA", symbols=["QQQ"])

    env_file = tmp_path / ".env"
    env_file.write_text("DEFAULT_WATCHLIST=SPY,TSLA,AMD\n", encoding="utf-8")
    assert be.resolve_target_symbols(env_path=env_file) == ("SPY", "TSLA", "AMD")

    monkeypatch.setenv("DEFAULT_WATCHLIST", "SPY,META")
    args = be.parse_args([])
    assert args.symbol is None
    assert args.symbols is None
    assert be.resolve_target_symbols(symbol=args.symbol, symbols=args.symbols) == ("SPY", "META")

    with pytest.raises(SystemExit):
        be.parse_args(["--symbol", "NVDA", "--symbols", "QQQ"])


def test_resolve_plot_output_path(tmp_path: Path) -> None:
    """Multi-symbol custom --output paths avoid overwriting earlier charts."""
    assert be._resolve_plot_output_path(None, "NVDA", "1d", multi_symbol=True) is None
    assert be._resolve_plot_output_path("outputs/one.png", "NVDA", "1d", multi_symbol=False) == "outputs/one.png"

    per_sym = be._resolve_plot_output_path(str(tmp_path / "custom.png"), "QQQ", "1d", multi_symbol=True)
    assert per_sym == tmp_path / "custom_QQQ.png"

    out_dir = tmp_path / "charts"
    out_dir.mkdir()
    dir_path = be._resolve_plot_output_path(str(out_dir), "AAPL", "1h", multi_symbol=True)
    assert dir_path == out_dir / "backtest_AAPL_1h.png"


def test_main_runs_default_watchlist_and_prints_summary(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Running main() without --symbol/--symbols backtests DEFAULT_WATCHLIST end-to-end."""
    data_dir = tmp_path / "data"
    out_dir = tmp_path / "outputs"
    out_dir.mkdir()

    spy_df, qqq_df = _generate_three_regime_prices(seed=23)
    store = MarketDataStore(data_dir=data_dir, file_format="csv")
    store.save("SPY", "1d", spy_df)
    store.save("QQQ", "1d", qqq_df)

    monkeypatch.setenv("DEFAULT_WATCHLIST", "SPY,QQQ")
    be.main(
        [
            "--data-dir",
            str(data_dir),
            "--format",
            "csv",
            "--min-train-bars",
            "120",
            "--retrain-interval",
            "20",
            "--output",
            str(out_dir),
        ]
    )

    stdout = capsys.readouterr().out
    assert "WATCHLIST SUMMARY (2 symbols | Timeframe: 1d)" in stdout
    assert (out_dir / "backtest_SPY_1d.png").exists()
    assert (out_dir / "backtest_QQQ_1d.png").exists()

    # Partial failure in multi-symbol run still completes valid symbols before exiting non-zero.
    monkeypatch.setenv("DEFAULT_WATCHLIST", "QQQ,MISSING")
    with pytest.raises(SystemExit, match="MISSING"):
        be.main(
            [
                "--data-dir",
                str(data_dir),
                "--format",
                "csv",
                "--min-train-bars",
                "120",
                "--retrain-interval",
                "20",
                "--output",
                str(out_dir),
            ]
        )
    partial_out = capsys.readouterr().out
    assert "Target: QQQ" in partial_out


def test_hmm_sanitizes_degenerate_zero_sum_transmat_row(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Zero-sum transmat_ rows after EM fit must not crash predict_proba or step()."""
    from hmmlearn.hmm import GaussianHMM

    from radar.quant.hmm import (
        HMMRegimeFilter,
        _has_valid_prob_matrices,
        _sanitize_hmm_probs,
    )

    real_fit = GaussianHMM.fit
    call_count = 0

    def _degenerate_fit(
        self: GaussianHMM, X: np.ndarray, lengths: object = None
    ) -> GaussianHMM:
        nonlocal call_count
        call_count += 1
        real_fit(self, X)
        # Simulate hmmlearn's zero-sum outgoing row bug on both full and diag fits.
        bad = np.asarray(self.transmat_, dtype=float).copy()
        bad[2, :] = 0.0
        self.transmat_ = bad
        self.startprob_ = np.array([0.0, 0.0, 0.0], dtype=float)
        return self

    monkeypatch.setattr(GaussianHMM, "fit", _degenerate_fit)

    spy_df, _ = _generate_three_regime_prices(seed=7)
    hmm = HMMRegimeFilter(vol_window=10, min_train_bars=60, retrain_interval=20)
    out = hmm.transform_causal(spy_df["close"].iloc[:120])

    valid = out[out["regime"] >= 0]
    assert not valid.empty
    assert call_count >= 2  # Retried diag fallback before sanitizing
    prob_sums = valid[["prob_calm", "prob_noisy", "prob_crash"]].sum(axis=1)
    assert np.allclose(prob_sums.to_numpy(dtype=float), 1.0, atol=1e-6)

    dummy = GaussianHMM(n_components=3)
    dummy.startprob_ = np.array([0.0, 0.0, 0.0])
    dummy.transmat_ = np.array([[0.8, 0.2, 0.0], [0.1, 0.9, 0.0], [0.0, 0.0, 0.0]])
    assert _has_valid_prob_matrices(dummy) is False
    _sanitize_hmm_probs(dummy, 3)
    assert _has_valid_prob_matrices(dummy) is True
    assert np.allclose(dummy.transmat_.sum(axis=1), 1.0)
    assert np.isclose(dummy.startprob_.sum(), 1.0)


def test_backtest_cli_auto_regime_mapping_and_summary_column(tmp_path: Path) -> None:
    import radar.backtest.cli as bt_cli
    from radar.data import RegimeMapStore

    store = RegimeMapStore(state_path=tmp_path / "regime_map.json")
    assert bt_cli._resolve_backtest_regime_symbol("auto", "FIS", regime_store=store) == "XLF"
    assert bt_cli._resolve_backtest_regime_symbol("auto", "BA", regime_store=store) == "XLI"
    assert bt_cli._resolve_backtest_regime_symbol("SPY", "FIS", regime_store=store) == "SPY"
    assert bt_cli._resolve_backtest_regime_symbol(None, "NVDA", regime_store=store) == "XLK"

    # Verify format_watchlist_summary displays the Regime column.
    idx = pd.date_range("2025-01-01", periods=2, tz="UTC")
    empty_df = pd.DataFrame({"regime": [0, 0]}, index=idx)
    dummy_metrics = {
        "total_return_pct": 1.0,
        "sharpe_ratio": 0.5,
        "max_drawdown_pct": -1.0,
        "win_rate_pct": 50.0,
        "num_trades": 1.0,
        "exposure_pct": 25.0,
        "final_equity": 101_000.0,
    }
    res = be.ABComparisonResult(
        config=be.BacktestConfig(target_symbol="FIS", regime_symbol="XLF", timeframe="1d"),
        aligned_df=empty_df,
        eval_start_idx=0,
        scenario_a=be.BacktestResult("A", pd.Series([100.0, 101.0], index=idx), [], pd.DataFrame({"action": []}), dummy_metrics),
        scenario_b=be.BacktestResult("B", pd.Series([100.0, 101.0], index=idx), [], pd.DataFrame({"action": []}), dummy_metrics),
        buy_and_hold=be.BacktestResult("BH", pd.Series([100.0, 101.0], index=idx), [], pd.DataFrame({"action": []}), dummy_metrics),
    )
    summary_text = be.format_watchlist_summary([res])
    assert "Regime" in summary_text
    assert "XLF" in summary_text


def test_bull_exit_truncation_invariance_and_profit_ride_backtest() -> None:
    """BullExitEvaluator must be truncation-invariant and let Scenario B ride bull winners."""
    spy_df, target_df = _generate_three_regime_prices(seed=17)
    kalman_out = be.KalmanSignalGenerator(zscore_window=15).transform_causal(
        target_df["close"]
    )
    evaluator = be.BullExitEvaluator(be.BullExitConfig())

    cutoff = 250
    full_bull = evaluator.transform_causal(
        target_df=target_df,
        kalman_trend=kalman_out["kalman_trend"],
        regime_df=spy_df,
    )
    trunc_bull = evaluator.transform_causal(
        target_df=target_df.iloc[:cutoff],
        kalman_trend=kalman_out["kalman_trend"].iloc[:cutoff],
        regime_df=spy_df.iloc[:cutoff],
    )
    np.testing.assert_array_equal(
        full_bull["regime_above_sma"].iloc[:cutoff].to_numpy(),
        trunc_bull["regime_above_sma"].to_numpy(),
    )
    np.testing.assert_array_equal(
        full_bull["kalman_trend_rising"].iloc[:cutoff].to_numpy(),
        trunc_bull["kalman_trend_rising"].to_numpy(),
    )

    bull_cfg = be.BullExitConfig(exit_z_boost=0.75, max_exit_zscore=2.5)
    # 1. Bull active at Z=+1.30 (above base 1.0, below 1.75) -> hold & arm Profit-Ride
    dec_hold = be.evaluate_bull_exit(
        config=bull_cfg,
        base_exit_zscore=1.0,
        zscore=1.30,
        regime=0,
        prob_calm=0.90,
        prob_crash=0.02,
        regime_above_sma=True,
        kalman_trend_rising=True,
        current_close=105.0,
        kalman_trend=102.0,
    )
    assert dec_hold.bull_active is True
    assert dec_hold.effective_exit_zscore == pytest.approx(1.75)
    assert dec_hold.should_exit is False
    assert dec_hold.profit_ride_armed is True
    assert dec_hold.holding_ride_active is True

    # 2. Climax blow-off Z=+1.85 >= 1.75 -> bull_climax_exit
    dec_climax = be.evaluate_bull_exit(
        config=bull_cfg,
        base_exit_zscore=1.0,
        zscore=1.85,
        regime=0,
        prob_calm=0.90,
        prob_crash=0.02,
        regime_above_sma=True,
        kalman_trend_rising=True,
        profit_ride_armed=True,
    )
    assert dec_climax.should_exit is True
    assert dec_climax.exit_reason == "bull_climax_exit"

    # 3. Armed position breaks below Kalman trend with Z <= 0 -> bull_trend_lock_exit
    dec_trend_lock = be.evaluate_bull_exit(
        config=bull_cfg,
        base_exit_zscore=1.0,
        zscore=-0.10,
        regime=0,
        prob_calm=0.88,
        prob_crash=0.03,
        regime_above_sma=True,
        kalman_trend_rising=True,
        current_close=103.5,
        kalman_trend=104.0,
        profit_ride_armed=True,
    )
    assert dec_trend_lock.should_exit is True
    assert dec_trend_lock.exit_reason == "bull_trend_lock_exit"

    # 4. Bad news veto on armed position -> immediate bull_event_lock_exit
    dec_news_veto = be.evaluate_bull_exit(
        config=bull_cfg,
        base_exit_zscore=1.0,
        zscore=0.45,
        regime=0,
        prob_calm=0.90,
        prob_crash=0.02,
        profit_ride_armed=True,
        news_clean=False,
        news_veto_reason="bad_news:NVDA",
    )
    assert dec_news_veto.bull_active is False
    assert dec_news_veto.effective_exit_zscore == pytest.approx(1.0)
    assert dec_news_veto.should_exit is True
    assert dec_news_veto.exit_reason == "bull_event_lock_exit"

    # 4b. Armed position pulls back >= 2.0 * ATR from peak -> bull_atr_lock_exit
    dec_atr_lock = be.evaluate_bull_exit(
        config=be.BullExitConfig(exit_z_boost=0.75, profit_ride_trailing_atr_mult=2.0),
        base_exit_zscore=1.0,
        zscore=0.25,
        regime=0,
        prob_calm=0.90,
        prob_crash=0.02,
        regime_above_sma=True,
        kalman_trend_rising=True,
        current_close=114.0,
        kalman_trend=110.0,
        peak_close=120.0,
        entry_atr=3.0,
        profit_ride_armed=True,
    )
    assert dec_atr_lock.should_exit is True
    assert dec_atr_lock.exit_reason == "bull_atr_lock_exit"

    # 5. Synthetic backtest: Bull Exit holds through Z=+1.25 at bar 3 and captures rally to 120 at bar 5
    idx = pd.date_range("2025-01-01", periods=7, freq="B", tz="UTC", name="timestamp")
    market_df = pd.DataFrame(
        {
            "open": [100.0, 100.0, 100.0, 106.0, 108.0, 120.0, 120.0],
            "high": [100.5, 100.5, 106.0, 108.5, 120.5, 121.0, 121.0],
            "low": [99.5, 99.5, 99.5, 105.5, 107.5, 119.5, 119.5],
            "close": [100.0, 100.0, 105.0, 108.0, 119.0, 120.0, 120.0],
            "kalman_zscore": [0.0, -2.0, 0.4, 1.25, 1.90, 0.2, 0.0],
            "kalman_trend": [100.0, 100.0, 101.0, 103.0, 107.0, 110.0, 112.0],
            "regime": [0, 0, 0, 0, 0, 0, 0],
            "prob_calm": [0.9, 0.9, 0.9, 0.9, 0.9, 0.9, 0.9],
            "prob_crash": [0.01, 0.01, 0.01, 0.01, 0.01, 0.01, 0.01],
            "regime_above_sma": [True] * 7,
            "kalman_trend_rising": [True] * 7,
        },
        index=idx,
    )
    cfg_bull_on = be.BacktestConfig(
        entry_zscore=-1.5,
        exit_zscore=1.0,
        slippage_rate=0.0,
        initial_capital=10_000.0,
        bull_exit=be.BullExitConfig(enabled=True, exit_z_boost=0.75),
    )
    cfg_bull_off = be.BacktestConfig(
        entry_zscore=-1.5,
        exit_zscore=1.0,
        slippage_rate=0.0,
        initial_capital=10_000.0,
        bull_exit=be.BullExitConfig(enabled=False),
    )
    res_on = be.run_backtest(
        market_df, eval_start_idx=2, config=cfg_bull_on, use_hmm_filter=True, scenario_name="B-On"
    )
    res_off = be.run_backtest(
        market_df, eval_start_idx=2, config=cfg_bull_off, use_hmm_filter=True, scenario_name="B-Off"
    )
    assert len(res_off.trades) == 1
    assert res_off.trades[0].exit_price == pytest.approx(108.0)
    assert res_off.trades[0].exit_reason == "kalman_exit"

    assert len(res_on.trades) == 1
    assert res_on.trades[0].exit_price == pytest.approx(120.0)
    assert res_on.trades[0].exit_reason == "bull_climax_exit"
    assert res_on.metrics["total_return_pct"] > res_off.metrics["total_return_pct"]


