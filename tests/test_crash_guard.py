"""Unit tests for Layer 1 causal CrashGuard and backtest/scanner parity."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from radar.backtest.engine import run_backtest
from radar.backtest.models import BacktestConfig
from radar.quant import (
    CrashGuardConfig,
    CrashGuardEvaluator,
    evaluate_crash_exit,
    evaluate_entry_guard,
)


def _make_ohlcv(
    closes: np.ndarray,
    *,
    opens: np.ndarray | None = None,
    highs: np.ndarray | None = None,
    lows: np.ndarray | None = None,
    volumes: np.ndarray | None = None,
    start: str = "2025-01-02",
) -> pd.DataFrame:
    idx = pd.date_range(start=start, periods=len(closes), freq="B", tz="UTC")
    idx.name = "timestamp"
    op = closes.copy() if opens is None else opens
    hi = np.maximum(op, closes) * 1.005 if highs is None else highs
    lo = np.minimum(op, closes) * 0.995 if lows is None else lows
    vol = np.full(len(closes), 1_000_000.0) if volumes is None else volumes
    return pd.DataFrame(
        {"open": op, "high": hi, "low": lo, "close": closes, "volume": vol},
        index=idx,
    )


def test_crash_guard_truncation_invariance() -> None:
    """CrashGuard outputs at bar t must not change when future bars are appended."""
    rng = np.random.default_rng(7)
    n_total = 120
    rets = rng.normal(0.0005, 0.01, size=n_total)
    rets[55] = -0.06  # idiosyncratic shock
    rets[80] = -0.04  # another shock
    closes = 100.0 * np.exp(np.cumsum(rets))
    opens = closes * (1.0 + rng.normal(0.0, 0.003, size=n_total))
    opens[55] = closes[54] * 0.955  # gap down
    volumes = np.full(n_total, 1_000_000.0)
    volumes[55] = 4_000_000.0
    target_df = _make_ohlcv(closes, opens=opens, volumes=volumes)

    reg_rets = rng.normal(0.0003, 0.008, size=n_total)
    reg_rets[90] = -0.032  # market circuit breaker
    reg_closes = 500.0 * np.exp(np.cumsum(reg_rets))
    regime_df = _make_ohlcv(reg_closes)

    evaluator = CrashGuardEvaluator(CrashGuardConfig(shock_cooldown_bars=3))
    full_out = evaluator.transform_causal(target_df, regime_df)

    for cutoff in (40, 56, 60, 91, 100):
        trunc_out = evaluator.transform_causal(
            target_df.iloc[:cutoff], regime_df.iloc[:cutoff]
        )
        pd.testing.assert_frame_equal(
            full_out.iloc[:cutoff],
            trunc_out,
            check_dtype=False,
        )


def test_stock_gap_down_and_cooldown_bars() -> None:
    n = 40
    closes = np.full(n, 100.0)
    opens = np.full(n, 100.0)
    # Shock bar at index 25: -4% gap down, closes below prev close
    opens[25] = 96.0
    closes[25] = 95.5
    closes[26:] = 96.0
    opens[26:] = 96.0
    df = _make_ohlcv(closes, opens=opens)

    out = CrashGuardEvaluator(
        CrashGuardConfig(shock_gap_down_pct=0.03, shock_cooldown_bars=3)
    ).transform_causal(df)
    assert bool(out.iloc[24]["shock_cooldown_active"]) is False
    assert bool(out.iloc[25]["stock_shock"]) is True
    assert "gap_down" in str(out.iloc[25]["shock_reason"])
    # Shock bar + next 3 bars remain frozen
    for i in (25, 26, 27, 28):
        assert bool(out.iloc[i]["shock_cooldown_active"]) is True
    assert bool(out.iloc[29]["shock_cooldown_active"]) is False


def test_volume_climax_and_atr_crash() -> None:
    n = 40
    closes = np.linspace(100.0, 103.0, n)
    volumes = np.full(n, 1_000_000.0)
    # Bar 30: moderate drop (~1.8 * ATR) with 3x volume spike -> volume_climax
    highs = closes + 0.5
    lows = closes - 0.5
    closes[30] = closes[29] - 1.8
    highs[30] = closes[29]
    lows[30] = closes[30] - 0.1
    volumes[30] = 3_200_000.0
    df = _make_ohlcv(closes, highs=highs, lows=lows, volumes=volumes)

    out = CrashGuardEvaluator(CrashGuardConfig(shock_cooldown_bars=2)).transform_causal(df)
    assert bool(out.iloc[30]["stock_shock"]) is True
    assert "volume_climax" in str(out.iloc[30]["shock_reason"])


def test_market_shock_circuit_breaker_1bar_and_3bar() -> None:
    n = 40
    target = _make_ohlcv(np.full(n, 100.0))
    reg_closes = np.full(n, 500.0)
    # 1-bar drop >= 2.5% at bar 15
    reg_closes[15] = 485.0
    # 3-bar cumulative drop >= 4% at bar 28
    reg_closes[26] = 490.0
    reg_closes[27] = 483.0
    reg_closes[28] = 475.0
    reg_closes[29:] = 475.0
    regime = _make_ohlcv(reg_closes)

    out = CrashGuardEvaluator(CrashGuardConfig(shock_cooldown_bars=2)).transform_causal(
        target, regime
    )
    assert bool(out.iloc[15]["market_shock"]) is True
    assert bool(out.iloc[16]["shock_cooldown_active"]) is True
    assert bool(out.iloc[28]["market_shock"]) is True

    # Duplicate / unsorted regime timestamps must not raise during reindex + ffill
    dup_regime = pd.concat([regime.iloc[::-1], regime.iloc[[15]]])
    out_dup = CrashGuardEvaluator(CrashGuardConfig(shock_cooldown_bars=2)).transform_causal(
        target, dup_regime
    )
    assert bool(out_dup.iloc[15]["market_shock"]) is True


def test_evaluate_entry_guard_rules() -> None:
    cfg = CrashGuardConfig(
        enabled=True,
        hmm_crash_prob_threshold=0.40,
        shock_gap_down_pct=0.03,
        min_entry_zscore=-3.5,
    )
    # Allowed in calm regime with normal z-score
    assert evaluate_entry_guard(
        config=cfg, regime=0, prob_crash=0.05, zscore=-1.8
    ) == (True, None)

    # Blocked by soft prob_crash even while regime == 1
    allowed, reason = evaluate_entry_guard(
        config=cfg, regime=1, prob_crash=0.45, zscore=-1.8
    )
    assert allowed is False
    assert reason == "hmm_prob_crash"

    # Blocked by shock cooldown
    allowed, reason = evaluate_entry_guard(
        config=cfg,
        regime=0,
        prob_crash=0.05,
        zscore=-1.8,
        shock_cooldown_active=True,
        shock_reason="gap_down",
    )
    assert allowed is False
    assert reason == "shock_cooldown:gap_down"

    # Blocked by falling-knife Z floor
    allowed, reason = evaluate_entry_guard(
        config=cfg, regime=0, prob_crash=0.05, zscore=-4.2
    )
    assert allowed is False
    assert reason == "zscore_floor"

    # Blocked by live quote drop
    allowed, reason = evaluate_entry_guard(
        config=cfg,
        regime=0,
        prob_crash=0.05,
        zscore=-1.8,
        live_daily_change_pct=-3.8,
    )
    assert allowed is False
    assert reason == "live_gap_down"


def test_evaluate_crash_exit_and_backtest_atr_stop() -> None:
    cfg = CrashGuardConfig(
        enabled=True,
        hmm_crash_exit_prob_threshold=0.60,
        exit_on_shock=True,
        stop_loss_atr_mult=3.0,
    )
    assert evaluate_crash_exit(
        config=cfg,
        exit_on_crash_regime=True,
        regime=1,
        prob_crash=0.65,
    ) == (True, "hmm_crash_exit")
    assert evaluate_crash_exit(
        config=cfg,
        exit_on_crash_regime=False,
        regime=0,
        prob_crash=0.1,
        stock_shock=True,
    ) == (True, "shock_exit")
    assert evaluate_crash_exit(
        config=cfg,
        exit_on_crash_regime=False,
        regime=0,
        prob_crash=0.1,
        current_close=93.0,
        peak_close=100.0,
        entry_atr=2.0,
    ) == (True, "atr_stop_exit")

    # Verify backtest Scenario B executes causal ATR stop at open[t] based on close[t-1]
    idx = pd.date_range("2026-01-02", periods=6, freq="B", tz="UTC")
    closes = np.array([100.0, 100.0, 105.0, 97.0, 95.0, 94.0])
    opens = np.array([100.0, 100.0, 100.0, 104.0, 96.5, 94.5])
    market_df = pd.DataFrame(
        {
            "open": opens,
            "high": closes + 1.0,
            "low": closes - 1.0,
            "close": closes,
            "volume": np.full(6, 1_000_000.0),
            "kalman_zscore": np.array([-2.0, 0.0, 0.0, 0.0, 0.0, 0.0]),
            "regime": np.zeros(6, dtype=int),
            "prob_crash": np.full(6, 0.05),
            "atr": np.full(6, 2.0),
            "stock_shock": np.zeros(6, dtype=bool),
            "market_shock": np.zeros(6, dtype=bool),
            "shock_cooldown_active": np.zeros(6, dtype=bool),
            "shock_reason": [""] * 6,
        },
        index=idx,
    )
    bt_cfg = BacktestConfig(
        slippage_rate=0.0,
        crash_guard=CrashGuardConfig(enabled=True, stop_loss_atr_mult=3.0),
    )
    res = run_backtest(
        market_df=market_df,
        eval_start_idx=1,
        config=bt_cfg,
        use_hmm_filter=True,
        scenario_name="B",
    )
    assert len(res.trades) == 1
    trade = res.trades[0]
    assert trade.exit_reason == "atr_stop_exit"
    assert trade.entry_time == idx[1]
    # peak_close reached 105 at bar 2; stop_level = 105 - 3*2 = 99; bar 3 close=97 <= 99 -> exit at open[4]
    assert trade.exit_time == idx[4]
    assert trade.exit_price == pytest.approx(opens[4])
