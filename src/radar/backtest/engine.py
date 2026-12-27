"""Causal portfolio simulation, performance metrics, and A/B backtest runner."""

from __future__ import annotations

import logging
import math
from typing import Sequence

import numpy as np
import pandas as pd

from radar.backtest.models import (
    ANNUALIZATION_BARS,
    ABComparisonResult,
    BacktestConfig,
    BacktestResult,
    TradeRecord,
)
from radar.quant import (
    BullExitEvaluator,
    CrashGuardEvaluator,
    HMMRegimeFilter,
    KalmanSignalGenerator,
    evaluate_bull_exit,
    evaluate_crash_exit,
    evaluate_entry_guard,
    load_aligned_data,
    resolve_hmm_min_train_bars,
)

logger = logging.getLogger(__name__)


def compute_metrics(
    equity_curve: pd.Series,
    initial_capital: float,
    trades: Sequence[TradeRecord],
    exposure_bars: int,
    timeframe: str = "1d",
) -> dict[str, float]:
    """Calculate Total Return, Annualized Sharpe Ratio, Max Drawdown, and Win Rate."""
    if equity_curve.empty:
        return {
            "total_return_pct": 0.0,
            "sharpe_ratio": 0.0,
            "max_drawdown_pct": 0.0,
            "win_rate_pct": 0.0,
            "num_trades": 0.0,
            "exposure_pct": 0.0,
            "final_equity": initial_capital,
        }

    final_equity = float(equity_curve.iloc[-1])
    total_return_pct = (final_equity / initial_capital - 1.0) * 100.0

    # Prepend initial capital at start of out-of-sample window so bar 0 return & drawdown are captured.
    eq_values = np.concatenate([[initial_capital], equity_curve.to_numpy(dtype=float)])
    bar_returns = np.diff(eq_values) / eq_values[:-1]
    ann_factor = ANNUALIZATION_BARS.get(timeframe, 252.0)

    if len(bar_returns) >= 2:
        ret_std = float(np.std(bar_returns, ddof=1))
        sharpe_ratio = (
            math.sqrt(ann_factor) * float(np.mean(bar_returns)) / ret_std
            if ret_std > 1e-12
            else 0.0
        )
    else:
        sharpe_ratio = 0.0

    running_peak = np.maximum.accumulate(eq_values)
    drawdowns = (eq_values - running_peak) / running_peak
    max_drawdown_pct = float(np.min(drawdowns)) * 100.0

    num_trades = len(trades)
    winning_trades = sum(1 for t in trades if t.return_pct > 0.0)
    win_rate_pct = (winning_trades / num_trades * 100.0) if num_trades > 0 else 0.0
    exposure_pct = (exposure_bars / len(equity_curve)) * 100.0

    return {
        "total_return_pct": total_return_pct,
        "sharpe_ratio": sharpe_ratio,
        "max_drawdown_pct": max_drawdown_pct,
        "win_rate_pct": win_rate_pct,
        "num_trades": float(num_trades),
        "exposure_pct": exposure_pct,
        "final_equity": final_equity,
    }


def run_backtest(
    market_df: pd.DataFrame,
    eval_start_idx: int,
    config: BacktestConfig,
    use_hmm_filter: bool,
    scenario_name: str,
    eval_end_idx: int | None = None,
) -> BacktestResult:
    """Simulate causal long-only execution from ``t-1`` signals filled at ``open[t]``."""
    opens = market_df["open"].to_numpy(dtype=float)
    closes = market_df["close"].to_numpy(dtype=float)
    zscores = market_df["kalman_zscore"].to_numpy(dtype=float)
    regimes = market_df["regime"].to_numpy(dtype=int)
    n_bars = len(market_df)
    probs_calm = (
        market_df["prob_calm"].to_numpy(dtype=float)
        if "prob_calm" in market_df.columns
        else np.full(n_bars, np.nan, dtype=float)
    )
    probs_crash = (
        market_df["prob_crash"].to_numpy(dtype=float)
        if "prob_crash" in market_df.columns
        else np.full(n_bars, np.nan, dtype=float)
    )
    kalman_trends = (
        market_df["kalman_trend"].to_numpy(dtype=float)
        if "kalman_trend" in market_df.columns
        else np.full(n_bars, np.nan, dtype=float)
    )
    regime_above_smas = (
        market_df["regime_above_sma"].to_numpy(dtype=bool)
        if "regime_above_sma" in market_df.columns
        else np.ones(n_bars, dtype=bool)
    )
    kalman_trend_risings = (
        market_df["kalman_trend_rising"].to_numpy(dtype=bool)
        if "kalman_trend_rising" in market_df.columns
        else np.ones(n_bars, dtype=bool)
    )
    stock_shocks = (
        market_df["stock_shock"].to_numpy(dtype=bool)
        if "stock_shock" in market_df.columns
        else np.zeros(n_bars, dtype=bool)
    )
    market_shocks = (
        market_df["market_shock"].to_numpy(dtype=bool)
        if "market_shock" in market_df.columns
        else np.zeros(n_bars, dtype=bool)
    )
    shock_cooldowns = (
        market_df["shock_cooldown_active"].to_numpy(dtype=bool)
        if "shock_cooldown_active" in market_df.columns
        else np.zeros(n_bars, dtype=bool)
    )
    shock_reasons = (
        [str(v) if pd.notna(v) else "" for v in market_df["shock_reason"].tolist()]
        if "shock_reason" in market_df.columns
        else [""] * n_bars
    )
    atr_vals = (
        market_df["atr"].to_numpy(dtype=float)
        if "atr" in market_df.columns
        else np.full(n_bars, np.nan, dtype=float)
    )
    timestamps = market_df.index

    end_idx = n_bars if eval_end_idx is None else min(n_bars, eval_end_idx)
    cash = float(config.initial_capital)
    shares = 0.0
    in_position = False
    entry_time: pd.Timestamp | None = None
    entry_price = 0.0
    entry_z = 0.0
    entry_reg = -1
    entry_atr: float | None = None
    peak_close: float | None = None
    profit_ride_armed = False
    exposure_bars = 0

    equity_values: list[float] = []
    eval_timestamps: list[pd.Timestamp] = []
    trades: list[TradeRecord] = []
    signal_rows: list[dict[str, object]] = []

    for t in range(eval_start_idx, end_idx):
        z_prev = zscores[t - 1]
        reg_prev = int(regimes[t - 1])
        prob_calm_prev = float(probs_calm[t - 1])
        prob_crash_prev = float(probs_crash[t - 1])
        trend_prev_raw = float(kalman_trends[t - 1])
        trend_prev = trend_prev_raw if math.isfinite(trend_prev_raw) else None
        reg_above_sma_prev = bool(regime_above_smas[t - 1])
        trend_rising_prev = bool(kalman_trend_risings[t - 1])
        stock_shock_prev = bool(stock_shocks[t - 1])
        market_shock_prev = bool(market_shocks[t - 1])
        cooldown_prev = bool(shock_cooldowns[t - 1])
        shock_reason_prev = shock_reasons[t - 1]
        atr_prev = float(atr_vals[t - 1])
        ts_t = timestamps[t]

        if not in_position:
            entry_signal = np.isfinite(z_prev) and (z_prev <= config.entry_zscore)
            if use_hmm_filter:
                regime_allows_buy, block_reason = evaluate_entry_guard(
                    config=config.crash_guard,
                    regime=reg_prev,
                    prob_crash=prob_crash_prev,
                    zscore=float(z_prev),
                    shock_cooldown_active=cooldown_prev,
                    shock_reason=shock_reason_prev,
                )
            else:
                regime_allows_buy, block_reason = True, None

            if entry_signal and regime_allows_buy:
                fill_price = opens[t] * (1.0 + config.slippage_rate)
                shares = cash / fill_price
                cash = 0.0
                in_position = True
                entry_time = ts_t
                entry_price = fill_price
                entry_z = float(z_prev)
                entry_reg = reg_prev
                entry_atr = atr_prev if math.isfinite(atr_prev) and atr_prev > 0.0 else None
                peak_close = float(closes[t])
                profit_ride_armed = False
                signal_rows.append(
                    {
                        "timestamp": ts_t,
                        "action": "BUY",
                        "fill_price": fill_price,
                        "close_price": closes[t],
                        "zscore_prev": float(z_prev),
                        "regime_prev": reg_prev,
                        "block_reason": "",
                    }
                )
            elif entry_signal and not regime_allows_buy:
                signal_rows.append(
                    {
                        "timestamp": ts_t,
                        "action": "BLOCKED_BUY",
                        "fill_price": opens[t],
                        "close_price": closes[t],
                        "zscore_prev": float(z_prev),
                        "regime_prev": reg_prev,
                        "block_reason": block_reason or "hmm_crash",
                    }
                )
        else:
            should_exit = False
            resolved_exit_reason = "kalman_exit"
            if use_hmm_filter:
                bull_dec = evaluate_bull_exit(
                    config=config.bull_exit,
                    base_exit_zscore=config.exit_zscore,
                    zscore=float(z_prev),
                    regime=reg_prev,
                    prob_calm=prob_calm_prev,
                    prob_crash=prob_crash_prev,
                    shock_cooldown_active=cooldown_prev,
                    regime_above_sma=reg_above_sma_prev,
                    kalman_trend_rising=trend_rising_prev,
                    current_close=float(closes[t - 1]),
                    kalman_trend=trend_prev,
                    peak_close=peak_close,
                    entry_atr=entry_atr,
                    profit_ride_armed=profit_ride_armed,
                )
                profit_ride_armed = bull_dec.profit_ride_armed
                is_primary_z_exit = bull_dec.should_exit and (
                    bull_dec.exit_reason in {"kalman_exit", "bull_climax_exit"}
                )
                if is_primary_z_exit:
                    should_exit = True
                    resolved_exit_reason = bull_dec.exit_reason or "kalman_exit"
                else:
                    crash_exit, crash_exit_reason = evaluate_crash_exit(
                        config=config.crash_guard,
                        exit_on_crash_regime=config.exit_on_crash_regime,
                        regime=reg_prev,
                        prob_crash=prob_crash_prev,
                        stock_shock=stock_shock_prev,
                        market_shock=market_shock_prev,
                        current_close=float(closes[t - 1]),
                        peak_close=peak_close,
                        entry_atr=entry_atr,
                    )
                    if crash_exit:
                        should_exit = True
                        resolved_exit_reason = crash_exit_reason or "hmm_crash_exit"
                    elif bull_dec.should_exit:
                        should_exit = True
                        resolved_exit_reason = (
                            bull_dec.exit_reason or "bull_trend_lock_exit"
                        )
            else:
                if np.isfinite(z_prev) and (z_prev >= config.exit_zscore):
                    should_exit = True
                    resolved_exit_reason = "kalman_exit"

            if should_exit:
                fill_price = opens[t] * (1.0 - config.slippage_rate)
                proceeds = shares * fill_price
                cost_basis = shares * entry_price
                pnl = proceeds - cost_basis
                ret_pct = (fill_price / entry_price - 1.0) * 100.0
                exit_reason = resolved_exit_reason

                if entry_time is None:
                    raise RuntimeError(
                        "Internal backtest error: missing entry_time for open position."
                    )
                trades.append(
                    TradeRecord(
                        entry_time=entry_time,
                        exit_time=ts_t,
                        entry_price=entry_price,
                        exit_price=fill_price,
                        shares=shares,
                        pnl=pnl,
                        return_pct=ret_pct,
                        entry_zscore=entry_z,
                        entry_regime=entry_reg,
                        exit_reason=exit_reason,
                    )
                )
                cash = proceeds
                shares = 0.0
                in_position = False
                entry_atr = None
                peak_close = None
                profit_ride_armed = False
                signal_rows.append(
                    {
                        "timestamp": ts_t,
                        "action": "SELL",
                        "fill_price": fill_price,
                        "close_price": closes[t],
                        "zscore_prev": float(z_prev),
                        "regime_prev": reg_prev,
                        "block_reason": exit_reason,
                    }
                )
            elif peak_close is not None:
                peak_close = max(peak_close, float(closes[t]))

        if in_position:
            exposure_bars += 1

        mtm_equity = cash + shares * closes[t]
        equity_values.append(mtm_equity)
        eval_timestamps.append(ts_t)

    equity_curve = pd.Series(
        equity_values, index=pd.DatetimeIndex(eval_timestamps), name=scenario_name
    )
    signals_df = (
        pd.DataFrame(signal_rows).set_index("timestamp")
        if signal_rows
        else pd.DataFrame(
            columns=[
                "action",
                "fill_price",
                "close_price",
                "zscore_prev",
                "regime_prev",
                "block_reason",
            ]
        )
    )
    metrics = compute_metrics(
        equity_curve=equity_curve,
        initial_capital=config.initial_capital,
        trades=trades,
        exposure_bars=exposure_bars,
        timeframe=config.timeframe,
    )
    return BacktestResult(
        scenario_name=scenario_name,
        equity_curve=equity_curve,
        trades=trades,
        signals=signals_df,
        metrics=metrics,
    )


def _run_buy_and_hold(
    market_df: pd.DataFrame,
    eval_start_idx: int,
    config: BacktestConfig,
    eval_end_idx: int | None = None,
) -> BacktestResult:
    """Compute passive Buy & Hold benchmark over the exact out-of-sample slice."""
    end_idx = len(market_df) if eval_end_idx is None else min(len(market_df), eval_end_idx)
    eval_slice = market_df.iloc[eval_start_idx:end_idx]
    entry_price = float(eval_slice["open"].iloc[0]) * (1.0 + config.slippage_rate)
    shares = config.initial_capital / entry_price
    equity_curve = shares * eval_slice["close"]
    equity_curve.name = "Buy & Hold"

    metrics = compute_metrics(
        equity_curve=equity_curve,
        initial_capital=config.initial_capital,
        trades=[],
        exposure_bars=len(eval_slice),
        timeframe=config.timeframe,
    )
    return BacktestResult(
        scenario_name="Buy & Hold",
        equity_curve=equity_curve,
        trades=[],
        signals=pd.DataFrame(),
        metrics=metrics,
    )


def run_ab_comparison(
    config: BacktestConfig,
    regime_df: pd.DataFrame | None = None,
    target_df: pd.DataFrame | None = None,
) -> ABComparisonResult:
    """Execute Tier 1 HMM + Tier 2 Kalman pipeline and compare Scenarios A and B."""
    if regime_df is None or target_df is None:
        regime_df, target_df = load_aligned_data(config)

    resolved_min_train = resolve_hmm_min_train_bars(
        requested_min_train=config.hmm_min_train_bars,
        total_bars=len(regime_df),
        vol_window=config.hmm_vol_window,
        min_eval_bars=19,
    )
    if resolved_min_train != config.hmm_min_train_bars:
        logger.warning(
            "Adjusted hmm_min_train_bars from %d to %d to fit %d aligned bars.",
            config.hmm_min_train_bars,
            resolved_min_train,
            len(regime_df),
        )

    hmm_filter = HMMRegimeFilter(
        n_states=config.hmm_n_states,
        vol_window=config.hmm_vol_window,
        min_train_bars=resolved_min_train,
        retrain_interval=config.hmm_retrain_interval,
        window_type=config.hmm_window_type,
        rolling_window=config.hmm_rolling_window,
        random_state=config.hmm_random_state,
    )
    kalman_gen = KalmanSignalGenerator(
        process_var=config.kalman_process_var,
        measurement_var=config.kalman_measurement_var,
        zscore_window=config.kalman_zscore_window,
    )

    hmm_out = hmm_filter.transform_causal(regime_df["close"])
    kalman_out = kalman_gen.transform_causal(target_df["close"])
    guard_out = CrashGuardEvaluator(config.crash_guard).transform_causal(
        target_df=target_df,
        regime_df=regime_df,
    )
    bull_out = BullExitEvaluator(config.bull_exit).transform_causal(
        target_df=target_df,
        kalman_trend=kalman_out["kalman_trend"],
        regime_df=regime_df,
    )

    aligned_df = target_df.copy()
    aligned_df["spy_close"] = regime_df["close"]
    for col in hmm_out.columns:
        aligned_df[col] = hmm_out[col]
    for col in kalman_out.columns:
        aligned_df[col] = kalman_out[col]
    for col in guard_out.columns:
        aligned_df[col] = guard_out[col]
    for col in bull_out.columns:
        aligned_df[col] = bull_out[col]

    # First bar t >= 1 where both regime[t-1] and kalman_zscore[t-1] are valid.
    prev_valid = (aligned_df["regime"].shift(1) >= 0) & aligned_df["kalman_zscore"].shift(
        1
    ).notna()
    valid_positions = np.flatnonzero(prev_valid.to_numpy(dtype=bool))
    if len(valid_positions) == 0:
        raise ValueError("No valid out-of-sample evaluation bars after model warm-up.")
    eval_start_idx = int(valid_positions[0])

    scenario_a = run_backtest(
        market_df=aligned_df,
        eval_start_idx=eval_start_idx,
        config=config,
        use_hmm_filter=False,
        scenario_name="Scenario A (Kalman Only)",
    )
    scenario_b = run_backtest(
        market_df=aligned_df,
        eval_start_idx=eval_start_idx,
        config=config,
        use_hmm_filter=True,
        scenario_name="Scenario B (HMM + Kalman)",
    )
    buy_hold = _run_buy_and_hold(
        market_df=aligned_df,
        eval_start_idx=eval_start_idx,
        config=config,
    )

    return ABComparisonResult(
        config=config,
        aligned_df=aligned_df,
        eval_start_idx=eval_start_idx,
        scenario_a=scenario_a,
        scenario_b=scenario_b,
        buy_and_hold=buy_hold,
    )
