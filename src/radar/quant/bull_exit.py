"""Causal Bull-Regime Dynamic Exit Z-Score & Profit-Ride Evaluator."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class BullExitConfig:
    """Configuration for causal Bull-Regime exit Z-score expansion and profit lock."""

    enabled: bool = True
    exit_z_boost: float = 0.75
    max_exit_zscore: float = 2.5
    min_prob_calm: float = 0.65
    max_prob_crash: float = 0.15
    regime_sma_window: int = 20
    require_positive_kalman_slope: bool = True

    # Profit-Ride protection once position has already crossed base_exit_zscore
    profit_ride_lock_enabled: bool = True
    profit_ride_trailing_atr_mult: float | None = 2.0
    profit_ride_trend_break_exit: bool = True
    profit_ride_trend_break_max_zscore: float = 0.0
    profit_ride_min_unrealized_gain_pct: float = 2.0
    exit_armed_on_event_risk: bool = True

    def __post_init__(self) -> None:
        if not math.isfinite(self.exit_z_boost) or self.exit_z_boost < 0.0:
            raise ValueError("exit_z_boost must be a finite number >= 0.")
        if not math.isfinite(self.max_exit_zscore) or self.max_exit_zscore <= 0.0:
            raise ValueError("max_exit_zscore must be a finite number > 0.")
        if not (0.0 < self.min_prob_calm <= 1.0):
            raise ValueError("min_prob_calm must be in (0, 1].")
        if not (0.0 <= self.max_prob_crash <= 1.0):
            raise ValueError("max_prob_crash must be in [0, 1].")
        if self.regime_sma_window < 2:
            raise ValueError("regime_sma_window must be >= 2.")
        if (
            self.profit_ride_trailing_atr_mult is not None
            and (
                not math.isfinite(self.profit_ride_trailing_atr_mult)
                or self.profit_ride_trailing_atr_mult <= 0.0
            )
        ):
            raise ValueError("profit_ride_trailing_atr_mult must be > 0 when set.")
        if not math.isfinite(self.profit_ride_trend_break_max_zscore):
            raise ValueError("profit_ride_trend_break_max_zscore must be finite.")
        if (
            not math.isfinite(self.profit_ride_min_unrealized_gain_pct)
            or self.profit_ride_min_unrealized_gain_pct < 0.0
        ):
            raise ValueError("profit_ride_min_unrealized_gain_pct must be >= 0.")


@dataclass(frozen=True)
class BullExitDecision:
    """Result of evaluating causal Bull-Regime dynamic exit rules at bar ``t-1``."""

    bull_active: bool
    effective_exit_zscore: float
    should_exit: bool
    exit_reason: str | None = None
    profit_ride_armed: bool = False
    holding_ride_active: bool = False
    inactive_reason: str | None = None


def evaluate_bull_exit(
    *,
    config: BullExitConfig,
    base_exit_zscore: float,
    zscore: float,
    regime: int,
    prob_calm: float,
    prob_crash: float = 0.0,
    shock_cooldown_active: bool = False,
    regime_above_sma: bool = True,
    kalman_trend_rising: bool = True,
    current_close: float | None = None,
    kalman_trend: float | None = None,
    peak_close: float | None = None,
    entry_atr: float | None = None,
    profit_ride_armed: bool = False,
    unrealized_gain_pct: float | None = None,
    news_clean: bool = True,
    news_veto_reason: str | None = None,
    earnings_blocked: bool = False,
) -> BullExitDecision:
    """Evaluate causal Bull-Regime dynamic exit Z-score and Profit-Ride locks.

    All inputs must represent closed-bar or pre-decision state available at ``t-1``.
    """
    if not config.enabled:
        z_exit = math.isfinite(zscore) and (zscore >= base_exit_zscore)
        return BullExitDecision(
            bull_active=False,
            effective_exit_zscore=base_exit_zscore,
            should_exit=z_exit,
            exit_reason="kalman_exit" if z_exit else None,
            profit_ride_armed=False,
            holding_ride_active=False,
            inactive_reason="disabled",
        )

    inactive_reason: str | None = None
    if regime != 0:
        inactive_reason = "regime_not_calm"
    elif not math.isfinite(prob_calm) or prob_calm < config.min_prob_calm:
        inactive_reason = "low_prob_calm"
    elif math.isfinite(prob_crash) and prob_crash > config.max_prob_crash:
        inactive_reason = "high_prob_crash"
    elif shock_cooldown_active:
        inactive_reason = "shock_cooldown"
    elif not regime_above_sma:
        inactive_reason = "regime_below_sma"
    elif config.require_positive_kalman_slope and not kalman_trend_rising:
        inactive_reason = "kalman_slope_negative"
    elif earnings_blocked:
        inactive_reason = "earnings_blackout"
    elif not news_clean:
        inactive_reason = news_veto_reason or "bad_news"

    bull_active = inactive_reason is None

    if bull_active and config.exit_z_boost > 0.0:
        if base_exit_zscore >= config.max_exit_zscore:
            effective_exit_z = base_exit_zscore
        else:
            effective_exit_z = min(
                config.max_exit_zscore,
                base_exit_zscore + config.exit_z_boost,
            )
    else:
        effective_exit_z = base_exit_zscore

    crossed_base_in_bull = (
        bull_active
        and math.isfinite(zscore)
        and (zscore >= base_exit_zscore)
        and (effective_exit_z > base_exit_zscore)
    )
    gain_armed = (
        unrealized_gain_pct is not None
        and math.isfinite(unrealized_gain_pct)
        and unrealized_gain_pct >= config.profit_ride_min_unrealized_gain_pct
        and bull_active
    )
    next_armed = bool(profit_ride_armed or crossed_base_in_bull or gain_armed)

    # 1. Primary Z-score threshold exit (boosted during Bull, base otherwise).
    if math.isfinite(zscore) and zscore >= effective_exit_z:
        reason = (
            "bull_climax_exit"
            if (bull_active and effective_exit_z > base_exit_zscore)
            else "kalman_exit"
        )
        return BullExitDecision(
            bull_active=bull_active,
            effective_exit_zscore=effective_exit_z,
            should_exit=True,
            exit_reason=reason,
            profit_ride_armed=next_armed,
            holding_ride_active=False,
            inactive_reason=inactive_reason,
        )

    # 2. Profit-Ride protective locks once position has crossed base_exit_zscore / gain floor.
    if next_armed and config.profit_ride_lock_enabled:
        if config.exit_armed_on_event_risk and (earnings_blocked or not news_clean):
            return BullExitDecision(
                bull_active=False,
                effective_exit_zscore=effective_exit_z,
                should_exit=True,
                exit_reason="bull_event_lock_exit",
                profit_ride_armed=next_armed,
                holding_ride_active=False,
                inactive_reason=inactive_reason,
            )

        if (
            config.profit_ride_trailing_atr_mult is not None
            and current_close is not None
            and peak_close is not None
            and entry_atr is not None
            and math.isfinite(current_close)
            and math.isfinite(peak_close)
            and math.isfinite(entry_atr)
            and entry_atr > 0.0
        ):
            lock_stop = peak_close - config.profit_ride_trailing_atr_mult * entry_atr
            if current_close <= lock_stop:
                return BullExitDecision(
                    bull_active=bull_active,
                    effective_exit_zscore=effective_exit_z,
                    should_exit=True,
                    exit_reason="bull_atr_lock_exit",
                    profit_ride_armed=next_armed,
                    holding_ride_active=False,
                    inactive_reason=inactive_reason,
                )

        if (
            config.profit_ride_trend_break_exit
            and current_close is not None
            and kalman_trend is not None
            and math.isfinite(current_close)
            and math.isfinite(kalman_trend)
            and current_close < kalman_trend
            and math.isfinite(zscore)
            and zscore <= config.profit_ride_trend_break_max_zscore
        ):
            return BullExitDecision(
                bull_active=bull_active,
                effective_exit_zscore=effective_exit_z,
                should_exit=True,
                exit_reason="bull_trend_lock_exit",
                profit_ride_armed=next_armed,
                holding_ride_active=False,
                inactive_reason=inactive_reason,
            )

    holding_ride = bool(bull_active and next_armed)
    return BullExitDecision(
        bull_active=bull_active,
        effective_exit_zscore=effective_exit_z,
        should_exit=False,
        exit_reason=None,
        profit_ride_armed=next_armed,
        holding_ride_active=holding_ride,
        inactive_reason=inactive_reason,
    )


def infer_causal_position_context(
    *,
    symbol_df: pd.DataFrame,
    kalman_out: pd.DataFrame,
    atr_series: pd.Series | None,
    entry_zscore: float,
    base_exit_zscore: float,
    position_entry_price: float | None,
    resolved_price: float,
) -> tuple[float | None, float | None, bool]:
    """Infer causal ``(peak_close, entry_atr, wave_crossed_base_exit)`` from closed bars.

    Searches back up to 60 bars for the most recent dip bar (``kalman_zscore <= entry_zscore``)
    to anchor the current trade wave without looking ahead.
    """
    n_bars = len(symbol_df)
    if n_bars == 0:
        return None, None, False

    z_arr = kalman_out["kalman_zscore"].to_numpy(dtype=float)
    dip_indices = [
        idx
        for idx in range(max(0, n_bars - 60), max(0, n_bars - 1))
        if math.isfinite(float(z_arr[idx])) and float(z_arr[idx]) <= entry_zscore
    ]
    start_idx = dip_indices[-1] if dip_indices else max(0, n_bars - 20)

    closes_slice = symbol_df["close"].iloc[start_idx:].to_numpy(dtype=float)
    finite_closes = closes_slice[np.isfinite(closes_slice)]
    peak_close = float(np.max(finite_closes)) if len(finite_closes) > 0 else None

    entry_atr: float | None = None
    if atr_series is not None and len(atr_series) > start_idx:
        raw_atr = float(atr_series.iloc[start_idx])
        if math.isfinite(raw_atr) and raw_atr > 0.0:
            entry_atr = raw_atr

    wave_crossed = False
    if start_idx < n_bars - 1:
        prior_z = z_arr[start_idx : n_bars - 1]
        wave_crossed = bool(
            np.any(np.isfinite(prior_z) & (prior_z >= base_exit_zscore))
        )
        if (
            wave_crossed
            and position_entry_price is not None
            and math.isfinite(position_entry_price)
            and position_entry_price > 0.0
            and resolved_price < position_entry_price
        ):
            wave_crossed = False

    return peak_close, entry_atr, wave_crossed


class BullExitEvaluator:
    """Computes strictly causal trend confirmation flags for Bull-Regime Dynamic Exit."""

    def __init__(self, config: BullExitConfig | None = None) -> None:
        self.config = config or BullExitConfig()

    def transform_causal(
        self,
        target_df: pd.DataFrame,
        kalman_trend: pd.Series,
        regime_df: pd.DataFrame | None = None,
    ) -> pd.DataFrame:
        """Compute causal ``regime_above_sma`` and ``kalman_trend_rising`` flags.

        Strictly satisfies truncation invariance: outputs at bar ``i`` depend only
        on observations ``<= i`` in ``target_df``, ``kalman_trend``, and ``regime_df``.
        """
        cfg = self.config
        idx = target_df.index
        n_bars = len(target_df)

        if n_bars == 0:
            return pd.DataFrame(
                {
                    "regime_sma": pd.Series(dtype=float),
                    "regime_above_sma": pd.Series(dtype=bool),
                    "kalman_trend_rising": pd.Series(dtype=bool),
                },
                index=idx,
            )

        trend_aligned = kalman_trend.reindex(idx).to_numpy(dtype=float)
        trend_rising = np.zeros(n_bars, dtype=bool)
        if n_bars > 1:
            prev_t = trend_aligned[:-1]
            curr_t = trend_aligned[1:]
            valid_t = np.isfinite(prev_t) & np.isfinite(curr_t)
            trend_rising[1:] = valid_t & (curr_t >= prev_t)

        regime_sma_arr = np.full(n_bars, np.nan, dtype=float)
        regime_above_arr = np.ones(n_bars, dtype=bool)

        if regime_df is not None and not regime_df.empty:
            reg_close = regime_df["close"].astype(float)
            if not reg_close.index.equals(idx):
                if reg_close.index.has_duplicates:
                    reg_close = reg_close[~reg_close.index.duplicated(keep="last")]
                if not reg_close.index.is_monotonic_increasing:
                    reg_close = reg_close.sort_index()
                reg_close = reg_close.reindex(idx).ffill()

            min_sma_periods = min(5, cfg.regime_sma_window)
            reg_sma = reg_close.rolling(
                window=cfg.regime_sma_window,
                min_periods=min_sma_periods,
            ).mean()
            rc_arr = reg_close.to_numpy(dtype=float)
            regime_sma_arr = reg_sma.to_numpy(dtype=float)
            valid_sma = np.isfinite(rc_arr) & np.isfinite(regime_sma_arr)
            regime_above_arr = valid_sma & (rc_arr >= regime_sma_arr)

        return pd.DataFrame(
            {
                "regime_sma": regime_sma_arr,
                "regime_above_sma": regime_above_arr,
                "kalman_trend_rising": trend_rising,
            },
            index=idx,
        )
