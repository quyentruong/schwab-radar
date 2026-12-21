"""Layer 1: Strictly causal OHLCV Crash Guard shared by backtest and live scanner."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class CrashGuardConfig:
    """Configuration for causal crash, shock, and falling-knife defenses."""

    enabled: bool = True

    # Tier 1 HMM soft probability gates
    hmm_crash_prob_threshold: float = 0.40
    hmm_crash_exit_prob_threshold: float = 0.60

    # Stock-specific OHLCV shock detection (baseline shifted by 1 bar for causality)
    atr_window: int = 14
    volume_window: int = 20
    shock_atr_mult: float = 2.5
    shock_gap_down_pct: float = 0.07
    shock_volume_mult: float = 2.5
    volume_climax_atr_mult: float = 1.5

    # Broad market / sector ETF circuit breaker
    market_shock_1bar_pct: float = 0.025
    market_shock_3bar_pct: float = 0.04

    # Cooldown bars after any detected shock bar before re-allowing BUY
    shock_cooldown_bars: int = 3

    # Falling-knife Z-score floor (blocks extreme structural breakdowns)
    min_entry_zscore: float | None = -3.5

    # Emergency exit & causal ATR trailing stop
    exit_on_shock: bool = True
    stop_loss_atr_mult: float | None = 3.0

    def __post_init__(self) -> None:
        if not (0.0 < self.hmm_crash_prob_threshold <= 1.0):
            raise ValueError("hmm_crash_prob_threshold must be in (0, 1].")
        if not (0.0 < self.hmm_crash_exit_prob_threshold <= 1.0):
            raise ValueError("hmm_crash_exit_prob_threshold must be in (0, 1].")
        if self.atr_window < 2:
            raise ValueError("atr_window must be >= 2.")
        if self.volume_window < 2:
            raise ValueError("volume_window must be >= 2.")
        if self.shock_atr_mult <= 0.0:
            raise ValueError("shock_atr_mult must be > 0.")
        if self.shock_gap_down_pct <= 0.0:
            raise ValueError("shock_gap_down_pct must be > 0.")
        if self.shock_volume_mult <= 0.0:
            raise ValueError("shock_volume_mult must be > 0.")
        if self.volume_climax_atr_mult <= 0.0:
            raise ValueError("volume_climax_atr_mult must be > 0.")
        if self.market_shock_1bar_pct <= 0.0 or self.market_shock_3bar_pct <= 0.0:
            raise ValueError("market shock thresholds must be > 0.")
        if self.shock_cooldown_bars < 0:
            raise ValueError("shock_cooldown_bars must be >= 0.")
        if self.stop_loss_atr_mult is not None and self.stop_loss_atr_mult <= 0.0:
            raise ValueError("stop_loss_atr_mult must be > 0 when set.")


def _compute_causal_true_range(df: pd.DataFrame) -> pd.Series:
    """Compute causal True Range using only current bar and previous close."""
    high = df["high"].astype(float)
    low = df["low"].astype(float)
    prev_close = df["close"].astype(float).shift(1)
    tr_hl = high - low
    tr_hc = (high - prev_close).abs()
    tr_lc = (low - prev_close).abs()
    return pd.concat([tr_hl, tr_hc, tr_lc], axis=1).max(axis=1)


def evaluate_entry_guard(
    *,
    config: CrashGuardConfig,
    regime: int,
    prob_crash: float,
    zscore: float,
    shock_cooldown_active: bool = False,
    shock_reason: str = "",
    live_daily_change_pct: float | None = None,
) -> tuple[bool, str | None]:
    """Evaluate causal Tier 1 + Crash Guard BUY gate at bar ``t-1``.

    Returns ``(allowed, block_reason)``. ``block_reason`` is ``None`` when allowed.
    """
    if regime == 2:
        return False, "hmm_crash"
    if not config.enabled:
        return True, None

    if math.isfinite(prob_crash) and prob_crash >= config.hmm_crash_prob_threshold:
        return False, "hmm_prob_crash"

    if shock_cooldown_active:
        detail = f"shock_cooldown:{shock_reason}" if shock_reason else "shock_cooldown"
        return False, detail

    if (
        live_daily_change_pct is not None
        and math.isfinite(live_daily_change_pct)
        and live_daily_change_pct <= -config.shock_gap_down_pct * 100.0
    ):
        return False, "live_gap_down"

    if (
        config.min_entry_zscore is not None
        and math.isfinite(zscore)
        and zscore < config.min_entry_zscore
    ):
        return False, "zscore_floor"

    return True, None


def evaluate_crash_exit(
    *,
    config: CrashGuardConfig,
    exit_on_crash_regime: bool,
    regime: int,
    prob_crash: float,
    stock_shock: bool = False,
    market_shock: bool = False,
    current_close: float | None = None,
    peak_close: float | None = None,
    entry_atr: float | None = None,
) -> tuple[bool, str | None]:
    """Evaluate causal emergency EXIT rules using information available at bar ``t-1``.

    Returns ``(should_exit, exit_reason)``.
    """
    if exit_on_crash_regime:
        if regime == 2:
            return True, "hmm_crash_exit"
        if (
            config.enabled
            and math.isfinite(prob_crash)
            and prob_crash >= config.hmm_crash_exit_prob_threshold
        ):
            return True, "hmm_crash_exit"

    if not config.enabled:
        return False, None

    if config.exit_on_shock and (stock_shock or market_shock):
        return True, "shock_exit"

    if (
        config.stop_loss_atr_mult is not None
        and current_close is not None
        and peak_close is not None
        and entry_atr is not None
        and math.isfinite(current_close)
        and math.isfinite(peak_close)
        and math.isfinite(entry_atr)
        and entry_atr > 0.0
    ):
        stop_level = peak_close - config.stop_loss_atr_mult * entry_atr
        if current_close <= stop_level:
            return True, "atr_stop_exit"

    return False, None


class CrashGuardEvaluator:
    """Computes strictly causal OHLCV shock, market circuit breaker, and cooldown flags."""

    def __init__(self, config: CrashGuardConfig | None = None) -> None:
        self.config = config or CrashGuardConfig()

    def transform_causal(
        self,
        target_df: pd.DataFrame,
        regime_df: pd.DataFrame | None = None,
    ) -> pd.DataFrame:
        """Compute causal crash-guard features for ``target_df`` and optional ``regime_df``.

        Strictly satisfies truncation invariance: outputs at bar ``i`` depend only
        on observations ``<= i`` in both ``target_df`` and ``regime_df``.
        """
        cfg = self.config
        idx = target_df.index
        n_bars = len(target_df)

        if n_bars == 0:
            return pd.DataFrame(
                {
                    "atr": pd.Series(dtype=float),
                    "gap_down_pct": pd.Series(dtype=float),
                    "volume_ratio": pd.Series(dtype=float),
                    "stock_shock": pd.Series(dtype=bool),
                    "market_shock": pd.Series(dtype=bool),
                    "shock_active": pd.Series(dtype=bool),
                    "shock_cooldown_active": pd.Series(dtype=bool),
                    "shock_reason": pd.Series(dtype=object),
                },
                index=idx,
            )

        opens = target_df["open"].astype(float)
        closes = target_df["close"].astype(float)
        volumes = target_df["volume"].astype(float)
        prev_close = closes.shift(1)

        tr = _compute_causal_true_range(target_df)
        min_atr_periods = min(5, cfg.atr_window)
        atr = tr.rolling(window=cfg.atr_window, min_periods=min_atr_periods).mean()
        prev_atr = atr.shift(1)

        min_vol_periods = min(5, cfg.volume_window)
        prev_avg_vol = (
            volumes.rolling(window=cfg.volume_window, min_periods=min_vol_periods)
            .mean()
            .shift(1)
        )

        prev_close_arr = prev_close.to_numpy(dtype=float)
        open_arr = opens.to_numpy(dtype=float)
        close_arr = closes.to_numpy(dtype=float)
        vol_arr = volumes.to_numpy(dtype=float)
        prev_atr_arr = prev_atr.to_numpy(dtype=float)
        prev_avg_vol_arr = prev_avg_vol.to_numpy(dtype=float)

        gap_down_arr = np.full(n_bars, np.nan, dtype=float)
        vol_ratio_arr = np.full(n_bars, np.nan, dtype=float)
        valid_pc = np.isfinite(prev_close_arr) & (prev_close_arr > 0.0)
        gap_down_arr[valid_pc] = (
            open_arr[valid_pc] / prev_close_arr[valid_pc]
        ) - 1.0

        valid_pv = np.isfinite(prev_avg_vol_arr) & (prev_avg_vol_arr > 1e-12)
        vol_ratio_arr[valid_pv] = vol_arr[valid_pv] / prev_avg_vol_arr[valid_pv]

        drop_from_prev = prev_close_arr - close_arr
        valid_atr = np.isfinite(prev_atr_arr) & (prev_atr_arr > 1e-12)

        atr_crash = valid_atr & (drop_from_prev >= cfg.shock_atr_mult * prev_atr_arr)
        gap_crash = (
            valid_pc
            & np.isfinite(gap_down_arr)
            & (gap_down_arr <= -cfg.shock_gap_down_pct)
            & (close_arr < prev_close_arr)
        )
        vol_climax = (
            valid_atr
            & np.isfinite(vol_ratio_arr)
            & (drop_from_prev >= cfg.volume_climax_atr_mult * prev_atr_arr)
            & (vol_ratio_arr >= cfg.shock_volume_mult)
        )
        stock_shock = atr_crash | gap_crash | vol_climax

        market_shock = np.zeros(n_bars, dtype=bool)
        if regime_df is not None and not regime_df.empty:
            reg_close = regime_df["close"].astype(float)
            if not reg_close.index.equals(idx):
                if reg_close.index.has_duplicates:
                    reg_close = reg_close[~reg_close.index.duplicated(keep="last")]
                if not reg_close.index.is_monotonic_increasing:
                    reg_close = reg_close.sort_index()
                reg_close = reg_close.reindex(idx).ffill()
            rc_arr = reg_close.to_numpy(dtype=float)

            ret_1 = np.full(n_bars, np.nan, dtype=float)
            ret_3 = np.full(n_bars, np.nan, dtype=float)
            if n_bars > 1:
                prev1 = rc_arr[:-1]
                ok1 = np.isfinite(prev1) & (prev1 > 0.0) & np.isfinite(rc_arr[1:])
                ret_1[1:] = np.where(ok1, rc_arr[1:] / np.where(ok1, prev1, 1.0) - 1.0, np.nan)
            if n_bars > 3:
                prev3 = rc_arr[:-3]
                ok3 = np.isfinite(prev3) & (prev3 > 0.0) & np.isfinite(rc_arr[3:])
                ret_3[3:] = np.where(ok3, rc_arr[3:] / np.where(ok3, prev3, 1.0) - 1.0, np.nan)

            m1 = np.isfinite(ret_1) & (ret_1 <= -cfg.market_shock_1bar_pct)
            m3 = np.isfinite(ret_3) & (ret_3 <= -cfg.market_shock_3bar_pct)
            market_shock = m1 | m3

        shock_active = stock_shock | market_shock
        shock_cooldown_active = np.zeros(n_bars, dtype=bool)
        shock_reasons: list[str] = [""] * n_bars

        remaining = 0
        last_reason = ""
        for i in range(n_bars):
            if shock_active[i]:
                parts: list[str] = []
                if atr_crash[i]:
                    parts.append("atr_crash")
                if gap_crash[i]:
                    parts.append("gap_down")
                if vol_climax[i]:
                    parts.append("volume_climax")
                if market_shock[i]:
                    parts.append("market_shock")
                reason = "+".join(parts)
                shock_reasons[i] = reason
                last_reason = reason
                shock_cooldown_active[i] = True
                remaining = cfg.shock_cooldown_bars
            elif remaining > 0:
                shock_cooldown_active[i] = True
                shock_reasons[i] = last_reason
                remaining -= 1

        return pd.DataFrame(
            {
                "atr": atr.to_numpy(dtype=float),
                "gap_down_pct": gap_down_arr,
                "volume_ratio": vol_ratio_arr,
                "stock_shock": stock_shock,
                "market_shock": market_shock,
                "shock_active": shock_active,
                "shock_cooldown_active": shock_cooldown_active,
                "shock_reason": shock_reasons,
            },
            index=idx,
        )
