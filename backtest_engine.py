"""Two-tier causal backtesting engine combining HMM Regime Filter & Kalman Filter.

Pipeline architecture (strictly causal, zero look-ahead bias):
1. Tier 1 (Regime Filter): Walk-forward Gaussian HMM (``hmmlearn``) trained on
   ``SPY`` log-returns and rolling volatility, using training-only feature
   scaling, deterministic canonical state mapping (0=Calm Growth, 1=Noisy
   Sideways, 2=High-Vol Crash), and causal forward filtering up to bar ``t-1``.
2. Tier 2 (Signal Generator): Pure-NumPy causal 1D Local-Level Kalman Filter
   applied to log-close prices of the target asset (e.g., ``NVDA`` or ``QQQ``)
   to estimate ``smoothed_trend`` and causal innovation ``residual_zscore``.
3. A/B Backtest & Visualization: Compares Scenario A (Kalman signals only)
   against Scenario B (HMM Regime Filter + Kalman signals, blocking new longs
   during high-volatility Regime 2) on the exact same out-of-sample period,
   executing orders at ``open[t]`` with ``0.05%`` slippage per side.
"""

from __future__ import annotations

import argparse
import logging
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import matplotlib
import numpy as np
import pandas as pd
from hmmlearn.hmm import GaussianHMM

from data_loader import (
    DEFAULT_DATA_DIR,
    MarketDataStore,
    load_default_watchlist,
    normalize_symbols,
    parse_watchlist,
)

# Use non-interactive backend by default so plots render cleanly in headless runs.
matplotlib.use("Agg")
import matplotlib.dates as mdates  # noqa: E402
import matplotlib.patches as mpatches  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.axes import Axes  # noqa: E402

logger = logging.getLogger(__name__)

DEFAULT_OUTPUT_DIR = Path("outputs")

REGIME_LABELS: dict[int, str] = {
    0: "State 0: Tang truong em dem (Calm)",
    1: "State 1: Di ngang nhieu loan (Noisy)",
    2: "State 2: Sut giam bien dong manh (High-Vol)",
}

REGIME_COLORS: dict[int, str] = {
    0: "#2ecc71",  # Green
    1: "#f39c12",  # Amber
    2: "#e74c3c",  # Red
}

ANNUALIZATION_BARS: dict[str, float] = {
    "1d": 252.0,
    "1h": 252.0 * 7.0,
}


# ---------------------------------------------------------------------------
# Configuration & Result Data Structures
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class BacktestConfig:
    """Configuration parameters for the 2-tier causal backtesting pipeline."""

    target_symbol: str = "NVDA"
    regime_symbol: str = "SPY"
    timeframe: str = "1d"
    data_dir: str | Path = DEFAULT_DATA_DIR
    file_format: str = "parquet"
    output_dir: str | Path = DEFAULT_OUTPUT_DIR

    # Tier 1: Causal HMM parameters
    hmm_n_states: int = 3
    hmm_vol_window: int = 20
    hmm_min_train_bars: int = 252
    hmm_retrain_interval: int = 21
    hmm_window_type: str = "expanding"  # "expanding" or "rolling"
    hmm_rolling_window: int = 504
    hmm_random_state: int = 42

    # Tier 2: Causal NumPy Kalman Filter parameters
    kalman_process_var: float = 1e-4
    kalman_measurement_var: float = 1e-3
    kalman_zscore_window: int = 20
    entry_zscore: float = -1.5
    exit_zscore: float = 1.0

    # Execution & Portfolio parameters
    slippage_rate: float = 0.0005  # 0.05% per side
    initial_capital: float = 100_000.0
    exit_on_crash_regime: bool = False


@dataclass(frozen=True)
class TradeRecord:
    """Completed round-trip long trade."""

    entry_time: pd.Timestamp
    exit_time: pd.Timestamp
    entry_price: float
    exit_price: float
    shares: float
    pnl: float
    return_pct: float
    entry_zscore: float
    entry_regime: int
    exit_reason: str


@dataclass
class BacktestResult:
    """Simulation output and summary metrics for a single strategy scenario."""

    scenario_name: str
    equity_curve: pd.Series
    trades: list[TradeRecord]
    signals: pd.DataFrame
    metrics: dict[str, float]


@dataclass
class ABComparisonResult:
    """Combined outputs from A/B backtesting Scenario A vs Scenario B."""

    config: BacktestConfig
    aligned_df: pd.DataFrame
    eval_start_idx: int
    scenario_a: BacktestResult
    scenario_b: BacktestResult
    buy_and_hold: BacktestResult


# ---------------------------------------------------------------------------
# Data Loading & Timestamp Alignment
# ---------------------------------------------------------------------------


def load_aligned_data(config: BacktestConfig) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load saved OHLCV data for ``regime_symbol`` and ``target_symbol`` and inner-join.

    Returns:
        Tuple ``(regime_df, target_df)`` with identical sorted UTC DatetimeIndex.
    """
    store = MarketDataStore(data_dir=config.data_dir, file_format=config.file_format)
    regime_df = store.load(config.regime_symbol, config.timeframe)
    if regime_df is None or regime_df.empty:
        raise FileNotFoundError(
            f"No cached data found for regime symbol '{config.regime_symbol}' "
            f"[{config.timeframe}] under '{store.data_dir}'."
        )

    target_df = store.load(config.target_symbol, config.timeframe)
    if target_df is None or target_df.empty:
        raise FileNotFoundError(
            f"No cached data found for target symbol '{config.target_symbol}' "
            f"[{config.timeframe}] under '{store.data_dir}'."
        )

    common_index = regime_df.index.intersection(target_df.index).sort_values()
    if common_index.empty:
        raise ValueError(
            f"No overlapping timestamps between {config.regime_symbol} and "
            f"{config.target_symbol} [{config.timeframe}]."
        )

    aligned_regime = regime_df.loc[common_index].copy()
    aligned_target = target_df.loc[common_index].copy()

    valid_price_mask = (
        (aligned_regime["close"] > 0)
        & (aligned_target["open"] > 0)
        & (aligned_target["close"] > 0)
    )
    aligned_regime = aligned_regime.loc[valid_price_mask]
    aligned_target = aligned_target.loc[valid_price_mask]

    if len(aligned_target) < 10:
        raise ValueError(
            f"Insufficient overlapping valid bars ({len(aligned_target)}) for backtest."
        )

    return aligned_regime, aligned_target


# ---------------------------------------------------------------------------
# Tier 1: Causal Walk-Forward HMM Regime Filter
# ---------------------------------------------------------------------------


def _logsumexp_1d(log_vals: np.ndarray) -> float:
    """Numerically stable log-sum-exp for a 1D array."""
    max_val = float(np.max(log_vals))
    if not np.isfinite(max_val):
        return -np.inf
    return max_val + float(np.log(np.sum(np.exp(log_vals - max_val))))


def _gaussian_emission_log_probs(
    x: np.ndarray,
    means: np.ndarray,
    covars: np.ndarray,
    covariance_type: str,
) -> np.ndarray:
    """Compute log N(x | mu_k, Sigma_k) for each HMM hidden state k."""
    n_states, n_dims = means.shape
    log_probs = np.empty(n_states, dtype=float)
    const_term = -0.5 * n_dims * math.log(2.0 * math.pi)

    for k in range(n_states):
        diff = x - means[k]
        if covariance_type == "diag":
            diag_var = np.maximum(covars[k], 1e-12)
            log_det = float(np.sum(np.log(diag_var)))
            quad = float(np.sum((diff**2) / diag_var))
        else:
            cov = covars[k]
            # Regularize diagonal slightly to guarantee positive-definiteness.
            cov_reg = cov + np.eye(n_dims) * 1e-9
            sign, log_det_raw = np.linalg.slogdet(cov_reg)
            if sign <= 0:
                diag_var = np.maximum(np.diag(cov_reg), 1e-9)
                log_det = float(np.sum(np.log(diag_var)))
                quad = float(np.sum((diff**2) / diag_var))
            else:
                log_det = float(log_det_raw)
                solved = np.linalg.solve(cov_reg, diff)
                quad = float(diff @ solved)
        log_probs[k] = const_term - 0.5 * (log_det + quad)

    return log_probs


@dataclass
class _FittedHMMState:
    """Frozen HMM parameters and causal forward filter state from a training window."""

    model: GaussianHMM
    covars: np.ndarray
    covariance_type: str
    scaler_mean: np.ndarray
    scaler_std: np.ndarray
    raw_to_canonical: dict[int, int]
    canonical_to_raw: np.ndarray
    alpha: np.ndarray

    def step(self, raw_obs: np.ndarray) -> tuple[int, np.ndarray]:
        """Advance causal forward filter by one observation and return canonical state."""
        scaled_obs = (raw_obs - self.scaler_mean) / self.scaler_std
        prior = self.alpha @ self.model.transmat_
        prior = np.maximum(prior, 1e-300)
        log_emit = _gaussian_emission_log_probs(
            scaled_obs,
            self.model.means_,
            self.covars,
            self.covariance_type,
        )
        log_post = np.log(prior) + log_emit
        log_norm = _logsumexp_1d(log_post)
        if np.isfinite(log_norm):
            self.alpha = np.exp(log_post - log_norm)
        else:
            self.alpha = prior / np.sum(prior)

        canonical_probs = self.alpha[self.canonical_to_raw]
        canonical_state = int(np.argmax(canonical_probs))
        return canonical_state, canonical_probs


class HMMRegimeFilter:
    """Walk-forward causal 3-state Gaussian HMM regime classifier on SPY."""

    def __init__(
        self,
        n_states: int = 3,
        vol_window: int = 20,
        min_train_bars: int = 252,
        retrain_interval: int = 21,
        window_type: str = "expanding",
        rolling_window: int = 504,
        random_state: int = 42,
    ) -> None:
        if n_states != 3:
            raise ValueError("HMMRegimeFilter requires exactly 3 states (0, 1, 2).")
        if window_type not in ("expanding", "rolling"):
            raise ValueError("window_type must be 'expanding' or 'rolling'.")
        if vol_window < 2:
            raise ValueError("vol_window must be >= 2.")
        if min_train_bars < 30:
            raise ValueError("min_train_bars must be >= 30.")

        self.n_states = n_states
        self.vol_window = vol_window
        self.min_train_bars = min_train_bars
        self.retrain_interval = max(1, retrain_interval)
        self.window_type = window_type
        self.rolling_window = max(min_train_bars, rolling_window)
        self.random_state = random_state

    def compute_features(self, close: pd.Series) -> pd.DataFrame:
        """Compute causal log-return and rolling volatility features from close prices."""
        ratio = (close / close.shift(1)).to_numpy(dtype=float)
        log_ret = pd.Series(np.log(ratio), index=close.index, dtype=float)
        rolling_vol = log_ret.rolling(
            window=self.vol_window, min_periods=self.vol_window
        ).std()
        return pd.DataFrame(
            {"spy_log_return": log_ret, "spy_rolling_vol": rolling_vol},
            index=close.index,
        )

    def _fit_window(self, train_raw: np.ndarray) -> _FittedHMMState:
        """Standardize training slice, fit GaussianHMM, and align state IDs causally."""
        scaler_mean = np.mean(train_raw, axis=0)
        scaler_std = np.std(train_raw, axis=0)
        scaler_std = np.where(scaler_std > 1e-12, scaler_std, 1.0)
        train_scaled = (train_raw - scaler_mean) / scaler_std

        model: GaussianHMM | None = None
        cov_type_used = "full"
        for cov_type in ("full", "diag"):
            candidate = GaussianHMM(
                n_components=self.n_states,
                covariance_type=cov_type,
                n_iter=200,
                tol=1e-4,
                min_covar=1e-3,
                random_state=self.random_state,
            )
            try:
                candidate.fit(train_scaled)
                model = candidate
                cov_type_used = cov_type
                break
            except (ValueError, np.linalg.LinAlgError) as exc:
                logger.debug("GaussianHMM(%s) fit failed, retrying fallback: %s", cov_type, exc)

        if model is None or model.covars_ is None:
            raise RuntimeError("Failed to fit GaussianHMM on training window.")
        covars = np.asarray(model.covars_, dtype=float)

        # Map hidden states deterministically using training-window statistics only:
        # Canonical 0 = lowest volatility (Calm Growth), 1 = medium (Noisy), 2 = highest (High-Vol).
        posteriors = model.predict_proba(train_scaled)
        weights = np.sum(posteriors, axis=0)
        unscaled_means = model.means_ * scaler_std + scaler_mean

        state_stats: list[tuple[float, float, int]] = []
        for raw_idx in range(self.n_states):
            if weights[raw_idx] > 1.0:
                mean_ret = float(np.sum(posteriors[:, raw_idx] * train_raw[:, 0]) / weights[raw_idx])
                mean_vol = float(np.sum(posteriors[:, raw_idx] * train_raw[:, 1]) / weights[raw_idx])
            else:
                mean_ret = float(unscaled_means[raw_idx, 0])
                mean_vol = float(unscaled_means[raw_idx, 1])
            state_stats.append((mean_vol, -mean_ret, raw_idx))

        state_stats.sort()
        raw_to_canonical = {raw_idx: canon for canon, (_, _, raw_idx) in enumerate(state_stats)}
        canonical_to_raw = np.array([raw_idx for _, _, raw_idx in state_stats], dtype=int)

        # Initialize causal forward filter belief alpha over the training slice itself.
        start_prior = np.maximum(model.startprob_, 1e-300)
        log_emit_0 = _gaussian_emission_log_probs(
            train_scaled[0], model.means_, covars, cov_type_used
        )
        log_alpha = np.log(start_prior) + log_emit_0
        alpha = np.exp(log_alpha - _logsumexp_1d(log_alpha))

        for obs in train_scaled[1:]:
            prior = np.maximum(alpha @ model.transmat_, 1e-300)
            log_emit = _gaussian_emission_log_probs(
                obs, model.means_, covars, cov_type_used
            )
            log_post = np.log(prior) + log_emit
            log_norm = _logsumexp_1d(log_post)
            alpha = np.exp(log_post - log_norm) if np.isfinite(log_norm) else prior / np.sum(prior)

        return _FittedHMMState(
            model=model,
            covars=covars,
            covariance_type=cov_type_used,
            scaler_mean=scaler_mean,
            scaler_std=scaler_std,
            raw_to_canonical=raw_to_canonical,
            canonical_to_raw=canonical_to_raw,
            alpha=alpha,
        )

    def transform_causal(self, close: pd.Series) -> pd.DataFrame:
        """Run strictly causal walk-forward HMM filtering across ``close``.

        At bar ``i``, only observations ``0..i`` are used to fit/update the HMM
        and infer ``regime[i]``. Backtest decisions for bar ``t`` must therefore
        read ``regime[t - 1]``.
        """
        features_df = self.compute_features(close)
        feat_vals = features_df[["spy_log_return", "spy_rolling_vol"]].to_numpy(dtype=float)
        n_bars = len(features_df)

        regimes = np.full(n_bars, -1, dtype=int)
        probs = np.full((n_bars, self.n_states), np.nan, dtype=float)

        valid_indices: list[int] = []
        fitted_state: _FittedHMMState | None = None

        for i in range(n_bars):
            row = feat_vals[i]
            if not np.all(np.isfinite(row)):
                continue

            valid_indices.append(i)
            valid_count = len(valid_indices)

            if valid_count < self.min_train_bars:
                continue

            retrain_due = (valid_count - self.min_train_bars) % self.retrain_interval == 0
            if fitted_state is None or retrain_due:
                if self.window_type == "rolling":
                    train_idx = valid_indices[-self.rolling_window :]
                else:
                    train_idx = valid_indices
                train_raw = feat_vals[train_idx]
                fitted_state = self._fit_window(train_raw)

                canonical_probs = fitted_state.alpha[fitted_state.canonical_to_raw]
                regimes[i] = int(np.argmax(canonical_probs))
                probs[i] = canonical_probs
            else:
                canon_state, canon_probs = fitted_state.step(row)
                regimes[i] = canon_state
                probs[i] = canon_probs

        result = features_df.copy()
        result["regime"] = regimes
        result["prob_calm"] = probs[:, 0]
        result["prob_noisy"] = probs[:, 1]
        result["prob_crash"] = probs[:, 2]
        return result


# ---------------------------------------------------------------------------
# Tier 2: Causal NumPy 1D Kalman Filter Signal Generator
# ---------------------------------------------------------------------------


class KalmanSignalGenerator:
    """Pure-NumPy causal 1D Local-Level Kalman Filter on log-close prices."""

    def __init__(
        self,
        process_var: float = 1e-4,
        measurement_var: float = 1e-3,
        zscore_window: int = 20,
    ) -> None:
        if process_var <= 0 or measurement_var <= 0:
            raise ValueError("process_var and measurement_var must be positive.")
        if zscore_window < 2:
            raise ValueError("zscore_window must be >= 2.")

        self.process_var = process_var
        self.measurement_var = measurement_var
        self.zscore_window = zscore_window

    def transform_causal(self, close: pd.Series) -> pd.DataFrame:
        """Estimate causal smoothed trend and innovation Z-score at each bar ``i``."""
        prices = close.to_numpy(dtype=float)
        if np.any(prices <= 0) or not np.all(np.isfinite(prices)):
            raise ValueError("Target close prices must be strictly positive and finite.")

        n_bars = len(prices)
        log_prices = np.log(prices)

        x_hat_arr = np.empty(n_bars, dtype=float)
        innov_arr = np.zeros(n_bars, dtype=float)
        innov_var_arr = np.empty(n_bars, dtype=float)
        zscore_arr = np.full(n_bars, np.nan, dtype=float)

        # Initialize filter at bar 0 with first observed log-price.
        x_hat = log_prices[0]
        p_cov = 1.0
        x_hat_arr[0] = x_hat
        innov_var_arr[0] = self.measurement_var

        q_var = self.process_var
        r_var = self.measurement_var

        for i in range(1, n_bars):
            # Predict step (strictly prior to observing bar i)
            x_pred = x_hat
            p_pred = p_cov + q_var

            # 1-step-ahead innovation (residual)
            innov = log_prices[i] - x_pred
            s_var = p_pred + r_var

            # Update step using observation at bar i
            kalman_gain = p_pred / s_var
            x_hat = x_pred + kalman_gain * innov
            p_cov = (1.0 - kalman_gain) * p_pred

            x_hat_arr[i] = x_hat
            innov_arr[i] = innov
            innov_var_arr[i] = s_var

            # Causal rolling Z-score of innovations using only bars <= i
            start_w = max(1, i - self.zscore_window + 1)
            win = innov_arr[start_w : i + 1]
            if len(win) >= 5:
                std_w = float(np.std(win, ddof=1))
                if std_w > 1e-12:
                    zscore_arr[i] = (innov - float(np.mean(win))) / std_w
                else:
                    zscore_arr[i] = innov / math.sqrt(s_var)
            else:
                zscore_arr[i] = innov / math.sqrt(s_var)

        return pd.DataFrame(
            {
                "kalman_trend": np.exp(x_hat_arr),
                "kalman_innovation": innov_arr,
                "kalman_zscore": zscore_arr,
            },
            index=close.index,
        )


# ---------------------------------------------------------------------------
# Portfolio Simulation & Performance Metrics
# ---------------------------------------------------------------------------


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
) -> BacktestResult:
    """Simulate causal long-only execution from ``t-1`` signals filled at ``open[t]``."""
    opens = market_df["open"].to_numpy(dtype=float)
    closes = market_df["close"].to_numpy(dtype=float)
    zscores = market_df["kalman_zscore"].to_numpy(dtype=float)
    regimes = market_df["regime"].to_numpy(dtype=int)
    timestamps = market_df.index

    cash = float(config.initial_capital)
    shares = 0.0
    in_position = False
    entry_time: pd.Timestamp | None = None
    entry_price = 0.0
    entry_z = 0.0
    entry_reg = -1
    exposure_bars = 0

    equity_values: list[float] = []
    eval_timestamps: list[pd.Timestamp] = []
    trades: list[TradeRecord] = []
    signal_rows: list[dict[str, object]] = []

    for t in range(eval_start_idx, len(market_df)):
        z_prev = zscores[t - 1]
        reg_prev = int(regimes[t - 1])
        ts_t = timestamps[t]

        if not in_position:
            entry_signal = np.isfinite(z_prev) and (z_prev <= config.entry_zscore)
            regime_allows_buy = (not use_hmm_filter) or (reg_prev != 2)

            if entry_signal and regime_allows_buy:
                fill_price = opens[t] * (1.0 + config.slippage_rate)
                shares = cash / fill_price
                cash = 0.0
                in_position = True
                entry_time = ts_t
                entry_price = fill_price
                entry_z = float(z_prev)
                entry_reg = reg_prev
                signal_rows.append(
                    {
                        "timestamp": ts_t,
                        "action": "BUY",
                        "fill_price": fill_price,
                        "close_price": closes[t],
                        "zscore_prev": float(z_prev),
                        "regime_prev": reg_prev,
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
                    }
                )
        else:
            z_exit = np.isfinite(z_prev) and (z_prev >= config.exit_zscore)
            regime_exit = (
                use_hmm_filter and config.exit_on_crash_regime and (reg_prev == 2)
            )
            if z_exit or regime_exit:
                fill_price = opens[t] * (1.0 - config.slippage_rate)
                proceeds = shares * fill_price
                cost_basis = shares * entry_price
                pnl = proceeds - cost_basis
                ret_pct = (fill_price / entry_price - 1.0) * 100.0
                exit_reason = "kalman_exit" if z_exit else "hmm_crash_exit"

                if entry_time is None:
                    raise RuntimeError("Internal backtest error: missing entry_time for open position.")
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
                signal_rows.append(
                    {
                        "timestamp": ts_t,
                        "action": "SELL",
                        "fill_price": fill_price,
                        "close_price": closes[t],
                        "zscore_prev": float(z_prev),
                        "regime_prev": reg_prev,
                    }
                )

        if in_position:
            exposure_bars += 1

        mtm_equity = cash + shares * closes[t]
        equity_values.append(mtm_equity)
        eval_timestamps.append(ts_t)

    equity_curve = pd.Series(equity_values, index=pd.DatetimeIndex(eval_timestamps), name=scenario_name)
    signals_df = (
        pd.DataFrame(signal_rows).set_index("timestamp")
        if signal_rows
        else pd.DataFrame(
            columns=["action", "fill_price", "close_price", "zscore_prev", "regime_prev"]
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
) -> BacktestResult:
    """Compute passive Buy & Hold benchmark over the exact out-of-sample slice."""
    eval_slice = market_df.iloc[eval_start_idx:]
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


def resolve_hmm_min_train_bars(
    requested_min_train: int,
    total_bars: int,
    vol_window: int,
    min_eval_bars: int = 20,
) -> int:
    """Adapt ``hmm_min_train_bars`` safely when available history is shorter than requested."""
    valid_bars = total_bars - vol_window - 1
    if valid_bars < 30:
        raise ValueError(
            f"Insufficient bars ({total_bars}) for HMM warm-up with vol_window={vol_window}."
        )
    max_possible_train = max(30, valid_bars - max(1, min_eval_bars))
    return min(requested_min_train, max_possible_train)


def run_ab_comparison(
    config: BacktestConfig,
    regime_df: pd.DataFrame | None = None,
    target_df: pd.DataFrame | None = None,
) -> ABComparisonResult:
    """Execute Tier 1 HMM + Tier 2 Kalman pipeline and compare Scenarios A and B."""
    if regime_df is None or target_df is None:
        regime_df, target_df = load_aligned_data(config)

    # Adapt HMM min_train_bars safely if dataset is shorter (e.g., 1h 6-month cache).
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

    aligned_df = target_df.copy()
    aligned_df["spy_close"] = regime_df["close"]
    for col in hmm_out.columns:
        aligned_df[col] = hmm_out[col]
    for col in kalman_out.columns:
        aligned_df[col] = kalman_out[col]

    # First bar t >= 1 where both regime[t-1] and kalman_zscore[t-1] are valid.
    prev_valid = (aligned_df["regime"].shift(1) >= 0) & aligned_df["kalman_zscore"].shift(1).notna()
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


# ---------------------------------------------------------------------------
# Reporting & Visualization
# ---------------------------------------------------------------------------


def _count_blocked_buys(result: ABComparisonResult) -> int:
    """Count Scenario B buy signals blocked by Tier 1 HMM Regime 2."""
    signals = result.scenario_b.signals
    return int((signals["action"] == "BLOCKED_BUY").sum()) if not signals.empty else 0


def format_ab_report(result: ABComparisonResult) -> str:
    """Format A/B testing metrics comparison table for terminal output."""
    cfg = result.config
    eval_df = result.aligned_df.iloc[result.eval_start_idx :]
    start_str = eval_df.index.min().strftime("%Y-%m-%d")
    end_str = eval_df.index.max().strftime("%Y-%m-%d")

    regime_counts = (
        result.aligned_df["regime"]
        .iloc[max(0, result.eval_start_idx - 1) : -1]
        .value_counts()
        .to_dict()
    )

    rows = [result.scenario_a, result.scenario_b, result.buy_and_hold]
    header = (
        f"\n{'=' * 94}\n"
        f"A/B BACKTEST REPORT | Target: {cfg.target_symbol} | Regime: {cfg.regime_symbol} "
        f"| Timeframe: {cfg.timeframe}\n"
        f"Out-of-Sample Period: {start_str} -> {end_str} ({len(eval_df)} bars) "
        f"| Slippage: {cfg.slippage_rate * 100:.2f}%/side\n"
        f"HMM ({cfg.hmm_window_type}) States Observed [t-1]: "
        f"0(Calm)={regime_counts.get(0, 0)}, "
        f"1(Noisy)={regime_counts.get(1, 0)}, "
        f"2(High-Vol)={regime_counts.get(2, 0)}\n"
        f"{'-' * 94}\n"
        f"{'Scenario':<28} {'Total Ret':>11} {'Sharpe':>9} {'Max DD':>10} "
        f"{'Win Rate':>10} {'Trades':>8} {'Exposure':>10}\n"
        f"{'-' * 94}"
    )

    lines = [header]
    for res in rows:
        m = res.metrics
        lines.append(
            f"{res.scenario_name:<28} "
            f"{m['total_return_pct']:>10.2f}% "
            f"{m['sharpe_ratio']:>9.2f} "
            f"{m['max_drawdown_pct']:>9.2f}% "
            f"{m['win_rate_pct']:>9.2f}% "
            f"{int(m['num_trades']):>8d} "
            f"{m['exposure_pct']:>9.1f}%"
        )

    blocked_count = _count_blocked_buys(result)
    lines.append("-" * 94)
    lines.append(
        f"Initial Capital: ${cfg.initial_capital:,.2f} | "
        f"Final A: ${result.scenario_a.metrics['final_equity']:,.2f} | "
        f"Final B: ${result.scenario_b.metrics['final_equity']:,.2f} | "
        f"Blocked Buys by HMM State 2: {blocked_count}"
    )
    lines.append("=" * 94)
    return "\n".join(lines)


def format_watchlist_summary(results: Sequence[ABComparisonResult]) -> str:
    """Format a compact cross-symbol summary table for multi-symbol backtests."""
    if not results:
        return ""

    tf = results[0].config.timeframe
    header = (
        f"\n{'=' * 94}\n"
        f"WATCHLIST SUMMARY ({len(results)} symbols | Timeframe: {tf})\n"
        f"{'-' * 94}\n"
        f"{'Symbol':<8} {'A Ret':>10} {'B Ret':>10} {'B&H Ret':>10} "
        f"{'A Sharpe':>9} {'B Sharpe':>9} {'B MaxDD':>10} {'Blocked':>9}\n"
        f"{'-' * 94}"
    )
    lines = [header]
    for res in results:
        ma = res.scenario_a.metrics
        mb = res.scenario_b.metrics
        mh = res.buy_and_hold.metrics
        blocked_count = _count_blocked_buys(res)
        lines.append(
            f"{res.config.target_symbol:<8} "
            f"{ma['total_return_pct']:>9.2f}% "
            f"{mb['total_return_pct']:>9.2f}% "
            f"{mh['total_return_pct']:>9.2f}% "
            f"{ma['sharpe_ratio']:>9.2f} "
            f"{mb['sharpe_ratio']:>9.2f} "
            f"{mb['max_drawdown_pct']:>9.2f}% "
            f"{blocked_count:>9d}"
        )
    lines.append("=" * 94)
    return "\n".join(lines)


def _shade_hmm_regimes(ax: Axes, timestamps: pd.DatetimeIndex, regimes: np.ndarray) -> None:
    """Draw contiguous colored background regions representing HMM regimes."""
    if len(timestamps) == 0:
        return

    run_start = 0
    current_state = int(regimes[0])

    for i in range(1, len(regimes) + 1):
        state = int(regimes[i]) if i < len(regimes) else None
        if state != current_state:
            if current_state in REGIME_COLORS:
                x0 = mdates.date2num(timestamps[run_start].to_pydatetime())
                end_idx = min(i, len(timestamps) - 1)
                x1 = mdates.date2num(timestamps[end_idx].to_pydatetime())
                if x1 == x0:
                    x1 = x0 + 1.0
                ax.axvspan(
                    x0,
                    x1,
                    color=REGIME_COLORS[current_state],
                    alpha=0.14,
                    linewidth=0,
                    zorder=0,
                )
            if state is not None:
                run_start = i
                current_state = state


def plot_backtest_results(
    result: ABComparisonResult,
    output_path: str | Path | None = None,
    show: bool = False,
) -> Path:
    """Plot price, HMM regime background bands, Kalman trend/z-score, signals, and equity."""
    cfg = result.config
    if output_path is None:
        out_dir = Path(cfg.output_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        resolved_path = out_dir / f"backtest_{cfg.target_symbol}_{cfg.timeframe}.png"
    else:
        resolved_path = Path(output_path)
        resolved_path.parent.mkdir(parents=True, exist_ok=True)

    eval_df = result.aligned_df.iloc[result.eval_start_idx :]
    ts = (
        eval_df.index
        if isinstance(eval_df.index, pd.DatetimeIndex)
        else pd.DatetimeIndex(eval_df.index)
    )
    # Display the regime[t-1] state that governed decisions at each bar t.
    decision_regimes = result.aligned_df["regime"].shift(1).iloc[result.eval_start_idx :].fillna(-1).to_numpy(dtype=int)

    plt.style.use("seaborn-v0_8-whitegrid")
    fig, (ax_price, ax_z, ax_eq) = plt.subplots(
        3,
        1,
        figsize=(16, 11),
        sharex=True,
        gridspec_kw={"height_ratios": [2.4, 1.0, 1.3]},
    )

    # Panel 1: Price, Kalman trend, HMM background shading, and Scenario B signals
    _shade_hmm_regimes(ax_price, ts, decision_regimes)
    ax_price.plot(
        ts,
        eval_df["close"],
        color="#1f2d3d",
        linewidth=1.5,
        label=f"{cfg.target_symbol} Close",
        zorder=3,
    )
    ax_price.plot(
        ts,
        eval_df["kalman_trend"],
        color="#2980b9",
        linewidth=1.4,
        linestyle="--",
        label="Kalman Smoothed Trend",
        zorder=4,
    )

    sig_b = result.scenario_b.signals
    if not sig_b.empty:
        buys = sig_b[sig_b["action"] == "BUY"]
        sells = sig_b[sig_b["action"] == "SELL"]
        blocked = sig_b[sig_b["action"] == "BLOCKED_BUY"]

        if not buys.empty:
            ax_price.scatter(
                buys.index,
                buys["close_price"],
                marker="^",
                s=95,
                color="#00897b",
                edgecolor="black",
                linewidth=0.6,
                zorder=6,
                label="Scenario B BUY",
            )
        if not sells.empty:
            ax_price.scatter(
                sells.index,
                sells["close_price"],
                marker="v",
                s=95,
                color="#c0392b",
                edgecolor="black",
                linewidth=0.6,
                zorder=6,
                label="Scenario B SELL",
            )
        if not blocked.empty:
            ax_price.scatter(
                blocked.index,
                blocked["close_price"],
                marker="x",
                s=75,
                color="#8e44ad",
                linewidth=1.8,
                zorder=6,
                label="Blocked Buy (HMM State 2)",
            )

    regime_patches = [
        mpatches.Patch(color=REGIME_COLORS[k], alpha=0.25, label=REGIME_LABELS[k])
        for k in (0, 1, 2)
    ]
    handles, _ = ax_price.get_legend_handles_labels()
    ax_price.legend(
        handles=[*handles, *regime_patches],
        loc="upper left",
        fontsize=8.5,
        ncol=2,
        framealpha=0.92,
    )
    ax_price.set_ylabel("Price ($)", fontsize=10)
    ax_price.set_title(
        f"{cfg.target_symbol} ({cfg.timeframe}) — Causal 2-Tier Backtest "
        f"(Tier 1: {cfg.regime_symbol} HMM | Tier 2: Kalman Filter | Slippage: {cfg.slippage_rate * 100:.2f}%/side)",
        fontsize=12.5,
        fontweight="bold",
    )

    # Panel 2: Kalman Innovation Z-score (shifted t-1 to align with decision bar t)
    z_decision = result.aligned_df["kalman_zscore"].shift(1).iloc[result.eval_start_idx :]
    ax_z.plot(ts, z_decision, color="#34495e", linewidth=1.1, label="Kalman Residual Z-score [t-1]")
    ax_z.axhline(cfg.entry_zscore, color="#00897b", linestyle="--", linewidth=1.0, label=f"Entry ({cfg.entry_zscore:+.1f})")
    ax_z.axhline(cfg.exit_zscore, color="#c0392b", linestyle="--", linewidth=1.0, label=f"Exit ({cfg.exit_zscore:+.1f})")
    ax_z.axhline(0.0, color="#7f8c8d", linestyle=":", linewidth=0.9)
    ax_z.set_ylabel("Z-score", fontsize=10)
    ax_z.legend(loc="upper left", fontsize=8.5, ncol=3, framealpha=0.9)

    # Panel 3: Equity Curve A/B Comparison
    eq_a = result.scenario_a.equity_curve
    eq_b = result.scenario_b.equity_curve
    eq_bh = result.buy_and_hold.equity_curve
    ma = result.scenario_a.metrics
    mb = result.scenario_b.metrics
    mbh = result.buy_and_hold.metrics

    ax_eq.plot(
        eq_a.index,
        eq_a.values,
        color="#e67e22",
        linewidth=1.6,
        label=(
            f"Scenario A (Kalman Only): Ret={ma['total_return_pct']:+.1f}%, "
            f"Sharpe={ma['sharpe_ratio']:.2f}, MaxDD={ma['max_drawdown_pct']:.1f}%, "
            f"WR={ma['win_rate_pct']:.1f}%"
        ),
    )
    ax_eq.plot(
        eq_b.index,
        eq_b.values,
        color="#1b7f5c",
        linewidth=2.0,
        label=(
            f"Scenario B (HMM + Kalman): Ret={mb['total_return_pct']:+.1f}%, "
            f"Sharpe={mb['sharpe_ratio']:.2f}, MaxDD={mb['max_drawdown_pct']:.1f}%, "
            f"WR={mb['win_rate_pct']:.1f}%"
        ),
    )
    ax_eq.plot(
        eq_bh.index,
        eq_bh.values,
        color="#7f8c8d",
        linewidth=1.2,
        linestyle=":",
        label=(
            f"Buy & Hold: Ret={mbh['total_return_pct']:+.1f}%, "
            f"Sharpe={mbh['sharpe_ratio']:.2f}, MaxDD={mbh['max_drawdown_pct']:.1f}%"
        ),
    )
    ax_eq.set_ylabel("Equity ($)", fontsize=10)
    ax_eq.set_xlabel("Date (UTC)", fontsize=10)
    ax_eq.legend(loc="upper left", fontsize=8.5, framealpha=0.92)
    ax_eq.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))

    try:
        fig.tight_layout()
        fig.savefig(resolved_path, dpi=160, bbox_inches="tight")
        if show:
            plt.show()
    finally:
        plt.close(fig)
    return resolved_path


# ---------------------------------------------------------------------------
# CLI Entrypoint
# ---------------------------------------------------------------------------


def resolve_target_symbols(
    symbol: str | None = None,
    symbols: Sequence[str] | None = None,
    env_path: str | Path | None = None,
) -> tuple[str, ...]:
    """Resolve backtest target symbols from CLI options or ``DEFAULT_WATCHLIST``."""
    if symbol is not None and symbols is not None:
        raise ValueError("Specify either 'symbol' or 'symbols', not both.")

    if symbol is not None:
        normalized = normalize_symbols([symbol])
        if not normalized:
            raise ValueError("Target --symbol cannot be empty.")
        return normalized

    if symbols is not None:
        normalized = parse_watchlist(" ".join(symbols), fallback=())
        if not normalized:
            raise ValueError("Target --symbols cannot be empty.")
        return normalized

    return load_default_watchlist(env_path=env_path)


def _resolve_plot_output_path(
    output_arg: str | None,
    symbol: str,
    timeframe: str,
    multi_symbol: bool,
) -> str | Path | None:
    """Resolve per-symbol PNG output path without overwriting in multi-symbol runs."""
    if output_arg is None or not multi_symbol:
        return output_arg

    path = Path(output_arg)
    if path.is_dir() or output_arg.endswith(("/", "\\")):
        return path / f"backtest_{symbol}_{timeframe}.png"

    suffix = path.suffix or ".png"
    return path.with_name(f"{path.stem}_{symbol}{suffix}")


def _build_backtest_config(args: argparse.Namespace, symbol: str) -> BacktestConfig:
    """Construct a ``BacktestConfig`` for a single target symbol from parsed CLI args."""
    return BacktestConfig(
        target_symbol=symbol,
        regime_symbol=args.regime_symbol.strip().upper(),
        timeframe=args.timeframe,
        data_dir=args.data_dir,
        file_format=args.format,
        hmm_min_train_bars=args.min_train_bars,
        hmm_retrain_interval=args.retrain_interval,
        hmm_window_type=args.window_type,
        hmm_rolling_window=args.rolling_window,
        entry_zscore=args.entry_z,
        exit_zscore=args.exit_z,
        slippage_rate=args.slippage_bps / 10_000.0,
        exit_on_crash_regime=args.exit_on_crash,
    )


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments for running the 2-tier causal backtest."""
    parser = argparse.ArgumentParser(
        description="Two-tier causal backtest engine (SPY HMM Regime Filter + Kalman Filter)."
    )
    default_watchlist = " ".join(load_default_watchlist())
    symbol_group = parser.add_mutually_exclusive_group()
    symbol_group.add_argument(
        "--symbol",
        default=None,
        help="Single target symbol to backtest (default: run DEFAULT_WATCHLIST)",
    )
    symbol_group.add_argument(
        "--symbols",
        nargs="+",
        default=None,
        help=f"Target symbols to backtest (default from DEFAULT_WATCHLIST env: {default_watchlist})",
    )
    parser.add_argument("--regime-symbol", default="SPY", help="Market regime symbol (default: SPY)")
    parser.add_argument("--timeframe", default="1d", choices=("1d", "1h"), help="Bar timeframe")
    parser.add_argument("--data-dir", default=str(DEFAULT_DATA_DIR), help="Cached data directory")
    parser.add_argument("--format", default="parquet", choices=("parquet", "csv"), help="Cache file format")
    parser.add_argument("--window-type", default="expanding", choices=("expanding", "rolling"), help="HMM fit window mode")
    parser.add_argument("--rolling-window", type=int, default=504, help="HMM rolling window size")
    parser.add_argument("--min-train-bars", type=int, default=252, help="Minimum bars before first HMM fit")
    parser.add_argument("--retrain-interval", type=int, default=21, help="Bars between HMM refits")
    parser.add_argument("--entry-z", type=float, default=-1.5, help="Kalman Z-score long entry threshold")
    parser.add_argument("--exit-z", type=float, default=1.0, help="Kalman Z-score exit threshold")
    parser.add_argument("--slippage-bps", type=float, default=5.0, help="One-way slippage in bps (default: 5.0 = 0.05%%)")
    parser.add_argument("--exit-on-crash", action="store_true", help="Force exit open long in Scenario B if HMM hits State 2")
    parser.add_argument("--output", default=None, help="Optional custom output PNG path (or directory in multi-symbol runs)")
    parser.add_argument("--show", action="store_true", help="Display plot interactively")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> None:
    """Run A/B backtest comparison and export visualization."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s - %(message)s",
    )
    args = parse_args(argv)
    target_symbols = resolve_target_symbols(symbol=args.symbol, symbols=args.symbols)
    multi_symbol = len(target_symbols) > 1

    results: list[ABComparisonResult] = []
    failed_symbols: list[tuple[str, Exception]] = []

    for sym in target_symbols:
        config = _build_backtest_config(args, sym)
        try:
            result = run_ab_comparison(config)
        except (FileNotFoundError, ValueError) as exc:
            if not multi_symbol:
                raise
            logger.error("Backtest failed for %s [%s]: %s", sym, config.timeframe, exc)
            failed_symbols.append((sym, exc))
            continue

        results.append(result)
        print(format_ab_report(result))
        out_path = _resolve_plot_output_path(
            args.output,
            symbol=sym,
            timeframe=config.timeframe,
            multi_symbol=multi_symbol,
        )
        plot_path = plot_backtest_results(result, output_path=out_path, show=args.show)
        print(f"\nSaved backtest chart -> {plot_path}")

    if multi_symbol and results:
        print(format_watchlist_summary(results))

    if failed_symbols:
        failed_list = ", ".join(sym for sym, _ in failed_symbols)
        raise SystemExit(f"Backtest failed for symbol(s): {failed_list}")


if __name__ == "__main__":
    main()
