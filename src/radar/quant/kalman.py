"""Tier 2: Pure-NumPy causal 1D Local-Level Kalman Filter Signal Generator."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd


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
        x_pred_arr = np.empty(n_bars, dtype=float)
        innov_arr = np.zeros(n_bars, dtype=float)
        innov_var_arr = np.empty(n_bars, dtype=float)
        zscore_arr = np.full(n_bars, np.nan, dtype=float)

        # Initialize filter at bar 0 with first observed log-price.
        x_hat = log_prices[0]
        p_cov = 1.0
        x_hat_arr[0] = x_hat
        x_pred_arr[0] = x_hat
        innov_var_arr[0] = self.measurement_var

        q_var = self.process_var
        r_var = self.measurement_var

        for i in range(1, n_bars):
            # Predict step (strictly prior to observing bar i)
            x_pred = x_hat
            p_pred = p_cov + q_var
            x_pred_arr[i] = x_pred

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

        trend_arr = np.exp(x_hat_arr)
        prior_trend_arr = np.exp(x_pred_arr)
        slope_pct_arr = np.zeros(n_bars, dtype=float)
        if n_bars > 1:
            slope_pct_arr[1:] = (trend_arr[1:] / trend_arr[:-1] - 1.0) * 100.0

        return pd.DataFrame(
            {
                "kalman_trend": trend_arr,
                "kalman_prior_trend": prior_trend_arr,
                "kalman_trend_slope_pct": slope_pct_arr,
                "kalman_innovation": innov_arr,
                "kalman_zscore": zscore_arr,
            },
            index=close.index,
        )
