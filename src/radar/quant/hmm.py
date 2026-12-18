"""Tier 1: Strictly causal walk-forward Gaussian HMM Regime Filter."""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass

import numpy as np
import pandas as pd
from hmmlearn.hmm import GaussianHMM

logger = logging.getLogger(__name__)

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


def _has_valid_prob_matrices(model: GaussianHMM) -> bool:
    """Return True when ``startprob_`` and every ``transmat_`` row are valid distributions."""
    startprob = np.asarray(model.startprob_, dtype=float)
    transmat = np.asarray(model.transmat_, dtype=float)
    if not (np.all(np.isfinite(startprob)) and np.all(np.isfinite(transmat))):
        return False
    if np.any(startprob < 0.0) or np.any(transmat < 0.0):
        return False
    if not np.isclose(float(np.sum(startprob)), 1.0, atol=1e-6):
        return False
    return bool(np.allclose(np.sum(transmat, axis=1), 1.0, atol=1e-6))


def _sanitize_hmm_probs(model: GaussianHMM, n_states: int) -> None:
    """Repair zero-sum or non-finite ``startprob_``/``transmat_`` rows causally."""
    uniform = np.full(n_states, 1.0 / n_states, dtype=float)

    raw_start = np.asarray(model.startprob_, dtype=float)
    startprob = np.where(np.isfinite(raw_start), np.maximum(raw_start, 0.0), 0.0)
    start_sum = float(np.sum(startprob))
    model.startprob_ = startprob / start_sum if start_sum > 0.0 else uniform.copy()

    transmat = np.asarray(model.transmat_, dtype=float)
    clean = np.where(np.isfinite(transmat), np.maximum(transmat, 0.0), 0.0)
    for k in range(clean.shape[0]):
        row_sum = float(np.sum(clean[k]))
        if row_sum <= 0.0:
            clean[k] = uniform
        else:
            clean[k] = clean[k] / row_sum
    model.transmat_ = clean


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
        fallback_model: GaussianHMM | None = None
        fallback_cov_type = "full"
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
            except (ValueError, np.linalg.LinAlgError) as exc:
                logger.debug(
                    "GaussianHMM(%s) fit failed, retrying fallback: %s", cov_type, exc
                )
                continue

            if _has_valid_prob_matrices(candidate):
                model = candidate
                cov_type_used = cov_type
                break

            logger.debug(
                "GaussianHMM(%s) produced degenerate transition matrix (row_sums=%s); retrying fallback.",
                cov_type,
                np.asarray(candidate.transmat_, dtype=float).sum(axis=1),
            )
            if fallback_model is None:
                fallback_model = candidate
                fallback_cov_type = cov_type

        if model is None and fallback_model is not None:
            _sanitize_hmm_probs(fallback_model, self.n_states)
            logger.warning(
                "Sanitized degenerate GaussianHMM(%s) probability matrix on %d-bar training window.",
                fallback_cov_type,
                len(train_scaled),
            )
            model = fallback_model
            cov_type_used = fallback_cov_type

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
                mean_ret = float(
                    np.sum(posteriors[:, raw_idx] * train_raw[:, 0]) / weights[raw_idx]
                )
                mean_vol = float(
                    np.sum(posteriors[:, raw_idx] * train_raw[:, 1]) / weights[raw_idx]
                )
            else:
                mean_ret = float(unscaled_means[raw_idx, 0])
                mean_vol = float(unscaled_means[raw_idx, 1])
            state_stats.append((mean_vol, -mean_ret, raw_idx))

        state_stats.sort()
        raw_to_canonical = {
            raw_idx: canon for canon, (_, _, raw_idx) in enumerate(state_stats)
        }
        canonical_to_raw = np.array(
            [raw_idx for _, _, raw_idx in state_stats], dtype=int
        )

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
            alpha = (
                np.exp(log_post - log_norm)
                if np.isfinite(log_norm)
                else prior / np.sum(prior)
            )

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
        feat_vals = features_df[["spy_log_return", "spy_rolling_vol"]].to_numpy(
            dtype=float
        )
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

            retrain_due = (
                valid_count - self.min_train_bars
            ) % self.retrain_interval == 0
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
