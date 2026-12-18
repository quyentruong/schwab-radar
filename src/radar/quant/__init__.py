"""Shared causal quantitative models enforcing Train/Serve Parity."""

from __future__ import annotations

from radar.quant.alignment import AlignmentConfigLike, load_aligned_data
from radar.quant.hmm import (
    REGIME_COLORS,
    REGIME_LABELS,
    HMMRegimeFilter,
    _FittedHMMState,
    _gaussian_emission_log_probs,
    _logsumexp_1d,
    resolve_hmm_min_train_bars,
)
from radar.quant.kalman import KalmanSignalGenerator

__all__ = [
    "AlignmentConfigLike",
    "HMMRegimeFilter",
    "KalmanSignalGenerator",
    "REGIME_COLORS",
    "REGIME_LABELS",
    "_FittedHMMState",
    "_gaussian_emission_log_probs",
    "_logsumexp_1d",
    "load_aligned_data",
    "resolve_hmm_min_train_bars",
]
