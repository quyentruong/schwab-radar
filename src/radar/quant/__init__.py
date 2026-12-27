"""Shared causal quantitative models enforcing Train/Serve Parity."""

from __future__ import annotations

from radar.quant.alignment import AlignmentConfigLike, load_aligned_data
from radar.quant.bull_exit import (
    BullExitConfig,
    BullExitDecision,
    BullExitEvaluator,
    evaluate_bull_exit,
    infer_causal_position_context,
)
from radar.quant.crash_guard import (
    CrashGuardConfig,
    CrashGuardEvaluator,
    evaluate_crash_exit,
    evaluate_entry_guard,
)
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
    "BullExitConfig",
    "BullExitDecision",
    "BullExitEvaluator",
    "CrashGuardConfig",
    "CrashGuardEvaluator",
    "HMMRegimeFilter",
    "KalmanSignalGenerator",
    "REGIME_COLORS",
    "REGIME_LABELS",
    "_FittedHMMState",
    "_gaussian_emission_log_probs",
    "_logsumexp_1d",
    "evaluate_bull_exit",
    "evaluate_crash_exit",
    "evaluate_entry_guard",
    "infer_causal_position_context",
    "load_aligned_data",
    "resolve_hmm_min_train_bars",
]
