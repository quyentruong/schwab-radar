"""Two-tier causal A/B backtesting engine, reporting, and Matplotlib plotting."""

from __future__ import annotations

from radar.backtest.cli import (
    _build_backtest_config,
    _resolve_plot_output_path,
    main,
    parse_args,
    resolve_target_symbols,
)
from radar.backtest.engine import (
    _run_buy_and_hold,
    compute_metrics,
    run_ab_comparison,
    run_backtest,
)
from radar.backtest.models import (
    ANNUALIZATION_BARS,
    DEFAULT_OUTPUT_DIR,
    ABComparisonResult,
    BacktestConfig,
    BacktestResult,
    TradeRecord,
)
from radar.backtest.optimizer import (
    SUPPORTED_OBJECTIVES,
    AutoTuneConfig,
    CandidateScore,
    SymbolTuneResult,
    compute_objective_score,
    format_tune_report,
    format_tune_summary,
    tune_symbol_params,
    tune_watchlist_params,
)
from radar.backtest.plotting import _shade_hmm_regimes, plot_backtest_results
from radar.backtest.reporting import (
    _count_blocked_buys,
    format_ab_report,
    format_watchlist_summary,
)
from radar.quant import (
    REGIME_COLORS,
    REGIME_LABELS,
    BullExitConfig,
    BullExitDecision,
    BullExitEvaluator,
    HMMRegimeFilter,
    KalmanSignalGenerator,
    _FittedHMMState,
    _gaussian_emission_log_probs,
    _logsumexp_1d,
    evaluate_bull_exit,
    load_aligned_data,
    resolve_hmm_min_train_bars,
)

__all__ = [
    "ABComparisonResult",
    "ANNUALIZATION_BARS",
    "AutoTuneConfig",
    "BacktestConfig",
    "BacktestResult",
    "BullExitConfig",
    "BullExitDecision",
    "BullExitEvaluator",
    "CandidateScore",
    "DEFAULT_OUTPUT_DIR",
    "HMMRegimeFilter",
    "KalmanSignalGenerator",
    "REGIME_COLORS",
    "REGIME_LABELS",
    "SUPPORTED_OBJECTIVES",
    "SymbolTuneResult",
    "TradeRecord",
    "_FittedHMMState",
    "_build_backtest_config",
    "_count_blocked_buys",
    "_gaussian_emission_log_probs",
    "_logsumexp_1d",
    "_resolve_plot_output_path",
    "_run_buy_and_hold",
    "_shade_hmm_regimes",
    "compute_metrics",
    "compute_objective_score",
    "evaluate_bull_exit",
    "format_ab_report",
    "format_tune_report",
    "format_tune_summary",
    "format_watchlist_summary",
    "load_aligned_data",
    "main",
    "parse_args",
    "plot_backtest_results",
    "resolve_hmm_min_train_bars",
    "resolve_target_symbols",
    "run_ab_comparison",
    "run_backtest",
    "tune_symbol_params",
    "tune_watchlist_params",
]
