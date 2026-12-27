"""Causal per-symbol Tier 2 Kalman auto-tuner with Holdout Validation Gate."""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass, field, replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Mapping, Sequence

import numpy as np
import pandas as pd

from radar.backtest.engine import run_backtest
from radar.backtest.models import BacktestConfig
from radar.data import (
    DEFAULT_DATA_DIR,
    DataPaths,
    KalmanParamSet,
    MarketDataStore,
    RegimeMapStore,
    SymbolParamProfile,
    SymbolParamsStore,
    TuneMetricsSnapshot,
    validate_symbol_token,
)
from radar.quant import (
    BullExitConfig,
    BullExitEvaluator,
    CrashGuardConfig,
    CrashGuardEvaluator,
    HMMRegimeFilter,
    KalmanSignalGenerator,
    load_aligned_data,
    resolve_hmm_min_train_bars,
)
from radar.scanner import SUPPORTED_SCANNER_TIMEFRAMES, filter_closed_bars

logger = logging.getLogger(__name__)

SUPPORTED_OBJECTIVES: tuple[str, ...] = ("sharpe_dd", "sharpe", "calmar", "return")

DEFAULT_KALMAN_Q_GRID: tuple[float, ...] = (2e-5, 5e-5, 1e-4, 2.5e-4, 5e-4)
DEFAULT_KALMAN_MEASUREMENT_VAR: float = 1e-3
DEFAULT_KALMAN_WINDOW_GRID: tuple[int, ...] = (15, 20, 30)
DEFAULT_ENTRY_Z_GRID: tuple[float, ...] = (-2.25, -2.0, -1.75, -1.5, -1.25)
DEFAULT_EXIT_Z_GRID: tuple[float, ...] = (0.5, 0.75, 1.0, 1.5)


@dataclass(frozen=True)
class AutoTuneConfig:
    """Configuration for causal walk-forward / holdout Kalman parameter tuning."""

    timeframe: str = "1h"
    data_dir: str | Path = DEFAULT_DATA_DIR
    file_format: str = "parquet"
    objective: str = "sharpe_dd"
    train_ratio: float = 0.70
    min_train_bars: int = 120
    min_val_bars: int = 60
    min_train_trades: int = 4
    min_val_trades: int = 2
    top_k_validate: int = 8
    min_val_improvement: float = 0.10
    max_val_drawdown_pct: float = 25.0
    plateau_self_weight: float = 0.70
    slippage_rate: float = 0.0005
    initial_capital: float = 100_000.0
    exit_on_crash_regime: bool = False
    crash_guard: CrashGuardConfig = field(default_factory=CrashGuardConfig)
    bull_exit: BullExitConfig = field(default_factory=BullExitConfig)

    # Fixed Tier 1 HMM settings (aligned with BacktestConfig / ScannerConfig defaults)
    hmm_n_states: int = 3
    hmm_vol_window: int = 20
    hmm_min_train_bars: int = 252
    hmm_retrain_interval: int = 21
    hmm_window_type: str = "expanding"
    hmm_rolling_window: int = 504
    hmm_random_state: int = 42

    # Tier 2 Kalman search grid (measurement_var held fixed; Q/R varies across grid)
    kalman_process_vars: tuple[float, ...] = DEFAULT_KALMAN_Q_GRID
    kalman_measurement_var: float = DEFAULT_KALMAN_MEASUREMENT_VAR
    kalman_zscore_windows: tuple[int, ...] = DEFAULT_KALMAN_WINDOW_GRID
    entry_zscores: tuple[float, ...] = DEFAULT_ENTRY_Z_GRID
    exit_zscores: tuple[float, ...] = DEFAULT_EXIT_Z_GRID

    # Baseline defaults to beat on the unseen Holdout Validation window
    baseline_params: KalmanParamSet = KalmanParamSet()

    def __post_init__(self) -> None:
        clean_obj = self.objective.strip().lower()
        if clean_obj not in SUPPORTED_OBJECTIVES:
            raise ValueError(
                f"Unsupported objective '{self.objective}'. "
                f"Expected one of {SUPPORTED_OBJECTIVES}."
            )
        if not (0.50 <= self.train_ratio <= 0.85):
            raise ValueError(
                f"train_ratio ({self.train_ratio}) must be within [0.50, 0.85]."
            )
        if self.min_train_bars < 20 or self.min_val_bars < 20:
            raise ValueError("min_train_bars and min_val_bars must be >= 20.")
        if self.top_k_validate < 1:
            raise ValueError("top_k_validate must be >= 1.")
        if not (0.0 <= self.plateau_self_weight <= 1.0):
            raise ValueError("plateau_self_weight must be within [0.0, 1.0].")
        object.__setattr__(self, "objective", clean_obj)


@dataclass(frozen=True)
class CandidateScore:
    """Evaluated candidate parameter set on Train (and optionally Holdout Validation)."""

    params: KalmanParamSet
    train_metrics: dict[str, float]
    train_score: float
    plateau_score: float
    val_metrics: dict[str, float] | None = None
    val_score: float | None = None


@dataclass(frozen=True)
class SymbolTuneResult:
    """Complete outcome of auto-tuning a single symbol on one timeframe."""

    symbol: str
    timeframe: str
    regime_symbol: str
    accepted: bool
    reason: str
    profile: SymbolParamProfile
    baseline_val_metrics: dict[str, float]
    baseline_val_score: float
    best_candidate: CandidateScore | None
    top_candidates: tuple[CandidateScore, ...]
    grid_size: int
    total_bars: int
    train_bars: int
    val_bars: int


def compute_objective_score(
    metrics: Mapping[str, float],
    *,
    objective: str = "sharpe_dd",
    eval_bars: int | None = None,
) -> float:
    """Compute a risk-adjusted scalar score from ``compute_metrics`` output."""
    sharpe = float(metrics.get("sharpe_ratio", 0.0))
    total_ret = float(metrics.get("total_return_pct", 0.0))
    max_dd = abs(float(metrics.get("max_drawdown_pct", 0.0)))
    num_trades = float(metrics.get("num_trades", 0.0))

    overtrade_penalty = 0.0
    if eval_bars is not None and eval_bars > 0:
        trade_rate = num_trades / float(eval_bars)
        if trade_rate > 0.15:
            overtrade_penalty = (trade_rate - 0.15) * 4.0

    if objective == "sharpe":
        score = sharpe - overtrade_penalty
    elif objective == "calmar":
        score = (total_ret / max(max_dd, 1.0)) - overtrade_penalty
    elif objective == "return":
        score = total_ret - 0.25 * max_dd - overtrade_penalty * 5.0
    else:
        # Default "sharpe_dd": balances risk-adjusted return with drawdown control.
        score = sharpe - 0.5 * (max_dd / 100.0) - overtrade_penalty

    return score if math.isfinite(score) else -1e9


def _compute_plateau_scores(
    entries: list[tuple[tuple[int, int, int, int], KalmanParamSet, dict[str, float], float]],
    *,
    self_weight: float,
) -> dict[tuple[int, int, int, int], float]:
    """Blend each candidate's Train score with its immediate 4D grid neighbors."""
    raw_scores: dict[tuple[int, int, int, int], float] = {
        idx_tuple: score for idx_tuple, _, _, score in entries
    }
    plateau: dict[tuple[int, int, int, int], float] = {}
    nbr_weight = 1.0 - self_weight

    for idx_tuple, _, _, self_score in entries:
        if nbr_weight <= 0.0:
            plateau[idx_tuple] = self_score
            continue
        neighbor_scores: list[float] = []
        for dim in range(4):
            for delta in (-1, 1):
                nbr = list(idx_tuple)
                nbr[dim] += delta
                key = (nbr[0], nbr[1], nbr[2], nbr[3])
                if key in raw_scores:
                    neighbor_scores.append(raw_scores[key])
        if neighbor_scores:
            avg_nbr = float(np.mean(neighbor_scores))
            plateau[idx_tuple] = self_weight * self_score + nbr_weight * avg_nbr
        else:
            plateau[idx_tuple] = self_score
    return plateau


def _evaluate_params_slice(
    market_df: pd.DataFrame,
    *,
    eval_start_idx: int,
    eval_end_idx: int,
    params: KalmanParamSet,
    base_bt_config: BacktestConfig,
) -> dict[str, float]:
    cfg = replace(
        base_bt_config,
        kalman_process_var=params.kalman_process_var,
        kalman_measurement_var=params.kalman_measurement_var,
        kalman_zscore_window=params.kalman_zscore_window,
        entry_zscore=params.entry_zscore,
        exit_zscore=params.exit_zscore,
    )
    res = run_backtest(
        market_df=market_df,
        eval_start_idx=eval_start_idx,
        eval_end_idx=eval_end_idx,
        config=cfg,
        use_hmm_filter=True,
        scenario_name="Tune Candidate",
    )
    return res.metrics


def _build_metrics_snapshot(
    *,
    objective: str,
    candidate: CandidateScore,
    baseline_val_metrics: dict[str, float],
    baseline_val_score: float,
    total_bars: int,
    train_bars: int,
    val_bars: int,
) -> TuneMetricsSnapshot:
    val_m = candidate.val_metrics or {}
    val_s = candidate.val_score if candidate.val_score is not None else 0.0
    train_m = candidate.train_metrics
    return TuneMetricsSnapshot(
        objective=objective,
        train_score=float(candidate.train_score),
        train_sharpe=float(train_m.get("sharpe_ratio", 0.0)),
        train_return_pct=float(train_m.get("total_return_pct", 0.0)),
        train_max_dd_pct=float(train_m.get("max_drawdown_pct", 0.0)),
        train_trades=int(round(float(train_m.get("num_trades", 0.0)))),
        val_score=float(val_s),
        val_sharpe=float(val_m.get("sharpe_ratio", 0.0)),
        val_return_pct=float(val_m.get("total_return_pct", 0.0)),
        val_max_dd_pct=float(val_m.get("max_drawdown_pct", 0.0)),
        val_trades=int(round(float(val_m.get("num_trades", 0.0)))),
        baseline_val_score=float(baseline_val_score),
        baseline_val_sharpe=float(baseline_val_metrics.get("sharpe_ratio", 0.0)),
        baseline_val_return_pct=float(baseline_val_metrics.get("total_return_pct", 0.0)),
        baseline_val_max_dd_pct=float(baseline_val_metrics.get("max_drawdown_pct", 0.0)),
        baseline_val_trades=int(round(float(baseline_val_metrics.get("num_trades", 0.0)))),
        total_bars=int(total_bars),
        train_bars=int(train_bars),
        val_bars=int(val_bars),
    )


def _compute_hmm_output(
    regime_df: pd.DataFrame,
    config: AutoTuneConfig,
) -> pd.DataFrame:
    resolved_min_train = resolve_hmm_min_train_bars(
        requested_min_train=config.hmm_min_train_bars,
        total_bars=len(regime_df),
        vol_window=config.hmm_vol_window,
        min_eval_bars=max(20, config.min_train_bars + config.min_val_bars),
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
    return hmm_filter.transform_causal(regime_df["close"])


def tune_symbol_params(
    symbol: str,
    *,
    regime_symbol: str = "SPY",
    config: AutoTuneConfig | None = None,
    regime_df: pd.DataFrame | None = None,
    target_df: pd.DataFrame | None = None,
    hmm_out: pd.DataFrame | None = None,
    updated_by: str | None = None,
) -> SymbolTuneResult:
    """Search Tier 2 Kalman parameters using causal Train/Holdout Validation Gate."""
    cfg = config or AutoTuneConfig()
    clean_sym = validate_symbol_token(symbol)
    clean_regime = validate_symbol_token(regime_symbol)
    base_bt_config = BacktestConfig(
        target_symbol=clean_sym,
        regime_symbol=clean_regime,
        timeframe=cfg.timeframe,
        data_dir=cfg.data_dir,
        file_format=cfg.file_format,
        hmm_n_states=cfg.hmm_n_states,
        hmm_vol_window=cfg.hmm_vol_window,
        hmm_min_train_bars=cfg.hmm_min_train_bars,
        hmm_retrain_interval=cfg.hmm_retrain_interval,
        hmm_window_type=cfg.hmm_window_type,
        hmm_rolling_window=cfg.hmm_rolling_window,
        hmm_random_state=cfg.hmm_random_state,
        slippage_rate=cfg.slippage_rate,
        initial_capital=cfg.initial_capital,
        exit_on_crash_regime=cfg.exit_on_crash_regime,
        crash_guard=cfg.crash_guard,
        bull_exit=cfg.bull_exit,
    )

    if regime_df is None or target_df is None:
        regime_df, target_df = load_aligned_data(base_bt_config)
    else:
        common_idx = regime_df.index.intersection(target_df.index).sort_values()
        regime_df = regime_df.loc[common_idx]
        target_df = target_df.loc[common_idx]

    if hmm_out is None:
        active_hmm_out = _compute_hmm_output(regime_df, cfg)
    else:
        active_hmm_out = hmm_out.reindex(regime_df.index)

    # Precompute causal Kalman outputs once per unique (Q, window) pair (including baseline).
    kalman_cache: dict[tuple[float, float, int], pd.DataFrame] = {}
    unique_pairs: set[tuple[float, float, int]] = {
        (q, cfg.kalman_measurement_var, w)
        for q in cfg.kalman_process_vars
        for w in cfg.kalman_zscore_windows
    }
    unique_pairs.add(
        (
            cfg.baseline_params.kalman_process_var,
            cfg.baseline_params.kalman_measurement_var,
            cfg.baseline_params.kalman_zscore_window,
        )
    )
    for q_val, r_val, win in sorted(unique_pairs):
        gen = KalmanSignalGenerator(
            process_var=q_val,
            measurement_var=r_val,
            zscore_window=win,
        )
        kalman_cache[(q_val, r_val, win)] = gen.transform_causal(target_df["close"])

    # Determine a single consistent evaluation window across all candidates and baseline.
    prev_valid = active_hmm_out["regime"].shift(1) >= 0
    for k_df in kalman_cache.values():
        prev_valid = prev_valid & k_df["kalman_zscore"].shift(1).notna()
    valid_positions = np.flatnonzero(prev_valid.to_numpy(dtype=bool))
    if len(valid_positions) == 0:
        raise ValueError(
            f"No valid out-of-sample bars for {clean_sym} [{cfg.timeframe}] after warm-up."
        )

    eval_start_idx = int(valid_positions[0])
    total_bars = len(target_df)
    oos_bars = total_bars - eval_start_idx
    min_required = cfg.min_train_bars + cfg.min_val_bars
    if oos_bars < min_required:
        raise ValueError(
            f"Insufficient out-of-sample bars for {clean_sym} [{cfg.timeframe}]: "
            f"{oos_bars} < required {min_required} ({cfg.min_train_bars} train + {cfg.min_val_bars} val)."
        )

    split_idx = eval_start_idx + int(oos_bars * cfg.train_ratio)
    split_idx = max(eval_start_idx + cfg.min_train_bars, split_idx)
    split_idx = min(total_bars - cfg.min_val_bars, split_idx)
    train_bars = split_idx - eval_start_idx
    val_bars = total_bars - split_idx

    # Shared base DataFrame with regime + causal crash guard columns; swap kalman_zscore per (Q, R, window).
    base_market_df = target_df[["open", "close"]].copy()
    base_market_df["regime"] = active_hmm_out["regime"].fillna(-1).astype(int)
    if "prob_calm" in active_hmm_out.columns:
        base_market_df["prob_calm"] = active_hmm_out["prob_calm"].to_numpy(dtype=float)
    if "prob_crash" in active_hmm_out.columns:
        base_market_df["prob_crash"] = active_hmm_out["prob_crash"].to_numpy(dtype=float)
    guard_out = CrashGuardEvaluator(cfg.crash_guard).transform_causal(
        target_df=target_df,
        regime_df=regime_df,
    )
    for col in guard_out.columns:
        base_market_df[col] = guard_out[col]

    bull_eval = BullExitEvaluator(cfg.bull_exit)
    bull_cache: dict[tuple[float, float, int], pd.DataFrame] = {
        key: bull_eval.transform_causal(
            target_df=target_df,
            kalman_trend=k_df["kalman_trend"],
            regime_df=regime_df,
        )
        for key, k_df in kalman_cache.items()
    }

    def _apply_kalman_key(key: tuple[float, float, int]) -> None:
        k_df = kalman_cache[key]
        b_df = bull_cache[key]
        base_market_df["kalman_zscore"] = k_df["kalman_zscore"]
        base_market_df["kalman_trend"] = k_df["kalman_trend"]
        base_market_df["regime_above_sma"] = b_df["regime_above_sma"]
        base_market_df["kalman_trend_rising"] = b_df["kalman_trend_rising"]

    # Evaluate Baseline Default on Holdout Validation (and cache its DataFrame).
    base_key = (
        cfg.baseline_params.kalman_process_var,
        cfg.baseline_params.kalman_measurement_var,
        cfg.baseline_params.kalman_zscore_window,
    )
    _apply_kalman_key(base_key)
    baseline_val_metrics = _evaluate_params_slice(
        base_market_df,
        eval_start_idx=split_idx,
        eval_end_idx=total_bars,
        params=cfg.baseline_params,
        base_bt_config=base_bt_config,
    )
    baseline_val_score = compute_objective_score(
        baseline_val_metrics, objective=cfg.objective, eval_bars=val_bars
    )

    # Sweep entire grid on Train window only (strictly unseen Holdout Validation).
    raw_entries: list[
        tuple[tuple[int, int, int, int], KalmanParamSet, dict[str, float], float]
    ] = []
    grid_size = 0
    for qi, q_val in enumerate(cfg.kalman_process_vars):
        for wi, win in enumerate(cfg.kalman_zscore_windows):
            _apply_kalman_key((q_val, cfg.kalman_measurement_var, win))
            for ei, ez in enumerate(cfg.entry_zscores):
                for xi, xz in enumerate(cfg.exit_zscores):
                    if ez >= xz:
                        continue
                    grid_size += 1
                    candidate_params = KalmanParamSet(
                        kalman_process_var=q_val,
                        kalman_measurement_var=cfg.kalman_measurement_var,
                        kalman_zscore_window=win,
                        entry_zscore=ez,
                        exit_zscore=xz,
                    )
                    train_metrics = _evaluate_params_slice(
                        base_market_df,
                        eval_start_idx=eval_start_idx,
                        eval_end_idx=split_idx,
                        params=candidate_params,
                        base_bt_config=base_bt_config,
                    )
                    t_score = compute_objective_score(
                        train_metrics, objective=cfg.objective, eval_bars=train_bars
                    )
                    raw_entries.append(((qi, wi, ei, xi), candidate_params, train_metrics, t_score))

    plateau_map = _compute_plateau_scores(
        raw_entries, self_weight=cfg.plateau_self_weight
    )

    eligible: list[CandidateScore] = []
    for idx_tuple, p, t_metrics, t_score in raw_entries:
        t_trades = int(round(float(t_metrics.get("num_trades", 0.0))))
        if t_trades >= cfg.min_train_trades:
            eligible.append(
                CandidateScore(
                    params=p,
                    train_metrics=t_metrics,
                    train_score=t_score,
                    plateau_score=plateau_map[idx_tuple],
                )
            )

    eligible.sort(
        key=lambda c: (c.plateau_score, c.train_score),
        reverse=True,
    )
    shortlist = eligible[: cfg.top_k_validate]

    now_iso = datetime.now(timezone.utc).isoformat()
    if not shortlist:
        reason = (
            f"No candidate reached min_train_trades={cfg.min_train_trades} "
            f"on {train_bars} train bars; keeping default."
        )
        profile = SymbolParamProfile(
            symbol=clean_sym,
            timeframe=cfg.timeframe,
            params=cfg.baseline_params,
            source="fallback_default",
            accepted=False,
            updated_at_utc=now_iso,
            reason=reason,
            updated_by=updated_by,
            regime_symbol=clean_regime,
            metrics=None,
        )
        return SymbolTuneResult(
            symbol=clean_sym,
            timeframe=cfg.timeframe,
            regime_symbol=clean_regime,
            accepted=False,
            reason=reason,
            profile=profile,
            baseline_val_metrics=baseline_val_metrics,
            baseline_val_score=baseline_val_score,
            best_candidate=None,
            top_candidates=(),
            grid_size=grid_size,
            total_bars=total_bars,
            train_bars=train_bars,
            val_bars=val_bars,
        )

    validated: list[CandidateScore] = []
    for cand in shortlist:
        key = (
            cand.params.kalman_process_var,
            cand.params.kalman_measurement_var,
            cand.params.kalman_zscore_window,
        )
        _apply_kalman_key(key)
        val_metrics = _evaluate_params_slice(
            base_market_df,
            eval_start_idx=split_idx,
            eval_end_idx=total_bars,
            params=cand.params,
            base_bt_config=base_bt_config,
        )
        val_score = compute_objective_score(
            val_metrics, objective=cfg.objective, eval_bars=val_bars
        )
        validated.append(
            CandidateScore(
                params=cand.params,
                train_metrics=cand.train_metrics,
                train_score=cand.train_score,
                plateau_score=cand.plateau_score,
                val_metrics=val_metrics,
                val_score=val_score,
            )
        )

    validated.sort(
        key=lambda c: (
            c.val_score if c.val_score is not None else -1e9,
            c.plateau_score,
        ),
        reverse=True,
    )
    best = validated[0]
    best_val_m = best.val_metrics or {}
    best_val_score = best.val_score if best.val_score is not None else -1e9
    best_val_trades = int(round(float(best_val_m.get("num_trades", 0.0))))
    best_val_dd = abs(float(best_val_m.get("max_drawdown_pct", 0.0)))
    improvement = best_val_score - baseline_val_score

    # Holdout Validation Gate
    if best_val_trades < cfg.min_val_trades:
        accepted = False
        reason = (
            f"Rejected: OOS trades ({best_val_trades}) < minimum ({cfg.min_val_trades})."
        )
    elif best_val_score <= 0.0:
        accepted = False
        reason = (
            f"Rejected: OOS score ({best_val_score:+.2f}) <= 0.00 (no positive edge)."
        )
    elif best_val_dd > cfg.max_val_drawdown_pct:
        accepted = False
        reason = (
            f"Rejected: OOS max drawdown ({best_val_dd:.1f}%) > limit "
            f"({cfg.max_val_drawdown_pct:.1f}%)."
        )
    elif improvement < cfg.min_val_improvement:
        accepted = False
        reason = (
            f"Rejected: OOS score delta vs default ({improvement:+.2f}) "
            f"< min_val_improvement ({cfg.min_val_improvement:+.2f})."
        )
    else:
        accepted = True
        reason = (
            f"Accepted: OOS score {best_val_score:+.2f} vs default "
            f"{baseline_val_score:+.2f} ({improvement:+.2f}, {best_val_trades} trades)."
        )

    metrics_snapshot = _build_metrics_snapshot(
        objective=cfg.objective,
        candidate=best,
        baseline_val_metrics=baseline_val_metrics,
        baseline_val_score=baseline_val_score,
        total_bars=total_bars,
        train_bars=train_bars,
        val_bars=val_bars,
    )
    profile = SymbolParamProfile(
        symbol=clean_sym,
        timeframe=cfg.timeframe,
        params=best.params if accepted else cfg.baseline_params,
        source="auto_tuned" if accepted else "fallback_default",
        accepted=accepted,
        updated_at_utc=now_iso,
        reason=reason,
        updated_by=updated_by,
        regime_symbol=clean_regime,
        metrics=metrics_snapshot,
    )
    return SymbolTuneResult(
        symbol=clean_sym,
        timeframe=cfg.timeframe,
        regime_symbol=clean_regime,
        accepted=accepted,
        reason=reason,
        profile=profile,
        baseline_val_metrics=baseline_val_metrics,
        baseline_val_score=baseline_val_score,
        best_candidate=best,
        top_candidates=tuple(validated[:5]),
        grid_size=grid_size,
        total_bars=total_bars,
        train_bars=train_bars,
        val_bars=val_bars,
    )


def tune_watchlist_params(
    symbols: Sequence[str],
    *,
    config: AutoTuneConfig | None = None,
    regime_store: RegimeMapStore | None = None,
    default_regime: str = "SPY",
    regime_override: str | None = None,
    params_store: SymbolParamsStore | None = None,
    apply: bool = True,
    preserve_manual: bool = True,
    updated_by: str | None = None,
    exclude_open_bars: bool = False,
    now_utc: datetime | None = None,
) -> tuple[tuple[SymbolTuneResult, ...], tuple[tuple[str, str], ...]]:
    """Auto-tune multiple symbols (reusing cached HMM runs per regime ETF)."""
    cfg = config or AutoTuneConfig()
    filter_intraday = exclude_open_bars and cfg.timeframe in SUPPORTED_SCANNER_TIMEFRAMES
    ref_utc = now_utc or datetime.now(timezone.utc)
    data_paths = DataPaths.from_root(cfg.data_dir)
    data_store = MarketDataStore(data_dir=cfg.data_dir, file_format=cfg.file_format)
    reg_store = regime_store or RegimeMapStore(state_path=data_paths.regime_map)
    target_store = params_store or SymbolParamsStore(state_path=data_paths.symbol_params)
    clean_default_regime = validate_symbol_token(default_regime)
    is_auto_regime = regime_override is None or not regime_override.strip() or (
        regime_override.strip().lower() == "auto"
    )

    hmm_cache: dict[str, tuple[pd.DataFrame, pd.DataFrame]] = {}
    results: list[SymbolTuneResult] = []
    failed: list[tuple[str, str]] = []

    for raw_sym in symbols:
        try:
            sym = validate_symbol_token(raw_sym)
            if is_auto_regime:
                eff_regime = reg_store.resolve(
                    sym,
                    default_regime=clean_default_regime,
                    regime_mode="auto",
                    auto_discover=True,
                ).regime_symbol
            else:
                assert regime_override is not None
                eff_regime = validate_symbol_token(regime_override)

            target_df = data_store.load(sym, cfg.timeframe)
            if target_df is not None and not target_df.empty and filter_intraday:
                target_df = filter_closed_bars(target_df, cfg.timeframe, now_utc=ref_utc)
            if target_df is None or target_df.empty:
                raise FileNotFoundError(
                    f"Missing cached data for {sym} [{cfg.timeframe}] in {cfg.data_dir}."
                )

            if eff_regime not in hmm_cache:
                regime_df = data_store.load(eff_regime, cfg.timeframe)
                if regime_df is not None and not regime_df.empty and filter_intraday:
                    regime_df = filter_closed_bars(
                        regime_df, cfg.timeframe, now_utc=ref_utc
                    )
                if (regime_df is None or regime_df.empty) and (
                    is_auto_regime and eff_regime != clean_default_regime
                ):
                    logger.warning(
                        "Missing cached regime data for %s [%s]; falling back to %s for %s.",
                        eff_regime,
                        cfg.timeframe,
                        clean_default_regime,
                        sym,
                    )
                    eff_regime = clean_default_regime
                    if eff_regime not in hmm_cache:
                        regime_df = data_store.load(eff_regime, cfg.timeframe)
                        if (
                            regime_df is not None
                            and not regime_df.empty
                            and filter_intraday
                        ):
                            regime_df = filter_closed_bars(
                                regime_df, cfg.timeframe, now_utc=ref_utc
                            )
                if eff_regime not in hmm_cache:
                    if regime_df is None or regime_df.empty:
                        raise FileNotFoundError(
                            f"Missing cached regime data for {eff_regime} [{cfg.timeframe}] in {cfg.data_dir}."
                        )
                    hmm_cache[eff_regime] = (regime_df, _compute_hmm_output(regime_df, cfg))

            cached_reg_df, cached_hmm_out = hmm_cache[eff_regime]
            common_idx = cached_reg_df.index.intersection(target_df.index).sort_values()
            aligned_reg = cached_reg_df.loc[common_idx]
            aligned_tgt = target_df.loc[common_idx]
            valid_mask = (aligned_reg["close"] > 0) & (aligned_tgt["close"] > 0)
            aligned_reg = aligned_reg.loc[valid_mask]
            aligned_tgt = aligned_tgt.loc[valid_mask]

            # If exact index matches cached regime series, reuse HMM output; else recompute on aligned index.
            if aligned_reg.index.equals(cached_reg_df.index):
                eff_hmm_out = cached_hmm_out
            else:
                eff_hmm_out = _compute_hmm_output(aligned_reg, cfg)

            res = tune_symbol_params(
                sym,
                regime_symbol=eff_regime,
                config=cfg,
                regime_df=aligned_reg,
                target_df=aligned_tgt,
                hmm_out=eff_hmm_out,
                updated_by=updated_by,
            )
            if apply:
                existing = target_store.get_profile(sym, cfg.timeframe)
                if (
                    preserve_manual
                    and existing is not None
                    and existing.source == "manual"
                ):
                    logger.info(
                        "Preserving manual profile for %s [%s]; skipping overwrite "
                        "(pass preserve_manual=False / --force to replace).",
                        sym,
                        cfg.timeframe,
                    )
                else:
                    target_store.save_profile(res.profile)
            results.append(res)
        except (FileNotFoundError, ValueError, KeyError, OSError) as exc:
            logger.warning("Auto-tune failed for %s [%s]: %s", raw_sym, cfg.timeframe, exc)
            failed.append((str(raw_sym).upper(), str(exc)))

    return tuple(results), tuple(failed)


def format_tune_report(result: SymbolTuneResult) -> str:
    """Format a human-readable CLI report for one ``SymbolTuneResult``."""
    status = "ACCEPTED (auto_tuned)" if result.accepted else "FALLBACK (default)"
    lines = [
        "=" * 76,
        f"Auto-Tune Report: {result.symbol} [{result.timeframe}] | Regime: {result.regime_symbol}",
        f"Status: {status} | Grid: {result.grid_size} combos | Bars: {result.total_bars} (train={result.train_bars}, val={result.val_bars})",
        f"Decision: {result.reason}",
        "-" * 76,
    ]
    base_m = result.baseline_val_metrics
    lines.append(
        f"Baseline Default (Val): score={result.baseline_val_score:+.3f} | "
        f"ret={base_m.get('total_return_pct', 0.0):+.2f}% | "
        f"sharpe={base_m.get('sharpe_ratio', 0.0):+.2f} | "
        f"dd={base_m.get('max_drawdown_pct', 0.0):.2f}% | "
        f"trades={int(round(base_m.get('num_trades', 0.0)))}"
    )
    if result.best_candidate is not None:
        bc = result.best_candidate
        p = bc.params
        vm = bc.val_metrics or {}
        tm = bc.train_metrics
        lines.append(
            f"Best Candidate: Q={p.kalman_process_var:.1e}, R={p.kalman_measurement_var:.1e}, "
            f"W={p.kalman_zscore_window}, entry={p.entry_zscore:+.2f}, exit={p.exit_zscore:+.2f}"
        )
        lines.append(
            f"  Train: score={bc.train_score:+.3f} (plateau={bc.plateau_score:+.3f}) | "
            f"ret={tm.get('total_return_pct', 0.0):+.2f}% | "
            f"sharpe={tm.get('sharpe_ratio', 0.0):+.2f} | "
            f"dd={tm.get('max_drawdown_pct', 0.0):.2f}% | "
            f"trades={int(round(tm.get('num_trades', 0.0)))}"
        )
        lines.append(
            f"  Val:   score={(bc.val_score or 0.0):+.3f} | "
            f"ret={vm.get('total_return_pct', 0.0):+.2f}% | "
            f"sharpe={vm.get('sharpe_ratio', 0.0):+.2f} | "
            f"dd={vm.get('max_drawdown_pct', 0.0):.2f}% | "
            f"trades={int(round(vm.get('num_trades', 0.0)))}"
        )
    lines.append("=" * 76)
    return "\n".join(lines)


def format_tune_summary(results: Sequence[SymbolTuneResult]) -> str:
    """Format a compact multi-symbol auto-tune summary table."""
    header = (
        f"{'Symbol':<8} {'TF':<4} {'Status':<10} {'Q':>8} {'W':>3} "
        f"{'Entry':>6} {'Exit':>5} {'ValScore':>9} {'DefScore':>9} {'Delta':>7}"
    )
    sep = "-" * len(header)
    lines = ["", "Auto-Tune Watchlist Summary", sep, header, sep]
    for r in results:
        p = r.profile.params
        status = "ACCEPTED" if r.accepted else "DEFAULT"
        val_s = (
            r.best_candidate.val_score
            if r.best_candidate is not None and r.best_candidate.val_score is not None
            else r.baseline_val_score
        )
        delta = val_s - r.baseline_val_score
        lines.append(
            f"{r.symbol:<8} {r.timeframe:<4} {status:<10} {p.kalman_process_var:>8.1e} "
            f"{p.kalman_zscore_window:>3d} {p.entry_zscore:>+6.2f} {p.exit_zscore:>+5.2f} "
            f"{val_s:>+9.3f} {r.baseline_val_score:>+9.3f} {delta:>+7.3f}"
        )
    lines.append(sep)
    return "\n".join(lines)
