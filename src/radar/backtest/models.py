"""Configuration and result data structures for A/B backtesting."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd

from radar.data import DEFAULT_DATA_DIR
from radar.quant import BullExitConfig, CrashGuardConfig

DEFAULT_OUTPUT_DIR = Path("outputs")

ANNUALIZATION_BARS: dict[str, float] = {
    "1d": 252.0,
    "1h": 252.0 * 7.0,
    "15m": 252.0 * 26.0,
}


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
    crash_guard: CrashGuardConfig = field(default_factory=CrashGuardConfig)
    bull_exit: BullExitConfig = field(default_factory=BullExitConfig)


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
