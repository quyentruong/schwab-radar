"""Timestamp alignment between regime and target OHLCV series."""

from __future__ import annotations

from pathlib import Path
from typing import Protocol

import pandas as pd

from radar.data import MarketDataStore


class AlignmentConfigLike(Protocol):
    """Minimal configuration interface required to load and align OHLCV series."""

    @property
    def regime_symbol(self) -> str: ...

    @property
    def target_symbol(self) -> str: ...

    @property
    def timeframe(self) -> str: ...

    @property
    def data_dir(self) -> str | Path: ...

    @property
    def file_format(self) -> str: ...


def load_aligned_data(config: AlignmentConfigLike) -> tuple[pd.DataFrame, pd.DataFrame]:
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
