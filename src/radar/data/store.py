"""Atomic OHLCV cache storage layer (.parquet / .csv)."""

from __future__ import annotations

import logging
import os
import time
from pathlib import Path

import pandas as pd

from radar.data.config import (
    DEFAULT_DATA_DIR,
    OHLCV_COLUMNS,
    SUPPORTED_FORMATS,
    SUPPORTED_TIMEFRAMES,
)
from radar.data.exceptions import ConfigurationError

logger = logging.getLogger(__name__)


def _empty_ohlcv_df() -> pd.DataFrame:
    """Return an empty DataFrame with canonical UTC DatetimeIndex and OHLCV columns."""
    empty_index = pd.DatetimeIndex([], tz="UTC", name="timestamp")
    return pd.DataFrame(index=empty_index, columns=list(OHLCV_COLUMNS), dtype="float64")


def _normalize_ohlcv_df(df: pd.DataFrame) -> pd.DataFrame:
    """Ensure canonical column types, UTC DatetimeIndex, deduplication, and sorting."""
    if df is None or df.empty:
        return _empty_ohlcv_df()

    normalized = df.copy()

    if "timestamp" in normalized.columns and not isinstance(
        normalized.index, pd.DatetimeIndex
    ):
        normalized["timestamp"] = pd.to_datetime(normalized["timestamp"], utc=True)
        normalized = normalized.set_index("timestamp")

    if not isinstance(normalized.index, pd.DatetimeIndex):
        normalized.index = pd.to_datetime(normalized.index, utc=True)
    elif normalized.index.tz is None:
        normalized.index = normalized.index.tz_localize("UTC")
    else:
        normalized.index = normalized.index.tz_convert("UTC")

    normalized.index.name = "timestamp"

    for col in OHLCV_COLUMNS:
        if col not in normalized.columns:
            normalized[col] = pd.NA
        normalized[col] = pd.to_numeric(normalized[col], errors="coerce")

    normalized = normalized[list(OHLCV_COLUMNS)]
    normalized = normalized.dropna(subset=["open", "high", "low", "close"])
    normalized = normalized[~normalized.index.duplicated(keep="last")]
    normalized = normalized.sort_index()
    return normalized


class MarketDataStore:
    """Manages reading, merging, and atomically saving OHLCV data under ``data/``."""

    def __init__(
        self,
        data_dir: str | Path = DEFAULT_DATA_DIR,
        file_format: str = "parquet",
    ) -> None:
        fmt = file_format.strip().lower()
        if fmt not in SUPPORTED_FORMATS:
            raise ValueError(
                f"Unsupported file_format '{file_format}'. Expected one of {SUPPORTED_FORMATS}."
            )
        self.data_dir = Path(data_dir)
        self.file_format = fmt
        self.data_dir.mkdir(parents=True, exist_ok=True)

    def get_file_path(self, symbol: str, timeframe: str) -> Path:
        """Build the canonical cache path ``data/{SYMBOL}_{timeframe}.{ext}``."""
        clean_symbol = symbol.strip().upper()
        clean_tf = timeframe.strip().lower()
        if not clean_symbol:
            raise ValueError("Symbol must be a non-empty string.")
        if clean_tf not in SUPPORTED_TIMEFRAMES:
            raise ValueError(
                f"Unsupported timeframe '{timeframe}'. Expected one of {SUPPORTED_TIMEFRAMES}."
            )
        return self.data_dir / f"{clean_symbol}_{clean_tf}.{self.file_format}"

    def load(self, symbol: str, timeframe: str) -> pd.DataFrame | None:
        """Load cached OHLCV DataFrame for ``(symbol, timeframe)``, or ``None`` if absent.

        If the local cache file is corrupted, renames it to ``*.corrupt.<ts>`` and
        returns ``None`` so the next update re-downloads clean history automatically.
        """
        path = self.get_file_path(symbol, timeframe)
        if not path.exists():
            return None

        try:
            if self.file_format == "parquet":
                df = pd.read_parquet(path)
            else:
                df = pd.read_csv(path, index_col="timestamp", parse_dates=["timestamp"])
            return _normalize_ohlcv_df(df)
        except ImportError as exc:
            raise ConfigurationError(
                "Reading .parquet files requires 'pyarrow'. Run: pip install pyarrow"
            ) from exc
        except Exception as exc:
            corrupt_path = path.with_name(f"{path.name}.corrupt.{int(time.time())}")
            logger.warning(
                "Corrupted cache file '%s' (%s). Moving to '%s' and forcing fresh download.",
                path,
                exc,
                corrupt_path,
            )
            try:
                os.replace(path, corrupt_path)
            except OSError as rename_exc:
                logger.warning("Failed quarantining corrupted cache '%s': %s", path, rename_exc)
            return None

    def save(self, symbol: str, timeframe: str, df: pd.DataFrame) -> Path:
        """Atomically persist normalized OHLCV DataFrame to disk."""
        path = self.get_file_path(symbol, timeframe)
        normalized = _normalize_ohlcv_df(df)
        tmp_path = path.with_name(f".{path.name}.tmp.{os.getpid()}")

        try:
            if self.file_format == "parquet":
                normalized.to_parquet(tmp_path, index=True)
            else:
                normalized.to_csv(tmp_path, index=True)
            os.replace(tmp_path, path)
        except ImportError as exc:
            raise ConfigurationError(
                "Writing .parquet files requires 'pyarrow'. Run: pip install pyarrow"
            ) from exc
        finally:
            if tmp_path.exists():
                tmp_path.unlink(missing_ok=True)

        return path

    @staticmethod
    def merge_ohlcv(
        existing_df: pd.DataFrame | None,
        new_df: pd.DataFrame | None,
    ) -> pd.DataFrame:
        """Merge existing and newly downloaded OHLCV data, keeping latest candles."""
        if (existing_df is None or existing_df.empty) and (new_df is None or new_df.empty):
            return _empty_ohlcv_df()
        if existing_df is None or existing_df.empty:
            assert new_df is not None
            return _normalize_ohlcv_df(new_df)
        if new_df is None or new_df.empty:
            return _normalize_ohlcv_df(existing_df)

        combined = pd.concat(
            [_normalize_ohlcv_df(existing_df), _normalize_ohlcv_df(new_df)]
        )
        return _normalize_ohlcv_df(combined)
