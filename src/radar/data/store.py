"""Atomic OHLCV cache storage layer (.parquet / .csv)."""

from __future__ import annotations

import logging
import os
import time
from collections.abc import Collection
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from radar.data.config import (
    DEFAULT_DATA_DIR,
    OHLCV_COLUMNS,
    SUPPORTED_FORMATS,
    SUPPORTED_TIMEFRAMES,
)
from radar.data.exceptions import ConfigurationError
from radar.data.paths import LEGACY_OHLCV_RE, DataPaths

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class PruneResult:
    """Summary of pruning unused OHLCV cache files and orphaned temp/corrupt artifacts."""

    removed: tuple[Path, ...] = ()
    kept: int = 0
    errors: tuple[tuple[Path, str], ...] = ()
    dry_run: bool = False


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
    """Manages reading, merging, and atomically saving OHLCV data under ``data/cache/ohlcv/``."""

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
        self.paths = DataPaths.from_root(self.data_dir)
        self.file_format = fmt
        self.paths.ohlcv_dir.mkdir(parents=True, exist_ok=True)

    def get_file_path(self, symbol: str, timeframe: str) -> Path:
        """Build canonical cache path ``data/cache/ohlcv/{timeframe}/{SYMBOL}_{timeframe}.{ext}``."""
        return self.paths.ohlcv_path(symbol, timeframe, self.file_format)

    def list_cached_files(self, timeframe: str | None = None) -> list[Path]:
        """Return sorted OHLCV cache files under ``data/cache/ohlcv/``."""
        if timeframe is not None:
            target_dir = self.paths.ohlcv_dir_for(timeframe)
            if not target_dir.exists():
                return []
            return sorted(
                p
                for p in target_dir.iterdir()
                if p.is_file() and LEGACY_OHLCV_RE.match(p.name)
            )
        files: list[Path] = []
        for tf in SUPPORTED_TIMEFRAMES:
            tf_dir = self.paths.ohlcv_dir / tf
            if not tf_dir.exists():
                continue
            files.extend(
                p for p in tf_dir.iterdir() if p.is_file() and LEGACY_OHLCV_RE.match(p.name)
            )
        return sorted(files)

    def prune_unused(
        self,
        keep_symbols: Collection[str],
        *,
        max_age_days: int = 30,
        dry_run: bool = False,
        now_ts: float | None = None,
    ) -> PruneResult:
        """Remove OHLCV cache files not in ``keep_symbols`` older than ``max_age_days``.

        Also removes orphaned ``*.corrupt.*`` and ``.*.tmp.*`` files older than 1 day.
        """
        if max_age_days < 0:
            raise ValueError(f"max_age_days must be >= 0, got {max_age_days}.")

        protected = {s.strip().upper() for s in keep_symbols if s and s.strip()}
        ref_ts = time.time() if now_ts is None else now_ts
        max_age_seconds = float(max_age_days) * 86400.0
        artifact_max_age_seconds = 86400.0

        removed: list[Path] = []
        errors: list[tuple[Path, str]] = []
        kept = 0

        if not self.paths.ohlcv_dir.exists():
            return PruneResult(dry_run=dry_run)

        for tf in SUPPORTED_TIMEFRAMES:
            tf_dir = self.paths.ohlcv_dir / tf
            if not tf_dir.exists():
                continue
            for entry in sorted(tf_dir.iterdir(), key=lambda p: p.name):
                if not entry.is_file():
                    continue
                is_artifact = ".corrupt." in entry.name or (
                    entry.name.startswith(".") and ".tmp." in entry.name
                )
                match = LEGACY_OHLCV_RE.match(entry.name)
                if not is_artifact and not match:
                    continue

                try:
                    age_seconds = ref_ts - entry.stat().st_mtime
                except OSError as exc:
                    errors.append((entry, str(exc)))
                    continue

                if is_artifact:
                    if age_seconds < artifact_max_age_seconds:
                        kept += 1
                        continue
                else:
                    assert match is not None
                    sym = match.group(1).upper()
                    if sym in protected or (max_age_days > 0 and age_seconds < max_age_seconds):
                        kept += 1
                        continue

                if dry_run:
                    removed.append(entry)
                    continue

                try:
                    entry.unlink(missing_ok=True)
                    removed.append(entry)
                except OSError as exc:
                    errors.append((entry, str(exc)))
                    logger.warning("Failed pruning cache file '%s': %s", entry, exc)

        return PruneResult(
            removed=tuple(removed),
            kept=kept,
            errors=tuple(errors),
            dry_run=dry_run,
        )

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
        path.parent.mkdir(parents=True, exist_ok=True)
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
