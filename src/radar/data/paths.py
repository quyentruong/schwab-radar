"""Centralized data directory layout and safe legacy migration utilities."""

from __future__ import annotations

import logging
import os
import re
from dataclasses import dataclass
from pathlib import Path

from radar.data.config import DEFAULT_DATA_DIR, SUPPORTED_FORMATS, SUPPORTED_TIMEFRAMES

logger = logging.getLogger(__name__)

LEGACY_STATE_FILENAMES: tuple[str, ...] = (
    "watchlist.json",
    "holdings.json",
    "regime_map.json",
    "symbol_params.json",
    "language.json",
    "alert_cooldowns.json",
    "autodelete.json",
    "autotune_schedules.json",
)

LEGACY_CACHE_FILENAMES: tuple[str, ...] = (
    "earnings_calendar.json",
    "news_cache.json",
)

LEGACY_OHLCV_RE = re.compile(r"^([A-Z0-9.\-]+)_(1d|1h|15m)\.(parquet|csv)$")


@dataclass(frozen=True)
class DataPaths:
    """Canonical hierarchical layout under ``data/`` (no database required).

    Layout::

        data/
        ├── state/                      # Persistent user/runtime state (do not delete)
        │   ├── watchlist.json
        │   ├── holdings.json
        │   ├── regime_map.json
        │   ├── symbol_params.json
        │   ├── language.json
        │   ├── alert_cooldowns.json
        │   ├── autodelete.json
        │   ├── autotune_schedules.json
        │   └── macro_shield.json
        └── cache/                      # Regenerable market & feed caches
            ├── ohlcv/
            │   ├── 1d/{SYMBOL}_1d.{parquet|csv}
            │   ├── 1h/{SYMBOL}_1h.{parquet|csv}
            │   └── 15m/{SYMBOL}_15m.{parquet|csv}
            ├── earnings_calendar.json
            ├── news_cache.json
            └── market_stress.json
    """

    root: Path = DEFAULT_DATA_DIR

    @classmethod
    def from_root(cls, data_dir: str | Path = DEFAULT_DATA_DIR) -> DataPaths:
        return cls(root=Path(data_dir))

    @property
    def state_dir(self) -> Path:
        return self.root / "state"

    @property
    def cache_dir(self) -> Path:
        return self.root / "cache"

    @property
    def ohlcv_dir(self) -> Path:
        return self.cache_dir / "ohlcv"

    @property
    def watchlist(self) -> Path:
        return self.state_dir / "watchlist.json"

    @property
    def holdings(self) -> Path:
        return self.state_dir / "holdings.json"

    @property
    def regime_map(self) -> Path:
        return self.state_dir / "regime_map.json"

    @property
    def symbol_params(self) -> Path:
        return self.state_dir / "symbol_params.json"

    @property
    def language(self) -> Path:
        return self.state_dir / "language.json"

    @property
    def alert_cooldowns(self) -> Path:
        return self.state_dir / "alert_cooldowns.json"

    @property
    def autodelete(self) -> Path:
        return self.state_dir / "autodelete.json"

    @property
    def autotune_schedules(self) -> Path:
        return self.state_dir / "autotune_schedules.json"

    @property
    def macro_shield(self) -> Path:
        return self.state_dir / "macro_shield.json"

    @property
    def earnings_calendar(self) -> Path:
        return self.cache_dir / "earnings_calendar.json"

    @property
    def news_cache(self) -> Path:
        return self.cache_dir / "news_cache.json"

    @property
    def market_stress_cache(self) -> Path:
        return self.cache_dir / "market_stress.json"

    def ohlcv_dir_for(self, timeframe: str) -> Path:
        clean_tf = timeframe.strip().lower()
        if clean_tf not in SUPPORTED_TIMEFRAMES:
            raise ValueError(
                f"Unsupported timeframe '{timeframe}'. Expected one of {SUPPORTED_TIMEFRAMES}."
            )
        return self.ohlcv_dir / clean_tf

    def ohlcv_path(
        self,
        symbol: str,
        timeframe: str,
        file_format: str = "parquet",
    ) -> Path:
        clean_symbol = symbol.strip().upper()
        if not clean_symbol:
            raise ValueError("Symbol must be a non-empty string.")
        clean_tf = timeframe.strip().lower()
        if clean_tf not in SUPPORTED_TIMEFRAMES:
            raise ValueError(
                f"Unsupported timeframe '{timeframe}'. Expected one of {SUPPORTED_TIMEFRAMES}."
            )
        clean_fmt = file_format.strip().lower()
        if clean_fmt not in SUPPORTED_FORMATS:
            raise ValueError(
                f"Unsupported file_format '{file_format}'. Expected one of {SUPPORTED_FORMATS}."
            )
        return self.ohlcv_dir / clean_tf / f"{clean_symbol}_{clean_tf}.{clean_fmt}"


@dataclass(frozen=True)
class MigrationResult:
    """Summary of migrating flat legacy files under ``data/`` to the nested layout."""

    moved: tuple[tuple[Path, Path], ...] = ()
    skipped: tuple[tuple[Path, Path], ...] = ()
    errors: tuple[tuple[Path, str], ...] = ()
    dry_run: bool = False

    @property
    def changed_count(self) -> int:
        return len(self.moved)


def _plan_legacy_moves(paths: DataPaths) -> list[tuple[Path, Path]]:
    root = paths.root
    if not root.exists() or not root.is_dir():
        return []

    planned: list[tuple[Path, Path]] = []

    for name in LEGACY_STATE_FILENAMES:
        src = root / name
        if src.is_file():
            planned.append((src, paths.state_dir / name))

    for name in LEGACY_CACHE_FILENAMES:
        src = root / name
        if src.is_file():
            planned.append((src, paths.cache_dir / name))

    for entry in sorted(root.iterdir(), key=lambda p: p.name):
        if not entry.is_file():
            continue
        match = LEGACY_OHLCV_RE.match(entry.name)
        if not match:
            continue
        tf = match.group(2)
        planned.append((entry, paths.ohlcv_dir / tf / entry.name))

    return planned


def migrate_legacy_data_layout(
    data_dir: str | Path = DEFAULT_DATA_DIR,
    *,
    dry_run: bool = False,
) -> MigrationResult:
    """Safely and idempotently migrate flat legacy files under ``data_dir``.

    Never overwrites an existing destination file. Returns a ``MigrationResult``
    detailing moved, skipped, and failed items.
    """
    paths = DataPaths.from_root(data_dir)
    planned = _plan_legacy_moves(paths)
    if not planned:
        return MigrationResult(dry_run=dry_run)

    moved: list[tuple[Path, Path]] = []
    skipped: list[tuple[Path, Path]] = []
    errors: list[tuple[Path, str]] = []

    for src, dst in planned:
        if dst.exists():
            skipped.append((src, dst))
            continue
        if dry_run:
            moved.append((src, dst))
            continue
        try:
            dst.parent.mkdir(parents=True, exist_ok=True)
            try:
                os.link(src, dst)
                src.unlink(missing_ok=True)
            except FileExistsError:
                skipped.append((src, dst))
                continue
            except FileNotFoundError:
                if dst.exists():
                    skipped.append((src, dst))
                continue
            except OSError:
                if dst.exists():
                    skipped.append((src, dst))
                    continue
                os.replace(src, dst)
            moved.append((src, dst))
        except FileNotFoundError:
            if dst.exists():
                skipped.append((src, dst))
        except OSError as exc:
            errors.append((src, str(exc)))
            logger.warning("Failed migrating '%s' -> '%s': %s", src, dst, exc)

    if not dry_run and moved:
        logger.info(
            "Auto-migrated %d legacy file(s) under '%s' to state/ and cache/ layout.",
            len(moved),
            paths.root,
        )
    if not dry_run and skipped:
        logger.info(
            "Skipped %d legacy file(s) under '%s' because destination already exists.",
            len(skipped),
            paths.root,
        )

    return MigrationResult(
        moved=tuple(moved),
        skipped=tuple(skipped),
        errors=tuple(errors),
        dry_run=dry_run,
    )


DEFAULT_DATA_PATHS: DataPaths = DataPaths(DEFAULT_DATA_DIR)

__all__ = [
    "DEFAULT_DATA_PATHS",
    "LEGACY_CACHE_FILENAMES",
    "LEGACY_OHLCV_RE",
    "LEGACY_STATE_FILENAMES",
    "DataPaths",
    "MigrationResult",
    "migrate_legacy_data_layout",
]
