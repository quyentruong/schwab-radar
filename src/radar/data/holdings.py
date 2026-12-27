"""Persistent manual holdings store shared between Discord bot and live scanner."""

from __future__ import annotations

import json
import logging
import math
import os
import threading
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Mapping, Sequence

from radar.data.config import DEFAULT_DATA_DIR, normalize_symbols
from radar.data.paths import DataPaths
from radar.data.watchlist import validate_symbol_token

logger = logging.getLogger(__name__)

DEFAULT_HOLDINGS_PATH: Path = DataPaths.from_root(DEFAULT_DATA_DIR).holdings
MAX_HOLDINGS_SIZE = 50
HOLDINGS_SCHEMA_VERSION = 1


def _coerce_positive_price(raw: object) -> float | None:
    if raw is None:
        return None
    if isinstance(raw, bool) or not isinstance(raw, (int, float, str)):
        raise ValueError("avg_entry_price must be a positive finite number.")
    val = float(raw)
    if not math.isfinite(val) or val <= 0.0:
        raise ValueError(f"avg_entry_price must be > 0, got {raw!r}.")
    return val


@dataclass(frozen=True)
class HoldingRecord:
    """Manual position record tracked for EXIT & Bull Profit-Ride alerts."""

    symbol: str
    avg_entry_price: float | None = None
    added_at_utc: str = ""
    updated_by: str | None = None
    note: str | None = None

    def __post_init__(self) -> None:
        clean_sym = validate_symbol_token(self.symbol)
        clean_price = _coerce_positive_price(self.avg_entry_price)
        clean_ts = (
            self.added_at_utc.strip()
            if isinstance(self.added_at_utc, str) and self.added_at_utc.strip()
            else datetime.now(timezone.utc).isoformat()
        )
        clean_by = (
            self.updated_by.strip()
            if isinstance(self.updated_by, str) and self.updated_by.strip()
            else None
        )
        clean_note = (
            self.note.strip()
            if isinstance(self.note, str) and self.note.strip()
            else None
        )
        object.__setattr__(self, "symbol", clean_sym)
        object.__setattr__(self, "avg_entry_price", clean_price)
        object.__setattr__(self, "added_at_utc", clean_ts)
        object.__setattr__(self, "updated_by", clean_by)
        object.__setattr__(self, "note", clean_note)

    def to_dict(self) -> dict[str, object]:
        payload: dict[str, object] = {
            "symbol": self.symbol,
            "added_at_utc": self.added_at_utc,
        }
        if self.avg_entry_price is not None:
            payload["avg_entry_price"] = self.avg_entry_price
        if self.updated_by is not None:
            payload["updated_by"] = self.updated_by
        if self.note is not None:
            payload["note"] = self.note
        return payload

    @classmethod
    def from_dict(cls, raw: Mapping[str, object]) -> HoldingRecord:
        sym_raw = raw.get("symbol")
        if not isinstance(sym_raw, str):
            raise ValueError("Invalid HoldingRecord: missing 'symbol'.")
        ts_raw = raw.get("added_at_utc")
        by_raw = raw.get("updated_by")
        note_raw = raw.get("note")
        return cls(
            symbol=sym_raw,
            avg_entry_price=_coerce_positive_price(raw.get("avg_entry_price")),
            added_at_utc=ts_raw if isinstance(ts_raw, str) else "",
            updated_by=by_raw if isinstance(by_raw, str) else None,
            note=note_raw if isinstance(note_raw, str) else None,
        )


def _parse_holdings_map(raw: object) -> dict[str, HoldingRecord]:
    if not isinstance(raw, Mapping):
        return {}
    parsed: dict[str, HoldingRecord] = {}
    for key, entry in raw.items():
        if isinstance(entry, Mapping):
            payload = dict(entry)
            if "symbol" not in payload and isinstance(key, str):
                payload["symbol"] = key
            try:
                rec = HoldingRecord.from_dict(payload)
            except (ValueError, TypeError) as exc:
                logger.warning("Skipping invalid holdings entry '%s': %s", key, exc)
                continue
            parsed[rec.symbol] = rec
    return parsed


class HoldingsStore:
    """Atomic JSON store for user-owned positions (hot-reloaded by scanner and bot)."""

    def __init__(
        self,
        state_path: str | Path = DEFAULT_HOLDINGS_PATH,
        *,
        max_size: int = MAX_HOLDINGS_SIZE,
    ) -> None:
        if max_size < 1:
            raise ValueError("max_size must be >= 1.")
        self.state_path = Path(state_path)
        self.max_size = max_size
        self._lock = threading.Lock()
        self._state_stamp: tuple[int, int] | None = self._read_state_stamp()
        self._holdings: dict[str, HoldingRecord] = {}
        if self._state_stamp is not None:
            self._holdings = self._read_state()

    def _read_state_stamp(self) -> tuple[int, int] | None:
        try:
            st = self.state_path.stat()
            return (st.st_mtime_ns, st.st_size)
        except OSError:
            return None

    def _read_state(self) -> dict[str, HoldingRecord]:
        if not self.state_path.exists():
            return {}
        try:
            raw = json.loads(self.state_path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            logger.warning("Failed reading holdings '%s': %s", self.state_path, exc)
            return {}
        if not isinstance(raw, dict):
            logger.warning(
                "Invalid holdings format in '%s'; ignoring.", self.state_path
            )
            return {}
        return _parse_holdings_map(raw.get("holdings"))

    def _sync_from_disk_unlocked(self) -> None:
        current_stamp = self._read_state_stamp()
        if current_stamp == self._state_stamp:
            return
        self._state_stamp = current_stamp
        if current_stamp is None:
            self._holdings = {}
        else:
            self._holdings = self._read_state()

    def _persist_unlocked(self, holdings: dict[str, HoldingRecord]) -> None:
        if not holdings:
            if self.state_path.exists():
                self.state_path.unlink(missing_ok=True)
            self._holdings = {}
            self._state_stamp = self._read_state_stamp()
            return

        self.state_path.parent.mkdir(parents=True, exist_ok=True)
        serialized = {
            sym: holdings[sym].to_dict() for sym in sorted(holdings)
        }
        payload: dict[str, object] = {
            "schema_version": HOLDINGS_SCHEMA_VERSION,
            "updated_at_utc": datetime.now(timezone.utc).isoformat(),
            "holdings": serialized,
        }
        tmp_path = self.state_path.with_name(
            f".{self.state_path.name}.tmp.{os.getpid()}.{threading.get_ident()}"
        )
        try:
            tmp_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
            os.replace(tmp_path, self.state_path)
            self._holdings = dict(holdings)
            self._state_stamp = self._read_state_stamp()
        finally:
            if tmp_path.exists():
                tmp_path.unlink(missing_ok=True)

    def list_holdings(self) -> dict[str, HoldingRecord]:
        """Return all stored holdings ordered by ticker symbol."""
        with self._lock:
            self._sync_from_disk_unlocked()
            return {sym: self._holdings[sym] for sym in sorted(self._holdings)}

    def load_symbols(self) -> tuple[str, ...]:
        """Return sorted tuple of manually held ticker symbols."""
        with self._lock:
            self._sync_from_disk_unlocked()
            return tuple(sorted(self._holdings))

    def get_holding(self, symbol: str) -> HoldingRecord | None:
        """Return stored ``HoldingRecord`` for ``symbol``, or ``None`` if not held."""
        clean_sym = validate_symbol_token(symbol)
        with self._lock:
            self._sync_from_disk_unlocked()
            return self._holdings.get(clean_sym)

    def add_symbols(
        self,
        symbols: Sequence[str],
        *,
        avg_entry_price: float | None = None,
        updated_by: str | None = None,
        note: str | None = None,
    ) -> tuple[tuple[str, ...], tuple[str, ...], tuple[str, ...]]:
        """Add or update held symbols atomically.

        Returns ``(added_or_updated, already_present, all_held_symbols)``.
        """
        validated = tuple(dict.fromkeys(validate_symbol_token(s) for s in symbols))
        clean_price = _coerce_positive_price(avg_entry_price)
        if clean_price is not None and len(validated) > 1:
            raise ValueError(
                "avg_entry_price can only be specified when adding a single symbol."
            )

        now_iso = datetime.now(timezone.utc).isoformat()
        with self._lock:
            self._sync_from_disk_unlocked()
            updated_map = dict(self._holdings)
            changed_now: list[str] = []
            already_present: list[str] = []

            for sym in validated:
                existing = updated_map.get(sym)
                if existing is not None:
                    has_update = (
                        (clean_price is not None and clean_price != existing.avg_entry_price)
                        or (note is not None and note.strip() != (existing.note or ""))
                    )
                    if not has_update:
                        already_present.append(sym)
                        continue
                    updated_map[sym] = HoldingRecord(
                        symbol=sym,
                        avg_entry_price=(
                            clean_price
                            if clean_price is not None
                            else existing.avg_entry_price
                        ),
                        added_at_utc=existing.added_at_utc,
                        updated_by=updated_by or existing.updated_by,
                        note=note if note is not None else existing.note,
                    )
                    changed_now.append(sym)
                else:
                    updated_map[sym] = HoldingRecord(
                        symbol=sym,
                        avg_entry_price=clean_price,
                        added_at_utc=now_iso,
                        updated_by=updated_by,
                        note=note,
                    )
                    changed_now.append(sym)

            if len(updated_map) > self.max_size:
                raise ValueError(
                    f"Holdings list exceeds maximum limit of {self.max_size} symbols "
                    f"(projected {len(updated_map)})."
                )

            if changed_now:
                self._persist_unlocked(updated_map)
            return (
                tuple(changed_now),
                tuple(already_present),
                tuple(sorted(updated_map)),
            )

    def remove_symbols(
        self,
        symbols: Sequence[str],
    ) -> tuple[tuple[str, ...], tuple[str, ...], tuple[str, ...]]:
        """Remove ticker symbols from manual holdings atomically.

        Returns ``(removed_now, not_found, remaining_symbols)``.
        """
        targets = normalize_symbols(symbols)
        with self._lock:
            self._sync_from_disk_unlocked()
            updated_map = dict(self._holdings)
            removed_now: list[str] = []
            not_found: list[str] = []

            for sym in targets:
                if sym in updated_map:
                    del updated_map[sym]
                    removed_now.append(sym)
                else:
                    not_found.append(sym)

            if removed_now:
                self._persist_unlocked(updated_map)
            return (
                tuple(removed_now),
                tuple(not_found),
                tuple(sorted(updated_map)),
            )

    def clear(self) -> int:
        """Clear all manual holdings and remove the state file."""
        with self._lock:
            self._sync_from_disk_unlocked()
            removed_count = len(self._holdings)
            if removed_count > 0 or self.state_path.exists():
                self._persist_unlocked({})
            return removed_count
