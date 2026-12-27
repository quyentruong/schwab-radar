"""Persistent overlay watchlist store shared between Discord bot and live scanner."""

from __future__ import annotations

import json
import logging
import os
import re
import threading
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Sequence

from radar.data.config import DEFAULT_DATA_DIR, load_default_watchlist, normalize_symbols
from radar.data.paths import DataPaths

logger = logging.getLogger(__name__)

DEFAULT_WATCHLIST_PATH = DataPaths.from_root(DEFAULT_DATA_DIR).watchlist
MAX_WATCHLIST_SIZE = 50
_VALID_TICKER_RE = re.compile(r"^[A-Z][A-Z0-9.\-]{0,9}$")


def validate_symbol_token(raw: str) -> str:
    """Normalize and validate a single ticker symbol token."""
    cleaned = raw.strip().upper()
    if not cleaned or not _VALID_TICKER_RE.match(cleaned):
        raise ValueError(
            f"Mã cổ phiếu không hợp lệ: '{raw}'. "
            "Chỉ chấp nhận chữ cái/số và dấu '.' hoặc '-' (tối đa 10 ký tự)."
        )
    return cleaned


def parse_symbol_tokens(raw: str) -> tuple[tuple[str, ...], tuple[str, ...]]:
    """Split comma/whitespace-separated input into ``(valid_symbols, invalid_tokens)``."""
    tokens = [tok.strip() for tok in raw.replace(",", " ").split() if tok.strip()]
    valid: list[str] = []
    invalid: list[str] = []
    seen_valid: set[str] = set()
    seen_invalid: set[str] = set()

    for tok in tokens:
        try:
            sym = validate_symbol_token(tok)
        except ValueError:
            key = tok.upper()
            if key not in seen_invalid:
                seen_invalid.add(key)
                invalid.append(tok)
            continue
        if sym not in seen_valid:
            seen_valid.add(sym)
            valid.append(sym)

    return tuple(valid), tuple(invalid)


@dataclass(frozen=True)
class WatchlistState:
    """Snapshot of base watchlist, persisted overlay delta, and effective symbols."""

    base_symbols: tuple[str, ...]
    added: tuple[str, ...]
    removed: tuple[str, ...]
    effective_symbols: tuple[str, ...]

    @property
    def is_customized(self) -> bool:
        """Return True when Discord overlay adds or removes any symbol from base."""
        return bool(self.added or self.removed)


def _compute_effective(
    base_symbols: Sequence[str],
    added: Sequence[str],
    removed: Sequence[str],
) -> tuple[str, ...]:
    removed_set = set(removed)
    filtered_base = [sym for sym in base_symbols if sym not in removed_set]
    return normalize_symbols([*filtered_base, *added])


def _clean_symbol_list(raw: object) -> tuple[str, ...]:
    if not isinstance(raw, list):
        return ()
    cleaned: list[str] = []
    seen: set[str] = set()
    for item in raw:
        if not isinstance(item, str):
            continue
        try:
            sym = validate_symbol_token(item)
        except ValueError:
            continue
        if sym not in seen:
            seen.add(sym)
            cleaned.append(sym)
    return tuple(cleaned)


class WatchlistStore:
    """Atomic JSON overlay store (``added``/``removed``) layered over ``DEFAULT_WATCHLIST``.

    Storing only the delta allows users to both edit ``DEFAULT_WATCHLIST`` in ``.env``
    (picked up on restart) and add/remove tickers from Discord (hot-reloaded via
    file ``mtime``/``size`` checks) without one overwriting the other.
    """

    def __init__(
        self,
        state_path: str | Path = DEFAULT_WATCHLIST_PATH,
        base_watchlist: Sequence[str] | None = None,
        *,
        max_size: int = MAX_WATCHLIST_SIZE,
    ) -> None:
        if max_size < 1:
            raise ValueError("max_size must be >= 1.")
        self.state_path = Path(state_path)
        self.base_watchlist: tuple[str, ...] = (
            normalize_symbols(base_watchlist)
            if base_watchlist is not None
            else load_default_watchlist()
        )
        self.max_size = max_size
        self._lock = threading.Lock()
        self._state_stamp: tuple[int, int] | None = self._read_state_stamp()
        self._added: tuple[str, ...] = ()
        self._removed: tuple[str, ...] = ()
        if self._state_stamp is not None:
            self._added, self._removed = self._read_overlay()

    def _read_state_stamp(self) -> tuple[int, int] | None:
        try:
            st = self.state_path.stat()
            return (st.st_mtime_ns, st.st_size)
        except OSError:
            return None

    def _read_overlay(self) -> tuple[tuple[str, ...], tuple[str, ...]]:
        if not self.state_path.exists():
            return (), ()
        try:
            raw = json.loads(self.state_path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            logger.warning(
                "Failed reading watchlist overlay '%s': %s", self.state_path, exc
            )
            return (), ()

        if not isinstance(raw, dict):
            logger.warning(
                "Invalid watchlist overlay format in '%s'; ignoring.", self.state_path
            )
            return (), ()

        added = _clean_symbol_list(raw.get("added"))
        removed = _clean_symbol_list(raw.get("removed"))
        added_set = set(added)
        removed = tuple(sym for sym in removed if sym not in added_set)
        return added, removed

    def _sync_from_disk_unlocked(self) -> None:
        current_stamp = self._read_state_stamp()
        if current_stamp == self._state_stamp:
            return
        self._state_stamp = current_stamp
        if current_stamp is None:
            self._added = ()
            self._removed = ()
        else:
            self._added, self._removed = self._read_overlay()

    def _persist_overlay_unlocked(
        self,
        added: tuple[str, ...],
        removed: tuple[str, ...],
        *,
        updated_by: str | None = None,
    ) -> None:
        if not added and not removed:
            if self.state_path.exists():
                self.state_path.unlink(missing_ok=True)
            self._added = ()
            self._removed = ()
            self._state_stamp = self._read_state_stamp()
            return

        self.state_path.parent.mkdir(parents=True, exist_ok=True)
        payload: dict[str, object] = {
            "added": list(added),
            "removed": list(removed),
            "updated_at_utc": datetime.now(timezone.utc).isoformat(),
        }
        if updated_by:
            payload["updated_by"] = updated_by

        tmp_path = self.state_path.with_name(
            f".{self.state_path.name}.tmp.{os.getpid()}.{threading.get_ident()}"
        )
        try:
            tmp_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
            os.replace(tmp_path, self.state_path)
            self._added = added
            self._removed = removed
            self._state_stamp = self._read_state_stamp()
        finally:
            if tmp_path.exists():
                tmp_path.unlink(missing_ok=True)

    def _build_state_unlocked(self) -> WatchlistState:
        base_set = set(self.base_watchlist)
        active_removed = tuple(sym for sym in self._removed if sym in base_set)
        effective = _compute_effective(self.base_watchlist, self._added, active_removed)
        if not effective:
            effective = self.base_watchlist
        return WatchlistState(
            base_symbols=self.base_watchlist,
            added=self._added,
            removed=active_removed,
            effective_symbols=effective,
        )

    def get_state(self) -> WatchlistState:
        """Return the latest overlay state synchronized from disk."""
        with self._lock:
            self._sync_from_disk_unlocked()
            return self._build_state_unlocked()

    def load(self) -> tuple[str, ...]:
        """Return effective watchlist symbols (falls back to base if empty)."""
        return self.get_state().effective_symbols

    def add_symbols(
        self,
        symbols: Sequence[str],
        *,
        updated_by: str | None = None,
    ) -> tuple[tuple[str, ...], tuple[str, ...], tuple[str, ...]]:
        """Add ticker symbols to the overlay and persist atomically.

        Returns ``(added_now, already_present, effective_watchlist)``.
        """
        validated = tuple(dict.fromkeys(validate_symbol_token(s) for s in symbols))
        with self._lock:
            self._sync_from_disk_unlocked()
            current_effective = self._build_state_unlocked().effective_symbols
            effective_set = set(current_effective)
            base_set = set(self.base_watchlist)

            new_added = list(self._added)
            new_removed = list(self._removed)
            added_now: list[str] = []
            already_present: list[str] = []

            for sym in validated:
                if sym in effective_set:
                    already_present.append(sym)
                    continue
                if sym in new_removed:
                    new_removed.remove(sym)
                if sym not in base_set and sym not in new_added:
                    new_added.append(sym)
                effective_set.add(sym)
                added_now.append(sym)

            final_added = tuple(new_added)
            final_removed = tuple(new_removed)
            new_effective = _compute_effective(
                self.base_watchlist, final_added, final_removed
            )
            if len(new_effective) > self.max_size:
                raise ValueError(
                    f"Watchlist vượt quá giới hạn tối đa {self.max_size} mã "
                    f"(sau khi thêm sẽ có {len(new_effective)} mã)."
                )

            if added_now:
                self._persist_overlay_unlocked(
                    final_added, final_removed, updated_by=updated_by
                )
            return tuple(added_now), tuple(already_present), new_effective

    def remove_symbols(
        self,
        symbols: Sequence[str],
        *,
        updated_by: str | None = None,
    ) -> tuple[tuple[str, ...], tuple[str, ...], tuple[str, ...]]:
        """Remove ticker symbols from the effective watchlist and persist atomically.

        Returns ``(removed_now, not_found, effective_watchlist)``.
        """
        targets = normalize_symbols(symbols)
        with self._lock:
            self._sync_from_disk_unlocked()
            current_effective = self._build_state_unlocked().effective_symbols
            effective_set = set(current_effective)
            base_set = set(self.base_watchlist)

            new_added = list(self._added)
            new_removed = list(self._removed)
            removed_now: list[str] = []
            not_found: list[str] = []

            for sym in targets:
                if sym not in effective_set:
                    not_found.append(sym)
                    continue
                if sym in new_added:
                    new_added.remove(sym)
                if sym in base_set and sym not in new_removed:
                    new_removed.append(sym)
                effective_set.discard(sym)
                removed_now.append(sym)

            final_added = tuple(new_added)
            final_removed = tuple(new_removed)
            new_effective = _compute_effective(
                self.base_watchlist, final_added, final_removed
            )
            if removed_now and not new_effective:
                raise ValueError(
                    "Không thể xóa hết toàn bộ mã trong watchlist (phải giữ lại ít nhất 1 mã)."
                )

            if removed_now:
                self._persist_overlay_unlocked(
                    final_added, final_removed, updated_by=updated_by
                )
            return tuple(removed_now), tuple(not_found), new_effective

    def reset(self) -> tuple[str, ...]:
        """Clear overlay state file and restore the base ``DEFAULT_WATCHLIST``."""
        with self._lock:
            self._persist_overlay_unlocked((), ())
            return self.base_watchlist
