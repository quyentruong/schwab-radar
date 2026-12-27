"""Atomic JSON store for runtime Discord message language mode."""

from __future__ import annotations

import json
import logging
import os
import threading
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

from radar.i18n import (
    DEFAULT_LANGUAGE_MODE,
    DEFAULT_LANGUAGE_STATE_PATH,
    SUPPORTED_LANGUAGE_MODES,
    load_language_mode_from_env,
    normalize_language_mode,
)

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class LanguageState:
    """Snapshot of the effective language mode and persistence metadata."""

    mode: str
    base_mode: str
    is_customized: bool
    updated_at_utc: str | None = None
    updated_by: str | None = None


class LanguageStore:
    """Atomic JSON state store for ``RADAR_LANG`` runtime switching via ``/language``.

    Mirrors :class:`radar.data.WatchlistStore`: both the Discord Gateway Bot and
    the Live Scanner share ``data/state/language.json`` and hot-reload on ``mtime_ns``/``size``
    changes without restarting services.
    """

    def __init__(
        self,
        state_path: str | Path = DEFAULT_LANGUAGE_STATE_PATH,
        base_mode: str | None = None,
    ) -> None:
        self.state_path = Path(state_path)
        self.base_mode: str = (
            normalize_language_mode(base_mode)
            if base_mode is not None
            else load_language_mode_from_env()
        )
        self._lock = threading.Lock()
        self._state_stamp: tuple[int, int] | None = self._read_state_stamp()
        self._persisted_mode: str | None = None
        self._updated_at_utc: str | None = None
        self._updated_by: str | None = None
        if self._state_stamp is not None:
            (
                self._persisted_mode,
                self._updated_at_utc,
                self._updated_by,
            ) = self._read_file()

    def _read_state_stamp(self) -> tuple[int, int] | None:
        try:
            st = self.state_path.stat()
            return (st.st_mtime_ns, st.st_size)
        except OSError:
            return None

    def _read_file(self) -> tuple[str | None, str | None, str | None]:
        if not self.state_path.exists():
            return None, None, None
        try:
            raw = json.loads(self.state_path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            logger.warning(
                "Failed reading language state '%s': %s", self.state_path, exc
            )
            return None, None, None

        if not isinstance(raw, dict):
            logger.warning(
                "Invalid language state format in '%s'; ignoring.", self.state_path
            )
            return None, None, None

        raw_mode = raw.get("mode")
        if not isinstance(raw_mode, str):
            return None, None, None
        try:
            mode = normalize_language_mode(raw_mode)
        except ValueError:
            logger.warning(
                "Unsupported language mode '%s' in '%s'; ignoring.",
                raw_mode,
                self.state_path,
            )
            return None, None, None

        updated_at = raw.get("updated_at_utc")
        updated_by = raw.get("updated_by")
        return (
            mode,
            updated_at if isinstance(updated_at, str) else None,
            updated_by if isinstance(updated_by, str) else None,
        )

    def _sync_from_disk_unlocked(self) -> None:
        current_stamp = self._read_state_stamp()
        if current_stamp == self._state_stamp:
            return
        self._state_stamp = current_stamp
        if current_stamp is None:
            self._persisted_mode = None
            self._updated_at_utc = None
            self._updated_by = None
        else:
            (
                self._persisted_mode,
                self._updated_at_utc,
                self._updated_by,
            ) = self._read_file()

    def _build_state_unlocked(self) -> LanguageState:
        if self._persisted_mode is not None:
            return LanguageState(
                mode=self._persisted_mode,
                base_mode=self.base_mode,
                is_customized=True,
                updated_at_utc=self._updated_at_utc,
                updated_by=self._updated_by,
            )
        return LanguageState(
            mode=self.base_mode,
            base_mode=self.base_mode,
            is_customized=False,
        )

    def get_state(self) -> LanguageState:
        """Return the latest language state synchronized from disk."""
        with self._lock:
            self._sync_from_disk_unlocked()
            return self._build_state_unlocked()

    def get_mode(self) -> str:
        """Return the effective language mode (``auto`` | ``en`` | ``vi``)."""
        return self.get_state().mode

    def set_mode(
        self,
        mode: str,
        *,
        updated_by: str | None = None,
    ) -> LanguageState:
        """Validate and atomically persist ``mode`` to ``data/state/language.json``."""
        clean_mode = normalize_language_mode(mode)
        if clean_mode not in SUPPORTED_LANGUAGE_MODES:
            raise ValueError(
                f"Unsupported language mode '{mode}'. "
                f"Expected one of {SUPPORTED_LANGUAGE_MODES}."
            )

        updated_at = datetime.now(timezone.utc).isoformat()
        payload: dict[str, object] = {
            "version": 1,
            "mode": clean_mode,
            "updated_at_utc": updated_at,
        }
        if updated_by:
            payload["updated_by"] = updated_by

        with self._lock:
            self.state_path.parent.mkdir(parents=True, exist_ok=True)
            tmp_path = self.state_path.with_name(
                f".{self.state_path.name}.tmp.{os.getpid()}.{threading.get_ident()}"
            )
            try:
                tmp_path.write_text(
                    json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8"
                )
                os.replace(tmp_path, self.state_path)
                self._persisted_mode = clean_mode
                self._updated_at_utc = updated_at
                self._updated_by = updated_by
                self._state_stamp = self._read_state_stamp()
            finally:
                if tmp_path.exists():
                    tmp_path.unlink(missing_ok=True)
            return self._build_state_unlocked()

    def reset(self) -> LanguageState:
        """Delete the persisted override so the store falls back to ``base_mode``."""
        with self._lock:
            if self.state_path.exists():
                self.state_path.unlink(missing_ok=True)
            self._persisted_mode = None
            self._updated_at_utc = None
            self._updated_by = None
            self._state_stamp = self._read_state_stamp()
            return self._build_state_unlocked()


__all__ = [
    "DEFAULT_LANGUAGE_MODE",
    "DEFAULT_LANGUAGE_STATE_PATH",
    "LanguageState",
    "LanguageStore",
]
