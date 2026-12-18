"""Persistent anti-spam alert cooldown state manager."""

from __future__ import annotations

import json
import logging
import os
from datetime import datetime, timedelta, timezone
from pathlib import Path

from radar.scanner.models import DEFAULT_COOLDOWN_PATH

logger = logging.getLogger(__name__)


class AlertCooldownManager:
    """Enforces a persistent per-(symbol, signal_type) anti-spam alert cooldown."""

    def __init__(
        self,
        cooldown_hours: float = 4.0,
        state_path: str | Path = DEFAULT_COOLDOWN_PATH,
    ) -> None:
        if cooldown_hours < 0:
            raise ValueError("cooldown_hours must be non-negative.")
        self.cooldown = timedelta(hours=cooldown_hours)
        self.state_path = Path(state_path)
        self._state_stamp: tuple[int, int] | None = self._read_state_stamp()
        self._last_sent: dict[str, datetime] = self._load_state()

    def _read_state_stamp(self) -> tuple[int, int] | None:
        try:
            st = self.state_path.stat()
            return (st.st_mtime_ns, st.st_size)
        except OSError:
            return None

    def _sync_from_disk(self) -> None:
        """Reload cooldown state when another process updates the JSON file."""
        current_stamp = self._read_state_stamp()
        if current_stamp == self._state_stamp:
            return
        self._state_stamp = current_stamp
        self._last_sent = self._load_state() if current_stamp is not None else {}

    @staticmethod
    def _make_key(symbol: str, signal_type: str) -> str:
        return f"{symbol.strip().upper()}:{signal_type.strip().upper()}"

    def _load_state(self) -> dict[str, datetime]:
        if not self.state_path.exists():
            return {}
        try:
            raw = json.loads(self.state_path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            logger.warning("Failed reading cooldown state '%s': %s", self.state_path, exc)
            return {}

        if not isinstance(raw, dict):
            return {}

        loaded: dict[str, datetime] = {}
        for key, iso_val in raw.items():
            if not isinstance(key, str) or not isinstance(iso_val, str):
                continue
            try:
                parsed = datetime.fromisoformat(iso_val)
                if parsed.tzinfo is None:
                    parsed = parsed.replace(tzinfo=timezone.utc)
                loaded[key] = parsed.astimezone(timezone.utc)
            except ValueError:
                continue
        return loaded

    def _save_state(self, reference_utc: datetime) -> None:
        self.state_path.parent.mkdir(parents=True, exist_ok=True)
        retention = max(self.cooldown * 2, timedelta(hours=24))
        pruned = {
            key: ts.astimezone(timezone.utc).isoformat()
            for key, ts in self._last_sent.items()
            if (reference_utc - ts) <= retention
        }
        tmp_path = self.state_path.with_name(f".{self.state_path.name}.tmp.{os.getpid()}")
        try:
            tmp_path.write_text(
                json.dumps(pruned, indent=2, sort_keys=True), encoding="utf-8"
            )
            os.replace(tmp_path, self.state_path)
            self._state_stamp = self._read_state_stamp()
        finally:
            if tmp_path.exists():
                tmp_path.unlink(missing_ok=True)

    def can_alert(
        self,
        symbol: str,
        signal_type: str = "BUY",
        now_utc: datetime | None = None,
    ) -> bool:
        """Return True if no alert of ``signal_type`` for ``symbol`` fired within cooldown."""
        if self.cooldown.total_seconds() == 0:
            return True
        self._sync_from_disk()
        ref = (now_utc or datetime.now(timezone.utc)).astimezone(timezone.utc)
        key = self._make_key(symbol, signal_type)
        last_ts = self._last_sent.get(key)
        if last_ts is None:
            return True
        return (ref - last_ts) >= self.cooldown

    def remaining_cooldown(
        self,
        symbol: str,
        signal_type: str = "BUY",
        now_utc: datetime | None = None,
    ) -> timedelta:
        """Return remaining cooldown duration (``timedelta(0)`` if ready)."""
        self._sync_from_disk()
        ref = (now_utc or datetime.now(timezone.utc)).astimezone(timezone.utc)
        key = self._make_key(symbol, signal_type)
        last_ts = self._last_sent.get(key)
        if last_ts is None:
            return timedelta(0)
        elapsed = ref - last_ts
        return max(timedelta(0), self.cooldown - elapsed)

    def record_alert(
        self,
        symbol: str,
        signal_type: str = "BUY",
        now_utc: datetime | None = None,
    ) -> None:
        """Record an emitted alert timestamp and persist atomically to disk."""
        self._sync_from_disk()
        ref = (now_utc or datetime.now(timezone.utc)).astimezone(timezone.utc)
        key = self._make_key(symbol, signal_type)
        self._last_sent[key] = ref
        self._save_state(ref)

    def list_active(
        self,
        now_utc: datetime | None = None,
    ) -> list[tuple[str, str, timedelta]]:
        """Return active ``(symbol, signal_type, remaining)`` cooldown entries."""
        if self.cooldown.total_seconds() == 0:
            return []
        self._sync_from_disk()
        ref = (now_utc or datetime.now(timezone.utc)).astimezone(timezone.utc)
        active: list[tuple[str, str, timedelta]] = []
        for key, last_ts in sorted(self._last_sent.items()):
            remaining = self.cooldown - (ref - last_ts)
            if remaining.total_seconds() > 0:
                symbol, _, signal_type = key.partition(":")
                active.append((symbol, signal_type or "BUY", remaining))
        return active

    def clear_cooldown(
        self,
        symbol: str | None = None,
        signal_type: str | None = None,
        now_utc: datetime | None = None,
    ) -> int:
        """Clear matching cooldown entries (all if ``symbol`` is None) and persist atomically."""
        self._sync_from_disk()
        ref = (now_utc or datetime.now(timezone.utc)).astimezone(timezone.utc)
        target_sym = (
            symbol.strip().upper() if symbol is not None and symbol.strip() else None
        )
        target_sig = (
            signal_type.strip().upper()
            if signal_type is not None and signal_type.strip()
            else None
        )
        removed = 0
        for key in list(self._last_sent.keys()):
            sym_part, _, sig_part = key.partition(":")
            if target_sym is not None and sym_part != target_sym:
                continue
            if target_sig is not None and sig_part != target_sig:
                continue
            del self._last_sent[key]
            removed += 1
        if removed > 0:
            self._save_state(ref)
        return removed
