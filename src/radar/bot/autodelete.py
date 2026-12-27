"""Persistent per-channel auto-delete rules and hybrid Discord message sweeper."""

from __future__ import annotations

import asyncio
import json
import logging
import os
import re
import threading
from collections.abc import Sequence
from dataclasses import dataclass, replace
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import discord

from radar.data import DEFAULT_DATA_DIR, DataPaths
from radar.telemetry import redact_secrets

logger = logging.getLogger(__name__)

DEFAULT_AUTODELETE_PATH: Path = DataPaths.from_root(DEFAULT_DATA_DIR).autodelete
MIN_AUTODELETE_SECONDS = 60
MAX_AUTODELETE_SECONDS = 365 * 86400
AUTODELETE_SWEEP_INTERVAL_SECONDS = 300
MIN_SWEEP_INTERVAL_SECONDS = 30
DISCORD_BULK_DELETE_BATCH_SIZE = 100
DISCORD_BULK_DELETE_MAX_AGE = timedelta(days=14) - timedelta(minutes=5)
DEFAULT_MAX_SCAN_PER_SWEEP = 500
DEFAULT_MAX_SINGLE_DELETES_PER_SWEEP = 50
SINGLE_DELETE_SLEEP_SECONDS = 1.1

_REQUIRED_CHANNEL_PERMS: tuple[str, ...] = (
    "view_channel",
    "read_message_history",
    "manage_messages",
)

_DURATION_UNIT_SECONDS: dict[str, int] = {
    "w": 7 * 86400,
    "d": 86400,
    "h": 3600,
    "m": 60,
    "s": 1,
}
_DURATION_TOKEN_RE = re.compile(r"(\d+)([wdhms])", re.IGNORECASE)


def _ensure_utc(dt: datetime) -> datetime:
    if dt.tzinfo is None:
        return dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


def _parse_optional_str(raw: object) -> str | None:
    if not isinstance(raw, str) or not raw.strip():
        return None
    return raw.strip()


class DurationParseError(ValueError):
    """Structured ``ValueError`` carrying an i18n message key and format kwargs."""

    def __init__(self, message: str, *, key: str, **params: object) -> None:
        super().__init__(message)
        self.key = key
        self.params: dict[str, object] = dict(params)


def parse_iso_datetime(raw: str | None) -> datetime | None:
    """Parse an ISO-8601 timestamp string into a UTC-aware ``datetime``."""
    if not raw:
        return None
    try:
        parsed = datetime.fromisoformat(raw.replace("Z", "+00:00"))
    except ValueError:
        return None
    return _ensure_utc(parsed)


def parse_duration_seconds(raw: str) -> int:
    """Parse a compact duration string (e.g. ``30m``, ``24h``, ``7d``, ``1d12h``).

    Returns the duration in seconds, validated within
    ``[MIN_AUTODELETE_SECONDS, MAX_AUTODELETE_SECONDS]``.
    """
    compact = re.sub(r"\s+", "", raw or "")
    if not compact:
        raise DurationParseError(
            "Duration cannot be empty. Examples: 30m, 6h, 24h, 7d, 1d12h.",
            key="bot.err.autodelete_duration.empty",
        )

    pos = 0
    total = 0
    seen_units: set[str] = set()
    for match in _DURATION_TOKEN_RE.finditer(compact):
        if match.start() != pos:
            raise DurationParseError(
                f"Invalid duration '{raw}'. Use combinations like 30m, 6h, 24h, 7d, 1d12h.",
                key="bot.err.autodelete_duration.invalid",
                raw=raw,
            )
        value_str, unit_raw = match.group(1), match.group(2)
        unit = unit_raw.lower()
        if unit in seen_units:
            raise DurationParseError(
                f"Duplicate unit '{unit}' in duration '{raw}'.",
                key="bot.err.autodelete_duration.duplicate_unit",
                unit=unit,
                raw=raw,
            )
        seen_units.add(unit)
        value = int(value_str)
        if value <= 0:
            raise DurationParseError(
                f"Duration value must be positive in '{raw}'.",
                key="bot.err.autodelete_duration.non_positive",
                raw=raw,
            )
        total += value * _DURATION_UNIT_SECONDS[unit]
        pos = match.end()

    if pos != len(compact):
        raise DurationParseError(
            f"Invalid duration '{raw}'. Use combinations like 30m, 6h, 24h, 7d, 1d12h.",
            key="bot.err.autodelete_duration.invalid",
            raw=raw,
        )

    if total < MIN_AUTODELETE_SECONDS:
        raise DurationParseError(
            f"Duration '{raw}' is too short (minimum {MIN_AUTODELETE_SECONDS // 60}m).",
            key="bot.err.autodelete_duration.too_short",
            raw=raw,
            minutes=MIN_AUTODELETE_SECONDS // 60,
        )
    if total > MAX_AUTODELETE_SECONDS:
        raise DurationParseError(
            f"Duration '{raw}' is too long (maximum {MAX_AUTODELETE_SECONDS // 86400}d).",
            key="bot.err.autodelete_duration.too_long",
            raw=raw,
            days=MAX_AUTODELETE_SECONDS // 86400,
        )
    return total


@dataclass(frozen=True)
class AutoDeleteRule:
    """Persistent auto-delete policy for a single Discord channel."""

    channel_id: int
    max_age_seconds: int
    enabled: bool = True
    updated_at_utc: str | None = None
    updated_by: str | None = None
    last_sweep_at_utc: str | None = None
    last_deleted_count: int = 0
    total_deleted_count: int = 0
    last_error: str | None = None

    def to_dict(self) -> dict[str, object]:
        return {
            "channel_id": self.channel_id,
            "max_age_seconds": self.max_age_seconds,
            "enabled": self.enabled,
            "updated_at_utc": self.updated_at_utc,
            "updated_by": self.updated_by,
            "last_sweep_at_utc": self.last_sweep_at_utc,
            "last_deleted_count": self.last_deleted_count,
            "total_deleted_count": self.total_deleted_count,
            "last_error": self.last_error,
        }


@dataclass(frozen=True)
class AutoDeleteSweepResult:
    """Summary of one manual or scheduled auto-delete sweep on a channel."""

    channel_id: int
    max_age_seconds: int
    scanned_count: int = 0
    eligible_count: int = 0
    deleted_count: int = 0
    bulk_deleted_count: int = 0
    single_deleted_count: int = 0
    skipped_pinned_count: int = 0
    has_more: bool = False
    dry_run: bool = False
    error: str | None = None


class AutoDeleteStore:
    """Thread-safe, atomic JSON store for per-channel auto-delete rules."""

    def __init__(self, state_path: str | Path = DEFAULT_AUTODELETE_PATH) -> None:
        self.state_path = Path(state_path)
        self._lock = threading.Lock()
        self._state_stamp: tuple[int, int] | None = self._read_state_stamp()
        self._rules: dict[int, AutoDeleteRule] = (
            self._read_file() if self._state_stamp is not None else {}
        )

    def _read_state_stamp(self) -> tuple[int, int] | None:
        try:
            st = self.state_path.stat()
            return (st.st_mtime_ns, st.st_size)
        except OSError:
            return None

    def _read_file(self) -> dict[int, AutoDeleteRule]:
        if not self.state_path.exists():
            return {}
        try:
            raw = json.loads(self.state_path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            logger.warning(
                "Failed reading autodelete state '%s': %s", self.state_path, exc
            )
            return {}

        if not isinstance(raw, dict):
            logger.warning(
                "Invalid autodelete state format in '%s'; ignoring.", self.state_path
            )
            return {}

        raw_rules = raw.get("rules")
        if not isinstance(raw_rules, dict):
            return {}

        parsed: dict[int, AutoDeleteRule] = {}
        for key, item in raw_rules.items():
            if not isinstance(item, dict):
                continue
            try:
                channel_id = int(item.get("channel_id", key))
                max_age_seconds = int(item.get("max_age_seconds", 0))
            except (TypeError, ValueError):
                continue
            if (
                channel_id <= 0
                or max_age_seconds < MIN_AUTODELETE_SECONDS
                or max_age_seconds > MAX_AUTODELETE_SECONDS
            ):
                continue

            raw_last_del = item.get("last_deleted_count", 0)
            raw_total_del = item.get("total_deleted_count", 0)
            last_deleted = (
                int(raw_last_del)
                if isinstance(raw_last_del, (int, float))
                and not isinstance(raw_last_del, bool)
                else 0
            )
            total_deleted = (
                int(raw_total_del)
                if isinstance(raw_total_del, (int, float))
                and not isinstance(raw_total_del, bool)
                else 0
            )
            parsed[channel_id] = AutoDeleteRule(
                channel_id=channel_id,
                max_age_seconds=max_age_seconds,
                enabled=bool(item.get("enabled", True)),
                updated_at_utc=_parse_optional_str(item.get("updated_at_utc")),
                updated_by=_parse_optional_str(item.get("updated_by")),
                last_sweep_at_utc=_parse_optional_str(item.get("last_sweep_at_utc")),
                last_deleted_count=max(0, last_deleted),
                total_deleted_count=max(0, total_deleted),
                last_error=_parse_optional_str(item.get("last_error")),
            )
        return parsed

    def _sync_from_disk_unlocked(self) -> None:
        current_stamp = self._read_state_stamp()
        if current_stamp == self._state_stamp:
            return
        self._state_stamp = current_stamp
        self._rules = self._read_file() if current_stamp is not None else {}

    def _write_unlocked(self) -> None:
        payload: dict[str, object] = {
            "version": 1,
            "rules": {
                str(cid): rule.to_dict()
                for cid, rule in sorted(self._rules.items(), key=lambda kv: kv[0])
            },
        }
        self.state_path.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = self.state_path.with_name(
            f".{self.state_path.name}.tmp.{os.getpid()}.{threading.get_ident()}"
        )
        try:
            tmp_path.write_text(
                json.dumps(payload, indent=2, ensure_ascii=False),
                encoding="utf-8",
            )
            os.replace(tmp_path, self.state_path)
            self._state_stamp = self._read_state_stamp()
        finally:
            if tmp_path.exists():
                tmp_path.unlink(missing_ok=True)

    def list_rules(self) -> list[AutoDeleteRule]:
        """Return all persisted rules sorted by ``channel_id``."""
        with self._lock:
            self._sync_from_disk_unlocked()
            return [
                self._rules[cid] for cid in sorted(self._rules.keys())
            ]

    def get_rule(self, channel_id: int) -> AutoDeleteRule | None:
        """Return the rule for ``channel_id`` if present."""
        with self._lock:
            self._sync_from_disk_unlocked()
            return self._rules.get(channel_id)

    def set_rule(
        self,
        channel_id: int,
        max_age_seconds: int,
        *,
        updated_by: str | None = None,
        enabled: bool = True,
    ) -> AutoDeleteRule:
        """Create or update an auto-delete rule and persist atomically."""
        if channel_id <= 0:
            raise ValueError(f"Invalid channel_id: {channel_id}")
        if (
            max_age_seconds < MIN_AUTODELETE_SECONDS
            or max_age_seconds > MAX_AUTODELETE_SECONDS
        ):
            raise ValueError(
                f"max_age_seconds ({max_age_seconds}) must be between "
                f"{MIN_AUTODELETE_SECONDS} and {MAX_AUTODELETE_SECONDS}."
            )

        now_iso = datetime.now(timezone.utc).isoformat()
        with self._lock:
            self._sync_from_disk_unlocked()
            prev = self._rules.get(channel_id)
            rule = AutoDeleteRule(
                channel_id=channel_id,
                max_age_seconds=max_age_seconds,
                enabled=enabled,
                updated_at_utc=now_iso,
                updated_by=updated_by,
                last_sweep_at_utc=prev.last_sweep_at_utc if prev is not None else None,
                last_deleted_count=prev.last_deleted_count if prev is not None else 0,
                total_deleted_count=prev.total_deleted_count if prev is not None else 0,
                last_error=None,
            )
            self._rules[channel_id] = rule
            self._write_unlocked()
            return rule

    def remove_rule(self, channel_id: int) -> AutoDeleteRule | None:
        """Remove the rule for ``channel_id`` if present and persist atomically."""
        with self._lock:
            self._sync_from_disk_unlocked()
            removed = self._rules.pop(channel_id, None)
            if removed is not None:
                self._write_unlocked()
            return removed

    def record_sweep(
        self,
        channel_id: int,
        *,
        deleted_count: int,
        swept_at_utc: datetime | None = None,
        error: str | None = None,
    ) -> AutoDeleteRule | None:
        """Record sweep telemetry on an existing rule and persist atomically."""
        ts = _ensure_utc(swept_at_utc or datetime.now(timezone.utc)).isoformat()
        safe_deleted = max(0, int(deleted_count))
        clean_error = error.strip()[:500] if isinstance(error, str) and error.strip() else None
        with self._lock:
            self._sync_from_disk_unlocked()
            existing = self._rules.get(channel_id)
            if existing is None:
                return None
            updated = replace(
                existing,
                last_sweep_at_utc=ts,
                last_deleted_count=safe_deleted,
                total_deleted_count=existing.total_deleted_count + safe_deleted,
                last_error=clean_error,
            )
            self._rules[channel_id] = updated
            self._write_unlocked()
            return updated


class AutoDeleteManager:
    """Schedules and executes hybrid bulk/single message sweeps per channel."""

    def __init__(
        self,
        store: AutoDeleteStore,
        *,
        sweep_interval_seconds: int = AUTODELETE_SWEEP_INTERVAL_SECONDS,
        max_scan_per_sweep: int = DEFAULT_MAX_SCAN_PER_SWEEP,
        max_single_deletes_per_sweep: int = DEFAULT_MAX_SINGLE_DELETES_PER_SWEEP,
        single_delete_sleep_seconds: float = SINGLE_DELETE_SLEEP_SECONDS,
        secrets: Sequence[str] = (),
    ) -> None:
        if sweep_interval_seconds < MIN_SWEEP_INTERVAL_SECONDS:
            raise ValueError(
                f"sweep_interval_seconds ({sweep_interval_seconds}) must be >= "
                f"{MIN_SWEEP_INTERVAL_SECONDS}."
            )
        self.store = store
        self.sweep_interval_seconds = sweep_interval_seconds
        self.max_scan_per_sweep = max(1, int(max_scan_per_sweep))
        self.max_single_deletes_per_sweep = max(0, int(max_single_deletes_per_sweep))
        self.single_delete_sleep_seconds = max(0.0, float(single_delete_sleep_seconds))
        self.secrets = tuple(secrets)

        self._channel_locks: dict[int, asyncio.Lock] = {}
        self._stop_event: asyncio.Event | None = None
        self._task: asyncio.Task[None] | None = None

    def _lock_for(self, channel_id: int) -> asyncio.Lock:
        lock = self._channel_locks.get(channel_id)
        if lock is None:
            lock = asyncio.Lock()
            self._channel_locks[channel_id] = lock
        return lock

    def _safe_error(self, exc: BaseException) -> str:
        return redact_secrets(str(exc), self.secrets)[:400]

    @staticmethod
    def check_channel_permissions(channel: Any) -> list[str]:
        """Return list of required Discord permission names missing in ``channel``."""
        guild = getattr(channel, "guild", None)
        perms_for = getattr(channel, "permissions_for", None)
        me = getattr(guild, "me", None) if guild is not None else None
        if me is None or not callable(perms_for):
            return []
        perms = perms_for(me)
        if perms is None:
            return []
        missing: list[str] = []
        for perm_name in _REQUIRED_CHANNEL_PERMS:
            if not bool(getattr(perms, perm_name, False)):
                missing.append(perm_name)
        return missing

    async def _delete_single_message(self, message: Any) -> tuple[bool, str | None]:
        """Delete one message; returns ``(deleted, fatal_error)``."""
        try:
            await message.delete()
            return True, None
        except discord.NotFound:
            return False, None
        except discord.Forbidden as exc:
            return False, self._safe_error(exc)
        except discord.HTTPException as exc:
            return False, self._safe_error(exc)

    async def sweep_channel(
        self,
        channel: Any,
        rule: AutoDeleteRule,
        *,
        dry_run: bool = False,
        now_utc: datetime | None = None,
    ) -> AutoDeleteSweepResult:
        """Scan and delete non-pinned messages older than ``rule.max_age_seconds``."""
        now = _ensure_utc(now_utc or datetime.now(timezone.utc))
        lock = self._lock_for(rule.channel_id)
        async with lock:
            active_rule = await asyncio.to_thread(self.store.get_rule, rule.channel_id)
            if active_rule is None or not active_rule.enabled:
                return AutoDeleteSweepResult(
                    channel_id=rule.channel_id,
                    max_age_seconds=rule.max_age_seconds,
                    dry_run=dry_run,
                )

            missing_perms = self.check_channel_permissions(channel)
            if missing_perms:
                err_msg = f"Missing permissions: {', '.join(missing_perms)}"
                if not dry_run:
                    await asyncio.to_thread(
                        self.store.record_sweep,
                        active_rule.channel_id,
                        deleted_count=0,
                        swept_at_utc=now,
                        error=err_msg,
                    )
                return AutoDeleteSweepResult(
                    channel_id=active_rule.channel_id,
                    max_age_seconds=active_rule.max_age_seconds,
                    dry_run=dry_run,
                    error=err_msg,
                )

            cutoff = now - timedelta(seconds=active_rule.max_age_seconds)
            bulk_cutoff = now - DISCORD_BULK_DELETE_MAX_AGE

            scanned_count = 0
            skipped_pinned_count = 0
            bulk_msgs: list[Any] = []
            single_msgs: list[Any] = []

            try:
                async for msg in channel.history(
                    limit=self.max_scan_per_sweep,
                    before=cutoff,
                    oldest_first=False,
                ):
                    scanned_count += 1
                    if bool(getattr(msg, "pinned", False)):
                        skipped_pinned_count += 1
                        continue
                    created_at = getattr(msg, "created_at", None)
                    if not isinstance(created_at, datetime):
                        continue
                    created_utc = _ensure_utc(created_at)
                    if created_utc >= cutoff:
                        continue
                    if created_utc > bulk_cutoff:
                        bulk_msgs.append(msg)
                    else:
                        single_msgs.append(msg)
            except (discord.Forbidden, discord.NotFound, discord.HTTPException) as exc:
                err_msg = self._safe_error(exc)
                if not dry_run:
                    await asyncio.to_thread(
                        self.store.record_sweep,
                        active_rule.channel_id,
                        deleted_count=0,
                        swept_at_utc=now,
                        error=err_msg,
                    )
                return AutoDeleteSweepResult(
                    channel_id=active_rule.channel_id,
                    max_age_seconds=active_rule.max_age_seconds,
                    scanned_count=scanned_count,
                    skipped_pinned_count=skipped_pinned_count,
                    dry_run=dry_run,
                    error=err_msg,
                )

            eligible_count = len(bulk_msgs) + len(single_msgs)
            if dry_run:
                bulk_remainder = (
                    1
                    if len(bulk_msgs) % DISCORD_BULK_DELETE_BATCH_SIZE == 1
                    else 0
                )
                has_more = (
                    len(single_msgs) + bulk_remainder > self.max_single_deletes_per_sweep
                    or scanned_count >= self.max_scan_per_sweep
                )
                return AutoDeleteSweepResult(
                    channel_id=active_rule.channel_id,
                    max_age_seconds=active_rule.max_age_seconds,
                    scanned_count=scanned_count,
                    eligible_count=eligible_count,
                    deleted_count=0,
                    bulk_deleted_count=0,
                    single_deleted_count=0,
                    skipped_pinned_count=skipped_pinned_count,
                    has_more=has_more,
                    dry_run=True,
                )

            bulk_deleted = 0
            single_deleted = 0
            single_attempted = 0
            fallback_queue: list[Any] = []
            fatal_error: str | None = None

            # Phase 1: Bulk delete recent messages (< 14 days) in chunks of up to 100.
            for idx in range(0, len(bulk_msgs), DISCORD_BULK_DELETE_BATCH_SIZE):
                chunk = bulk_msgs[idx : idx + DISCORD_BULK_DELETE_BATCH_SIZE]
                if len(chunk) == 1:
                    fallback_queue.append(chunk[0])
                    continue
                if not callable(getattr(channel, "delete_messages", None)):
                    fallback_queue.extend(chunk)
                    continue
                try:
                    await channel.delete_messages(
                        chunk, reason="schwab-radar autodelete"
                    )
                    bulk_deleted += len(chunk)
                except discord.Forbidden as exc:
                    fatal_error = self._safe_error(exc)
                    break
                except discord.HTTPException as exc:
                    logger.warning(
                        "Bulk delete failed in channel %s (%d msgs); falling back to single delete: %s",
                        active_rule.channel_id,
                        len(chunk),
                        self._safe_error(exc),
                    )
                    fallback_queue.extend(chunk)

            # Phase 2: Rate-limited single deletes for >= 14d messages and bulk fallbacks.
            single_queue = [*fallback_queue, *single_msgs]
            if fatal_error is None and single_queue:
                budget = self.max_single_deletes_per_sweep
                to_delete = single_queue[:budget]
                for idx, msg in enumerate(to_delete):
                    single_attempted += 1
                    deleted, err = await self._delete_single_message(msg)
                    if err is not None:
                        fatal_error = err
                        break
                    if deleted:
                        single_deleted += 1
                        if (
                            self.single_delete_sleep_seconds > 0
                            and idx + 1 < len(to_delete)
                        ):
                            await asyncio.sleep(self.single_delete_sleep_seconds)

            total_deleted = bulk_deleted + single_deleted
            has_more = (
                len(single_queue) > single_attempted
                or scanned_count >= self.max_scan_per_sweep
            )
            await asyncio.to_thread(
                self.store.record_sweep,
                active_rule.channel_id,
                deleted_count=total_deleted,
                swept_at_utc=now,
                error=fatal_error,
            )
            return AutoDeleteSweepResult(
                channel_id=active_rule.channel_id,
                max_age_seconds=active_rule.max_age_seconds,
                scanned_count=scanned_count,
                eligible_count=eligible_count,
                deleted_count=total_deleted,
                bulk_deleted_count=bulk_deleted,
                single_deleted_count=single_deleted,
                skipped_pinned_count=skipped_pinned_count,
                has_more=has_more,
                dry_run=False,
                error=fatal_error,
            )

    async def _resolve_channel(self, client: Any, channel_id: int) -> Any:
        channel = client.get_channel(channel_id)
        if channel is not None:
            return channel
        return await client.fetch_channel(channel_id)

    async def sweep_all(
        self,
        client: Any,
        *,
        dry_run: bool = False,
        now_utc: datetime | None = None,
    ) -> list[AutoDeleteSweepResult]:
        """Run one sweep across all enabled rules in ``self.store``."""
        results: list[AutoDeleteSweepResult] = []
        all_rules = await asyncio.to_thread(self.store.list_rules)
        rules = [rule for rule in all_rules if rule.enabled]
        for rule in rules:
            latest_rule = await asyncio.to_thread(self.store.get_rule, rule.channel_id)
            if latest_rule is None or not latest_rule.enabled:
                continue
            rule = latest_rule
            try:
                channel = await self._resolve_channel(client, rule.channel_id)
            except (discord.NotFound, discord.Forbidden, discord.HTTPException) as exc:
                err_msg = self._safe_error(exc)
                logger.warning(
                    "Auto-delete could not access channel %s: %s",
                    rule.channel_id,
                    err_msg,
                )
                if not dry_run:
                    await asyncio.to_thread(
                        self.store.record_sweep,
                        rule.channel_id,
                        deleted_count=0,
                        swept_at_utc=now_utc,
                        error=err_msg,
                    )
                results.append(
                    AutoDeleteSweepResult(
                        channel_id=rule.channel_id,
                        max_age_seconds=rule.max_age_seconds,
                        dry_run=dry_run,
                        error=err_msg,
                    )
                )
                continue

            if not hasattr(channel, "history"):
                err_msg = "Channel does not support message history."
                if not dry_run:
                    await asyncio.to_thread(
                        self.store.record_sweep,
                        rule.channel_id,
                        deleted_count=0,
                        swept_at_utc=now_utc,
                        error=err_msg,
                    )
                results.append(
                    AutoDeleteSweepResult(
                        channel_id=rule.channel_id,
                        max_age_seconds=rule.max_age_seconds,
                        dry_run=dry_run,
                        error=err_msg,
                    )
                )
                continue

            try:
                res = await self.sweep_channel(
                    channel, rule, dry_run=dry_run, now_utc=now_utc
                )
                results.append(res)
                if res.deleted_count > 0 or res.error is not None:
                    logger.info(
                        "Auto-delete sweep channel=%s deleted=%d (bulk=%d, single=%d) "
                        "pinned_skipped=%d has_more=%s error=%s",
                        res.channel_id,
                        res.deleted_count,
                        res.bulk_deleted_count,
                        res.single_deleted_count,
                        res.skipped_pinned_count,
                        res.has_more,
                        res.error,
                    )
            except Exception as exc:
                err_msg = self._safe_error(exc)
                logger.exception(
                    "Unexpected error during auto-delete sweep for channel %s: %s",
                    rule.channel_id,
                    err_msg,
                )
                if not dry_run:
                    await asyncio.to_thread(
                        self.store.record_sweep,
                        rule.channel_id,
                        deleted_count=0,
                        swept_at_utc=now_utc,
                        error=err_msg,
                    )
                results.append(
                    AutoDeleteSweepResult(
                        channel_id=rule.channel_id,
                        max_age_seconds=rule.max_age_seconds,
                        dry_run=dry_run,
                        error=err_msg,
                    )
                )
        return results

    async def _run_loop(self, client: Any) -> None:
        stop_event = self._stop_event
        if stop_event is None:
            return
        try:
            if callable(getattr(client, "wait_until_ready", None)):
                await client.wait_until_ready()
            while not stop_event.is_set():
                await self.sweep_all(client)
                try:
                    await asyncio.wait_for(
                        stop_event.wait(),
                        timeout=float(self.sweep_interval_seconds),
                    )
                except asyncio.TimeoutError:
                    continue
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            logger.exception(
                "Auto-delete background loop stopped unexpectedly: %s",
                self._safe_error(exc),
            )

    def start(self, client: Any) -> None:
        """Start the periodic background sweep task (idempotent)."""
        if self._task is not None and not self._task.done():
            return
        self._stop_event = asyncio.Event()
        self._task = asyncio.create_task(
            self._run_loop(client),
            name="schwab-radar-autodelete",
        )
        logger.info(
            "Started auto-delete background sweeper (interval=%ds, store=%s).",
            self.sweep_interval_seconds,
            self.store.state_path,
        )

    async def stop(self) -> None:
        """Stop the background sweep task cleanly."""
        if self._stop_event is not None:
            self._stop_event.set()
        task = self._task
        self._task = None
        if task is not None:
            if not task.done():
                task.cancel()
            try:
                await task
            except asyncio.CancelledError:
                pass


__all__ = [
    "AUTODELETE_SWEEP_INTERVAL_SECONDS",
    "AutoDeleteManager",
    "AutoDeleteRule",
    "AutoDeleteStore",
    "AutoDeleteSweepResult",
    "DEFAULT_AUTODELETE_PATH",
    "DEFAULT_MAX_SCAN_PER_SWEEP",
    "DEFAULT_MAX_SINGLE_DELETES_PER_SWEEP",
    "DISCORD_BULK_DELETE_BATCH_SIZE",
    "DISCORD_BULK_DELETE_MAX_AGE",
    "DurationParseError",
    "MAX_AUTODELETE_SECONDS",
    "MIN_AUTODELETE_SECONDS",
    "MIN_SWEEP_INTERVAL_SECONDS",
    "SINGLE_DELETE_SLEEP_SECONDS",
    "parse_duration_seconds",
    "parse_iso_datetime",
]
