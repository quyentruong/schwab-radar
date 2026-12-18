"""Systemd service inspection and journal/file/audit log inspectors."""

from __future__ import annotations

import json
import re
import subprocess
from collections import deque
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Sequence

from radar.bot.config import (
    DEFAULT_LOG_LINES,
    DEFAULT_SERVICE_NAME,
    MAX_DISCORD_ATTACHMENT_PREVIEW_CHARS,
    MAX_DISCORD_INLINE_CHARS,
    MAX_LOG_LINES,
    SUPPORTED_LOG_FILTERS,
    format_duration_compact,
)
from radar.i18n import DEFAULT_LANGUAGE, t
from radar.telemetry import (
    DEFAULT_AUDIT_LOG_NAME,
    DEFAULT_LOG_DIR,
    DEFAULT_TEXT_LOG_NAME,
    redact_secrets,
)

_ERROR_LOG_RE = re.compile(
    r"\[(ERROR|WARNING|CRITICAL)\]|traceback|exception|failed|stale", re.IGNORECASE
)
_SIGNAL_LOG_RE = re.compile(
    r"\b(BUY|EXIT|SELL|SIGNAL|TRADE|BLOCKED|COOLDOWN)\b|regime|z-score|z=",
    re.IGNORECASE,
)

_TZ_ABBREV_OFFSETS_HOURS: dict[str, int] = {
    "UTC": 0,
    "GMT": 0,
    "EST": -5,
    "EDT": -4,
    "CST": -6,
    "CDT": -5,
    "MST": -7,
    "MDT": -6,
    "PST": -8,
    "PDT": -7,
}


@dataclass(frozen=True)
class ServiceStatusSnapshot:
    """Parsed systemd service status snapshot."""

    service_name: str
    systemd_mode: str
    active_state: str
    sub_state: str
    main_pid: int | None
    memory_bytes: int | None
    uptime_str: str
    exec_main_status: int | None
    n_restarts: int | None
    error_message: str | None = None

    @property
    def is_active(self) -> bool:
        return self.active_state == "active"


def _parse_systemd_timestamp(raw: str) -> datetime | None:
    clean = raw.strip()
    if not clean or clean.lower() in {"n/a", "[not set]"}:
        return None
    parts = clean.split()
    if len(parts) >= 3 and len(parts[0]) == 3 and parts[0].isalpha():
        clean = " ".join(parts[1:])

    for fmt in ("%Y-%m-%d %H:%M:%S %z", "%Y-%m-%d %H:%M:%S"):
        try:
            parsed = datetime.strptime(clean, fmt)
            return parsed.astimezone(timezone.utc)
        except ValueError:
            continue

    tokens = clean.rsplit(" ", 1)
    if len(tokens) == 2:
        dt_part, tz_abbrev = tokens[0], tokens[1].upper()
        try:
            naive = datetime.strptime(dt_part, "%Y-%m-%d %H:%M:%S")
        except ValueError:
            return None
        if tz_abbrev in _TZ_ABBREV_OFFSETS_HOURS:
            tz_obj = timezone(timedelta(hours=_TZ_ABBREV_OFFSETS_HOURS[tz_abbrev]))
            return naive.replace(tzinfo=tz_obj).astimezone(timezone.utc)
        return naive.astimezone(timezone.utc)
    return None


class SystemdServiceInspector:
    """Reads status and triggers restart for the scanner ``systemd`` unit."""

    def __init__(
        self,
        service_name: str = DEFAULT_SERVICE_NAME,
        systemd_mode: str = "user",
        secrets: Sequence[str] = (),
        runner: Any = subprocess.run,
    ) -> None:
        self.service_name = service_name
        self.systemd_mode = systemd_mode
        self.secrets = tuple(secrets)
        self._runner = runner

    def _base_systemctl_cmd(self) -> list[str]:
        cmd = ["systemctl"]
        if self.systemd_mode == "user":
            cmd.append("--user")
        return cmd

    def get_status(self, now_utc: datetime | None = None) -> ServiceStatusSnapshot:
        """Query ``systemctl show`` for runtime metrics of ``service_name``."""
        unit = f"{self.service_name}.service"
        cmd = self._base_systemctl_cmd() + [
            "show",
            unit,
            "--property=ActiveState,SubState,MainPID,MemoryCurrent,ActiveEnterTimestamp,ExecMainStatus,NRestarts",
        ]
        try:
            proc = self._runner(
                cmd, capture_output=True, text=True, timeout=10, check=False
            )
        except (OSError, subprocess.SubprocessError) as exc:
            return ServiceStatusSnapshot(
                service_name=self.service_name,
                systemd_mode=self.systemd_mode,
                active_state="unknown",
                sub_state="error",
                main_pid=None,
                memory_bytes=None,
                uptime_str="N/A",
                exec_main_status=None,
                n_restarts=None,
                error_message=redact_secrets(str(exc), self.secrets),
            )

        if proc.returncode != 0:
            err = redact_secrets(
                (proc.stderr or proc.stdout or "").strip(), self.secrets
            )
            return ServiceStatusSnapshot(
                service_name=self.service_name,
                systemd_mode=self.systemd_mode,
                active_state="unknown",
                sub_state="unavailable",
                main_pid=None,
                memory_bytes=None,
                uptime_str="N/A",
                exec_main_status=None,
                n_restarts=None,
                error_message=err or f"systemctl exited with code {proc.returncode}",
            )

        props: dict[str, str] = {}
        for line in proc.stdout.splitlines():
            key, sep, val = line.partition("=")
            if sep:
                props[key.strip()] = val.strip()

        active_state = props.get("ActiveState", "unknown")
        sub_state = props.get("SubState", "unknown")

        pid_raw = props.get("MainPID", "")
        main_pid = int(pid_raw) if pid_raw.isdigit() and int(pid_raw) > 0 else None

        mem_raw = props.get("MemoryCurrent", "")
        memory_bytes = (
            int(mem_raw)
            if mem_raw.isdigit() and int(mem_raw) < 18446744073709551615
            else None
        )

        exit_raw = props.get("ExecMainStatus", "")
        exec_main_status = int(exit_raw) if exit_raw.lstrip("-").isdigit() else None

        restarts_raw = props.get("NRestarts", "")
        n_restarts = int(restarts_raw) if restarts_raw.isdigit() else None

        enter_ts = _parse_systemd_timestamp(props.get("ActiveEnterTimestamp", ""))
        ref_utc = (now_utc or datetime.now(timezone.utc)).astimezone(timezone.utc)
        uptime_str = (
            format_duration_compact(ref_utc - enter_ts)
            if enter_ts is not None and active_state == "active"
            else "N/A"
        )

        return ServiceStatusSnapshot(
            service_name=self.service_name,
            systemd_mode=self.systemd_mode,
            active_state=active_state,
            sub_state=sub_state,
            main_pid=main_pid,
            memory_bytes=memory_bytes,
            uptime_str=uptime_str,
            exec_main_status=exec_main_status,
            n_restarts=n_restarts,
        )

    def restart_service(self, *, lang: str = DEFAULT_LANGUAGE) -> tuple[bool, str]:
        """Restart the scanner ``systemd`` unit and return ``(success, message)``."""
        unit = f"{self.service_name}.service"
        cmd = self._base_systemctl_cmd() + ["restart", unit]
        try:
            proc = self._runner(
                cmd, capture_output=True, text=True, timeout=25, check=False
            )
        except (OSError, subprocess.SubprocessError) as exc:
            return (
                False,
                t(
                    "bot.msg.restart_systemctl_error",
                    lang=lang,
                    error=redact_secrets(str(exc), self.secrets),
                ),
            )

        if proc.returncode == 0:
            return True, t(
                "bot.msg.restart_success",
                lang=lang,
                unit=unit,
                mode=self.systemd_mode,
            )

        detail = redact_secrets(
            (proc.stderr or proc.stdout or "").strip(), self.secrets
        )
        if self.systemd_mode == "system" and any(
            hint in detail.lower()
            for hint in ("interactive authentication", "access denied", "permission")
        ):
            detail = f"{detail}\n{t('bot.msg.restart_polkit_note', lang=lang)}"
        return (
            False,
            detail
            or t(
                "bot.msg.restart_failed_code",
                lang=lang,
                unit=unit,
                code=proc.returncode,
            ),
        )


@dataclass(frozen=True)
class AuditSummary:
    """Latest cycle / heartbeat summary parsed from JSONL audit logs."""

    last_event_utc: datetime | None
    last_event_type: str
    regime_label: str | None = None
    prob_crash: float | None = None
    evaluated_symbols: int = 0
    actionable_signals: int = 0
    error_count: int = 0
    regime: int | None = None


@dataclass(frozen=True)
class LogReadResult:
    """Sanitized log lines returned by ``LogInspector``."""

    source: str
    log_filter: str
    lines: tuple[str, ...]
    error_message: str | None = None

    @property
    def text(self) -> str:
        return "\n".join(self.lines)


class LogInspector:
    """Reads and redacts ``journalctl`` logs, text logs, and JSONL audit summaries."""

    def __init__(
        self,
        service_name: str = DEFAULT_SERVICE_NAME,
        systemd_mode: str = "user",
        log_dir: str | Path = DEFAULT_LOG_DIR,
        secrets: Sequence[str] = (),
        runner: Any = subprocess.run,
    ) -> None:
        self.service_name = service_name
        self.systemd_mode = systemd_mode
        self.log_dir = Path(log_dir)
        self.secrets = tuple(secrets)
        self._runner = runner

    @staticmethod
    def filter_lines(raw_lines: Sequence[str], log_filter: str) -> list[str]:
        """Filter log lines by ``all``, ``error``, or ``signal``."""
        clean_filter = log_filter.strip().lower()
        if clean_filter == "all":
            return list(raw_lines)
        if clean_filter == "error":
            return [line for line in raw_lines if _ERROR_LOG_RE.search(line)]
        if clean_filter == "signal":
            return [line for line in raw_lines if _SIGNAL_LOG_RE.search(line)]
        raise ValueError(
            f"Unsupported log filter '{log_filter}'. Expected {SUPPORTED_LOG_FILTERS}."
        )

    def read_journal_logs(
        self, lines: int = DEFAULT_LOG_LINES, log_filter: str = "all"
    ) -> LogReadResult:
        """Read last ``lines`` from ``journalctl`` for ``service_name``."""
        clamped = max(1, min(int(lines), MAX_LOG_LINES))
        fetch_n = clamped if log_filter == "all" else min(1000, clamped * 10)
        cmd = ["journalctl"]
        if self.systemd_mode == "user":
            cmd.append("--user")
        cmd.extend(
            [
                "-u",
                f"{self.service_name}.service",
                "-n",
                str(fetch_n),
                "--no-pager",
                "-o",
                "short-iso",
            ]
        )

        try:
            proc = self._runner(
                cmd, capture_output=True, text=True, timeout=10, check=False
            )
        except (OSError, subprocess.SubprocessError) as exc:
            return LogReadResult(
                source="journal",
                log_filter=log_filter,
                lines=(),
                error_message=redact_secrets(str(exc), self.secrets),
            )

        if proc.returncode != 0:
            err = redact_secrets(
                (proc.stderr or proc.stdout or "").strip(), self.secrets
            )
            return LogReadResult(
                source="journal",
                log_filter=log_filter,
                lines=(),
                error_message=err or f"journalctl exited with code {proc.returncode}",
            )

        raw_lines = [
            redact_secrets(line, self.secrets)
            for line in proc.stdout.splitlines()
            if line.strip()
        ]
        filtered = self.filter_lines(raw_lines, log_filter)[-clamped:]
        return LogReadResult(
            source="journal", log_filter=log_filter, lines=tuple(filtered)
        )

    def read_file_logs(
        self,
        lines: int = DEFAULT_LOG_LINES,
        log_filter: str = "all",
        *,
        lang: str = DEFAULT_LANGUAGE,
    ) -> LogReadResult:
        """Read tail lines from ``logs/signal_scanner.log``."""
        clamped = max(1, min(int(lines), MAX_LOG_LINES))
        fetch_n = clamped if log_filter == "all" else min(2000, clamped * 20)
        log_path = self.log_dir / DEFAULT_TEXT_LOG_NAME
        if not log_path.exists():
            return LogReadResult(
                source="file",
                log_filter=log_filter,
                lines=(),
                error_message=t("bot.msg.logs_file_missing", lang=lang, path=log_path),
            )

        try:
            with log_path.open("r", encoding="utf-8", errors="replace") as fh:
                tail = deque(
                    (line.rstrip("\r\n") for line in fh if line.strip()), maxlen=fetch_n
                )
        except OSError as exc:
            return LogReadResult(
                source="file",
                log_filter=log_filter,
                lines=(),
                error_message=redact_secrets(str(exc), self.secrets),
            )

        raw_lines = [redact_secrets(line, self.secrets) for line in tail]
        filtered = self.filter_lines(raw_lines, log_filter)[-clamped:]
        return LogReadResult(
            source="file", log_filter=log_filter, lines=tuple(filtered)
        )

    def read_last_audit_summary(self) -> AuditSummary | None:
        """Parse the most recent evaluation cycle or heartbeat from ``logs/scanner_evaluations*.jsonl``."""
        if not self.log_dir.exists():
            return None

        audit_stem = Path(DEFAULT_AUDIT_LOG_NAME).stem
        audit_suffix = Path(DEFAULT_AUDIT_LOG_NAME).suffix
        candidates: list[Path] = []
        base_file = self.log_dir / DEFAULT_AUDIT_LOG_NAME
        if base_file.exists():
            candidates.append(base_file)
        rotated = sorted(
            self.log_dir.glob(f"{audit_stem}_[0-9][0-9][0-9][0-9]-[0-9][0-9]{audit_suffix}")
        )
        if rotated:
            candidates.append(rotated[-1])
        if not candidates:
            return None

        latest_file = max(candidates, key=lambda p: p.stat().st_mtime)
        try:
            with latest_file.open("r", encoding="utf-8", errors="replace") as fh:
                raw_lines = deque(fh, maxlen=200)
        except OSError:
            return None

        records: list[dict[str, Any]] = []
        for raw_line in raw_lines:
            clean = raw_line.strip()
            if not clean:
                continue
            try:
                parsed = json.loads(clean)
            except ValueError:
                continue
            if isinstance(parsed, dict):
                records.append(parsed)
        if not records:
            return None

        last = records[-1]
        event_type = str(last.get("event_type") or "unknown")
        ts_raw = last.get("scanned_at_utc") or last.get("checked_at_utc")
        last_dt: datetime | None = None
        if isinstance(ts_raw, str):
            try:
                last_dt = datetime.fromisoformat(
                    ts_raw.replace("Z", "+00:00")
                ).astimezone(timezone.utc)
            except ValueError:
                last_dt = None

        if event_type == "heartbeat":
            return AuditSummary(
                last_event_utc=last_dt,
                last_event_type="heartbeat",
                error_count=0 if last.get("healthy", True) else 1,
            )

        cycle_id = last.get("cycle_id")
        cycle_rows = [
            row
            for row in records
            if cycle_id is not None and row.get("cycle_id") == cycle_id
        ]
        if not cycle_rows:
            cycle_rows = [last]

        actionable = sum(
            1
            for row in cycle_rows
            if row.get("decision")
            in {"BUY_SENT", "BUY_DRY_RUN", "EXIT_SENT", "EXIT_DRY_RUN"}
        )
        errors = sum(
            1
            for row in cycle_rows
            if row.get("decision")
            in {"EVAL_ERROR", "DELIVERY_FAILED", "MISSING_DATA", "STALE_DATA"}
        )
        prob_crash_raw = last.get("prob_crash")
        prob_crash = (
            float(prob_crash_raw) if isinstance(prob_crash_raw, (int, float)) else None
        )
        regime_raw = last.get("regime")
        regime_id = (
            int(regime_raw)
            if isinstance(regime_raw, int) and not isinstance(regime_raw, bool)
            else None
        )
        return AuditSummary(
            last_event_utc=last_dt,
            last_event_type="scan",
            regime_label=last.get("regime_label"),
            prob_crash=prob_crash,
            evaluated_symbols=len(cycle_rows),
            actionable_signals=actionable,
            error_count=errors,
            regime=regime_id,
        )

    def format_discord_payload(
        self,
        result: LogReadResult,
        *,
        lang: str = DEFAULT_LANGUAGE,
    ) -> tuple[str, bytes | None, str | None]:
        """Format log lines for Discord inline display or attach ``.txt`` when exceeding limit."""
        if result.error_message:
            return (
                t(
                    "bot.msg.logs_read_error",
                    lang=lang,
                    source=result.source,
                    error=result.error_message[:1500],
                ),
                None,
                None,
            )
        if not result.lines:
            return (
                t(
                    "bot.msg.logs_empty",
                    lang=lang,
                    log_filter=result.log_filter,
                    source=result.source,
                ),
                None,
                None,
            )

        text = result.text
        if len(text) <= MAX_DISCORD_INLINE_CHARS:
            return f"```text\n{text}\n```", None, None

        preview = text[-MAX_DISCORD_ATTACHMENT_PREVIEW_CHARS:]
        filename = f"{self.service_name}-logs-{result.log_filter}.txt"
        return (
            t(
                "bot.msg.logs_attached",
                lang=lang,
                length=len(text),
                filename=filename,
            )
            + f"```text\n{preview}\n```",
            text.encode("utf-8"),
            filename,
        )
