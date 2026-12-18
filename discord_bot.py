"""Discord Gateway Bot (2-way Slash Commands) for ``schwab-radar``.

Runs as an independent ``systemd`` service (``schwab-radar-bot.service``)
alongside ``schwab-radar.service`` so users can inspect status, journald/file
logs, causal HMM/Kalman radar snapshots, charts, backtests, Alpaca Paper
portfolio state, and alert cooldowns even while the scanner is sleeping.

Safety & Causality Guarantees:
    * Fail-closed user authorization via ``DISCORD_ALLOWED_USER_IDS``.
    * All log/CLI/error text is passed through ``redact_secrets`` before
      sending to Discord.
    * 100% read-only for trading: never places, modifies, or cancels orders;
      ``/scan-now`` always forces ``--run-once --dry-run``.
    * Reuses ``HMMRegimeFilter``, ``KalmanSignalGenerator``, ``filter_closed_bars``,
      and ``MarketDataStore`` for strict train/serve parity.
"""

from __future__ import annotations

import argparse
import asyncio
from collections import deque
import io
import json
import logging
import math
import os
import re
import signal
import subprocess
import sys
import tempfile
import threading
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Sequence

import discord
from discord import app_commands
from dotenv import dotenv_values, load_dotenv
import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as mdates  # noqa: E402
import matplotlib.patches as mpatches  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

from backtest_engine import (  # noqa: E402
    ABComparisonResult,
    BacktestConfig,
    KalmanSignalGenerator,
    REGIME_COLORS,
    REGIME_LABELS,
    _count_blocked_buys,
    _shade_hmm_regimes,
    plot_backtest_results,
    run_ab_comparison,
)
from data_loader import (  # noqa: E402
    ConfigurationError,
    DEFAULT_DATA_DIR,
    MarketDataStore,
    SUPPORTED_TIMEFRAMES,
    TIMEZONE_ET,
    load_alpaca_config_from_env,
    load_default_watchlist,
    normalize_symbols,
)
from paper_trader import (  # noqa: E402
    AlpacaPaperTrader,
    PaperAccountSnapshot,
    PaperTradingConfig,
)
from scanner_logging import (  # noqa: E402
    DEFAULT_AUDIT_LOG_NAME,
    DEFAULT_LOG_DIR,
    DEFAULT_TEXT_LOG_NAME,
    RedactingFormatter,
    SecretRedactingFilter,
    redact_secrets,
)
from signal_scanner import (  # noqa: E402
    AlertCooldownManager,
    DEFAULT_COOLDOWN_PATH,
    DISCORD_COLOR_ALERT_RED,
    DISCORD_COLOR_CALM,
    DISCORD_COLOR_HEARTBEAT_OK,
    DISCORD_COLOR_NOISY,
    RegimeSnapshot,
    SUPPORTED_SCANNER_TIMEFRAMES,
    _collect_env_secrets,
    evaluate_causal_regime,
    filter_closed_bars,
)

logger = logging.getLogger(__name__)
_MATPLOTLIB_LOCK = threading.Lock()

DEFAULT_SERVICE_NAME = "schwab-radar"
SUPPORTED_SYSTEMD_MODES: tuple[str, ...] = ("user", "system")
SUPPORTED_LOG_FILTERS: tuple[str, ...] = ("all", "error", "signal")
SUPPORTED_LOG_SOURCES: tuple[str, ...] = ("journal", "file")
MAX_DISCORD_INLINE_CHARS = 1750
MAX_DISCORD_ATTACHMENT_PREVIEW_CHARS = 1500
MAX_LOG_LINES = 100
DEFAULT_LOG_LINES = 30
MAX_CHART_BARS = 160

_ERROR_LOG_RE = re.compile(r"\[(ERROR|WARNING|CRITICAL)\]|traceback|exception|failed|stale", re.IGNORECASE)
_SIGNAL_LOG_RE = re.compile(
    r"\b(BUY|EXIT|SELL|SIGNAL|TRADE|BLOCKED|COOLDOWN)\b|regime|z-score|z=",
    re.IGNORECASE,
)


# ---------------------------------------------------------------------------
# Configuration, Authorization & Formatting Helpers
# ---------------------------------------------------------------------------


def _parse_int_set(raw: str | None, var_name: str) -> frozenset[int]:
    """Parse a comma/space-separated list of positive integer Discord IDs."""
    if raw is None or not raw.strip():
        return frozenset()
    tokens = [tok.strip() for tok in re.split(r"[,\s]+", raw.strip()) if tok.strip()]
    ids: set[int] = set()
    for tok in tokens:
        if not tok.isdigit() or int(tok) <= 0:
            raise ConfigurationError(f"Invalid Discord ID '{tok}' in {var_name}.")
        ids.add(int(tok))
    return frozenset(ids)


def _parse_optional_int(raw: str | None, var_name: str) -> int | None:
    if raw is None or not raw.strip():
        return None
    val = raw.strip()
    if not val.isdigit() or int(val) <= 0:
        raise ConfigurationError(f"Invalid Discord ID '{val}' in {var_name}.")
    return int(val)


def _normalize_ephemeral_mode(raw: str | None) -> str:
    clean = (raw or "auto").strip().lower()
    if clean in {"auto", "true", "false"}:
        return clean
    if clean in {"1", "yes", "on"}:
        return "true"
    if clean in {"0", "no", "off"}:
        return "false"
    raise ConfigurationError(
        f"Invalid DISCORD_BOT_EPHEMERAL '{raw}'. Expected 'auto', 'true', or 'false'."
    )


def format_duration_compact(delta: timedelta) -> str:
    """Format a non-negative duration as ``Xd Xh Xm`` or ``Xh Xm``."""
    total_seconds = max(0, int(delta.total_seconds()))
    days, rem = divmod(total_seconds, 86400)
    hours, rem = divmod(rem, 3600)
    minutes, secs = divmod(rem, 60)
    if days > 0:
        return f"{days}d {hours:02d}h {minutes:02d}m"
    if hours > 0:
        return f"{hours}h {minutes:02d}m"
    if minutes > 0:
        return f"{minutes}m {secs:02d}s"
    return f"{secs}s"


def format_bytes_human(num_bytes: int | None) -> str:
    """Format byte count into human-readable MB/GB string."""
    if num_bytes is None or num_bytes < 0:
        return "N/A"
    if num_bytes >= 1024**3:
        return f"{num_bytes / (1024**3):.2f} GB"
    return f"{num_bytes / (1024**2):.1f} MB"


def _regime_color(regime: int) -> int:
    if regime == 0:
        return DISCORD_COLOR_CALM
    if regime == 1:
        return DISCORD_COLOR_NOISY
    return DISCORD_COLOR_ALERT_RED


@dataclass(frozen=True)
class BotConfig:
    """Configuration for the Discord Gateway Bot."""

    bot_token: str
    allowed_user_ids: frozenset[int]
    guild_id: int | None = None
    allowed_channel_ids: frozenset[int] = frozenset()
    ephemeral_mode: str = "auto"  # "auto" | "true" | "false"
    service_name: str = DEFAULT_SERVICE_NAME
    systemd_mode: str = "user"  # "user" | "system"
    timeframe: str = "1h"
    regime_symbol: str = "SPY"
    watchlist: tuple[str, ...] = field(default_factory=load_default_watchlist)
    data_dir: Path = DEFAULT_DATA_DIR
    file_format: str = "parquet"
    log_dir: Path = DEFAULT_LOG_DIR
    cooldown_path: Path = DEFAULT_COOLDOWN_PATH
    cooldown_hours: float = 4.0
    hmm_n_states: int = 3
    hmm_vol_window: int = 20
    hmm_min_train_bars: int = 252
    hmm_retrain_interval: int = 21
    hmm_window_type: str = "expanding"
    hmm_rolling_window: int = 504
    hmm_random_state: int = 42
    kalman_process_var: float = 1e-4
    kalman_measurement_var: float = 1e-3
    kalman_zscore_window: int = 20
    entry_zscore: float = -1.5
    exit_zscore: float = 1.0

    def __post_init__(self) -> None:
        if self.systemd_mode not in SUPPORTED_SYSTEMD_MODES:
            raise ValueError(
                f"Unsupported systemd_mode '{self.systemd_mode}'. "
                f"Expected one of {SUPPORTED_SYSTEMD_MODES}."
            )
        if self.timeframe not in SUPPORTED_TIMEFRAMES:
            raise ValueError(
                f"Unsupported timeframe '{self.timeframe}'. "
                f"Expected one of {SUPPORTED_TIMEFRAMES}."
            )

    def resolve_ephemeral(self, *, is_ops: bool) -> bool:
        """Resolve whether a slash command response should be ephemeral."""
        if self.ephemeral_mode == "true":
            return True
        if self.ephemeral_mode == "false":
            return False
        return is_ops


def load_bot_config_from_env(
    env_path: str | Path | None = None,
    *,
    service_name: str = DEFAULT_SERVICE_NAME,
    systemd_mode: str = "user",
    timeframe: str = "1h",
    data_dir: str | Path = DEFAULT_DATA_DIR,
    log_dir: str | Path = DEFAULT_LOG_DIR,
) -> BotConfig:
    """Load and validate Discord Gateway Bot configuration from environment / ``.env``."""
    if env_path is not None:
        env_values = {k: (v or "") for k, v in dotenv_values(dotenv_path=env_path).items()}

        def get_val(name: str) -> str | None:
            env_val = os.getenv(name)
            return env_val if env_val is not None else env_values.get(name)
    else:
        load_dotenv()

        def get_val(name: str) -> str | None:
            return os.getenv(name)

    bot_token = (get_val("DISCORD_BOT_TOKEN") or "").strip()
    if not bot_token or bot_token in {"your_bot_token_here", "your_discord_bot_token_here"}:
        raise ConfigurationError(
            "Missing or placeholder DISCORD_BOT_TOKEN. Set it in .env before starting discord_bot.py."
        )

    allowed_users = _parse_int_set(get_val("DISCORD_ALLOWED_USER_IDS"), "DISCORD_ALLOWED_USER_IDS")
    if not allowed_users:
        raise ConfigurationError(
            "DISCORD_ALLOWED_USER_IDS is required (fail-closed) and must contain at least one Discord User ID."
        )

    guild_id = _parse_optional_int(get_val("DISCORD_GUILD_ID"), "DISCORD_GUILD_ID")
    allowed_channels = _parse_int_set(
        get_val("DISCORD_ALLOWED_CHANNEL_IDS"),
        "DISCORD_ALLOWED_CHANNEL_IDS",
    )
    ephemeral_mode = _normalize_ephemeral_mode(get_val("DISCORD_BOT_EPHEMERAL"))
    resolved_data_dir = Path(data_dir)
    resolved_log_dir = Path(log_dir)

    return BotConfig(
        bot_token=bot_token,
        allowed_user_ids=allowed_users,
        guild_id=guild_id,
        allowed_channel_ids=allowed_channels,
        ephemeral_mode=ephemeral_mode,
        service_name=service_name.strip() or DEFAULT_SERVICE_NAME,
        systemd_mode=systemd_mode,
        timeframe=timeframe,
        watchlist=load_default_watchlist(env_path=env_path),
        data_dir=resolved_data_dir,
        log_dir=resolved_log_dir,
        cooldown_path=resolved_data_dir / "alert_cooldowns.json",
    )


class AuthorizationGuard:
    """Fail-closed Discord user and optional channel authorization guard."""

    def __init__(
        self,
        allowed_user_ids: frozenset[int],
        allowed_channel_ids: frozenset[int] = frozenset(),
    ) -> None:
        self.allowed_user_ids = allowed_user_ids
        self.allowed_channel_ids = allowed_channel_ids

    def is_authorized(self, user_id: int | None, channel_id: int | None) -> bool:
        """Return True iff ``user_id`` is allowlisted and channel matches (if restricted)."""
        if user_id is None or user_id not in self.allowed_user_ids:
            return False
        if self.allowed_channel_ids and (channel_id is None or channel_id not in self.allowed_channel_ids):
            return False
        return True

    def denial_reason(self, user_id: int | None, channel_id: int | None) -> str:
        if user_id is None or user_id not in self.allowed_user_ids:
            return "Bạn không nằm trong danh sách `DISCORD_ALLOWED_USER_IDS` được phép điều khiển bot."
        return "Lệnh này chỉ được phép chạy trong các kênh thuộc `DISCORD_ALLOWED_CHANNEL_IDS`."


# ---------------------------------------------------------------------------
# Systemd & Log Inspection Services
# ---------------------------------------------------------------------------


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


def _parse_systemd_timestamp(raw: str) -> datetime | None:
    clean = raw.strip()
    if not clean or clean.lower() in {"n/a", "[not set]"}:
        return None
    # Typical format: "Thu 2026-12-17 09:20:01 PST" or "2026-12-17 17:20:01 UTC"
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
            proc = self._runner(cmd, capture_output=True, text=True, timeout=10, check=False)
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
            err = redact_secrets((proc.stderr or proc.stdout or "").strip(), self.secrets)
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

    def restart_service(self) -> tuple[bool, str]:
        """Restart the scanner ``systemd`` unit and return ``(success, message)``."""
        unit = f"{self.service_name}.service"
        cmd = self._base_systemctl_cmd() + ["restart", unit]
        try:
            proc = self._runner(cmd, capture_output=True, text=True, timeout=25, check=False)
        except (OSError, subprocess.SubprocessError) as exc:
            return False, f"Không thể thực thi systemctl: {redact_secrets(str(exc), self.secrets)}"

        if proc.returncode == 0:
            return True, f"Đã restart `{unit}` ({self.systemd_mode} mode) thành công."

        detail = redact_secrets((proc.stderr or proc.stdout or "").strip(), self.secrets)
        if self.systemd_mode == "system" and any(
            hint in detail.lower() for hint in ("interactive authentication", "access denied", "permission")
        ):
            detail = (
                f"{detail}\n(Lưu ý: service chạy ở `--system` mode dưới user thường sẽ cần "
                "rule polkit/sudoers nếu muốn restart từ bot.)"
            )
        return False, detail or f"`systemctl restart {unit}` trả về mã lỗi {proc.returncode}."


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
        raise ValueError(f"Unsupported log filter '{log_filter}'. Expected {SUPPORTED_LOG_FILTERS}.")

    def read_journal_logs(self, lines: int = DEFAULT_LOG_LINES, log_filter: str = "all") -> LogReadResult:
        """Read last ``lines`` from ``journalctl`` for ``service_name``."""
        clamped = max(1, min(int(lines), MAX_LOG_LINES))
        fetch_n = clamped if log_filter == "all" else min(1000, clamped * 10)
        cmd = ["journalctl"]
        if self.systemd_mode == "user":
            cmd.append("--user")
        cmd.extend(["-u", f"{self.service_name}.service", "-n", str(fetch_n), "--no-pager", "-o", "short-iso"])

        try:
            proc = self._runner(cmd, capture_output=True, text=True, timeout=10, check=False)
        except (OSError, subprocess.SubprocessError) as exc:
            return LogReadResult(
                source="journal",
                log_filter=log_filter,
                lines=(),
                error_message=redact_secrets(str(exc), self.secrets),
            )

        if proc.returncode != 0:
            err = redact_secrets((proc.stderr or proc.stdout or "").strip(), self.secrets)
            return LogReadResult(
                source="journal",
                log_filter=log_filter,
                lines=(),
                error_message=err or f"journalctl exited with code {proc.returncode}",
            )

        raw_lines = [redact_secrets(line, self.secrets) for line in proc.stdout.splitlines() if line.strip()]
        filtered = self.filter_lines(raw_lines, log_filter)[-clamped:]
        return LogReadResult(source="journal", log_filter=log_filter, lines=tuple(filtered))

    def read_file_logs(self, lines: int = DEFAULT_LOG_LINES, log_filter: str = "all") -> LogReadResult:
        """Read tail lines from ``logs/signal_scanner.log``."""
        clamped = max(1, min(int(lines), MAX_LOG_LINES))
        fetch_n = clamped if log_filter == "all" else min(2000, clamped * 20)
        log_path = self.log_dir / DEFAULT_TEXT_LOG_NAME
        if not log_path.exists():
            return LogReadResult(
                source="file",
                log_filter=log_filter,
                lines=(),
                error_message=f"Không tìm thấy file log `{log_path}`.",
            )

        try:
            with log_path.open("r", encoding="utf-8", errors="replace") as fh:
                tail = deque((line.rstrip("\r\n") for line in fh if line.strip()), maxlen=fetch_n)
        except OSError as exc:
            return LogReadResult(
                source="file",
                log_filter=log_filter,
                lines=(),
                error_message=redact_secrets(str(exc), self.secrets),
            )

        raw_lines = [redact_secrets(line, self.secrets) for line in tail]
        filtered = self.filter_lines(raw_lines, log_filter)[-clamped:]
        return LogReadResult(source="file", log_filter=log_filter, lines=tuple(filtered))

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
        rotated = sorted(self.log_dir.glob(f"{audit_stem}_[0-9][0-9][0-9][0-9]-[0-9][0-9]{audit_suffix}"))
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
                last_dt = datetime.fromisoformat(ts_raw.replace("Z", "+00:00")).astimezone(timezone.utc)
            except ValueError:
                last_dt = None

        if event_type == "heartbeat":
            return AuditSummary(
                last_event_utc=last_dt,
                last_event_type="heartbeat",
                error_count=0 if last.get("healthy", True) else 1,
            )

        cycle_id = last.get("cycle_id")
        cycle_rows = [row for row in records if cycle_id is not None and row.get("cycle_id") == cycle_id]
        if not cycle_rows:
            cycle_rows = [last]

        actionable = sum(
            1
            for row in cycle_rows
            if row.get("decision") in {"BUY_SENT", "BUY_DRY_RUN", "EXIT_SENT", "EXIT_DRY_RUN"}
        )
        errors = sum(
            1
            for row in cycle_rows
            if row.get("decision") in {"EVAL_ERROR", "DELIVERY_FAILED", "MISSING_DATA", "STALE_DATA"}
        )
        prob_crash_raw = last.get("prob_crash")
        prob_crash = float(prob_crash_raw) if isinstance(prob_crash_raw, (int, float)) else None
        return AuditSummary(
            last_event_utc=last_dt,
            last_event_type="scan",
            regime_label=last.get("regime_label"),
            prob_crash=prob_crash,
            evaluated_symbols=len(cycle_rows),
            actionable_signals=actionable,
            error_count=errors,
        )

    def format_discord_payload(self, result: LogReadResult) -> tuple[str, bytes | None, str | None]:
        """Format log lines for Discord inline display or attach ``.txt`` when exceeding limit."""
        if result.error_message:
            return f"⚠️ Không thể đọc log (`{result.source}`): `{result.error_message[:1500]}`", None, None
        if not result.lines:
            return f"ℹ️ Không có dòng log nào khớp bộ lọc `{result.log_filter}` (`{result.source}`).", None, None

        text = result.text
        if len(text) <= MAX_DISCORD_INLINE_CHARS:
            return f"```text\n{text}\n```", None, None

        preview = text[-MAX_DISCORD_ATTACHMENT_PREVIEW_CHARS:]
        filename = f"{self.service_name}-logs-{result.log_filter}.txt"
        return (
            f"Log dài `{len(text)}` ký tự nên đã đính kèm file `{filename}` (preview phần cuối):\n"
            f"```text\n{preview}\n```",
            text.encode("utf-8"),
            filename,
        )


# ---------------------------------------------------------------------------
# Quant Radar, Charting & Cached Backtest Service
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class RadarSymbolRow:
    """Single symbol row in the causal ``/radar`` ranking."""

    symbol: str
    status: str  # "OK" | "MISSING" | "INSUFFICIENT" | "NON_FINITE"
    close_price: float | None = None
    kalman_trend: float | None = None
    kalman_zscore: float | None = None
    deviation_pct: float | None = None
    bar_timestamp: pd.Timestamp | None = None


@dataclass(frozen=True)
class RadarSnapshot:
    """Causal Tier 1 regime + ranked Tier 2 watchlist snapshot."""

    timeframe: str
    generated_at_utc: datetime
    regime: RegimeSnapshot
    rows: tuple[RadarSymbolRow, ...]
    entry_zscore: float
    exit_zscore: float


@dataclass(frozen=True)
class ChartRenderResult:
    """In-memory PNG chart and latest indicator metrics for ``/chart``."""

    symbol: str
    timeframe: str
    png_bytes: bytes
    last_bar_utc: pd.Timestamp
    close_price: float
    kalman_trend: float
    kalman_zscore: float
    regime: RegimeSnapshot


@dataclass(frozen=True)
class BacktestCommandResult:
    """Summary metrics and equity/signal PNG bytes for ``/backtest``."""

    ab_result: ABComparisonResult
    png_bytes: bytes
    blocked_buys: int


class QuantRadarService:
    """Read-only causal quant inference and visualization over cached OHLCV data."""

    def __init__(self, config: BotConfig) -> None:
        self.config = config
        self.store = MarketDataStore(data_dir=config.data_dir, file_format=config.file_format)

    def _load_closed_series(self, symbol: str, timeframe: str, now_utc: datetime) -> pd.DataFrame | None:
        df = self.store.load(symbol, timeframe)
        if df is None or df.empty:
            return None
        if timeframe in SUPPORTED_SCANNER_TIMEFRAMES:
            return filter_closed_bars(df, timeframe, now_utc=now_utc)
        return df

    def _evaluate_regime_with_series(self, spy_df: pd.DataFrame) -> tuple[RegimeSnapshot, pd.DataFrame]:
        return evaluate_causal_regime(
            spy_df,
            regime_symbol=self.config.regime_symbol,
            n_states=self.config.hmm_n_states,
            vol_window=self.config.hmm_vol_window,
            min_train_bars=self.config.hmm_min_train_bars,
            retrain_interval=self.config.hmm_retrain_interval,
            window_type=self.config.hmm_window_type,
            rolling_window=self.config.hmm_rolling_window,
            random_state=self.config.hmm_random_state,
        )

    def build_radar_snapshot(
        self,
        timeframe: str | None = None,
        now_utc: datetime | None = None,
    ) -> RadarSnapshot:
        """Compute SPY causal regime and rank cached watchlist symbols by Kalman Z-score."""
        tf = (timeframe or self.config.timeframe).strip().lower()
        if tf not in SUPPORTED_TIMEFRAMES:
            raise ValueError(f"Unsupported timeframe '{tf}'. Expected {SUPPORTED_TIMEFRAMES}.")

        ref_utc = (now_utc or datetime.now(timezone.utc)).astimezone(timezone.utc)
        spy_df = self._load_closed_series(self.config.regime_symbol, tf, ref_utc)
        if spy_df is None or spy_df.empty:
            raise FileNotFoundError(
                f"Không tìm thấy dữ liệu cache cho `{self.config.regime_symbol}` ({tf}) trong `{self.config.data_dir}`."
            )

        regime, _ = self._evaluate_regime_with_series(spy_df)
        kalman_gen = KalmanSignalGenerator(
            process_var=self.config.kalman_process_var,
            measurement_var=self.config.kalman_measurement_var,
            zscore_window=self.config.kalman_zscore_window,
        )
        min_bars = max(10, self.config.kalman_zscore_window)

        ok_rows: list[RadarSymbolRow] = []
        issue_rows: list[RadarSymbolRow] = []
        for sym in self.config.watchlist:
            sym_df = self._load_closed_series(sym, tf, ref_utc)
            if sym_df is None or sym_df.empty:
                issue_rows.append(RadarSymbolRow(symbol=sym, status="MISSING"))
                continue
            if len(sym_df) < min_bars:
                issue_rows.append(RadarSymbolRow(symbol=sym, status="INSUFFICIENT"))
                continue

            try:
                k_out = kalman_gen.transform_causal(sym_df["close"])
            except (ValueError, KeyError):
                issue_rows.append(RadarSymbolRow(symbol=sym, status="NON_FINITE"))
                continue

            last = k_out.iloc[-1]
            zscore = float(last["kalman_zscore"])
            trend = float(last["kalman_trend"])
            close_px = float(sym_df["close"].iloc[-1])
            if not (math.isfinite(zscore) and math.isfinite(trend) and trend > 0 and math.isfinite(close_px)):
                issue_rows.append(RadarSymbolRow(symbol=sym, status="NON_FINITE"))
                continue

            ok_rows.append(
                RadarSymbolRow(
                    symbol=sym,
                    status="OK",
                    close_price=close_px,
                    kalman_trend=trend,
                    kalman_zscore=zscore,
                    deviation_pct=(close_px / trend - 1.0) * 100.0,
                    bar_timestamp=sym_df.index[-1],
                )
            )

        ok_rows.sort(key=lambda row: row.kalman_zscore if row.kalman_zscore is not None else float("inf"))
        return RadarSnapshot(
            timeframe=tf,
            generated_at_utc=ref_utc,
            regime=regime,
            rows=tuple(ok_rows + issue_rows),
            entry_zscore=self.config.entry_zscore,
            exit_zscore=self.config.exit_zscore,
        )

    def render_symbol_chart(
        self,
        symbol: str,
        timeframe: str | None = None,
        now_utc: datetime | None = None,
    ) -> ChartRenderResult:
        """Render a causal 2-panel Price/Kalman/HMM + Z-score PNG chart into memory."""
        norm = normalize_symbols([symbol])
        if not norm:
            raise ValueError("Mã cổ phiếu không hợp lệ.")
        clean_sym = norm[0]
        tf = (timeframe or self.config.timeframe).strip().lower()
        if tf not in SUPPORTED_TIMEFRAMES:
            raise ValueError(f"Unsupported timeframe '{tf}'. Expected {SUPPORTED_TIMEFRAMES}.")

        ref_utc = (now_utc or datetime.now(timezone.utc)).astimezone(timezone.utc)
        spy_df = self._load_closed_series(self.config.regime_symbol, tf, ref_utc)
        sym_df = self._load_closed_series(clean_sym, tf, ref_utc)
        if spy_df is None or spy_df.empty:
            raise FileNotFoundError(f"Thiếu cache cho `{self.config.regime_symbol}` ({tf}).")
        if sym_df is None or sym_df.empty:
            raise FileNotFoundError(f"Thiếu cache cho `{clean_sym}` ({tf}).")

        common_idx = spy_df.index.intersection(sym_df.index).sort_values()
        if len(common_idx) < max(35, self.config.hmm_vol_window + 30):
            raise ValueError(f"Không đủ nến trùng khớp giữa SPY và {clean_sym} ({len(common_idx)} bars).")

        spy_aligned = spy_df.loc[common_idx]
        sym_aligned = sym_df.loc[common_idx]
        valid_mask = (spy_aligned["close"] > 0) & (sym_aligned["close"] > 0)
        spy_aligned = spy_aligned.loc[valid_mask]
        sym_aligned = sym_aligned.loc[valid_mask]
        common_idx = spy_aligned.index
        if len(common_idx) < max(35, self.config.hmm_vol_window + 30):
            raise ValueError(f"Không đủ nến hợp lệ giữa SPY và {clean_sym} ({len(common_idx)} bars).")

        regime_snap, hmm_out = self._evaluate_regime_with_series(spy_aligned)
        kalman_out = KalmanSignalGenerator(
            process_var=self.config.kalman_process_var,
            measurement_var=self.config.kalman_measurement_var,
            zscore_window=self.config.kalman_zscore_window,
        ).transform_causal(sym_aligned["close"])

        tail_n = min(MAX_CHART_BARS, len(common_idx))
        raw_plot_idx = common_idx[-tail_n:]
        plot_idx = (
            raw_plot_idx
            if isinstance(raw_plot_idx, pd.DatetimeIndex)
            else pd.DatetimeIndex(raw_plot_idx)
        )
        close_tail = sym_aligned["close"].iloc[-tail_n:]
        trend_tail = kalman_out["kalman_trend"].iloc[-tail_n:]
        z_tail = kalman_out["kalman_zscore"].iloc[-tail_n:]
        reg_tail = hmm_out["regime"].iloc[-tail_n:].to_numpy(dtype=int)

        with _MATPLOTLIB_LOCK:
            plt.style.use("seaborn-v0_8-whitegrid")
            fig, (ax_price, ax_z) = plt.subplots(
                2,
                1,
                figsize=(12, 7.5),
                sharex=True,
                gridspec_kw={"height_ratios": [2.2, 1.0]},
            )
            try:
                _shade_hmm_regimes(ax_price, plot_idx, reg_tail)
                ax_price.plot(plot_idx, close_tail, color="#1f2d3d", linewidth=1.6, label=f"{clean_sym} Close")
                ax_price.plot(
                    plot_idx,
                    trend_tail,
                    color="#2980b9",
                    linewidth=1.5,
                    linestyle="--",
                    label="Kalman Trend",
                )
                patches = [mpatches.Patch(color=REGIME_COLORS[k], alpha=0.25, label=REGIME_LABELS[k]) for k in (0, 1, 2)]
                handles, _ = ax_price.get_legend_handles_labels()
                ax_price.legend(handles=[*handles, *patches], loc="upper left", fontsize=8, ncol=2, framealpha=0.92)
                ax_price.set_ylabel("Price ($)")
                ax_price.set_title(
                    f"{clean_sym} ({tf}) — Causal Kalman & {self.config.regime_symbol} HMM Regime "
                    f"(Last {tail_n} closed bars)",
                    fontsize=11.5,
                    fontweight="bold",
                )

                ax_z.plot(plot_idx, z_tail, color="#34495e", linewidth=1.2, label="Kalman Z-score")
                ax_z.axhline(self.config.entry_zscore, color="#00897b", linestyle="--", label=f"Buy <= {self.config.entry_zscore:+.1f}")
                ax_z.axhline(self.config.exit_zscore, color="#c0392b", linestyle="--", label=f"Exit >= {self.config.exit_zscore:+.1f}")
                ax_z.axhline(0.0, color="#7f8c8d", linestyle=":", linewidth=0.9)
                ax_z.set_ylabel("Z-score")
                ax_z.set_xlabel("Time (UTC)")
                ax_z.legend(loc="upper left", fontsize=8, ncol=3, framealpha=0.92)
                ax_z.xaxis.set_major_formatter(mdates.DateFormatter("%m-%d %H:%M" if tf != "1d" else "%Y-%m-%d"))

                buf = io.BytesIO()
                fig.tight_layout()
                fig.savefig(buf, format="png", dpi=150, bbox_inches="tight")
                png_bytes = buf.getvalue()
            finally:
                plt.close(fig)

        return ChartRenderResult(
            symbol=clean_sym,
            timeframe=tf,
            png_bytes=png_bytes,
            last_bar_utc=plot_idx[-1],
            close_price=float(close_tail.iloc[-1]),
            kalman_trend=float(trend_tail.iloc[-1]),
            kalman_zscore=float(z_tail.iloc[-1]),
            regime=regime_snap,
        )

    def run_cached_backtest(
        self,
        symbol: str,
        timeframe: str = "1d",
        exit_on_crash: bool = False,
    ) -> BacktestCommandResult:
        """Run causal A/B backtest on cached data and render equity PNG into memory."""
        norm = normalize_symbols([symbol])
        if not norm:
            raise ValueError("Mã cổ phiếu không hợp lệ.")
        clean_sym = norm[0]
        tf = timeframe.strip().lower()
        if tf not in SUPPORTED_TIMEFRAMES:
            raise ValueError(f"Unsupported timeframe '{tf}'. Expected {SUPPORTED_TIMEFRAMES}.")

        cfg = BacktestConfig(
            target_symbol=clean_sym,
            regime_symbol=self.config.regime_symbol,
            timeframe=tf,
            data_dir=self.config.data_dir,
            file_format=self.config.file_format,
            hmm_n_states=self.config.hmm_n_states,
            hmm_vol_window=self.config.hmm_vol_window,
            hmm_min_train_bars=self.config.hmm_min_train_bars,
            hmm_retrain_interval=self.config.hmm_retrain_interval,
            hmm_window_type=self.config.hmm_window_type,
            hmm_rolling_window=self.config.hmm_rolling_window,
            hmm_random_state=self.config.hmm_random_state,
            kalman_process_var=self.config.kalman_process_var,
            kalman_measurement_var=self.config.kalman_measurement_var,
            kalman_zscore_window=self.config.kalman_zscore_window,
            entry_zscore=self.config.entry_zscore,
            exit_zscore=self.config.exit_zscore,
            exit_on_crash_regime=exit_on_crash,
        )
        ab_result = run_ab_comparison(cfg)
        blocked_buys = _count_blocked_buys(ab_result)

        with tempfile.TemporaryDirectory(prefix="radar-bt-") as tmp_dir:
            chart_path = Path(tmp_dir) / f"backtest_{clean_sym}_{tf}.png"
            with _MATPLOTLIB_LOCK:
                plot_backtest_results(ab_result, output_path=chart_path, show=False)
            png_bytes = chart_path.read_bytes()

        return BacktestCommandResult(
            ab_result=ab_result,
            png_bytes=png_bytes,
            blocked_buys=blocked_buys,
        )


# ---------------------------------------------------------------------------
# Portfolio & Dry-Run Scan Services
# ---------------------------------------------------------------------------


class PortfolioService:
    """Fetches read-only Alpaca Paper account equity and open positions."""

    def fetch_paper_portfolio(self) -> PaperAccountSnapshot:
        alpaca_cfg = load_alpaca_config_from_env()
        trader = AlpacaPaperTrader(
            alpaca_config=alpaca_cfg,
            trading_config=PaperTradingConfig(enabled=False),
        )
        try:
            return trader.get_account_snapshot(include_open_orders=True)
        finally:
            trader.close()


class DryRunScanService:
    """Runs an isolated one-off ``signal_scanner.py --run-once --dry-run`` subprocess."""

    def __init__(
        self,
        scanner_script: Path | None = None,
        secrets: Sequence[str] = (),
    ) -> None:
        self.scanner_script = scanner_script or Path(__file__).with_name("signal_scanner.py")
        self.secrets = tuple(secrets)

    async def run_dry_scan(
        self,
        timeframe: str = "1h",
        timeout_sec: float = 90.0,
    ) -> tuple[int, str]:
        if timeframe not in SUPPORTED_SCANNER_TIMEFRAMES:
            raise ValueError(
                f"Unsupported scanner timeframe '{timeframe}'. Expected {SUPPORTED_SCANNER_TIMEFRAMES}."
            )
        cmd = [
            sys.executable,
            str(self.scanner_script),
            "--run-once",
            "--dry-run",
            "--non-interactive",
            "--no-file-log",
            "--timeframe",
            timeframe,
        ]
        proc = await asyncio.create_subprocess_exec(
            *cmd,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.STDOUT,
        )
        try:
            stdout_bytes, _ = await asyncio.wait_for(proc.communicate(), timeout=timeout_sec)
        except asyncio.TimeoutError:
            proc.kill()
            await proc.communicate()
            return 124, f"Dry-run scan quá thời gian chờ ({timeout_sec:.0f}s)."

        raw_out = stdout_bytes.decode("utf-8", errors="replace").strip()
        return int(proc.returncode or 0), redact_secrets(raw_out, self.secrets)


# ---------------------------------------------------------------------------
# Discord Embed Builders
# ---------------------------------------------------------------------------


def build_status_embed(
    status: ServiceStatusSnapshot,
    audit: AuditSummary | None,
    cooldowns: Sequence[tuple[str, str, timedelta]],
    timeframe: str,
) -> discord.Embed:
    """Build the Discord Embed for ``/status``."""
    color = DISCORD_COLOR_CALM if status.is_active else DISCORD_COLOR_ALERT_RED
    badge = "🟢" if status.is_active else "🔴"
    embed = discord.Embed(
        title=f"{badge} Schwab Radar — Service Status",
        color=color,
        timestamp=datetime.now(timezone.utc),
    )
    embed.add_field(
        name="Service",
        value=f"`{status.service_name}.service` ({status.systemd_mode})\nState: `{status.active_state} ({status.sub_state})`",
        inline=True,
    )
    pid_str = f"`{status.main_pid}`" if status.main_pid is not None else "`N/A`"
    restarts_str = f"`{status.n_restarts}`" if status.n_restarts is not None else "`N/A`"
    embed.add_field(
        name="Runtime",
        value=(
            f"Uptime: `{status.uptime_str}`\n"
            f"PID: {pid_str} | RAM: `{format_bytes_human(status.memory_bytes)}`\n"
            f"Restarts: {restarts_str} | TF: `{timeframe}`"
        ),
        inline=True,
    )

    if status.error_message:
        embed.add_field(name="Systemd Note", value=f"```{status.error_message[:900]}```", inline=False)

    if audit is not None and audit.last_event_utc is not None:
        et_str = audit.last_event_utc.astimezone(TIMEZONE_ET).strftime("%Y-%m-%d %H:%M:%S ET")
        if audit.last_event_type == "heartbeat":
            audit_val = f"Heartbeat: `{et_str}` | Errors: `{audit.error_count}`"
        else:
            reg_str = audit.regime_label or "N/A"
            crash_str = f" (`P_crash={audit.prob_crash * 100:.1f}%`)" if audit.prob_crash is not None else ""
            audit_val = (
                f"Last Scan: `{et_str}`\n"
                f"Regime: **{reg_str}**{crash_str}\n"
                f"Evaluated: `{audit.evaluated_symbols}` | Signals: `{audit.actionable_signals}` | Errors: `{audit.error_count}`"
            )
    else:
        audit_val = "Chưa có dữ liệu trong `logs/scanner_evaluations.jsonl`."
    embed.add_field(name="Latest Audit Telemetry", value=audit_val, inline=False)

    if cooldowns:
        cd_lines = [
            f"• `{sym}` (`{sig}`): còn `{format_duration_compact(rem)}`"
            for sym, sig, rem in cooldowns[:10]
        ]
        if len(cooldowns) > 10:
            cd_lines.append(f"... và {len(cooldowns) - 10} mục khác")
        cd_val = "\n".join(cd_lines)
    else:
        cd_val = "Không có mã nào đang bị cooldown."
    embed.add_field(name="Active Cooldowns", value=cd_val, inline=False)
    return embed


def build_radar_embed(snapshot: RadarSnapshot) -> discord.Embed:
    """Build the Discord Embed for ``/radar``."""
    reg = snapshot.regime
    bar_et = reg.bar_timestamp.tz_convert(TIMEZONE_ET).strftime("%Y-%m-%d %H:%M ET")
    embed = discord.Embed(
        title=f"📡 Quant Radar ({snapshot.timeframe}) — {reg.symbol} Regime",
        color=_regime_color(reg.regime),
        timestamp=snapshot.generated_at_utc,
    )
    embed.add_field(
        name=f"Tier 1: {reg.symbol} HMM ({bar_et})",
        value=(
            f"**{reg.label}** ({reg.active_probability * 100:.1f}%)\n"
            f"Calm: `{reg.prob_calm * 100:.1f}%` | Noisy: `{reg.prob_noisy * 100:.1f}%` | "
            f"Crash: `{reg.prob_crash * 100:.1f}%`\n"
            f"Long Entries: **{'ALLOWED' if reg.allows_long else 'BLOCKED (State 2)'}**"
        ),
        inline=False,
    )

    table_lines = [
        f"{'SYM':<6} {'CLOSE':>9} {'TREND':>9} {'DEV%':>7} {'Z-SCORE':>8}  NOTE",
        "-" * 52,
    ]
    for row in snapshot.rows:
        if row.status != "OK" or row.kalman_zscore is None or row.close_price is None or row.kalman_trend is None:
            table_lines.append(f"{row.symbol:<6} {'-':>9} {'-':>9} {'-':>7} {'-':>8}  {row.status}")
            continue
        note = ""
        if row.kalman_zscore <= snapshot.entry_zscore:
            note = "BUY*" if reg.allows_long else "BLOCKED"
        elif row.kalman_zscore >= snapshot.exit_zscore:
            note = "EXIT*"
        dev_str = f"{row.deviation_pct:+.2f}%" if row.deviation_pct is not None else "-"
        table_lines.append(
            f"{row.symbol:<6} {row.close_price:>9.2f} {row.kalman_trend:>9.2f} "
            f"{dev_str:>7} {row.kalman_zscore:>+8.2f}  {note}"
        )

    table_text = "\n".join(table_lines)
    if len(table_text) > 980:
        table_text = table_text[:975] + "\n..."
    embed.add_field(
        name=f"Tier 2: Watchlist Kalman Z-Score (Buy <= {snapshot.entry_zscore:+.1f} | Exit >= {snapshot.exit_zscore:+.1f})",
        value=f"```text\n{table_text}\n```",
        inline=False,
    )
    embed.set_footer(text="Read-only closed-bar inference from local cache (data/)")
    return embed


def build_backtest_embed(bt_result: BacktestCommandResult) -> discord.Embed:
    """Build the Discord Embed for ``/backtest``."""
    ab = bt_result.ab_result
    cfg = ab.config
    eval_df = ab.aligned_df.iloc[ab.eval_start_idx :]
    start_str = eval_df.index.min().strftime("%Y-%m-%d")
    end_str = eval_df.index.max().strftime("%Y-%m-%d")
    ma = ab.scenario_a.metrics
    mb = ab.scenario_b.metrics
    mbh = ab.buy_and_hold.metrics

    embed = discord.Embed(
        title=f"📊 A/B Backtest: {cfg.target_symbol} ({cfg.timeframe})",
        description=f"Out-of-sample: `{start_str}` -> `{end_str}` (`{len(eval_df)}` bars) | Slippage: `{cfg.slippage_rate * 100:.2f}%`/side",
        color=DISCORD_COLOR_HEARTBEAT_OK,
        timestamp=datetime.now(timezone.utc),
    )
    for label, m in (
        ("Scenario A (Kalman Only)", ma),
        ("Scenario B (HMM + Kalman)", mb),
        ("Buy & Hold", mbh),
    ):
        embed.add_field(
            name=label,
            value=(
                f"Return: `{m['total_return_pct']:+.2f}%`\n"
                f"Sharpe: `{m['sharpe_ratio']:.2f}` | MaxDD: `{m['max_drawdown_pct']:.2f}%`\n"
                f"Win Rate: `{m['win_rate_pct']:.1f}%` ({int(m['num_trades'])} trades)"
            ),
            inline=True,
        )
    embed.set_footer(text=f"Blocked buys by HMM State 2: {bt_result.blocked_buys}")
    return embed


def build_portfolio_embed(snapshot: PaperAccountSnapshot) -> discord.Embed:
    """Build the Discord Embed for ``/portfolio``."""
    color = DISCORD_COLOR_CALM if snapshot.daily_pnl >= 0 else DISCORD_COLOR_ALERT_RED
    embed = discord.Embed(
        title="💼 Alpaca Paper Portfolio (Read-Only)",
        color=color,
        timestamp=datetime.now(timezone.utc),
    )
    embed.add_field(
        name="Account Summary",
        value=(
            f"Equity: **${snapshot.equity:,.2f}**\n"
            f"Cash: `${snapshot.cash:,.2f}` | Buying Power: `${snapshot.buying_power:,.2f}`\n"
            f"Daily P&L: `${snapshot.daily_pnl:+,.2f}` (`{snapshot.daily_pnl_pct:+.2f}%`)"
        ),
        inline=False,
    )

    if snapshot.positions:
        lines = []
        for sym in sorted(snapshot.positions):
            pos = snapshot.positions[sym]
            lines.append(
                f"• `{sym}`: `{pos.qty:g}` sh @ `${pos.avg_entry_price:,.2f}` -> "
                f"`${pos.current_price:,.2f}` | P&L `${pos.unrealized_pl:+,.2f}` (`{pos.unrealized_plpc * 100:+.2f}%`)"
            )
        pos_val = "\n".join(lines)[:1020]
    else:
        pos_val = "Không có vị thế mở."
    embed.add_field(name=f"Open Positions ({len(snapshot.positions)})", value=pos_val, inline=False)

    open_orders = ", ".join(sorted(snapshot.open_order_symbols)) if snapshot.open_order_symbols else "Không có"
    embed.add_field(name="Pending Orders", value=open_orders, inline=False)
    return embed


# ---------------------------------------------------------------------------
# Discord UI Views & Gateway Client
# ---------------------------------------------------------------------------


class RestartConfirmView(discord.ui.View):
    """Interactive Confirm / Cancel view for ``/restart``."""

    def __init__(
        self,
        *,
        requester_id: int,
        service_inspector: SystemdServiceInspector,
        restart_lock: asyncio.Lock,
        timeout: float = 30.0,
    ) -> None:
        super().__init__(timeout=timeout)
        self.requester_id = requester_id
        self.service_inspector = service_inspector
        self.restart_lock = restart_lock
        self.message: discord.InteractionMessage | None = None

    async def interaction_check(self, interaction: discord.Interaction, /) -> bool:
        if interaction.user.id != self.requester_id:
            await interaction.response.send_message(
                "Chỉ người gọi lệnh `/restart` mới có thể xác nhận thao tác này.",
                ephemeral=True,
            )
            return False
        return True

    def _disable_all(self) -> None:
        for child in self.children:
            if isinstance(child, discord.ui.Button):
                child.disabled = True

    async def on_timeout(self) -> None:
        self._disable_all()
        if self.message is not None:
            try:
                await self.message.edit(content="⌛ Hết thời gian xác nhận `/restart` (30s).", view=self)
            except discord.HTTPException:
                pass

    @discord.ui.button(label="Confirm Restart", style=discord.ButtonStyle.danger)
    async def confirm_button(self, interaction: discord.Interaction, button: discord.ui.Button[Any]) -> None:
        self._disable_all()
        if self.restart_lock.locked():
            await interaction.response.edit_message(
                content="⚠️ Một thao tác restart khác đang chạy, vui lòng chờ.",
                view=self,
            )
            self.stop()
            return

        await interaction.response.edit_message(
            content=f"🔄 Đang restart `{self.service_inspector.service_name}.service`...",
            view=self,
        )
        async with self.restart_lock:
            ok, msg = await asyncio.to_thread(self.service_inspector.restart_service)
        prefix = "✅" if ok else "❌"
        await interaction.edit_original_response(content=f"{prefix} {msg}", view=self)
        self.stop()

    @discord.ui.button(label="Cancel", style=discord.ButtonStyle.secondary)
    async def cancel_button(self, interaction: discord.Interaction, button: discord.ui.Button[Any]) -> None:
        self._disable_all()
        await interaction.response.edit_message(content="🛑 Đã hủy thao tác restart.", view=self)
        self.stop()


class SchwabRadarBot(discord.Client):
    """Discord Gateway Bot exposing 9 Slash Commands for ``schwab-radar``."""

    def __init__(self, config: BotConfig, secrets: Sequence[str] = ()) -> None:
        intents = discord.Intents.default()
        super().__init__(intents=intents)
        self.config = config
        self.secrets = tuple(dict.fromkeys([config.bot_token, *secrets]))
        self.tree = app_commands.CommandTree(self)
        self.guard = AuthorizationGuard(
            allowed_user_ids=config.allowed_user_ids,
            allowed_channel_ids=config.allowed_channel_ids,
        )
        self.service_inspector = SystemdServiceInspector(
            service_name=config.service_name,
            systemd_mode=config.systemd_mode,
            secrets=self.secrets,
        )
        self.log_inspector = LogInspector(
            service_name=config.service_name,
            systemd_mode=config.systemd_mode,
            log_dir=config.log_dir,
            secrets=self.secrets,
        )
        self.quant_service = QuantRadarService(config=config)
        self.portfolio_service = PortfolioService()
        self.dry_scan_service = DryRunScanService(secrets=self.secrets)
        self.heavy_semaphore = asyncio.Semaphore(2)
        self.restart_lock = asyncio.Lock()

        self._register_commands()
        self.tree.error(self._on_app_command_error)

    async def _authorize(self, interaction: discord.Interaction) -> bool:
        user_id = getattr(interaction.user, "id", None)
        channel_id = interaction.channel_id
        if self.guard.is_authorized(user_id, channel_id):
            return True
        await interaction.response.send_message(
            f"⛔ {self.guard.denial_reason(user_id, channel_id)}",
            ephemeral=True,
        )
        return False

    async def _on_app_command_error(
        self,
        interaction: discord.Interaction,
        error: app_commands.AppCommandError,
    ) -> None:
        safe_msg = redact_secrets(str(error), self.secrets)[:1500]
        logger.error("Slash command error (%s): %s", getattr(interaction.command, "name", "?"), safe_msg)
        text = f"❌ Lỗi khi thực thi lệnh: `{safe_msg}`"
        try:
            if interaction.response.is_done():
                await interaction.followup.send(text, ephemeral=True)
            else:
                await interaction.response.send_message(text, ephemeral=True)
        except discord.HTTPException:
            pass

    def _register_commands(self) -> None:
        @self.tree.command(
            name="status",
            description="Kiểm tra trạng thái service schwab-radar, uptime, audit cuối và cooldown",
        )
        async def status_cmd(interaction: discord.Interaction) -> None:
            if not await self._authorize(interaction):
                return
            ephemeral = self.config.resolve_ephemeral(is_ops=True)
            await interaction.response.defer(ephemeral=ephemeral, thinking=True)

            def _gather() -> discord.Embed:
                svc = self.service_inspector.get_status()
                audit = self.log_inspector.read_last_audit_summary()
                cd = AlertCooldownManager(
                    cooldown_hours=self.config.cooldown_hours,
                    state_path=self.config.cooldown_path,
                ).list_active()
                return build_status_embed(svc, audit, cd, timeframe=self.config.timeframe)

            embed = await asyncio.to_thread(_gather)
            await interaction.followup.send(embed=embed, ephemeral=ephemeral)

        @self.tree.command(
            name="logs",
            description="Xem N dòng log gần nhất của schwab-radar (tự đính kèm file .txt nếu dài)",
        )
        @app_commands.describe(
            lines=f"Số dòng log gần nhất (1-{MAX_LOG_LINES}, mặc định {DEFAULT_LOG_LINES})",
            filter="Lọc theo mức độ hoặc từ khóa sự kiện",
            source="Nguồn log: systemd journalctl hoặc file logs/signal_scanner.log",
        )
        @app_commands.choices(
            filter=[
                app_commands.Choice(name="all", value="all"),
                app_commands.Choice(name="error", value="error"),
                app_commands.Choice(name="signal", value="signal"),
            ],
            source=[
                app_commands.Choice(name="journal", value="journal"),
                app_commands.Choice(name="file", value="file"),
            ],
        )
        async def logs_cmd(
            interaction: discord.Interaction,
            lines: app_commands.Range[int, 1, MAX_LOG_LINES] = DEFAULT_LOG_LINES,
            filter: str = "all",
            source: str = "journal",
        ) -> None:
            if not await self._authorize(interaction):
                return
            ephemeral = self.config.resolve_ephemeral(is_ops=True)
            await interaction.response.defer(ephemeral=ephemeral, thinking=True)

            def _read() -> tuple[str, bytes | None, str | None]:
                res = (
                    self.log_inspector.read_file_logs(lines=lines, log_filter=filter)
                    if source == "file"
                    else self.log_inspector.read_journal_logs(lines=lines, log_filter=filter)
                )
                return self.log_inspector.format_discord_payload(res)

            msg, file_bytes, filename = await asyncio.to_thread(_read)
            header = f"📄 **Logs `{self.config.service_name}`** (`source={source}`, `filter={filter}`, `lines={lines}`)\n"
            if file_bytes is not None and filename is not None:
                attachment = discord.File(io.BytesIO(file_bytes), filename=filename)
                await interaction.followup.send(content=header + msg, file=attachment, ephemeral=ephemeral)
            else:
                await interaction.followup.send(content=header + msg, ephemeral=ephemeral)

        @self.tree.command(
            name="radar",
            description="Xem HMM Regime của SPY và bảng xếp hạng Kalman Z-score watchlist từ cache",
        )
        @app_commands.describe(timeframe="Khung thời gian nến trong cache (mặc định theo service)")
        @app_commands.choices(
            timeframe=[
                app_commands.Choice(name="1h", value="1h"),
                app_commands.Choice(name="15m", value="15m"),
                app_commands.Choice(name="1d", value="1d"),
            ]
        )
        async def radar_cmd(interaction: discord.Interaction, timeframe: str | None = None) -> None:
            if not await self._authorize(interaction):
                return
            ephemeral = self.config.resolve_ephemeral(is_ops=False)
            await interaction.response.defer(ephemeral=ephemeral, thinking=True)
            async with self.heavy_semaphore:
                snapshot = await asyncio.to_thread(self.quant_service.build_radar_snapshot, timeframe)
            await interaction.followup.send(embed=build_radar_embed(snapshot), ephemeral=ephemeral)

        @self.tree.command(
            name="chart",
            description="Vẽ biểu đồ giá, đường Kalman Trend, Z-score và vùng nền HMM Regime",
        )
        @app_commands.describe(
            symbol="Mã cổ phiếu cần vẽ (ví dụ: NVDA, AAPL, QQQ)",
            timeframe="Khung thời gian nến (mặc định theo service)",
        )
        @app_commands.choices(
            timeframe=[
                app_commands.Choice(name="1h", value="1h"),
                app_commands.Choice(name="15m", value="15m"),
                app_commands.Choice(name="1d", value="1d"),
            ]
        )
        async def chart_cmd(
            interaction: discord.Interaction,
            symbol: str,
            timeframe: str | None = None,
        ) -> None:
            if not await self._authorize(interaction):
                return
            ephemeral = self.config.resolve_ephemeral(is_ops=False)
            await interaction.response.defer(ephemeral=ephemeral, thinking=True)
            async with self.heavy_semaphore:
                rendered = await asyncio.to_thread(self.quant_service.render_symbol_chart, symbol, timeframe)

            filename = f"chart_{rendered.symbol}_{rendered.timeframe}.png"
            bar_et = rendered.last_bar_utc.tz_convert(TIMEZONE_ET).strftime("%Y-%m-%d %H:%M ET")
            embed = discord.Embed(
                title=f"📈 {rendered.symbol} ({rendered.timeframe}) — Kalman & HMM Chart",
                description=(
                    f"Bar cuối: `{bar_et}` | Close: `${rendered.close_price:,.2f}` | "
                    f"Kalman Trend: `${rendered.kalman_trend:,.2f}` | Z-score: `{rendered.kalman_zscore:+.2f}`\n"
                    f"SPY Regime: **{rendered.regime.label}** (`{rendered.regime.active_probability * 100:.1f}%`)"
                ),
                color=_regime_color(rendered.regime.regime),
                timestamp=datetime.now(timezone.utc),
            )
            embed.set_image(url=f"attachment://{filename}")
            file_obj = discord.File(io.BytesIO(rendered.png_bytes), filename=filename)
            await interaction.followup.send(embed=embed, file=file_obj, ephemeral=ephemeral)

        @self.tree.command(
            name="backtest",
            description="Chạy nhanh A/B Backtest (Kalman vs HMM+Kalman) trên dữ liệu cache",
        )
        @app_commands.describe(
            symbol="Mã cổ phiếu cần kiểm thử (ví dụ: NVDA, AAPL)",
            timeframe="Khung thời gian backtest (mặc định 1d)",
            exit_on_crash="Thoát vị thế ngay khi SPY vào HMM State 2 (Crash)",
        )
        @app_commands.choices(
            timeframe=[
                app_commands.Choice(name="1d", value="1d"),
                app_commands.Choice(name="1h", value="1h"),
                app_commands.Choice(name="15m", value="15m"),
            ]
        )
        async def backtest_cmd(
            interaction: discord.Interaction,
            symbol: str,
            timeframe: str = "1d",
            exit_on_crash: bool = False,
        ) -> None:
            if not await self._authorize(interaction):
                return
            ephemeral = self.config.resolve_ephemeral(is_ops=False)
            await interaction.response.defer(ephemeral=ephemeral, thinking=True)
            async with self.heavy_semaphore:
                bt_res = await asyncio.to_thread(
                    self.quant_service.run_cached_backtest,
                    symbol,
                    timeframe,
                    exit_on_crash,
                )
            cfg = bt_res.ab_result.config
            filename = f"backtest_{cfg.target_symbol}_{cfg.timeframe}.png"
            embed = build_backtest_embed(bt_res)
            embed.set_image(url=f"attachment://{filename}")
            file_obj = discord.File(io.BytesIO(bt_res.png_bytes), filename=filename)
            await interaction.followup.send(embed=embed, file=file_obj, ephemeral=ephemeral)

        @self.tree.command(
            name="portfolio",
            description="Xem số dư, vị thế mở và lệnh chờ trên tài khoản Alpaca Paper (chỉ đọc)",
        )
        async def portfolio_cmd(interaction: discord.Interaction) -> None:
            if not await self._authorize(interaction):
                return
            ephemeral = self.config.resolve_ephemeral(is_ops=True)
            await interaction.response.defer(ephemeral=ephemeral, thinking=True)
            snapshot = await asyncio.to_thread(self.portfolio_service.fetch_paper_portfolio)
            await interaction.followup.send(embed=build_portfolio_embed(snapshot), ephemeral=ephemeral)

        @self.tree.command(
            name="cooldowns",
            description="Xem hoặc xóa khóa chống spam 4h trong data/alert_cooldowns.json",
        )
        @app_commands.describe(
            action="Chọn 'view' để xem hoặc 'clear' để xóa cooldown",
            symbol="Mã cổ phiếu cần xóa (bỏ trống để xóa tất cả khi action=clear)",
        )
        @app_commands.choices(
            action=[
                app_commands.Choice(name="view", value="view"),
                app_commands.Choice(name="clear", value="clear"),
            ]
        )
        async def cooldowns_cmd(
            interaction: discord.Interaction,
            action: str = "view",
            symbol: str | None = None,
        ) -> None:
            if not await self._authorize(interaction):
                return
            ephemeral = self.config.resolve_ephemeral(is_ops=True)
            await interaction.response.defer(ephemeral=ephemeral, thinking=True)

            def _run_cooldown() -> str:
                mgr = AlertCooldownManager(
                    cooldown_hours=self.config.cooldown_hours,
                    state_path=self.config.cooldown_path,
                )
                if action == "clear":
                    removed = mgr.clear_cooldown(symbol=symbol)
                    target = symbol.strip().upper() if symbol and symbol.strip() else "ALL"
                    return f"🧹 Đã xóa `{removed}` cooldown cho `{target}`."

                active = mgr.list_active()
                if not active:
                    return "✅ Hiện không có mã nào đang trong thời gian cooldown."
                lines = [
                    f"• `{sym}` (`{sig}`): còn `{format_duration_compact(rem)}`"
                    for sym, sig, rem in active
                ]
                return "⏳ **Active Cooldowns:**\n" + "\n".join(lines)

            text = await asyncio.to_thread(_run_cooldown)
            await interaction.followup.send(content=text, ephemeral=ephemeral)

        @self.tree.command(
            name="scan-now",
            description="Chạy thử 1 vòng quét signal_scanner.py --run-once --dry-run ngay lập tức",
        )
        @app_commands.describe(timeframe="Khung thời gian scanner (1h hoặc 15m)")
        @app_commands.choices(
            timeframe=[
                app_commands.Choice(name="1h", value="1h"),
                app_commands.Choice(name="15m", value="15m"),
            ]
        )
        async def scan_now_cmd(interaction: discord.Interaction, timeframe: str | None = None) -> None:
            if not await self._authorize(interaction):
                return
            tf = (timeframe or self.config.timeframe).strip().lower()
            if tf not in SUPPORTED_SCANNER_TIMEFRAMES:
                tf = "1h"
            ephemeral = self.config.resolve_ephemeral(is_ops=False)
            await interaction.response.defer(ephemeral=ephemeral, thinking=True)

            async with self.heavy_semaphore:
                code, output = await self.dry_scan_service.run_dry_scan(timeframe=tf)

            badge = "✅" if code == 0 else "⚠️"
            header = f"{badge} **Dry-Run Scan (`--run-once --dry-run --timeframe {tf}`)** | exit=`{code}`\n"
            if len(output) <= MAX_DISCORD_INLINE_CHARS:
                body = f"```text\n{output or '(no output)'}\n```"
                await interaction.followup.send(content=header + body, ephemeral=ephemeral)
            else:
                preview = output[-MAX_DISCORD_INLINE_CHARS:]
                attachment = discord.File(io.BytesIO(output.encode("utf-8")), filename=f"dry-scan-{tf}.txt")
                await interaction.followup.send(
                    content=header + f"```text\n{preview}\n```",
                    file=attachment,
                    ephemeral=ephemeral,
                )

        @self.tree.command(
            name="restart",
            description="Khởi động lại service schwab-radar từ xa (có nút xác nhận Confirm/Cancel)",
        )
        async def restart_cmd(interaction: discord.Interaction) -> None:
            if not await self._authorize(interaction):
                return
            ephemeral = self.config.resolve_ephemeral(is_ops=True)
            view = RestartConfirmView(
                requester_id=interaction.user.id,
                service_inspector=self.service_inspector,
                restart_lock=self.restart_lock,
            )
            await interaction.response.send_message(
                f"⚠️ Bạn có chắc muốn restart `{self.config.service_name}.service` ({self.config.systemd_mode} mode)?",
                view=view,
                ephemeral=ephemeral,
            )
            view.message = await interaction.original_response()

    async def setup_hook(self) -> None:
        if self.config.guild_id is not None:
            guild_obj = discord.Object(id=self.config.guild_id)
            self.tree.copy_global_to(guild=guild_obj)
            synced = await self.tree.sync(guild=guild_obj)
            logger.info("Synced %d slash command(s) to guild %s.", len(synced), self.config.guild_id)
        else:
            synced = await self.tree.sync()
            logger.info("Synced %d global slash command(s).", len(synced))

    async def on_ready(self) -> None:
        logger.info(
            "Discord Gateway Bot ready as %s (watching service=%s, mode=%s, tf=%s).",
            self.user,
            self.config.service_name,
            self.config.systemd_mode,
            self.config.timeframe,
        )


# ---------------------------------------------------------------------------
# Logging, Preflight & CLI Entrypoint
# ---------------------------------------------------------------------------


def configure_bot_logging(
    *,
    log_level: str = "INFO",
    extra_secrets: Sequence[str] = (),
) -> None:
    """Configure console logging with automatic secret redaction."""
    root = logging.getLogger()
    for handler in list(root.handlers):
        if getattr(handler, "_schwab_radar_bot_handler", False):
            root.removeHandler(handler)
            handler.close()

    level = getattr(logging, log_level.upper(), logging.INFO)
    root.setLevel(level)
    handler = logging.StreamHandler(sys.stdout)
    handler.setLevel(level)
    handler.addFilter(SecretRedactingFilter(extra_secrets=extra_secrets))
    handler.setFormatter(RedactingFormatter(extra_secrets=extra_secrets))
    setattr(handler, "_schwab_radar_bot_handler", True)
    root.addHandler(handler)


def run_preflight_checks(config: BotConfig) -> bool:
    """Validate Discord Bot config and local paths without opening a Gateway socket."""
    print(
        f"[PASS] Bot Config: service={config.service_name}.service ({config.systemd_mode} mode) | "
        f"timeframe={config.timeframe} | allowed_users={len(config.allowed_user_ids)}"
    )
    if config.guild_id is not None:
        print(f"[PASS] Instant Guild Sync: DISCORD_GUILD_ID={config.guild_id}")
    else:
        print("[WARN] DISCORD_GUILD_ID unset: Slash commands will use global sync (~1h propagation).")
    return True


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments for the ``schwab-radar`` Discord Gateway Bot."""
    parser = argparse.ArgumentParser(
        description="Discord Gateway Bot (2-way Slash Commands) for schwab-radar."
    )
    parser.add_argument(
        "--service-name",
        default=DEFAULT_SERVICE_NAME,
        help=f"Target systemd service name to inspect/restart (default: {DEFAULT_SERVICE_NAME})",
    )
    parser.add_argument(
        "--systemd-mode",
        default="user",
        choices=SUPPORTED_SYSTEMD_MODES,
        help="systemd scope for systemctl/journalctl calls (default: user)",
    )
    parser.add_argument(
        "--timeframe",
        default="1h",
        choices=SUPPORTED_TIMEFRAMES,
        help="Default candle timeframe for /radar, /chart, and /scan-now (default: 1h)",
    )
    parser.add_argument("--data-dir", default=str(DEFAULT_DATA_DIR), help="Cached OHLCV directory")
    parser.add_argument("--log-dir", default=str(DEFAULT_LOG_DIR), help="Scanner logs directory")
    parser.add_argument(
        "--log-level",
        default="INFO",
        choices=("DEBUG", "INFO", "WARNING", "ERROR"),
        help="Console logging severity (default: INFO)",
    )
    parser.add_argument(
        "--preflight",
        action="store_true",
        help="Validate bot environment variables and exit without connecting to Discord",
    )
    return parser.parse_args(argv)


async def _run_bot_async(bot: SchwabRadarBot) -> None:
    """Run ``SchwabRadarBot`` with clean SIGINT/SIGTERM shutdown."""
    loop = asyncio.get_running_loop()
    stop_event = asyncio.Event()

    for sig in (signal.SIGINT, signal.SIGTERM):
        try:
            loop.add_signal_handler(sig, stop_event.set)
        except NotImplementedError:  # pragma: no cover - non-POSIX fallback
            pass

    async with bot:
        bot_task = asyncio.create_task(bot.start(bot.config.bot_token, reconnect=True))
        stop_task = asyncio.create_task(stop_event.wait())
        done, pending = await asyncio.wait(
            {bot_task, stop_task},
            return_when=asyncio.FIRST_COMPLETED,
        )
        if stop_task in done and not bot_task.done():
            logger.info("Shutdown signal received; closing Discord Gateway connection...")
            await bot.close()
        for task in pending:
            task.cancel()
            try:
                await task
            except asyncio.CancelledError:
                pass
        if bot_task in done:
            await bot_task


def main(argv: Sequence[str] | None = None) -> None:
    """Initialize config, logging, and start the Discord Gateway Bot."""
    args = parse_args(argv)
    load_dotenv()
    initial_secrets = _collect_env_secrets()
    configure_bot_logging(log_level=args.log_level, extra_secrets=initial_secrets)

    try:
        config = load_bot_config_from_env(
            service_name=args.service_name,
            systemd_mode=args.systemd_mode,
            timeframe=args.timeframe,
            data_dir=args.data_dir,
            log_dir=args.log_dir,
        )
    except (ConfigurationError, ValueError) as exc:
        logger.error("Bot startup configuration error: %s", exc)
        raise SystemExit(1) from exc

    all_secrets = _collect_env_secrets((config.bot_token,))
    configure_bot_logging(log_level=args.log_level, extra_secrets=all_secrets)

    if args.preflight:
        ok = run_preflight_checks(config)
        raise SystemExit(0 if ok else 1)

    bot = SchwabRadarBot(config=config, secrets=all_secrets)
    try:
        asyncio.run(_run_bot_async(bot))
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
