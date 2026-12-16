"""Structured logging and JSONL strategy audit helpers for ``signal_scanner.py``.

Provides two complementary logging layers:
1. Human-readable console + daily rotating file logs (``logs/signal_scanner.log``)
   with automatic Discord webhook URL redaction and watchlist-size-aware verbosity.
2. Machine-readable JSON Lines audit telemetry (``logs/scanner_evaluations.jsonl``)
   recording every Tier 1 HMM + Tier 2 Kalman evaluation, bar lag, and decision.
"""

from __future__ import annotations

import json
import logging
import math
import re
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from logging.handlers import TimedRotatingFileHandler
from pathlib import Path
from typing import Any, Sequence

import pandas as pd

logger = logging.getLogger(__name__)

DEFAULT_LOG_DIR = Path("logs")
DEFAULT_TEXT_LOG_NAME = "signal_scanner.log"
DEFAULT_AUDIT_LOG_NAME = "scanner_evaluations.jsonl"
AUTO_INFO_WATCHLIST_THRESHOLD = 15
AUDIT_SCHEMA_VERSION = 1

WEBHOOK_URL_RE = re.compile(
    r"https?://(?:canary\.|ptb\.)?discord(?:app)?\.com/api/webhooks/[^\s'\"]+"
)
LOG_FORMAT = "%(asctime)s [%(levelname)s] %(name)s - %(message)s"

# Standardized per-symbol evaluation decisions
DECISION_BUY_SENT = "BUY_SENT"
DECISION_BUY_DRY_RUN = "BUY_DRY_RUN"
DECISION_EXIT_SENT = "EXIT_SENT"
DECISION_EXIT_DRY_RUN = "EXIT_DRY_RUN"
DECISION_BLOCKED_HMM_CRASH = "BLOCKED_HMM_CRASH"
DECISION_SUPPRESSED_COOLDOWN = "SUPPRESSED_COOLDOWN"
DECISION_NO_SIGNAL = "NO_SIGNAL"
DECISION_MISSING_DATA = "MISSING_DATA"
DECISION_NO_CLOSED_BARS = "NO_CLOSED_BARS"
DECISION_INSUFFICIENT_BARS = "INSUFFICIENT_BARS"
DECISION_STALE_DATA = "STALE_DATA"
DECISION_NON_FINITE = "NON_FINITE"
DECISION_DELIVERY_FAILED = "DELIVERY_FAILED"
DECISION_EVAL_ERROR = "EVAL_ERROR"

_WARNING_DECISIONS = frozenset(
    {
        DECISION_MISSING_DATA,
        DECISION_NO_CLOSED_BARS,
        DECISION_INSUFFICIENT_BARS,
        DECISION_STALE_DATA,
        DECISION_DELIVERY_FAILED,
        DECISION_EVAL_ERROR,
    }
)
_ACTIONABLE_INFO_DECISIONS = frozenset(
    {
        DECISION_BUY_SENT,
        DECISION_BUY_DRY_RUN,
        DECISION_EXIT_SENT,
        DECISION_EXIT_DRY_RUN,
        DECISION_BLOCKED_HMM_CRASH,
        DECISION_SUPPRESSED_COOLDOWN,
    }
)


def redact_secrets(text: str, extra_secrets: Sequence[str] = ()) -> str:
    """Mask Discord webhook URLs and any explicit secret substrings in ``text``."""
    sanitized = WEBHOOK_URL_RE.sub("<redacted-webhook-url>", text)
    for secret in extra_secrets:
        if secret:
            sanitized = sanitized.replace(secret, "<redacted-secret>")
    return sanitized


def _redact_arg(value: Any, extra_secrets: Sequence[str]) -> Any:
    if isinstance(value, str):
        return redact_secrets(value, extra_secrets=extra_secrets)
    if isinstance(value, tuple):
        return tuple(_redact_arg(item, extra_secrets) for item in value)
    if isinstance(value, list):
        return [_redact_arg(item, extra_secrets) for item in value]
    if isinstance(value, dict):
        return {k: _redact_arg(v, extra_secrets) for k, v in value.items()}
    return value


class SecretRedactingFilter(logging.Filter):
    """Logging filter that redacts Discord webhook URLs before formatting."""

    def __init__(self, extra_secrets: Sequence[str] = ()) -> None:
        super().__init__()
        self._extra_secrets = tuple(s for s in extra_secrets if s)

    def filter(self, record: logging.LogRecord) -> bool:
        if isinstance(record.msg, str):
            record.msg = redact_secrets(record.msg, extra_secrets=self._extra_secrets)
        if record.args:
            record.args = _redact_arg(record.args, self._extra_secrets)
        return True


class RedactingFormatter(logging.Formatter):
    """Formatter that also redacts secrets in formatted messages and tracebacks."""

    def __init__(
        self,
        fmt: str = LOG_FORMAT,
        extra_secrets: Sequence[str] = (),
    ) -> None:
        super().__init__(fmt=fmt)
        self._extra_secrets = tuple(s for s in extra_secrets if s)

    def format(self, record: logging.LogRecord) -> str:
        rendered = super().format(record)
        return redact_secrets(rendered, extra_secrets=self._extra_secrets)


def resolve_symbol_log_level(decision: str, watchlist_size: int) -> int:
    """Choose text-log severity automatically based on decision and watchlist size.

    When ``watchlist_size <= AUTO_INFO_WATCHLIST_THRESHOLD`` (15), quiet symbols
    (``NO_SIGNAL``) are logged at ``INFO``. Above that threshold, quiet symbols drop
    to ``DEBUG`` so console and daily logs stay focused on signals, blocks, and issues.
    """
    if decision in _WARNING_DECISIONS:
        return logging.WARNING
    if decision in _ACTIONABLE_INFO_DECISIONS:
        return logging.INFO
    if watchlist_size <= AUTO_INFO_WATCHLIST_THRESHOLD:
        return logging.INFO
    return logging.DEBUG


def close_scanner_logging_handlers() -> None:
    """Close and detach handlers previously registered by ``configure_scanner_logging``."""
    root = logging.getLogger()
    for handler in list(root.handlers):
        if getattr(handler, "_schwab_radar_handler", False):
            root.removeHandler(handler)
            try:
                handler.flush()
                handler.close()
            except Exception:
                pass


def configure_scanner_logging(
    log_dir: str | Path | None = DEFAULT_LOG_DIR,
    log_level: str = "INFO",
    retention_days: int = 30,
    enable_file_log: bool = True,
    extra_secrets: Sequence[str] = (),
) -> Path | None:
    """Configure console + optional daily rotating file logging with secret redaction.

    Returns the text log file path if file logging is enabled, else ``None``.
    """
    normalized_level = log_level.strip().upper()
    numeric_level = logging.getLevelName(normalized_level)
    if not isinstance(numeric_level, int):
        raise ValueError(f"Unsupported log level '{log_level}'.")

    close_scanner_logging_handlers()

    root = logging.getLogger()
    root.setLevel(numeric_level)

    redacting_filter = SecretRedactingFilter(extra_secrets=extra_secrets)
    formatter = RedactingFormatter(fmt=LOG_FORMAT, extra_secrets=extra_secrets)

    console_handler = logging.StreamHandler()
    console_handler.setLevel(numeric_level)
    console_handler.setFormatter(formatter)
    console_handler.addFilter(redacting_filter)
    setattr(console_handler, "_schwab_radar_handler", True)
    root.addHandler(console_handler)

    text_log_path: Path | None = None
    if enable_file_log and log_dir is not None:
        resolved_dir = Path(log_dir)
        resolved_dir.mkdir(parents=True, exist_ok=True)
        text_log_path = resolved_dir / DEFAULT_TEXT_LOG_NAME
        file_handler = TimedRotatingFileHandler(
            filename=text_log_path,
            when="midnight",
            interval=1,
            backupCount=max(0, int(retention_days)),
            encoding="utf-8",
        )
        file_handler.setLevel(numeric_level)
        file_handler.setFormatter(formatter)
        file_handler.addFilter(redacting_filter)
        setattr(file_handler, "_schwab_radar_handler", True)
        root.addHandler(file_handler)

    return text_log_path


def _to_iso_utc(value: datetime | pd.Timestamp | None) -> str | None:
    if value is None:
        return None
    if isinstance(value, pd.Timestamp):
        if pd.isna(value):
            return None
        ts = value.tz_localize("UTC") if value.tzinfo is None else value.tz_convert("UTC")
        return ts.to_pydatetime().isoformat()
    dt = value.replace(tzinfo=timezone.utc) if value.tzinfo is None else value.astimezone(timezone.utc)
    return dt.isoformat()


def _clean_float(value: float | None) -> float | None:
    if value is None:
        return None
    numeric = float(value)
    return numeric if math.isfinite(numeric) else None


@dataclass(frozen=True)
class SymbolEvaluationRecord:
    """Structured per-symbol audit snapshot emitted on each scan cycle."""

    cycle_id: str
    scanned_at_utc: datetime
    timeframe: str
    symbol: str
    dry_run: bool
    closed_bars: int
    bar_timestamp_utc: pd.Timestamp | None
    bar_close_utc: datetime | None
    bar_lag_seconds: float | None
    bar_close: float | None
    live_price: float | None
    daily_change_pct: float | None
    regime_symbol: str
    regime_bar_timestamp_utc: pd.Timestamp | None
    regime: int | None
    regime_label: str | None
    prob_calm: float | None
    prob_noisy: float | None
    prob_crash: float | None
    regime_allows_long: bool | None
    kalman_trend: float | None
    kalman_zscore: float | None
    trend_deviation_pct: float | None
    entry_zscore: float
    exit_zscore: float
    alert_on_exit: bool
    decision: str
    signal_type: str | None
    cooldown_hours: float
    cooldown_remaining_seconds: float | None
    error_message: str | None = None
    trade_action: str | None = None
    order_id: str | None = None
    order_status: str | None = None
    order_notional: float | None = None
    order_qty: float | None = None
    event_type: str = "symbol_evaluation"
    schema_version: int = AUDIT_SCHEMA_VERSION

    def to_dict(self) -> dict[str, Any]:
        """Serialize record into a JSON-safe dictionary with UTC ISO timestamps."""
        raw = asdict(self)
        raw["scanned_at_utc"] = _to_iso_utc(self.scanned_at_utc)
        raw["bar_timestamp_utc"] = _to_iso_utc(self.bar_timestamp_utc)
        raw["bar_close_utc"] = _to_iso_utc(self.bar_close_utc)
        raw["regime_bar_timestamp_utc"] = _to_iso_utc(self.regime_bar_timestamp_utc)
        for key in (
            "bar_lag_seconds",
            "bar_close",
            "live_price",
            "daily_change_pct",
            "prob_calm",
            "prob_noisy",
            "prob_crash",
            "kalman_trend",
            "kalman_zscore",
            "trend_deviation_pct",
            "entry_zscore",
            "exit_zscore",
            "cooldown_hours",
            "cooldown_remaining_seconds",
            "order_notional",
            "order_qty",
        ):
            raw[key] = _clean_float(raw[key])
        if raw["error_message"]:
            raw["error_message"] = redact_secrets(str(raw["error_message"]))
        return raw


@dataclass(frozen=True)
class HeartbeatAuditRecord:
    """Structured audit record for daily pre-market heartbeat checks."""

    checked_at_utc: datetime
    healthy: bool
    token_status: str
    spy_price: float | None
    api_latency_ms: float | None
    market_open_today: bool | None
    timeframe: str
    dry_run: bool
    error_message: str | None = None
    provider: str | None = None
    refresh_token_remaining_hours: float | None = None
    paper_equity: float | None = None
    paper_open_positions: int | None = None
    event_type: str = "heartbeat"
    schema_version: int = AUDIT_SCHEMA_VERSION

    def to_dict(self) -> dict[str, Any]:
        """Serialize heartbeat record into a JSON-safe dictionary."""
        raw = asdict(self)
        raw["checked_at_utc"] = _to_iso_utc(self.checked_at_utc)
        raw["spy_price"] = _clean_float(self.spy_price)
        raw["api_latency_ms"] = _clean_float(self.api_latency_ms)
        raw["refresh_token_remaining_hours"] = _clean_float(self.refresh_token_remaining_hours)
        raw["paper_equity"] = _clean_float(self.paper_equity)
        if raw["error_message"]:
            raw["error_message"] = redact_secrets(str(raw["error_message"]))
        return raw


class JsonlAuditWriter:
    """Append-only JSON Lines writer for structured scanner audit events."""

    def __init__(
        self,
        path: str | Path,
        *,
        monthly_rotation: bool = False,
        retention_months: int = 12,
    ) -> None:
        self.path = Path(path)
        self.monthly_rotation = monthly_rotation
        self.retention_months = max(1, int(retention_months))
        self._last_pruned_month: str | None = None

    def _target_path(self, record: SymbolEvaluationRecord | HeartbeatAuditRecord) -> Path:
        if not self.monthly_rotation:
            return self.path
        ts = getattr(record, "scanned_at_utc", None) or getattr(record, "checked_at_utc", None)
        if isinstance(ts, datetime):
            dt_utc = ts.replace(tzinfo=timezone.utc) if ts.tzinfo is None else ts.astimezone(timezone.utc)
        else:
            dt_utc = datetime.now(timezone.utc)
        month_tag = dt_utc.strftime("%Y-%m")
        return self.path.with_name(f"{self.path.stem}_{month_tag}{self.path.suffix}")

    def _prune_old_months(self, current_month_tag: str) -> None:
        if self._last_pruned_month == current_month_tag or not self.path.parent.exists():
            return
        self._last_pruned_month = current_month_tag
        pattern = f"{self.path.stem}_[0-9][0-9][0-9][0-9]-[0-9][0-9]{self.path.suffix}"
        files = sorted(self.path.parent.glob(pattern))
        excess = len(files) - self.retention_months
        for old_file in files[: max(0, excess)]:
            try:
                old_file.unlink(missing_ok=True)
            except OSError:
                pass

    def write_record(self, record: SymbolEvaluationRecord | HeartbeatAuditRecord) -> bool:
        """Append one audit record as a UTF-8 JSON line; never raises on I/O errors."""
        try:
            payload = json.dumps(record.to_dict(), ensure_ascii=False, allow_nan=False)
            target = self._target_path(record)
            target.parent.mkdir(parents=True, exist_ok=True)
            with target.open("a", encoding="utf-8") as fh:
                fh.write(payload + "\n")
                fh.flush()
            if self.monthly_rotation:
                month_tag = target.stem.rsplit("_", 1)[-1]
                self._prune_old_months(month_tag)
            return True
        except Exception as exc:
            logger.warning("Failed writing audit record to '%s': %s", self.path, exc)
            return False
