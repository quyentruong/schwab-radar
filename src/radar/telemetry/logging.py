"""Rotating text logging and secret redaction helpers."""

from __future__ import annotations

import logging
import re
from logging.handlers import TimedRotatingFileHandler
from pathlib import Path
from typing import Any, Sequence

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
DECISION_HOLD_BULL_RIDE = "HOLD_BULL_RIDE"
DECISION_BLOCKED_HMM_CRASH = "BLOCKED_HMM_CRASH"
DECISION_BLOCKED_SHOCK_GUARD = "BLOCKED_SHOCK_GUARD"
DECISION_BLOCKED_EARNINGS_BLACKOUT = "BLOCKED_EARNINGS_BLACKOUT"
DECISION_BLOCKED_BAD_NEWS = "BLOCKED_BAD_NEWS"
DECISION_BLOCKED_MACRO_SHIELD = "BLOCKED_MACRO_SHIELD"
DECISION_BLOCKED_MARKET_STRESS = "BLOCKED_MARKET_STRESS"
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
        DECISION_HOLD_BULL_RIDE,
        DECISION_BLOCKED_HMM_CRASH,
        DECISION_BLOCKED_SHOCK_GUARD,
        DECISION_BLOCKED_EARNINGS_BLACKOUT,
        DECISION_BLOCKED_BAD_NEWS,
        DECISION_BLOCKED_MACRO_SHIELD,
        DECISION_BLOCKED_MARKET_STRESS,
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
    """Choose text-log severity automatically based on decision and watchlist size."""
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
    """Configure console + optional daily rotating file logging with secret redaction."""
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
