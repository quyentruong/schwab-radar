"""Structured JSONL audit telemetry models and append-only writer."""

from __future__ import annotations

import json
import logging
import math
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd

from radar.telemetry.logging import AUDIT_SCHEMA_VERSION, redact_secrets

logger = logging.getLogger(__name__)


def _to_iso_utc(value: datetime | pd.Timestamp | None) -> str | None:
    if value is None:
        return None
    if isinstance(value, pd.Timestamp):
        if pd.isna(value):
            return None
        ts = value.tz_localize("UTC") if value.tzinfo is None else value.tz_convert("UTC")
        return ts.to_pydatetime().isoformat()
    dt = (
        value.replace(tzinfo=timezone.utc)
        if value.tzinfo is None
        else value.astimezone(timezone.utc)
    )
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
    param_source: str = "default"
    guard_reason: str | None = None
    bad_news_headline: str | None = None
    earnings_date: str | None = None
    macro_event: str | None = None
    base_exit_zscore: float | None = None
    bull_exit_active: bool = False
    is_owned_position: bool = False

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
            "base_exit_zscore",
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
        raw["refresh_token_remaining_hours"] = _clean_float(
            self.refresh_token_remaining_hours
        )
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

    def _target_path(
        self,
        record: SymbolEvaluationRecord | HeartbeatAuditRecord,
    ) -> Path:
        if not self.monthly_rotation:
            return self.path
        ts = getattr(record, "scanned_at_utc", None) or getattr(
            record, "checked_at_utc", None
        )
        if isinstance(ts, datetime):
            dt_utc = (
                ts.replace(tzinfo=timezone.utc)
                if ts.tzinfo is None
                else ts.astimezone(timezone.utc)
            )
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

    def write_record(
        self,
        record: SymbolEvaluationRecord | HeartbeatAuditRecord,
    ) -> bool:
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
