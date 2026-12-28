"""Execution engines (Alpaca Paper-only auto-trading)."""

from __future__ import annotations

from radar.execution.alpaca_paper import (
    AlpacaPaperTrader,
    _extract_alpaca_error,
    _optional_float,
    _safe_float,
    build_client_order_id,
)
from radar.execution.models import (
    DEFAULT_FIXED_ORDER_NOTIONAL,
    DEFAULT_MAX_OPEN_POSITIONS,
    DEFAULT_MIN_CASH_RESERVE_PCT,
    DEFAULT_POSITION_PCT,
    SUPPORTED_CRASH_EXIT_POLICIES,
    PaperAccountSnapshot,
    PaperPosition,
    PaperTradingConfig,
    TradeExecutionResult,
    UNFILLED_TERMINAL_ORDER_STATUSES,
)

__all__ = [
    "AlpacaPaperTrader",
    "DEFAULT_FIXED_ORDER_NOTIONAL",
    "DEFAULT_MAX_OPEN_POSITIONS",
    "DEFAULT_MIN_CASH_RESERVE_PCT",
    "DEFAULT_POSITION_PCT",
    "PaperAccountSnapshot",
    "PaperPosition",
    "PaperTradingConfig",
    "SUPPORTED_CRASH_EXIT_POLICIES",
    "TradeExecutionResult",
    "UNFILLED_TERMINAL_ORDER_STATUSES",
    "_extract_alpaca_error",
    "_optional_float",
    "_safe_float",
    "build_client_order_id",
]
