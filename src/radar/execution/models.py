"""Configuration and result models for Alpaca Paper auto-trading."""

from __future__ import annotations

from dataclasses import dataclass

SUPPORTED_CRASH_EXIT_POLICIES: tuple[str, ...] = ("profitable", "all", "none")
DEFAULT_FIXED_ORDER_NOTIONAL = 2000.0
DEFAULT_POSITION_PCT = 0.10
DEFAULT_MAX_OPEN_POSITIONS = 5
DEFAULT_MIN_CASH_RESERVE_PCT = 0.05
DEFAULT_FILL_POLL_TIMEOUT_SECONDS = 4.0
DEFAULT_FILL_POLL_INTERVAL_SECONDS = 0.5
UNFILLED_TERMINAL_ORDER_STATUSES: frozenset[str] = frozenset(
    {"canceled", "expired", "rejected", "suspended"}
)


@dataclass(frozen=True)
class PaperTradingConfig:
    """Configuration & risk parameters for Alpaca Paper Trading."""

    enabled: bool = False
    fixed_notional: float | None = DEFAULT_FIXED_ORDER_NOTIONAL
    position_pct: float | None = None
    max_open_positions: int = DEFAULT_MAX_OPEN_POSITIONS
    min_cash_reserve_pct: float = DEFAULT_MIN_CASH_RESERVE_PCT
    order_type: str = "market"
    time_in_force: str = "day"
    crash_exit_policy: str = "profitable"  # "profitable", "all", or "none"
    dry_run: bool = False
    fill_poll_timeout_seconds: float = DEFAULT_FILL_POLL_TIMEOUT_SECONDS
    fill_poll_interval_seconds: float = DEFAULT_FILL_POLL_INTERVAL_SECONDS

    def __post_init__(self) -> None:
        if self.crash_exit_policy not in SUPPORTED_CRASH_EXIT_POLICIES:
            raise ValueError(
                f"Unsupported crash_exit_policy '{self.crash_exit_policy}'. "
                f"Expected one of {SUPPORTED_CRASH_EXIT_POLICIES}."
            )
        if self.fixed_notional is not None and self.fixed_notional <= 0:
            raise ValueError("fixed_notional must be positive.")
        if self.position_pct is not None and not (0 < self.position_pct <= 1.0):
            raise ValueError("position_pct must be in (0, 1.0].")
        if self.max_open_positions < 1:
            raise ValueError("max_open_positions must be >= 1.")
        if not (0.0 <= self.min_cash_reserve_pct < 1.0):
            raise ValueError("min_cash_reserve_pct must be in [0.0, 1.0).")
        if self.fill_poll_timeout_seconds < 0:
            raise ValueError("fill_poll_timeout_seconds must be >= 0.")
        if self.fill_poll_interval_seconds <= 0:
            raise ValueError("fill_poll_interval_seconds must be positive.")


@dataclass(frozen=True)
class PaperPosition:
    """Normalized open position from Alpaca Paper ``/v2/positions``."""

    symbol: str
    qty: float
    market_value: float
    avg_entry_price: float
    current_price: float
    unrealized_pl: float
    unrealized_plpc: float


@dataclass(frozen=True)
class PaperAccountSnapshot:
    """Point-in-time Alpaca Paper account & open positions snapshot."""

    equity: float
    cash: float
    buying_power: float
    last_equity: float
    daily_pnl: float
    daily_pnl_pct: float
    positions: dict[str, PaperPosition]
    open_order_symbols: frozenset[str] = frozenset()


@dataclass(frozen=True)
class TradeExecutionResult:
    """Structured outcome of an automated paper-trade attempt or skip."""

    action: str  # "BUY_SUBMITTED", "EXIT_SUBMITTED", "CRASH_TP_SUBMITTED", "SKIPPED", "FAILED", "DRY_RUN"
    symbol: str
    side: str  # "BUY" or "SELL"
    executed: bool
    order_id: str | None = None
    client_order_id: str | None = None
    status: str | None = None
    notional: float | None = None
    qty: float | None = None
    filled_avg_price: float | None = None
    filled_qty: float | None = None
    reference_price: float | None = None
    reason: str | None = None
    unrealized_pl: float | None = None
    unrealized_plpc: float | None = None
    account_equity: float | None = None
    account_cash: float | None = None
    open_positions_count: int | None = None
