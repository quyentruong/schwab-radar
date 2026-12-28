"""Alpaca Paper Auto-Trading execution engine for ``schwab-radar``.

Strict Paper-Only Safety Guarantee:
    This module ONLY connects to ``https://paper-api.alpaca.markets`` and
    refuses initialization if pointed at any live brokerage endpoint.
"""

from __future__ import annotations

import logging
import math
import time
from datetime import datetime, timezone
from typing import Any, Sequence

import pandas as pd
import requests

from radar.data import (
    ALPACA_PAPER_TRADING_BASE_URL,
    AlpacaConfig,
    AuthenticationError,
    ConfigurationError,
)
from radar.execution.models import (
    DEFAULT_POSITION_PCT,
    UNFILLED_TERMINAL_ORDER_STATUSES,
    PaperAccountSnapshot,
    PaperPosition,
    PaperTradingConfig,
    TradeExecutionResult,
)

logger = logging.getLogger(__name__)

_TERMINAL_ORDER_STATUSES: frozenset[str] = (
    UNFILLED_TERMINAL_ORDER_STATUSES
    | frozenset({"filled", "replaced", "done_for_day", "stopped"})
)


def _safe_float(value: Any, default: float = 0.0) -> float:
    try:
        numeric = float(value)
    except (TypeError, ValueError):
        return default
    return numeric if math.isfinite(numeric) else default


def _optional_float(value: Any) -> float | None:
    if value is None or isinstance(value, bool):
        return None
    try:
        numeric = float(value)
    except (TypeError, ValueError):
        return None
    return numeric if math.isfinite(numeric) else None


def _extract_alpaca_error(resp: Any) -> str:
    status_code = getattr(resp, "status_code", "?")
    try:
        data = resp.json()
        if isinstance(data, dict) and data.get("message"):
            return f"HTTP {status_code}: {data['message']}"
    except Exception:
        pass
    text = str(getattr(resp, "text", "") or "").strip()
    return f"HTTP {status_code}: {text[:240] or 'Unknown Alpaca error'}"


def build_client_order_id(symbol: str, side: str, bar_ts: pd.Timestamp | datetime) -> str:
    """Build an idempotent <=48-char ``client_order_id`` for Alpaca orders."""
    if isinstance(bar_ts, pd.Timestamp):
        ts_utc = (
            bar_ts.tz_localize("UTC")
            if bar_ts.tzinfo is None
            else bar_ts.tz_convert("UTC")
        )
        stamp = ts_utc.strftime("%Y%m%dT%H%M%SZ")
    else:
        dt_utc = (
            bar_ts.replace(tzinfo=timezone.utc)
            if bar_ts.tzinfo is None
            else bar_ts.astimezone(timezone.utc)
        )
        stamp = dt_utc.strftime("%Y%m%dT%H%M%SZ")
    clean_sym = "".join(
        ch for ch in symbol.strip().upper() if ch.isalnum() or ch in ".-_"
    )[:16]
    clean_side = side.strip().upper()[:6]
    return f"radar-{clean_sym}-{clean_side}-{stamp}"[:48]


class AlpacaPaperTrader:
    """Executes risk-guarded BUY / EXIT / Crash-Take-Profit orders on Alpaca Paper API."""

    def __init__(
        self,
        alpaca_config: AlpacaConfig,
        trading_config: PaperTradingConfig,
        session: requests.Session | None = None,
        timeout: float = 15.0,
        max_retries: int = 2,
    ) -> None:
        clean_url = alpaca_config.trading_base_url.strip().rstrip("/")
        if clean_url != ALPACA_PAPER_TRADING_BASE_URL:
            raise ConfigurationError(
                "Safety guard blocked AlpacaPaperTrader: trading_base_url must be "
                f"'{ALPACA_PAPER_TRADING_BASE_URL}', got '{clean_url}'."
            )
        self.alpaca_config = alpaca_config
        self.trading_config = trading_config
        self.base_url = clean_url
        self.timeout = timeout
        self.max_retries = max(1, max_retries)
        self._owns_session = session is None
        self._session = session or requests.Session()

    def close(self) -> None:
        """Close the owned HTTP session."""
        if self._owns_session:
            close_fn = getattr(self._session, "close", None)
            if callable(close_fn):
                close_fn()

    def _headers(self) -> dict[str, str]:
        return {
            "APCA-API-KEY-ID": self.alpaca_config.api_key,
            "APCA-API-SECRET-KEY": self.alpaca_config.api_secret,
            "Accept": "application/json",
            "Content-Type": "application/json",
        }

    def _request(
        self,
        method: str,
        path: str,
        *,
        params: dict[str, Any] | None = None,
        json_body: dict[str, Any] | None = None,
    ) -> requests.Response:
        url = f"{self.base_url}{path}"
        last_exc: Exception | None = None
        for attempt in range(self.max_retries):
            try:
                resp = self._session.request(
                    method=method,
                    url=url,
                    headers=self._headers(),
                    params=params,
                    json=json_body,
                    timeout=self.timeout,
                )
            except requests.RequestException as exc:
                last_exc = exc
                if attempt + 1 < self.max_retries:
                    wait_sec = 0.5 * (2**attempt)
                    logger.warning(
                        "Alpaca Paper network error (%s %s: %s). Retrying in %.1fs...",
                        method,
                        path,
                        exc,
                        wait_sec,
                    )
                    time.sleep(wait_sec)
                    continue
                raise RuntimeError(
                    f"Alpaca paper request error ({method} {path}): {exc}"
                ) from exc

            if resp.status_code in (401, 403):
                raise AuthenticationError(
                    f"Alpaca Paper API authentication rejected request ({method} {path}): "
                    f"{_extract_alpaca_error(resp)}"
                )

            if (
                resp.status_code in (429, 500, 502, 503, 504)
                and attempt + 1 < self.max_retries
            ):
                retry_after_raw = getattr(resp, "headers", {}).get("Retry-After")
                try:
                    wait_sec = (
                        max(0.0, min(float(retry_after_raw), 60.0))
                        if retry_after_raw is not None
                        else 0.5 * (2**attempt)
                    )
                except (TypeError, ValueError):
                    wait_sec = 0.5 * (2**attempt)
                logger.warning(
                    "Alpaca Paper transient HTTP %s on %s %s. Retrying in %.1fs...",
                    resp.status_code,
                    method,
                    path,
                    wait_sec,
                )
                time.sleep(wait_sec)
                continue
            return resp

        raise RuntimeError(f"Alpaca paper request failed ({method} {path}): {last_exc}")

    @staticmethod
    def _parse_json_payload(
        resp: Any, expected_type: type[dict] | type[list], context: str
    ) -> Any:
        try:
            payload = resp.json()
        except ValueError as exc:
            raise RuntimeError(
                f"Invalid JSON in Alpaca Paper response ({context}): {exc}"
            ) from exc
        if not isinstance(payload, expected_type):
            raise RuntimeError(
                f"Unexpected JSON payload type in Alpaca Paper response ({context}): "
                f"expected {expected_type.__name__}, got {type(payload).__name__}."
            )
        return payload

    def _wait_for_order_fill(self, order: dict[str, Any]) -> dict[str, Any]:
        """Poll ``GET /v2/orders/{id}`` briefly so market orders report ``filled_avg_price``.

        Fail-open: network/HTTP/JSON errors during polling return the latest known
        order payload without marking an already-submitted order as FAILED.
        """
        latest = order
        timeout_sec = self.trading_config.fill_poll_timeout_seconds
        interval_sec = self.trading_config.fill_poll_interval_seconds
        order_id = str(latest.get("id") or "").strip()
        status = str(latest.get("status") or "").strip().lower()
        if (
            timeout_sec <= 0
            or not order_id
            or status in _TERMINAL_ORDER_STATUSES
        ):
            return latest

        deadline = time.monotonic() + timeout_sec
        while time.monotonic() < deadline:
            remaining = deadline - time.monotonic()
            sleep_sec = min(interval_sec, max(0.0, remaining))
            if sleep_sec > 0:
                time.sleep(sleep_sec)
            try:
                resp = self._request("GET", f"/v2/orders/{order_id}")
            except Exception as exc:
                logger.warning(
                    "Alpaca Paper fill poll failed for order %s (%s); keeping status '%s'.",
                    order_id[:16],
                    exc,
                    latest.get("status"),
                )
                return latest
            if resp.status_code >= 400:
                logger.warning(
                    "Alpaca Paper fill poll returned HTTP %s for order %s; keeping status '%s'.",
                    resp.status_code,
                    order_id[:16],
                    latest.get("status"),
                )
                return latest
            try:
                polled = self._parse_json_payload(
                    resp, dict, f"GET /v2/orders/{order_id}"
                )
            except RuntimeError as exc:
                logger.warning("%s", exc)
                return latest
            latest = polled
            status = str(latest.get("status") or "").strip().lower()
            if status in _TERMINAL_ORDER_STATUSES:
                return latest

        return latest

    def get_account_snapshot(
        self, *, include_open_orders: bool = True
    ) -> PaperAccountSnapshot:
        """Fetch current Paper account equity, cash, positions, and pending order symbols."""
        acc_resp = self._request("GET", "/v2/account")
        if acc_resp.status_code >= 400:
            raise RuntimeError(
                f"Failed fetching Alpaca paper account: {_extract_alpaca_error(acc_resp)}"
            )
        acc = self._parse_json_payload(acc_resp, dict, "GET /v2/account")

        pos_resp = self._request("GET", "/v2/positions")
        if pos_resp.status_code >= 400:
            raise RuntimeError(
                f"Failed fetching Alpaca paper positions: {_extract_alpaca_error(pos_resp)}"
            )
        raw_positions = self._parse_json_payload(pos_resp, list, "GET /v2/positions")

        positions: dict[str, PaperPosition] = {}
        for item in raw_positions:
            if not isinstance(item, dict):
                continue
            sym = str(item.get("symbol") or "").strip().upper()
            if not sym:
                continue
            positions[sym] = PaperPosition(
                symbol=sym,
                qty=_safe_float(item.get("qty")),
                market_value=_safe_float(item.get("market_value")),
                avg_entry_price=_safe_float(item.get("avg_entry_price")),
                current_price=_safe_float(item.get("current_price")),
                unrealized_pl=_safe_float(item.get("unrealized_pl")),
                unrealized_plpc=_safe_float(item.get("unrealized_plpc")),
            )

        open_order_symbols: set[str] = set()
        if include_open_orders:
            ord_resp = self._request(
                "GET", "/v2/orders", params={"status": "open", "limit": 100}
            )
            if ord_resp.status_code < 400:
                try:
                    raw_orders = self._parse_json_payload(
                        ord_resp, list, "GET /v2/orders"
                    )
                except RuntimeError as exc:
                    logger.warning("%s", exc)
                    raw_orders = []
                for item in raw_orders:
                    if isinstance(item, dict) and item.get("symbol"):
                        open_order_symbols.add(str(item["symbol"]).strip().upper())

        equity = _safe_float(acc.get("equity"))
        cash = _safe_float(acc.get("cash"))
        buying_power = _safe_float(acc.get("buying_power"), default=cash)
        last_equity = _safe_float(acc.get("last_equity"), default=equity)
        daily_pnl = equity - last_equity
        daily_pnl_pct = (daily_pnl / last_equity * 100.0) if last_equity > 0 else 0.0

        return PaperAccountSnapshot(
            equity=equity,
            cash=cash,
            buying_power=buying_power,
            last_equity=last_equity,
            daily_pnl=daily_pnl,
            daily_pnl_pct=daily_pnl_pct,
            positions=positions,
            open_order_symbols=frozenset(open_order_symbols),
        )

    def _compute_target_notional(self, snapshot: PaperAccountSnapshot) -> float:
        if self.trading_config.position_pct is not None:
            return round(snapshot.equity * self.trading_config.position_pct, 2)
        if self.trading_config.fixed_notional is not None:
            return round(self.trading_config.fixed_notional, 2)
        return round(snapshot.equity * DEFAULT_POSITION_PCT, 2)

    def execute_buy(
        self,
        *,
        symbol: str,
        bar_timestamp: pd.Timestamp | datetime,
        reference_price: float | None = None,
        snapshot: PaperAccountSnapshot | None = None,
    ) -> TradeExecutionResult:
        """Place a risk-checked BUY order on Alpaca Paper, or return a clear SKIP/FAIL result."""
        clean_sym = symbol.strip().upper()
        try:
            snap = snapshot or self.get_account_snapshot(include_open_orders=True)
        except Exception as exc:
            return TradeExecutionResult(
                action="FAILED",
                symbol=clean_sym,
                side="BUY",
                executed=False,
                reason=str(exc),
            )

        if clean_sym in snap.positions:
            pos = snap.positions[clean_sym]
            return TradeExecutionResult(
                action="SKIPPED",
                symbol=clean_sym,
                side="BUY",
                executed=False,
                reason=f"Already holding {pos.qty:g} sh (P&L ${pos.unrealized_pl:+.2f})",
                account_equity=snap.equity,
                account_cash=snap.cash,
                open_positions_count=len(snap.positions),
            )

        if clean_sym in snap.open_order_symbols:
            return TradeExecutionResult(
                action="SKIPPED",
                symbol=clean_sym,
                side="BUY",
                executed=False,
                reason="Pending open order already exists",
                account_equity=snap.equity,
                account_cash=snap.cash,
                open_positions_count=len(snap.positions),
            )

        effective_open_count = len(set(snap.positions) | set(snap.open_order_symbols))
        if effective_open_count >= self.trading_config.max_open_positions:
            return TradeExecutionResult(
                action="SKIPPED",
                symbol=clean_sym,
                side="BUY",
                executed=False,
                reason=(
                    f"Max open positions/orders reached "
                    f"({effective_open_count}/{self.trading_config.max_open_positions})"
                ),
                account_equity=snap.equity,
                account_cash=snap.cash,
                open_positions_count=effective_open_count,
            )

        target_notional = self._compute_target_notional(snap)
        reserve_cash = snap.equity * self.trading_config.min_cash_reserve_pct
        spendable_cash = max(0.0, snap.cash - reserve_cash)
        if spendable_cash < 1.0 or target_notional > spendable_cash:
            return TradeExecutionResult(
                action="SKIPPED",
                symbol=clean_sym,
                side="BUY",
                executed=False,
                notional=target_notional,
                reason=(
                    f"Insufficient cash: need ${target_notional:,.2f}, "
                    f"spendable ${spendable_cash:,.2f} (reserve {self.trading_config.min_cash_reserve_pct * 100:.0f}%)"
                ),
                account_equity=snap.equity,
                account_cash=snap.cash,
                open_positions_count=len(snap.positions),
            )

        client_order_id = build_client_order_id(clean_sym, "BUY", bar_timestamp)
        if self.trading_config.dry_run:
            return TradeExecutionResult(
                action="DRY_RUN",
                symbol=clean_sym,
                side="BUY",
                executed=False,
                client_order_id=client_order_id,
                status="dry_run",
                notional=target_notional,
                reason=f"Dry-run: would BUY ${target_notional:,.2f} of {clean_sym}",
                account_equity=snap.equity,
                account_cash=snap.cash,
                open_positions_count=len(snap.positions),
            )

        payload: dict[str, Any] = {
            "symbol": clean_sym,
            "side": "buy",
            "type": self.trading_config.order_type,
            "time_in_force": self.trading_config.time_in_force,
            "notional": str(round(target_notional, 2)),
            "client_order_id": client_order_id,
        }
        try:
            resp = self._request("POST", "/v2/orders", json_body=payload)
        except Exception as exc:
            return TradeExecutionResult(
                action="FAILED",
                symbol=clean_sym,
                side="BUY",
                executed=False,
                client_order_id=client_order_id,
                notional=target_notional,
                reason=str(exc),
                account_equity=snap.equity,
                account_cash=snap.cash,
                open_positions_count=len(snap.positions),
            )

        if resp.status_code == 422 and reference_price and reference_price > 0:
            err_lower = _extract_alpaca_error(resp).lower()
            if "fractionable" in err_lower:
                whole_shares = int(target_notional // reference_price)
                if whole_shares < 1:
                    return TradeExecutionResult(
                        action="SKIPPED",
                        symbol=clean_sym,
                        side="BUY",
                        executed=False,
                        client_order_id=client_order_id,
                        notional=target_notional,
                        reason=(
                            f"Asset {clean_sym} is not fractionable and 1 share "
                            f"(~${reference_price:,.2f}) exceeds target notional ${target_notional:,.2f}"
                        ),
                        account_equity=snap.equity,
                        account_cash=snap.cash,
                        open_positions_count=effective_open_count,
                    )
                qty_payload = {
                    "symbol": clean_sym,
                    "side": "buy",
                    "type": self.trading_config.order_type,
                    "time_in_force": self.trading_config.time_in_force,
                    "qty": str(whole_shares),
                    "client_order_id": client_order_id,
                }
                try:
                    resp = self._request("POST", "/v2/orders", json_body=qty_payload)
                except Exception as exc:
                    return TradeExecutionResult(
                        action="FAILED",
                        symbol=clean_sym,
                        side="BUY",
                        executed=False,
                        client_order_id=client_order_id,
                        qty=float(whole_shares),
                        reason=str(exc),
                        account_equity=snap.equity,
                        account_cash=snap.cash,
                        open_positions_count=effective_open_count,
                    )

        if resp.status_code >= 400:
            err_msg = _extract_alpaca_error(resp)
            if "client_order_id" in err_msg.lower() and "duplicate" in err_msg.lower():
                return TradeExecutionResult(
                    action="SKIPPED",
                    symbol=clean_sym,
                    side="BUY",
                    executed=False,
                    client_order_id=client_order_id,
                    notional=target_notional,
                    reason="Duplicate order prevented (client_order_id already submitted)",
                    account_equity=snap.equity,
                    account_cash=snap.cash,
                    open_positions_count=effective_open_count,
                )
            return TradeExecutionResult(
                action="FAILED",
                symbol=clean_sym,
                side="BUY",
                executed=False,
                client_order_id=client_order_id,
                notional=target_notional,
                reason=err_msg,
                account_equity=snap.equity,
                account_cash=snap.cash,
                open_positions_count=effective_open_count,
            )

        try:
            order = self._parse_json_payload(resp, dict, f"POST /v2/orders {clean_sym}")
        except RuntimeError as exc:
            return TradeExecutionResult(
                action="FAILED",
                symbol=clean_sym,
                side="BUY",
                executed=False,
                client_order_id=client_order_id,
                notional=target_notional,
                reference_price=reference_price,
                reason=str(exc),
                account_equity=snap.equity,
                account_cash=snap.cash,
                open_positions_count=effective_open_count,
            )

        order = self._wait_for_order_fill(order)
        order_status = str(order.get("status") or "accepted")
        filled_avg_price = _optional_float(order.get("filled_avg_price"))
        filled_qty = _optional_float(order.get("filled_qty"))
        submitted_notional = _optional_float(order.get("notional"))
        submitted_qty = _optional_float(order.get("qty"))

        valid_fill_price = (
            filled_avg_price
            if (filled_avg_price is not None and filled_avg_price > 0)
            else None
        )
        valid_fill_qty = (
            filled_qty if (filled_qty is not None and filled_qty > 0) else None
        )
        if (
            order_status.strip().lower() in UNFILLED_TERMINAL_ORDER_STATUSES
            and valid_fill_qty is None
        ):
            return TradeExecutionResult(
                action="FAILED",
                symbol=clean_sym,
                side="BUY",
                executed=False,
                order_id=str(order.get("id") or ""),
                client_order_id=str(order.get("client_order_id") or client_order_id),
                status=order_status,
                notional=submitted_notional or target_notional,
                qty=submitted_qty,
                reference_price=reference_price,
                reason=f"Order {order_status}",
                account_equity=snap.equity,
                account_cash=snap.cash,
                open_positions_count=effective_open_count,
            )

        if valid_fill_price is not None and valid_fill_qty is not None:
            effective_notional = round(valid_fill_qty * valid_fill_price, 2)
            reason_msg = (
                f"Filled Paper BUY {valid_fill_qty:g} sh @ ${valid_fill_price:,.2f} "
                f"(${effective_notional:,.2f})"
            )
        else:
            effective_notional = submitted_notional
            if (
                effective_notional is None
                and submitted_qty is not None
                and reference_price
            ):
                effective_notional = round(submitted_qty * reference_price, 2)
            if effective_notional is None:
                effective_notional = target_notional
            reason_msg = f"Submitted Paper BUY ~${effective_notional:,.2f}"

        return TradeExecutionResult(
            action="BUY_SUBMITTED",
            symbol=clean_sym,
            side="BUY",
            executed=True,
            order_id=str(order.get("id") or ""),
            client_order_id=str(order.get("client_order_id") or client_order_id),
            status=order_status,
            notional=effective_notional,
            qty=valid_fill_qty if valid_fill_qty is not None else submitted_qty,
            filled_avg_price=valid_fill_price,
            filled_qty=valid_fill_qty,
            reference_price=reference_price,
            reason=reason_msg,
            account_equity=snap.equity,
            account_cash=max(0.0, snap.cash - effective_notional),
            open_positions_count=effective_open_count + 1,
        )

    def execute_exit(
        self,
        *,
        symbol: str,
        bar_timestamp: pd.Timestamp | datetime,
        reason: str = "Kalman exit threshold",
        snapshot: PaperAccountSnapshot | None = None,
        action_label: str = "EXIT_SUBMITTED",
    ) -> TradeExecutionResult | None:
        """Close an existing Alpaca Paper position for ``symbol``."""
        clean_sym = symbol.strip().upper()
        try:
            snap = snapshot or self.get_account_snapshot(include_open_orders=True)
        except Exception as exc:
            return TradeExecutionResult(
                action="FAILED",
                symbol=clean_sym,
                side="SELL",
                executed=False,
                reason=str(exc),
            )

        pos = snap.positions.get(clean_sym)
        if pos is None or pos.qty <= 0:
            return None

        if clean_sym in snap.open_order_symbols:
            return TradeExecutionResult(
                action="SKIPPED",
                symbol=clean_sym,
                side="SELL",
                executed=False,
                qty=pos.qty,
                notional=pos.market_value,
                unrealized_pl=pos.unrealized_pl,
                unrealized_plpc=pos.unrealized_plpc,
                reason="Pending open order already exists",
                account_equity=snap.equity,
                account_cash=snap.cash,
                open_positions_count=len(snap.positions),
            )

        client_order_id = build_client_order_id(clean_sym, "SELL", bar_timestamp)
        if self.trading_config.dry_run:
            return TradeExecutionResult(
                action="DRY_RUN",
                symbol=clean_sym,
                side="SELL",
                executed=False,
                client_order_id=client_order_id,
                status="dry_run",
                qty=pos.qty,
                notional=pos.market_value,
                unrealized_pl=pos.unrealized_pl,
                unrealized_plpc=pos.unrealized_plpc,
                reason=f"Dry-run: would close {pos.qty:g} sh ({reason}, P&L ${pos.unrealized_pl:+.2f})",
                account_equity=snap.equity,
                account_cash=snap.cash,
                open_positions_count=len(snap.positions),
            )

        try:
            resp = self._request("DELETE", f"/v2/positions/{clean_sym}")
        except Exception as exc:
            return TradeExecutionResult(
                action="FAILED",
                symbol=clean_sym,
                side="SELL",
                executed=False,
                client_order_id=client_order_id,
                qty=pos.qty,
                notional=pos.market_value,
                unrealized_pl=pos.unrealized_pl,
                unrealized_plpc=pos.unrealized_plpc,
                reason=str(exc),
                account_equity=snap.equity,
                account_cash=snap.cash,
                open_positions_count=len(snap.positions),
            )

        if resp.status_code == 404:
            return None
        if resp.status_code >= 400:
            return TradeExecutionResult(
                action="FAILED",
                symbol=clean_sym,
                side="SELL",
                executed=False,
                client_order_id=client_order_id,
                qty=pos.qty,
                notional=pos.market_value,
                unrealized_pl=pos.unrealized_pl,
                unrealized_plpc=pos.unrealized_plpc,
                reason=_extract_alpaca_error(resp),
                account_equity=snap.equity,
                account_cash=snap.cash,
                open_positions_count=len(snap.positions),
            )

        try:
            order = self._parse_json_payload(
                resp, dict, f"DELETE /v2/positions/{clean_sym}"
            )
        except RuntimeError as exc:
            return TradeExecutionResult(
                action="FAILED",
                symbol=clean_sym,
                side="SELL",
                executed=False,
                client_order_id=client_order_id,
                qty=pos.qty,
                notional=pos.market_value,
                reference_price=pos.current_price if pos.current_price > 0 else None,
                unrealized_pl=pos.unrealized_pl,
                unrealized_plpc=pos.unrealized_plpc,
                reason=str(exc),
                account_equity=snap.equity,
                account_cash=snap.cash,
                open_positions_count=len(snap.positions),
            )
        order = self._wait_for_order_fill(order)
        order_status = str(order.get("status") or "accepted")
        filled_avg_price = _optional_float(order.get("filled_avg_price"))
        filled_qty = _optional_float(order.get("filled_qty"))
        valid_fill_price = (
            filled_avg_price
            if (filled_avg_price is not None and filled_avg_price > 0)
            else None
        )
        valid_fill_qty = (
            filled_qty if (filled_qty is not None and filled_qty > 0) else None
        )
        ref_price = pos.current_price if pos.current_price > 0 else None
        if (
            order_status.strip().lower() in UNFILLED_TERMINAL_ORDER_STATUSES
            and valid_fill_qty is None
        ):
            return TradeExecutionResult(
                action="FAILED",
                symbol=clean_sym,
                side="SELL",
                executed=False,
                order_id=str(order.get("id") or ""),
                client_order_id=str(order.get("client_order_id") or client_order_id),
                status=order_status,
                qty=pos.qty,
                notional=pos.market_value,
                reference_price=ref_price,
                unrealized_pl=pos.unrealized_pl,
                unrealized_plpc=pos.unrealized_plpc,
                reason=f"Order {order_status}",
                account_equity=snap.equity,
                account_cash=snap.cash,
                open_positions_count=len(snap.positions),
            )
        exit_qty = valid_fill_qty or _optional_float(order.get("qty")) or pos.qty
        exit_notional = (
            round(valid_fill_qty * valid_fill_price, 2)
            if (valid_fill_qty is not None and valid_fill_price is not None)
            else pos.market_value
        )
        return TradeExecutionResult(
            action=action_label,
            symbol=clean_sym,
            side="SELL",
            executed=True,
            order_id=str(order.get("id") or ""),
            client_order_id=str(order.get("client_order_id") or client_order_id),
            status=order_status,
            qty=exit_qty,
            notional=exit_notional,
            filled_avg_price=valid_fill_price,
            filled_qty=valid_fill_qty,
            reference_price=ref_price,
            unrealized_pl=pos.unrealized_pl,
            unrealized_plpc=pos.unrealized_plpc,
            reason=f"{reason} (est. P&L ${pos.unrealized_pl:+.2f} / {pos.unrealized_plpc * 100:+.2f}%)",
            account_equity=snap.equity,
            account_cash=snap.cash + exit_notional,
            open_positions_count=max(0, len(snap.positions) - 1),
        )

    def handle_crash_regime(
        self,
        *,
        watchlist: Sequence[str],
        bar_timestamp: pd.Timestamp | datetime,
        snapshot: PaperAccountSnapshot | None = None,
    ) -> list[TradeExecutionResult]:
        """Apply crash-regime policy to open positions in ``watchlist`` when SPY HMM == State 2."""
        policy = self.trading_config.crash_exit_policy
        if policy == "none":
            return []

        try:
            snap = snapshot or self.get_account_snapshot(include_open_orders=True)
        except Exception as exc:
            logger.warning(
                "Failed reading Alpaca Paper account during crash regime: %s", exc
            )
            return [
                TradeExecutionResult(
                    action="FAILED",
                    symbol="*",
                    side="SELL",
                    executed=False,
                    reason=str(exc),
                )
            ]
        allowed_syms = {s.strip().upper() for s in watchlist}
        results: list[TradeExecutionResult] = []

        for sym, pos in sorted(snap.positions.items()):
            if sym not in allowed_syms or pos.qty <= 0:
                continue
            if policy == "profitable" and pos.unrealized_pl <= 0:
                logger.info(
                    "HMM Crash (State 2): keeping underwater position %s (P&L $%.2f <= 0); blocking new buys.",
                    sym,
                    pos.unrealized_pl,
                )
                continue

            reason = (
                "HMM Crash Take-Profit (State 2)"
                if policy == "profitable"
                else "HMM Crash Protective Exit (State 2)"
            )
            res = self.execute_exit(
                symbol=sym,
                bar_timestamp=bar_timestamp,
                reason=reason,
                snapshot=snap,
                action_label=(
                    "CRASH_TP_SUBMITTED"
                    if policy == "profitable"
                    else "EXIT_SUBMITTED"
                ),
            )
            if res is not None:
                results.append(res)
                if res.executed:
                    updated_positions = dict(snap.positions)
                    updated_positions.pop(sym, None)
                    snap = PaperAccountSnapshot(
                        equity=snap.equity,
                        cash=snap.cash + pos.market_value,
                        buying_power=snap.buying_power + pos.market_value,
                        last_equity=snap.last_equity,
                        daily_pnl=snap.daily_pnl,
                        daily_pnl_pct=snap.daily_pnl_pct,
                        positions=updated_positions,
                        open_order_symbols=snap.open_order_symbols,
                    )

        return results
