"""Discord Webhook embed builders and retry-capable notifier."""

from __future__ import annotations

import logging
import math
import time
from datetime import datetime, timezone
from typing import Any, Sequence

import pandas as pd
import requests

from radar.data import TIMEZONE_ET, ConfigurationError
from radar.execution import TradeExecutionResult
from radar.scanner.models import (
    DISCORD_COLOR_ALERT_RED,
    DISCORD_COLOR_CALM,
    DISCORD_COLOR_HEARTBEAT_OK,
    DISCORD_COLOR_NOISY,
    MARKET_CLOSE_ET,
    HeartbeatReport,
    RegimeSnapshot,
    SignalEvent,
)
from radar.telemetry import redact_secrets

logger = logging.getLogger(__name__)


def _format_trade_result_field(trade_result: TradeExecutionResult) -> dict[str, Any]:
    """Format an Alpaca Paper order/skip/fail outcome into a Discord Embed field."""
    lines: list[str] = [f"Action: **{trade_result.action}**"]
    if trade_result.order_id:
        lines.append(
            f"Order ID: `{trade_result.order_id[:16]}` (`{trade_result.status or 'accepted'}`)"
        )
    if trade_result.notional is not None:
        lines.append(f"Notional: `${trade_result.notional:,.2f}`")
    if trade_result.qty is not None:
        lines.append(f"Qty: `{trade_result.qty:g}` sh")
    if trade_result.unrealized_pl is not None:
        pct_str = (
            f" ({trade_result.unrealized_plpc * 100:+.2f}%)"
            if trade_result.unrealized_plpc is not None
            else ""
        )
        lines.append(f"Est. P&L: `${trade_result.unrealized_pl:+,.2f}`{pct_str}")
    if trade_result.reason:
        lines.append(f"Detail: {trade_result.reason}")
    if trade_result.account_equity is not None and trade_result.account_cash is not None:
        pos_str = (
            f" | Positions: `{trade_result.open_positions_count}`"
            if trade_result.open_positions_count is not None
            else ""
        )
        lines.append(
            f"Paper Equity: `${trade_result.account_equity:,.2f}` | "
            f"Cash: `${trade_result.account_cash:,.2f}`{pos_str}"
        )
    return {
        "name": "Alpaca Paper Execution",
        "value": "\n".join(lines)[:1024],
        "inline": False,
    }


def _to_et_str(bar_timestamp: object) -> str:
    if isinstance(bar_timestamp, pd.Timestamp):
        return bar_timestamp.tz_convert(TIMEZONE_ET).strftime("%Y-%m-%d %H:%M %Z")
    if isinstance(bar_timestamp, datetime):
        return bar_timestamp.astimezone(TIMEZONE_ET).strftime("%Y-%m-%d %H:%M %Z")
    return str(bar_timestamp)


def build_signal_embed(
    signal_event: SignalEvent,
    cooldown_hours: float = 4.0,
    trade_result: TradeExecutionResult | None = None,
) -> dict[str, Any]:
    """Build a Discord Embed dict for a triggered Tier 1 + Tier 2 trading signal."""
    reg = signal_event.regime
    bar_et_str = _to_et_str(signal_event.bar_timestamp)

    if signal_event.signal_type == "EXIT":
        title = f"📤 EXIT SIGNAL: {signal_event.symbol}"
        color = DISCORD_COLOR_ALERT_RED
        threshold_desc = (
            f"`{signal_event.kalman_zscore:+.2f}` (Exit >= `{signal_event.entry_threshold:+.2f}`)"
        )
    else:
        emoji = "🟢" if reg.regime == 0 else "🟠"
        title = f"{emoji} BUY ALERT: {signal_event.symbol}"
        color = DISCORD_COLOR_CALM if reg.regime == 0 else DISCORD_COLOR_NOISY
        threshold_desc = (
            f"`{signal_event.kalman_zscore:+.2f}` (Trigger <= `{signal_event.entry_threshold:+.2f}`)"
        )

    change_str = (
        f" ({signal_event.daily_change_pct:+.2f}%)"
        if signal_event.daily_change_pct is not None
        and math.isfinite(signal_event.daily_change_pct)
        else ""
    )
    price_val = f"**${signal_event.current_price:,.2f}**{change_str}"
    if abs(signal_event.current_price - signal_event.bar_close_price) > 1e-4:
        price_val += f"\nClosed Bar: `${signal_event.bar_close_price:,.2f}`"

    regime_val = (
        f"**{reg.label}** ({reg.active_probability * 100:.1f}%)\n"
        f"Calm: `{reg.prob_calm * 100:.1f}%` | "
        f"Noisy: `{reg.prob_noisy * 100:.1f}%` | "
        f"High-Vol: `{reg.prob_crash * 100:.1f}%`"
    )

    kalman_val = (
        f"Z-score: {threshold_desc}\n"
        f"Kalman Trend: `${signal_event.kalman_trend:,.2f}`\n"
        f"Trend Deviation: `{signal_event.trend_deviation_pct:+.2f}%`"
    )

    fields: list[dict[str, Any]] = [
        {"name": "Symbol & Current Price", "value": price_val, "inline": True},
        {"name": "Closed Candle (ET)", "value": bar_et_str, "inline": True},
        {"name": "Tier 1 — HMM Regime", "value": regime_val, "inline": False},
        {"name": "Tier 2 — Kalman Filter", "value": kalman_val, "inline": False},
    ]
    if trade_result is not None:
        fields.append(_format_trade_result_field(trade_result))
        mode_tag = "Paper Auto-Trade"
    else:
        mode_tag = "Alert-Only (No Auto-Order)"

    return {
        "title": title,
        "description": (
            f"Tier 1 (`{reg.symbol}` HMM) + Tier 2 (Kalman Filter) triggered on "
            f"**{signal_event.timeframe}** candle close."
        ),
        "color": color,
        "fields": fields,
        "footer": {
            "text": f"Schwab Radar • {mode_tag} • Cooldown {cooldown_hours:g}h"
        },
        "timestamp": datetime.now(timezone.utc).isoformat(),
    }


def build_trade_execution_embed(
    trade_result: TradeExecutionResult,
    regime: RegimeSnapshot,
) -> dict[str, Any]:
    """Build a Discord Embed reporting an automated Paper position exit."""
    bar_et_str = _to_et_str(regime.bar_timestamp)
    emoji = "💰" if trade_result.executed else "⚠️"
    color = DISCORD_COLOR_NOISY if trade_result.executed else DISCORD_COLOR_ALERT_RED
    return {
        "title": f"{emoji} PAPER {trade_result.action}: {trade_result.symbol}",
        "description": (
            f"Tier 1 (`{regime.symbol}` HMM) entered **{regime.label}** "
            f"(High-Vol prob `{regime.prob_crash * 100:.1f}%`)."
        ),
        "color": color,
        "fields": [
            {"name": "Closed Candle (ET)", "value": bar_et_str, "inline": True},
            _format_trade_result_field(trade_result),
        ],
        "footer": {"text": "Schwab Radar • Alpaca Paper Auto-Trade"},
        "timestamp": datetime.now(timezone.utc).isoformat(),
    }


def build_heartbeat_embed(
    report: HeartbeatReport,
    watchlist: Sequence[str],
    timeframe: str,
    entry_zscore: float,
) -> dict[str, Any]:
    """Build a Discord Embed dict for the 09:25 AM ET daily health check."""
    checked_et = report.checked_at_utc.astimezone(TIMEZONE_ET)
    watchlist_str = ", ".join(watchlist)
    provider_label = report.provider.upper()

    if report.healthy:
        if report.market_open_today is True:
            if (
                report.session_close_et is not None
                and report.session_close_et < MARKET_CLOSE_ET
            ):
                market_str = f"Early Close ({report.session_close_et.strftime('%H:%M')} ET)"
            else:
                market_str = "Open Today"
        elif report.market_open_today is False:
            market_str = "Closed / Holiday"
        else:
            market_str = "Regular Schedule (Check OK)"

        spy_str = (
            f"`${report.spy_price:,.2f}` ({report.api_latency_ms:.0f} ms)"
            if report.spy_price is not None and report.api_latency_ms is not None
            else "OK"
        )
        color = (
            DISCORD_COLOR_NOISY
            if report.token_expiring_soon
            else DISCORD_COLOR_HEARTBEAT_OK
        )
        title = (
            f"⚠️ {provider_label} Radar Heartbeat — Token Expiring Soon"
            if report.token_expiring_soon
            else f"💓 {provider_label} Radar Heartbeat — Healthy"
        )
        token_icon = "⚠️" if report.token_expiring_soon else "✅"

        fields: list[dict[str, Any]] = [
            {
                "name": f"{provider_label} Auth",
                "value": f"{token_icon} {report.token_status}",
                "inline": True,
            },
            {"name": "SPY Quote & Latency", "value": spy_str, "inline": True},
            {"name": "US Equity Market", "value": market_str, "inline": True},
        ]
        if report.paper_snapshot is not None:
            ps = report.paper_snapshot
            pos_summary = (
                ", ".join(
                    f"{sym} (`${p.unrealized_pl:+,.0f}`)"
                    for sym, p in sorted(ps.positions.items())
                )
                if ps.positions
                else "None"
            )
            fields.append(
                {
                    "name": "Alpaca Paper Portfolio",
                    "value": (
                        f"Equity: `${ps.equity:,.2f}` | Cash: `${ps.cash:,.2f}`\n"
                        f"Daily P&L: `${ps.daily_pnl:+,.2f}` (`{ps.daily_pnl_pct:+.2f}%`)\n"
                        f"Open Positions ({len(ps.positions)}): {pos_summary}"
                    )[:1024],
                    "inline": False,
                }
            )
        fields.append(
            {
                "name": "Scanner Config",
                "value": (
                    f"Provider: `{report.provider}` | Timeframe: `{timeframe}` | Entry Z <= `{entry_zscore:+.2f}`\n"
                    f"Watchlist: `{watchlist_str}`"
                ),
                "inline": False,
            }
        )
        mode_footer = (
            "Paper Auto-Trade" if report.paper_snapshot is not None else "Alert-Only"
        )
        return {
            "title": title,
            "description": "Pre-market health & calendar check passed. Ready for 09:30 AM ET open.",
            "color": color,
            "fields": fields,
            "footer": {
                "text": f"Checked at {checked_et.strftime('%Y-%m-%d %H:%M:%S %Z')} • {mode_footer}"
            },
            "timestamp": report.checked_at_utc.isoformat(),
        }

    return {
        "title": f"🚨 {provider_label} Radar Heartbeat — ACTION REQUIRED",
        "description": (
            f"{provider_label} API / authentication health check **FAILED** before market open."
        ),
        "color": DISCORD_COLOR_ALERT_RED,
        "fields": [
            {
                "name": "Auth Status",
                "value": f"❌ {report.token_status}",
                "inline": True,
            },
            {
                "name": "Checked At (ET)",
                "value": checked_et.strftime("%Y-%m-%d %H:%M:%S %Z"),
                "inline": True,
            },
            {
                "name": "Error Details",
                "value": f"```{(report.error_message or 'Unknown error')[:900]}```",
                "inline": False,
            },
        ],
        "footer": {"text": "Schwab Radar • Health Monitor"},
        "timestamp": report.checked_at_utc.isoformat(),
    }


class DiscordNotifier:
    """Sends rich Embed notifications to a Discord Webhook using ``requests``."""

    def __init__(
        self,
        webhook_url: str,
        username: str = "Schwab Radar",
        timeout: float = 10.0,
        max_retries: int = 3,
        dry_run: bool = False,
        session: requests.Session | None = None,
    ) -> None:
        self.webhook_url = webhook_url.strip()
        self.username = username
        self.timeout = timeout
        self.max_retries = max(1, max_retries)
        self.dry_run = dry_run
        self._owns_session = session is None
        self._session = session or requests.Session()

    def close(self) -> None:
        """Close the underlying HTTP session if owned by this notifier."""
        if self._owns_session:
            close_fn = getattr(self._session, "close", None)
            if callable(close_fn):
                close_fn()

    def __enter__(self) -> DiscordNotifier:
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()

    def _sanitize_error(self, exc: Exception) -> str:
        """Redact Discord webhook URLs/tokens from exception messages before logging."""
        extras = (self.webhook_url,) if self.webhook_url else ()
        return redact_secrets(str(exc), extra_secrets=extras)

    def send_embed(self, embed: dict[str, Any]) -> bool:
        """Post a single Discord Embed payload with rate-limit and retry handling."""
        if self.dry_run:
            logger.info(
                "[DRY-RUN] Discord Embed suppressed: %s", embed.get("title", "Untitled")
            )
            return True

        if not self.webhook_url:
            raise ConfigurationError("Discord webhook URL is empty.")

        payload = {
            "username": self.username,
            "embeds": [embed],
        }

        for attempt in range(self.max_retries):
            try:
                resp = self._session.post(
                    self.webhook_url,
                    json=payload,
                    timeout=self.timeout,
                )
            except requests.RequestException as exc:
                safe_err = self._sanitize_error(exc)
                if attempt + 1 < self.max_retries:
                    wait_sec = 1.5 * (2**attempt)
                    logger.warning(
                        "Discord request failed (%s). Retrying in %.1fs...",
                        safe_err,
                        wait_sec,
                    )
                    time.sleep(wait_sec)
                    continue
                logger.error(
                    "Failed sending Discord webhook after %d attempts: %s",
                    self.max_retries,
                    safe_err,
                )
                return False

            if 200 <= resp.status_code < 300:
                return True

            if resp.status_code == 429 and attempt + 1 < self.max_retries:
                retry_after = 2.0
                try:
                    retry_after = float(resp.json().get("retry_after", 2.0))
                except (ValueError, TypeError, AttributeError):
                    pass
                wait_sec = max(0.5, min(retry_after, 30.0))
                logger.warning("Discord rate limited (429). Sleeping %.2fs...", wait_sec)
                time.sleep(wait_sec)
                continue

            if resp.status_code >= 500 and attempt + 1 < self.max_retries:
                wait_sec = 1.5 * (2**attempt)
                logger.warning(
                    "Discord server error %d. Retrying in %.1fs...",
                    resp.status_code,
                    wait_sec,
                )
                time.sleep(wait_sec)
                continue

            logger.error(
                "Discord webhook rejected payload (HTTP %d): %s",
                resp.status_code,
                getattr(resp, "text", "")[:300],
            )
            return False

        return False

    def send_signal_alert(
        self,
        signal_event: SignalEvent,
        cooldown_hours: float = 4.0,
        trade_result: TradeExecutionResult | None = None,
    ) -> bool:
        """Format and send a trading signal Embed (with optional paper execution result)."""
        return self.send_embed(
            build_signal_embed(
                signal_event,
                cooldown_hours=cooldown_hours,
                trade_result=trade_result,
            )
        )

    def send_trade_execution(
        self,
        trade_result: TradeExecutionResult,
        regime: RegimeSnapshot,
    ) -> bool:
        """Format and send a standalone paper trade execution Embed."""
        return self.send_embed(build_trade_execution_embed(trade_result, regime))

    def send_heartbeat(
        self,
        report: HeartbeatReport,
        watchlist: Sequence[str],
        timeframe: str,
        entry_zscore: float,
    ) -> bool:
        """Format and send the morning Heartbeat health Embed."""
        return self.send_embed(
            build_heartbeat_embed(
                report=report,
                watchlist=watchlist,
                timeframe=timeframe,
                entry_zscore=entry_zscore,
            )
        )
