"""Discord Embed builders and interactive confirmation UI views."""

from __future__ import annotations

import asyncio
from datetime import datetime, timedelta, timezone
from typing import Any, Sequence

import discord

from radar.bot.config import _regime_color, format_bytes_human, format_duration_compact
from radar.bot.inspectors import (
    AuditSummary,
    ServiceStatusSnapshot,
    SystemdServiceInspector,
)
from radar.bot.services import BacktestCommandResult, RadarSnapshot
from radar.data import TIMEZONE_ET
from radar.execution import PaperAccountSnapshot
from radar.scanner import (
    DISCORD_COLOR_ALERT_RED,
    DISCORD_COLOR_CALM,
    DISCORD_COLOR_HEARTBEAT_OK,
)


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
        embed.add_field(
            name="Systemd Note", value=f"```{status.error_message[:900]}```", inline=False
        )

    if audit is not None and audit.last_event_utc is not None:
        et_str = audit.last_event_utc.astimezone(TIMEZONE_ET).strftime(
            "%Y-%m-%d %H:%M:%S ET"
        )
        if audit.last_event_type == "heartbeat":
            audit_val = f"Heartbeat: `{et_str}` | Errors: `{audit.error_count}`"
        else:
            reg_str = audit.regime_label or "N/A"
            crash_str = (
                f" (`P_crash={audit.prob_crash * 100:.1f}%`)"
                if audit.prob_crash is not None
                else ""
            )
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
        if (
            row.status != "OK"
            or row.kalman_zscore is None
            or row.close_price is None
            or row.kalman_trend is None
        ):
            table_lines.append(
                f"{row.symbol:<6} {'-':>9} {'-':>9} {'-':>7} {'-':>8}  {row.status}"
            )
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
    embed.add_field(
        name=f"Open Positions ({len(snapshot.positions)})", value=pos_val, inline=False
    )

    open_orders = (
        ", ".join(sorted(snapshot.open_order_symbols))
        if snapshot.open_order_symbols
        else "Không có"
    )
    embed.add_field(name="Pending Orders", value=open_orders, inline=False)
    return embed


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
                await self.message.edit(
                    content="⌛ Hết thời gian xác nhận `/restart` (30s).", view=self
                )
            except discord.HTTPException:
                pass

    @discord.ui.button(label="Confirm Restart", style=discord.ButtonStyle.danger)
    async def confirm_button(
        self, interaction: discord.Interaction, button: discord.ui.Button[Any]
    ) -> None:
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
    async def cancel_button(
        self, interaction: discord.Interaction, button: discord.ui.Button[Any]
    ) -> None:
        self._disable_all()
        await interaction.response.edit_message(
            content="🛑 Đã hủy thao tác restart.", view=self
        )
        self.stop()
