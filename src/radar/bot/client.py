"""Discord Gateway Bot client exposing Slash Commands."""

from __future__ import annotations

import asyncio
import io
import logging
import sys
from datetime import datetime, timezone
from typing import Sequence

import discord
from discord import app_commands

from radar.bot.config import (
    DEFAULT_LOG_LINES,
    MAX_DISCORD_INLINE_CHARS,
    MAX_LOG_LINES,
    AuthorizationGuard,
    BotConfig,
    _regime_color,
    format_duration_compact,
)
from radar.bot.embeds import (
    RestartConfirmView,
    build_backtest_embed,
    build_portfolio_embed,
    build_radar_embed,
    build_status_embed,
    build_watchlist_mutation_embed,
    build_watchlist_status_embed,
)
from radar.bot.inspectors import LogInspector, SystemdServiceInspector
from radar.bot.services import (
    DryRunScanService,
    PortfolioService,
    QuantRadarService,
    WatchlistService,
)
from radar.data import TIMEZONE_ET
from radar.scanner import SUPPORTED_SCANNER_TIMEFRAMES, AlertCooldownManager
from radar.telemetry import RedactingFormatter, SecretRedactingFilter, redact_secrets

logger = logging.getLogger(__name__)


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


class SchwabRadarBot(discord.Client):
    """Discord Gateway Bot exposing Slash Commands for ``schwab-radar``."""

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
        self.watchlist_service = WatchlistService(config=config, secrets=self.secrets)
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
        logger.error(
            "Slash command error (%s): %s",
            getattr(interaction.command, "name", "?"),
            safe_msg,
        )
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
                return build_status_embed(
                    svc, audit, cd, timeframe=self.config.timeframe
                )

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
                    else self.log_inspector.read_journal_logs(
                        lines=lines, log_filter=filter
                    )
                )
                return self.log_inspector.format_discord_payload(res)

            msg, file_bytes, filename = await asyncio.to_thread(_read)
            header = f"📄 **Logs `{self.config.service_name}`** (`source={source}`, `filter={filter}`, `lines={lines}`)\n"
            if file_bytes is not None and filename is not None:
                attachment = discord.File(io.BytesIO(file_bytes), filename=filename)
                await interaction.followup.send(
                    content=header + msg, file=attachment, ephemeral=ephemeral
                )
            else:
                await interaction.followup.send(
                    content=header + msg, ephemeral=ephemeral
                )

        @self.tree.command(
            name="radar",
            description="Xem HMM Regime của SPY và xếp hạng Kalman Z-score watchlist (tự tải nếu thiếu cache)",
        )
        @app_commands.describe(
            timeframe="Khung thời gian nến trong cache (mặc định theo service)"
        )
        @app_commands.choices(
            timeframe=[
                app_commands.Choice(name="1h", value="1h"),
                app_commands.Choice(name="15m", value="15m"),
                app_commands.Choice(name="1d", value="1d"),
            ]
        )
        async def radar_cmd(
            interaction: discord.Interaction, timeframe: str | None = None
        ) -> None:
            if not await self._authorize(interaction):
                return
            ephemeral = self.config.resolve_ephemeral(is_ops=False)
            await interaction.response.defer(ephemeral=ephemeral, thinking=True)
            async with self.heavy_semaphore:
                snapshot = await asyncio.to_thread(
                    self.quant_service.build_radar_snapshot, timeframe
                )
            await interaction.followup.send(
                embed=build_radar_embed(snapshot), ephemeral=ephemeral
            )

        @self.tree.command(
            name="chart",
            description="Vẽ biểu đồ giá, Kalman Trend, Z-score và HMM Regime (tự tải nếu thiếu cache)",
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
                rendered = await asyncio.to_thread(
                    self.quant_service.render_symbol_chart, symbol, timeframe
                )

            filename = f"chart_{rendered.symbol}_{rendered.timeframe}.png"
            bar_et = rendered.last_bar_utc.tz_convert(TIMEZONE_ET).strftime(
                "%Y-%m-%d %H:%M ET"
            )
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
            await interaction.followup.send(
                embed=embed, file=file_obj, ephemeral=ephemeral
            )

        @self.tree.command(
            name="backtest",
            description="Chạy nhanh A/B Backtest (Kalman vs HMM+Kalman, tự tải nếu thiếu cache)",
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
            await interaction.followup.send(
                embed=embed, file=file_obj, ephemeral=ephemeral
            )

        @self.tree.command(
            name="portfolio",
            description="Xem số dư, vị thế mở và lệnh chờ trên tài khoản Alpaca Paper (chỉ đọc)",
        )
        async def portfolio_cmd(interaction: discord.Interaction) -> None:
            if not await self._authorize(interaction):
                return
            ephemeral = self.config.resolve_ephemeral(is_ops=True)
            await interaction.response.defer(ephemeral=ephemeral, thinking=True)
            snapshot = await asyncio.to_thread(
                self.portfolio_service.fetch_paper_portfolio
            )
            await interaction.followup.send(
                embed=build_portfolio_embed(snapshot), ephemeral=ephemeral
            )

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
                    target = (
                        symbol.strip().upper() if symbol and symbol.strip() else "ALL"
                    )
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
            description="Chạy thử 1 vòng quét main.py scan --run-once --dry-run ngay lập tức",
        )
        @app_commands.describe(timeframe="Khung thời gian scanner (1h hoặc 15m)")
        @app_commands.choices(
            timeframe=[
                app_commands.Choice(name="1h", value="1h"),
                app_commands.Choice(name="15m", value="15m"),
            ]
        )
        async def scan_now_cmd(
            interaction: discord.Interaction, timeframe: str | None = None
        ) -> None:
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
                await interaction.followup.send(
                    content=header + body, ephemeral=ephemeral
                )
            else:
                preview = output[-MAX_DISCORD_INLINE_CHARS:]
                attachment = discord.File(
                    io.BytesIO(output.encode("utf-8")), filename=f"dry-scan-{tf}.txt"
                )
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

        watchlist_group = app_commands.Group(
            name="watchlist",
            description="Quản lý danh sách cổ phiếu theo dõi (watchlist overlay trên .env)",
        )

        @watchlist_group.command(
            name="list",
            description="Xem watchlist hiệu lực, overlay so với .env và trạng thái cache",
        )
        async def watchlist_list_cmd(interaction: discord.Interaction) -> None:
            if not await self._authorize(interaction):
                return
            ephemeral = self.config.resolve_ephemeral(is_ops=False)
            await interaction.response.defer(ephemeral=ephemeral, thinking=True)
            snapshot = await asyncio.to_thread(self.watchlist_service.get_status)
            await interaction.followup.send(
                embed=build_watchlist_status_embed(snapshot), ephemeral=ephemeral
            )

        @watchlist_group.command(
            name="add",
            description="Thêm 1 hoặc nhiều mã cổ phiếu vào watchlist (ví dụ: TSLA, AMD)",
        )
        @app_commands.describe(
            symbols="Mã cổ phiếu phân tách bằng dấu phẩy hoặc khoảng trắng (ví dụ: TSLA, AMD)",
            validate="Kiểm tra mã trên API và tải sẵn cache OHLCV trước khi lưu (mặc định: True)",
        )
        async def watchlist_add_cmd(
            interaction: discord.Interaction,
            symbols: str,
            validate: bool = True,
        ) -> None:
            if not await self._authorize(interaction):
                return
            ephemeral = self.config.resolve_ephemeral(is_ops=True)
            await interaction.response.defer(ephemeral=ephemeral, thinking=True)
            updated_by = f"discord:{interaction.user.id}"
            if validate:
                async with self.heavy_semaphore:
                    result = await asyncio.to_thread(
                        self.watchlist_service.add_symbols,
                        symbols,
                        validate=True,
                        updated_by=updated_by,
                    )
            else:
                result = await asyncio.to_thread(
                    self.watchlist_service.add_symbols,
                    symbols,
                    validate=False,
                    updated_by=updated_by,
                )
            await interaction.followup.send(
                embed=build_watchlist_mutation_embed(result), ephemeral=ephemeral
            )

        @watchlist_group.command(
            name="remove",
            description="Xóa 1 hoặc nhiều mã cổ phiếu khỏi watchlist hiệu lực",
        )
        @app_commands.describe(
            symbols="Mã cổ phiếu cần xóa phân tách bằng dấu phẩy hoặc khoảng trắng"
        )
        async def watchlist_remove_cmd(
            interaction: discord.Interaction,
            symbols: str,
        ) -> None:
            if not await self._authorize(interaction):
                return
            ephemeral = self.config.resolve_ephemeral(is_ops=True)
            await interaction.response.defer(ephemeral=ephemeral, thinking=True)
            result = await asyncio.to_thread(
                self.watchlist_service.remove_symbols,
                symbols,
                updated_by=f"discord:{interaction.user.id}",
            )
            await interaction.followup.send(
                embed=build_watchlist_mutation_embed(result), ephemeral=ephemeral
            )

        @watchlist_group.command(
            name="reset",
            description="Xóa overlay tùy chỉnh và khôi phục về DEFAULT_WATCHLIST trong .env",
        )
        async def watchlist_reset_cmd(interaction: discord.Interaction) -> None:
            if not await self._authorize(interaction):
                return
            ephemeral = self.config.resolve_ephemeral(is_ops=True)
            await interaction.response.defer(ephemeral=ephemeral, thinking=True)
            result = await asyncio.to_thread(self.watchlist_service.reset)
            await interaction.followup.send(
                embed=build_watchlist_mutation_embed(result), ephemeral=ephemeral
            )

        self.tree.add_command(watchlist_group)

    async def setup_hook(self) -> None:
        if self.config.guild_id is not None:
            guild_obj = discord.Object(id=self.config.guild_id)
            self.tree.copy_global_to(guild=guild_obj)
            synced = await self.tree.sync(guild=guild_obj)
            logger.info(
                "Synced %d slash command(s) to guild %s.",
                len(synced),
                self.config.guild_id,
            )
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
