"""Discord Gateway Bot client exposing Slash Commands."""

from __future__ import annotations

import asyncio
import io
import logging
import sys
from datetime import date, datetime, timezone
from typing import Sequence

import discord
from discord import app_commands

from radar.bot.autodelete import (
    AutoDeleteManager,
    AutoDeleteStore,
    DurationParseError,
    parse_duration_seconds,
)
from radar.bot.config import (
    DEFAULT_LOG_LINES,
    MAX_DISCORD_INLINE_CHARS,
    MAX_LOG_LINES,
    AuthorizationGuard,
    BotConfig,
    QuantOverrides,
    _regime_color,
    format_duration_compact,
)
from radar.bot.embeds import (
    RestartConfirmView,
    build_autodelete_rule_embed,
    build_autodelete_status_embed,
    build_autodelete_sweep_embed,
    build_backtest_embed,
    build_holdings_mutation_embed,
    build_holdings_status_embed,
    build_language_embed,
    build_macro_event_embed,
    build_macro_shield_embed,
    build_macro_status_embed,
    build_multi_backtest_embed,
    build_params_reset_embed,
    build_params_set_embed,
    build_params_tune_embed,
    build_params_view_embed,
    build_portfolio_embed,
    build_radar_embed,
    build_schedule_mutation_embed,
    build_schedule_status_embed,
    build_scheduled_tune_report_embed,
    build_status_embed,
    build_watchlist_mutation_embed,
    build_watchlist_regime_embed,
    build_watchlist_status_embed,
)
from radar.bot.inspectors import LogInspector, SystemdServiceInspector
from radar.bot.scheduler import (
    DEFAULT_SCHEDULE_DAY_OF_MONTH,
    DEFAULT_SCHEDULE_TIME_ET,
    DEFAULT_SCHEDULE_WEEKDAY,
    MAX_INTERVAL_DAYS,
    MIN_INTERVAL_DAYS,
    SUPPORTED_SCHEDULE_FREQUENCIES,
    AutoTuneSchedulerManager,
    AutoTuneScheduleStore,
    ScheduleParseError,
    WEEKDAY_CODES,
    validate_schedule_params,
)
from radar.bot.services import (
    DryRunScanService,
    HoldingsService,
    ParamsService,
    PortfolioService,
    QuantRadarService,
    WatchlistService,
)
from radar.bot.translator import RadarCommandTranslator
from radar.data import TIMEZONE_ET, parse_symbol_tokens
from radar.i18n import (
    LanguageState,
    LanguageStore,
    get_regime_label,
    resolve_effective_language,
    t,
)
from radar.scanner import SUPPORTED_SCANNER_TIMEFRAMES, AlertCooldownManager
from radar.telemetry import RedactingFormatter, SecretRedactingFilter, redact_secrets

logger = logging.getLogger(__name__)


def _ls(key: str) -> app_commands.locale_str:
    """Create a ``locale_str`` backed by the English catalog for ``RadarCommandTranslator``."""
    return app_commands.locale_str(t(key, lang="en")[:100], key=key)


def _window_type_choices() -> list[app_commands.Choice[str]]:
    return [
        app_commands.Choice(name=_ls("bot.choice.window_type.expanding"), value="expanding"),
        app_commands.Choice(name=_ls("bot.choice.window_type.rolling"), value="rolling"),
    ]


def _provider_choices() -> list[app_commands.Choice[str]]:
    return [
        app_commands.Choice(name=_ls("bot.choice.provider.alpaca"), value="alpaca"),
        app_commands.Choice(name=_ls("bot.choice.provider.schwab"), value="schwab"),
    ]


def _build_quant_overrides(
    *,
    regime_symbol: str | None = None,
    window_type: str | None = None,
    rolling_window: int | None = None,
    min_train_bars: int | None = None,
    retrain_interval: int | None = None,
    kalman_q: float | None = None,
    kalman_r: float | None = None,
    kalman_window: int | None = None,
    entry_z: float | None = None,
    exit_z: float | None = None,
) -> QuantOverrides | None:
    ov = QuantOverrides(
        regime_symbol=regime_symbol,
        window_type=window_type,
        rolling_window=rolling_window,
        min_train_bars=min_train_bars,
        retrain_interval=retrain_interval,
        kalman_process_var=kalman_q,
        kalman_measurement_var=kalman_r,
        kalman_zscore_window=kalman_window,
        entry_zscore=entry_z,
        exit_zscore=exit_z,
    )
    return None if ov.is_empty() else ov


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
        self.holdings_service = HoldingsService(config=config, secrets=self.secrets)
        self.params_service = ParamsService(config=config, secrets=self.secrets)
        self.portfolio_service = PortfolioService()
        self.dry_scan_service = DryRunScanService(
            secrets=self.secrets,
            config=config,
        )
        self.language_store: LanguageStore | None = (
            LanguageStore(
                state_path=config.language_path,
                base_mode=config.language_mode,
            )
            if config.language_path is not None
            else None
        )
        self.autodelete_store = AutoDeleteStore(state_path=config.autodelete_path)
        self.autodelete_manager = AutoDeleteManager(
            store=self.autodelete_store,
            sweep_interval_seconds=config.autodelete_sweep_interval_seconds,
            secrets=self.secrets,
        )
        self.heavy_semaphore = asyncio.Semaphore(2)
        self.autotune_schedule_store = AutoTuneScheduleStore(
            state_path=config.autotune_schedule_path
        )
        self.autotune_scheduler = AutoTuneSchedulerManager(
            store=self.autotune_schedule_store,
            params_service=self.params_service,
            heavy_semaphore=self.heavy_semaphore,
            check_interval_seconds=config.autotune_schedule_check_interval_seconds,
            lang_provider=lambda: resolve_effective_language(
                self._effective_language_mode()
            ),
            report_embed_builder=build_scheduled_tune_report_embed,
            secrets=self.secrets,
        )
        self.restart_lock = asyncio.Lock()
        self._sync_lock = asyncio.Lock()

        self._register_commands()
        self.tree.error(self._on_app_command_error)

    def _effective_language_mode(self) -> str:
        if self.language_store is not None:
            return self.language_store.get_mode()
        return self.config.language_mode

    def _lang_for(self, interaction: discord.Interaction) -> str:
        """Resolve concrete reply language (``'en'`` or ``'vi'``) for an interaction."""
        mode = self._effective_language_mode()
        return resolve_effective_language(
            mode,
            discord_locale=getattr(interaction, "locale", None),
        )

    async def _authorize(self, interaction: discord.Interaction) -> bool:
        user_id = getattr(interaction.user, "id", None)
        channel_id = interaction.channel_id
        if self.guard.is_authorized(user_id, channel_id):
            return True
        lang = self._lang_for(interaction)
        await interaction.response.send_message(
            f"⛔ {self.guard.denial_reason(user_id, channel_id, lang=lang)}",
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
        lang = self._lang_for(interaction)
        text = t("bot.error.command_failed", lang=lang, error=safe_msg)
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
            description=_ls("bot.cmd.status.desc"),
        )
        async def status_cmd(interaction: discord.Interaction) -> None:
            if not await self._authorize(interaction):
                return
            lang = self._lang_for(interaction)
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
                    svc, audit, cd, timeframe=self.config.timeframe, lang=lang
                )

            embed = await asyncio.to_thread(_gather)
            await interaction.followup.send(embed=embed, ephemeral=ephemeral)

        @self.tree.command(
            name="logs",
            description=_ls("bot.cmd.logs.desc"),
        )
        @app_commands.describe(
            lines=_ls("bot.cmd.logs.param.lines"),
            filter=_ls("bot.cmd.logs.param.filter"),
            source=_ls("bot.cmd.logs.param.source"),
        )
        @app_commands.choices(
            filter=[
                app_commands.Choice(name=_ls("bot.choice.filter.all"), value="all"),
                app_commands.Choice(name=_ls("bot.choice.filter.error"), value="error"),
                app_commands.Choice(name=_ls("bot.choice.filter.signal"), value="signal"),
            ],
            source=[
                app_commands.Choice(name=_ls("bot.choice.source.journal"), value="journal"),
                app_commands.Choice(name=_ls("bot.choice.source.file"), value="file"),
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
            lang = self._lang_for(interaction)
            ephemeral = self.config.resolve_ephemeral(is_ops=True)
            await interaction.response.defer(ephemeral=ephemeral, thinking=True)

            def _read() -> tuple[str, bytes | None, str | None]:
                res = (
                    self.log_inspector.read_file_logs(
                        lines=lines, log_filter=filter, lang=lang
                    )
                    if source == "file"
                    else self.log_inspector.read_journal_logs(
                        lines=lines, log_filter=filter
                    )
                )
                return self.log_inspector.format_discord_payload(res, lang=lang)

            msg, file_bytes, filename = await asyncio.to_thread(_read)
            header = t(
                "bot.msg.logs_header",
                lang=lang,
                service=self.config.service_name,
                source=source,
                filter=filter,
                lines=lines,
            )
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
            description=_ls("bot.cmd.radar.desc"),
        )
        @app_commands.describe(
            timeframe=_ls("bot.cmd.radar.param.timeframe"),
            symbols=_ls("bot.cmd.radar.param.symbols"),
            regime_symbol=_ls("bot.cmd.quant.param.regime_symbol"),
            entry_z=_ls("bot.cmd.quant.param.entry_z"),
            exit_z=_ls("bot.cmd.quant.param.exit_z"),
            window_type=_ls("bot.cmd.quant.param.window_type"),
            rolling_window=_ls("bot.cmd.quant.param.rolling_window"),
            min_train_bars=_ls("bot.cmd.quant.param.min_train_bars"),
            retrain_interval=_ls("bot.cmd.quant.param.retrain_interval"),
            kalman_q=_ls("bot.cmd.quant.param.kalman_q"),
            kalman_r=_ls("bot.cmd.quant.param.kalman_r"),
            kalman_window=_ls("bot.cmd.quant.param.kalman_window"),
            refresh=_ls("bot.cmd.radar.param.refresh"),
        )
        @app_commands.choices(
            timeframe=[
                app_commands.Choice(name="1h", value="1h"),
                app_commands.Choice(name="15m", value="15m"),
                app_commands.Choice(name="1d", value="1d"),
            ],
            window_type=_window_type_choices(),
        )
        async def radar_cmd(
            interaction: discord.Interaction,
            timeframe: str | None = None,
            symbols: str | None = None,
            regime_symbol: str | None = None,
            entry_z: app_commands.Range[float, -10.0, 0.0] | None = None,
            exit_z: app_commands.Range[float, -5.0, 10.0] | None = None,
            window_type: str | None = None,
            rolling_window: app_commands.Range[int, 30, 5000] | None = None,
            min_train_bars: app_commands.Range[int, 30, 5000] | None = None,
            retrain_interval: app_commands.Range[int, 1, 500] | None = None,
            kalman_q: app_commands.Range[float, 1e-7, 1.0] | None = None,
            kalman_r: app_commands.Range[float, 1e-7, 1.0] | None = None,
            kalman_window: app_commands.Range[int, 5, 500] | None = None,
            refresh: bool = False,
        ) -> None:
            if not await self._authorize(interaction):
                return
            lang = self._lang_for(interaction)
            ephemeral = self.config.resolve_ephemeral(is_ops=False)
            await interaction.response.defer(ephemeral=ephemeral, thinking=True)
            overrides = _build_quant_overrides(
                regime_symbol=regime_symbol,
                window_type=window_type,
                rolling_window=rolling_window,
                min_train_bars=min_train_bars,
                retrain_interval=retrain_interval,
                kalman_q=kalman_q,
                kalman_r=kalman_r,
                kalman_window=kalman_window,
                entry_z=entry_z,
                exit_z=exit_z,
            )
            async with self.heavy_semaphore:
                snapshot = await asyncio.to_thread(
                    self.quant_service.build_radar_snapshot,
                    timeframe,
                    symbols=symbols,
                    overrides=overrides,
                    lang=lang,
                    refresh=refresh,
                )
            await interaction.followup.send(
                embed=build_radar_embed(snapshot, lang=lang), ephemeral=ephemeral
            )

        @self.tree.command(
            name="chart",
            description=_ls("bot.cmd.chart.desc"),
        )
        @app_commands.describe(
            symbol=_ls("bot.cmd.chart.param.symbol"),
            timeframe=_ls("bot.cmd.chart.param.timeframe"),
            regime_symbol=_ls("bot.cmd.quant.param.regime_symbol"),
            entry_z=_ls("bot.cmd.quant.param.entry_z"),
            exit_z=_ls("bot.cmd.quant.param.exit_z"),
            window_type=_ls("bot.cmd.quant.param.window_type"),
            rolling_window=_ls("bot.cmd.quant.param.rolling_window"),
            min_train_bars=_ls("bot.cmd.quant.param.min_train_bars"),
            retrain_interval=_ls("bot.cmd.quant.param.retrain_interval"),
            kalman_q=_ls("bot.cmd.quant.param.kalman_q"),
            kalman_r=_ls("bot.cmd.quant.param.kalman_r"),
            kalman_window=_ls("bot.cmd.quant.param.kalman_window"),
        )
        @app_commands.choices(
            timeframe=[
                app_commands.Choice(name="1h", value="1h"),
                app_commands.Choice(name="15m", value="15m"),
                app_commands.Choice(name="1d", value="1d"),
            ],
            window_type=_window_type_choices(),
        )
        async def chart_cmd(
            interaction: discord.Interaction,
            symbol: str,
            timeframe: str | None = None,
            regime_symbol: str | None = None,
            entry_z: app_commands.Range[float, -10.0, 0.0] | None = None,
            exit_z: app_commands.Range[float, -5.0, 10.0] | None = None,
            window_type: str | None = None,
            rolling_window: app_commands.Range[int, 30, 5000] | None = None,
            min_train_bars: app_commands.Range[int, 30, 5000] | None = None,
            retrain_interval: app_commands.Range[int, 1, 500] | None = None,
            kalman_q: app_commands.Range[float, 1e-7, 1.0] | None = None,
            kalman_r: app_commands.Range[float, 1e-7, 1.0] | None = None,
            kalman_window: app_commands.Range[int, 5, 500] | None = None,
        ) -> None:
            if not await self._authorize(interaction):
                return
            lang = self._lang_for(interaction)
            ephemeral = self.config.resolve_ephemeral(is_ops=False)
            await interaction.response.defer(ephemeral=ephemeral, thinking=True)
            overrides = _build_quant_overrides(
                regime_symbol=regime_symbol,
                window_type=window_type,
                rolling_window=rolling_window,
                min_train_bars=min_train_bars,
                retrain_interval=retrain_interval,
                kalman_q=kalman_q,
                kalman_r=kalman_r,
                kalman_window=kalman_window,
                entry_z=entry_z,
                exit_z=exit_z,
            )
            async with self.heavy_semaphore:
                rendered = await asyncio.to_thread(
                    self.quant_service.render_symbol_chart,
                    symbol,
                    timeframe,
                    overrides=overrides,
                    lang=lang,
                )

            filename = f"chart_{rendered.symbol}_{rendered.timeframe}.png"
            bar_et = rendered.last_bar_utc.tz_convert(TIMEZONE_ET).strftime(
                "%Y-%m-%d %H:%M ET"
            )
            regime_label = get_regime_label(rendered.regime.regime, lang=lang)
            embed = discord.Embed(
                title=t(
                    "bot.msg.chart_title",
                    lang=lang,
                    symbol=rendered.symbol,
                    timeframe=rendered.timeframe,
                ),
                description=(
                    t(
                        "bot.msg.chart_desc_line1",
                        lang=lang,
                        bar_et=bar_et,
                        close=f"{rendered.close_price:,.2f}",
                        trend=f"{rendered.kalman_trend:,.2f}",
                        zscore=f"{rendered.kalman_zscore:+.2f}",
                    )
                    + "\n"
                    + t(
                        "bot.msg.chart_desc_line2",
                        lang=lang,
                        regime_symbol=rendered.regime.symbol,
                        label=regime_label,
                        prob=f"{rendered.regime.active_probability * 100:.1f}",
                    )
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
            description=_ls("bot.cmd.backtest.desc"),
        )
        @app_commands.describe(
            symbol=_ls("bot.cmd.backtest.param.symbol"),
            timeframe=_ls("bot.cmd.backtest.param.timeframe"),
            exit_on_crash=_ls("bot.cmd.backtest.param.exit_on_crash"),
            regime_symbol=_ls("bot.cmd.quant.param.regime_symbol"),
            entry_z=_ls("bot.cmd.quant.param.entry_z"),
            exit_z=_ls("bot.cmd.quant.param.exit_z"),
            slippage_bps=_ls("bot.cmd.backtest.param.slippage_bps"),
            window_type=_ls("bot.cmd.quant.param.window_type"),
            rolling_window=_ls("bot.cmd.quant.param.rolling_window"),
            min_train_bars=_ls("bot.cmd.quant.param.min_train_bars"),
            retrain_interval=_ls("bot.cmd.quant.param.retrain_interval"),
            kalman_q=_ls("bot.cmd.quant.param.kalman_q"),
            kalman_r=_ls("bot.cmd.quant.param.kalman_r"),
            kalman_window=_ls("bot.cmd.quant.param.kalman_window"),
            bull_exit=_ls("bot.cmd.backtest.param.bull_exit"),
            bull_exit_boost=_ls("bot.cmd.backtest.param.bull_exit_boost"),
        )
        @app_commands.choices(
            timeframe=[
                app_commands.Choice(name="1d", value="1d"),
                app_commands.Choice(name="1h", value="1h"),
                app_commands.Choice(name="15m", value="15m"),
            ],
            window_type=_window_type_choices(),
        )
        async def backtest_cmd(
            interaction: discord.Interaction,
            symbol: str | None = None,
            timeframe: str = "1d",
            exit_on_crash: bool = False,
            regime_symbol: str | None = None,
            entry_z: app_commands.Range[float, -10.0, 0.0] | None = None,
            exit_z: app_commands.Range[float, -5.0, 10.0] | None = None,
            slippage_bps: app_commands.Range[float, 0.0, 500.0] | None = None,
            window_type: str | None = None,
            rolling_window: app_commands.Range[int, 30, 5000] | None = None,
            min_train_bars: app_commands.Range[int, 30, 5000] | None = None,
            retrain_interval: app_commands.Range[int, 1, 500] | None = None,
            kalman_q: app_commands.Range[float, 1e-7, 1.0] | None = None,
            kalman_r: app_commands.Range[float, 1e-7, 1.0] | None = None,
            kalman_window: app_commands.Range[int, 5, 500] | None = None,
            bull_exit: bool | None = None,
            bull_exit_boost: app_commands.Range[float, 0.0, 5.0] | None = None,
        ) -> None:
            if not await self._authorize(interaction):
                return
            lang = self._lang_for(interaction)
            ephemeral = self.config.resolve_ephemeral(is_ops=False)
            await interaction.response.defer(ephemeral=ephemeral, thinking=True)
            overrides = _build_quant_overrides(
                regime_symbol=regime_symbol,
                window_type=window_type,
                rolling_window=rolling_window,
                min_train_bars=min_train_bars,
                retrain_interval=retrain_interval,
                kalman_q=kalman_q,
                kalman_r=kalman_r,
                kalman_window=kalman_window,
                entry_z=entry_z,
                exit_z=exit_z,
            )
            single_symbol: str | None = None
            if symbol is not None and symbol.strip():
                valid_syms, invalid_syms = parse_symbol_tokens(symbol)
                if invalid_syms:
                    raise ValueError(
                        t("bot.err.invalid_symbol", lang=lang)
                        + f" ({', '.join(invalid_syms)})"
                    )
                if not valid_syms:
                    raise ValueError(t("bot.err.invalid_symbol", lang=lang))
                if len(valid_syms) == 1:
                    single_symbol = valid_syms[0]

            if single_symbol is not None:
                async with self.heavy_semaphore:
                    bt_res = await asyncio.to_thread(
                        self.quant_service.run_cached_backtest,
                        single_symbol,
                        timeframe,
                        exit_on_crash,
                        slippage_bps=slippage_bps,
                        bull_exit=bull_exit,
                        bull_exit_boost=bull_exit_boost,
                        overrides=overrides,
                        lang=lang,
                    )
                cfg = bt_res.ab_result.config
                filename = f"backtest_{cfg.target_symbol}_{cfg.timeframe}.png"
                embed = build_backtest_embed(bt_res, lang=lang)
                embed.set_image(url=f"attachment://{filename}")
                file_obj = discord.File(io.BytesIO(bt_res.png_bytes), filename=filename)
                await interaction.followup.send(
                    embed=embed, file=file_obj, ephemeral=ephemeral
                )
                return

            async with self.heavy_semaphore:
                multi_res = await asyncio.to_thread(
                    self.quant_service.run_cached_multi_backtest,
                    symbol,
                    timeframe,
                    exit_on_crash,
                    slippage_bps=slippage_bps,
                    bull_exit=bull_exit,
                    bull_exit_boost=bull_exit_boost,
                    overrides=overrides,
                    lang=lang,
                )
            embed = build_multi_backtest_embed(multi_res, lang=lang)
            await interaction.followup.send(embed=embed, ephemeral=ephemeral)

        @self.tree.command(
            name="portfolio",
            description=_ls("bot.cmd.portfolio.desc"),
        )
        async def portfolio_cmd(interaction: discord.Interaction) -> None:
            if not await self._authorize(interaction):
                return
            lang = self._lang_for(interaction)
            ephemeral = self.config.resolve_ephemeral(is_ops=True)
            await interaction.response.defer(ephemeral=ephemeral, thinking=True)
            snapshot = await asyncio.to_thread(
                self.portfolio_service.fetch_paper_portfolio
            )
            await interaction.followup.send(
                embed=build_portfolio_embed(snapshot, lang=lang), ephemeral=ephemeral
            )

        @self.tree.command(
            name="cooldowns",
            description=_ls("bot.cmd.cooldowns.desc"),
        )
        @app_commands.describe(
            action=_ls("bot.cmd.cooldowns.param.action"),
            symbol=_ls("bot.cmd.cooldowns.param.symbol"),
        )
        @app_commands.choices(
            action=[
                app_commands.Choice(name=_ls("bot.choice.cooldowns.view"), value="view"),
                app_commands.Choice(name=_ls("bot.choice.cooldowns.clear"), value="clear"),
            ]
        )
        async def cooldowns_cmd(
            interaction: discord.Interaction,
            action: str = "view",
            symbol: str | None = None,
        ) -> None:
            if not await self._authorize(interaction):
                return
            lang = self._lang_for(interaction)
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
                    return t(
                        "bot.msg.cooldowns_cleared",
                        lang=lang,
                        count=removed,
                        target=target,
                    )

                active = mgr.list_active()
                if not active:
                    return t("bot.msg.cooldowns_empty", lang=lang)
                lines = [
                    t(
                        "bot.msg.cooldowns_item",
                        lang=lang,
                        symbol=sym,
                        signal=sig,
                        remaining=format_duration_compact(rem),
                    )
                    for sym, sig, rem in active
                ]
                return t("bot.msg.cooldowns_header", lang=lang) + "\n".join(lines)

            text = await asyncio.to_thread(_run_cooldown)
            await interaction.followup.send(content=text, ephemeral=ephemeral)

        @self.tree.command(
            name="scan-now",
            description=_ls("bot.cmd.scan_now.desc"),
        )
        @app_commands.describe(
            timeframe=_ls("bot.cmd.scan_now.param.timeframe"),
            symbols=_ls("bot.cmd.scan_now.param.symbols"),
            provider=_ls("bot.cmd.scan_now.param.provider"),
            regime_symbol=_ls("bot.cmd.quant.param.regime_symbol"),
            entry_z=_ls("bot.cmd.quant.param.entry_z"),
            exit_z=_ls("bot.cmd.quant.param.exit_z"),
            alert_on_exit=_ls("bot.cmd.scan_now.param.alert_on_exit"),
            window_type=_ls("bot.cmd.quant.param.window_type"),
            rolling_window=_ls("bot.cmd.quant.param.rolling_window"),
            min_train_bars=_ls("bot.cmd.quant.param.min_train_bars"),
            retrain_interval=_ls("bot.cmd.quant.param.retrain_interval"),
            kalman_q=_ls("bot.cmd.quant.param.kalman_q"),
            kalman_r=_ls("bot.cmd.quant.param.kalman_r"),
            kalman_window=_ls("bot.cmd.quant.param.kalman_window"),
            bull_exit=_ls("bot.cmd.backtest.param.bull_exit"),
            bull_exit_boost=_ls("bot.cmd.backtest.param.bull_exit_boost"),
            max_bar_lag=_ls("bot.cmd.scan_now.param.max_bar_lag"),
        )
        @app_commands.choices(
            timeframe=[
                app_commands.Choice(name="1h", value="1h"),
                app_commands.Choice(name="15m", value="15m"),
            ],
            provider=_provider_choices(),
            window_type=_window_type_choices(),
        )
        async def scan_now_cmd(
            interaction: discord.Interaction,
            timeframe: str | None = None,
            symbols: str | None = None,
            provider: str | None = None,
            regime_symbol: str | None = None,
            entry_z: app_commands.Range[float, -10.0, 0.0] | None = None,
            exit_z: app_commands.Range[float, -5.0, 10.0] | None = None,
            alert_on_exit: bool | None = None,
            window_type: str | None = None,
            rolling_window: app_commands.Range[int, 30, 5000] | None = None,
            min_train_bars: app_commands.Range[int, 30, 5000] | None = None,
            retrain_interval: app_commands.Range[int, 1, 500] | None = None,
            kalman_q: app_commands.Range[float, 1e-7, 1.0] | None = None,
            kalman_r: app_commands.Range[float, 1e-7, 1.0] | None = None,
            kalman_window: app_commands.Range[int, 5, 500] | None = None,
            bull_exit: bool | None = None,
            bull_exit_boost: app_commands.Range[float, 0.0, 5.0] | None = None,
            max_bar_lag: app_commands.Range[float, 0.0, 86400.0] | None = None,
        ) -> None:
            if not await self._authorize(interaction):
                return
            lang = self._lang_for(interaction)
            tf = (timeframe or self.config.timeframe).strip().lower()
            if tf not in SUPPORTED_SCANNER_TIMEFRAMES:
                tf = "1h"
            ephemeral = self.config.resolve_ephemeral(is_ops=False)
            await interaction.response.defer(ephemeral=ephemeral, thinking=True)
            overrides = _build_quant_overrides(
                regime_symbol=regime_symbol,
                window_type=window_type,
                rolling_window=rolling_window,
                min_train_bars=min_train_bars,
                retrain_interval=retrain_interval,
                kalman_q=kalman_q,
                kalman_r=kalman_r,
                kalman_window=kalman_window,
                entry_z=entry_z,
                exit_z=exit_z,
            )

            async with self.heavy_semaphore:
                code, output = await self.dry_scan_service.run_dry_scan(
                    timeframe=tf,
                    symbols=symbols,
                    provider=provider,
                    overrides=overrides,
                    alert_on_exit=alert_on_exit,
                    bull_exit=bull_exit,
                    bull_exit_boost=bull_exit_boost,
                    max_bar_lag=max_bar_lag,
                    lang=lang,
                )

            badge = "✅" if code == 0 else "⚠️"
            header = t(
                "bot.msg.scan_now_header",
                lang=lang,
                badge=badge,
                timeframe=tf,
                code=code,
            )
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
            description=_ls("bot.cmd.restart.desc"),
        )
        async def restart_cmd(interaction: discord.Interaction) -> None:
            if not await self._authorize(interaction):
                return
            lang = self._lang_for(interaction)
            ephemeral = self.config.resolve_ephemeral(is_ops=True)
            view = RestartConfirmView(
                requester_id=interaction.user.id,
                service_inspector=self.service_inspector,
                restart_lock=self.restart_lock,
                lang=lang,
            )
            await interaction.response.send_message(
                t(
                    "bot.msg.restart_prompt",
                    lang=lang,
                    service=self.config.service_name,
                    mode=self.config.systemd_mode,
                ),
                view=view,
                ephemeral=ephemeral,
            )
            view.message = await interaction.original_response()

        @self.tree.command(
            name="language",
            description=_ls("bot.cmd.language.desc"),
        )
        @app_commands.describe(mode=_ls("bot.cmd.language.param.mode"))
        @app_commands.choices(
            mode=[
                app_commands.Choice(name=_ls("bot.choice.language.auto"), value="auto"),
                app_commands.Choice(name=_ls("bot.choice.language.en"), value="en"),
                app_commands.Choice(name=_ls("bot.choice.language.vi"), value="vi"),
            ]
        )
        async def language_cmd(
            interaction: discord.Interaction,
            mode: str | None = None,
        ) -> None:
            if not await self._authorize(interaction):
                return
            ephemeral = self.config.resolve_ephemeral(is_ops=True)
            await interaction.response.defer(ephemeral=ephemeral, thinking=True)

            store = self.language_store
            cli_override = store is None
            updated = False
            sync_status: str | None = None
            prev_mode = self._effective_language_mode()
            if store is None:
                state = LanguageState(
                    mode=self.config.language_mode,
                    base_mode=self.config.language_mode,
                    is_customized=False,
                )
            elif mode is not None:
                updated = True
                state = await asyncio.to_thread(
                    store.set_mode,
                    mode,
                    updated_by=f"discord:{interaction.user.id}",
                )
                if state.mode != prev_mode:
                    try:
                        await self._sync_commands()
                        sync_status = (
                            "guild" if self.config.guild_id is not None else "global"
                        )
                    except discord.HTTPException as exc:
                        sync_status = "failed"
                        logger.warning(
                            "Failed to re-sync slash command descriptions after /language %s: %s",
                            state.mode,
                            redact_secrets(str(exc), self.secrets),
                        )
            else:
                state = await asyncio.to_thread(store.get_state)

            eff_bot = resolve_effective_language(
                state.mode,
                discord_locale=getattr(interaction, "locale", None),
            )
            eff_scanner = resolve_effective_language(state.mode)
            embed = build_language_embed(
                state,
                effective_bot_lang=eff_bot,
                effective_scanner_lang=eff_scanner,
                updated=updated,
                cli_override=cli_override,
                sync_status=sync_status,
                lang=eff_bot,
            )
            await interaction.followup.send(embed=embed, ephemeral=ephemeral)

        watchlist_group = app_commands.Group(
            name="watchlist",
            description=_ls("bot.cmd.watchlist.desc"),
        )

        @watchlist_group.command(
            name="list",
            description=_ls("bot.cmd.watchlist.list.desc"),
        )
        async def watchlist_list_cmd(interaction: discord.Interaction) -> None:
            if not await self._authorize(interaction):
                return
            lang = self._lang_for(interaction)
            ephemeral = self.config.resolve_ephemeral(is_ops=False)
            await interaction.response.defer(ephemeral=ephemeral, thinking=True)
            snapshot = await asyncio.to_thread(self.watchlist_service.get_status)
            await interaction.followup.send(
                embed=build_watchlist_status_embed(snapshot, lang=lang),
                ephemeral=ephemeral,
            )

        @watchlist_group.command(
            name="add",
            description=_ls("bot.cmd.watchlist.add.desc"),
        )
        @app_commands.describe(
            symbols=_ls("bot.cmd.watchlist.add.param.symbols"),
            validate=_ls("bot.cmd.watchlist.add.param.validate"),
        )
        async def watchlist_add_cmd(
            interaction: discord.Interaction,
            symbols: str,
            validate: bool = True,
        ) -> None:
            if not await self._authorize(interaction):
                return
            lang = self._lang_for(interaction)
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
                        lang=lang,
                    )
            else:
                result = await asyncio.to_thread(
                    self.watchlist_service.add_symbols,
                    symbols,
                    validate=False,
                    updated_by=updated_by,
                    lang=lang,
                )
            await interaction.followup.send(
                embed=build_watchlist_mutation_embed(result, lang=lang),
                ephemeral=ephemeral,
            )

        @watchlist_group.command(
            name="remove",
            description=_ls("bot.cmd.watchlist.remove.desc"),
        )
        @app_commands.describe(symbols=_ls("bot.cmd.watchlist.remove.param.symbols"))
        async def watchlist_remove_cmd(
            interaction: discord.Interaction,
            symbols: str,
        ) -> None:
            if not await self._authorize(interaction):
                return
            lang = self._lang_for(interaction)
            ephemeral = self.config.resolve_ephemeral(is_ops=True)
            await interaction.response.defer(ephemeral=ephemeral, thinking=True)
            result = await asyncio.to_thread(
                self.watchlist_service.remove_symbols,
                symbols,
                updated_by=f"discord:{interaction.user.id}",
            )
            await interaction.followup.send(
                embed=build_watchlist_mutation_embed(result, lang=lang),
                ephemeral=ephemeral,
            )

        @watchlist_group.command(
            name="reset",
            description=_ls("bot.cmd.watchlist.reset.desc"),
        )
        async def watchlist_reset_cmd(interaction: discord.Interaction) -> None:
            if not await self._authorize(interaction):
                return
            lang = self._lang_for(interaction)
            ephemeral = self.config.resolve_ephemeral(is_ops=True)
            await interaction.response.defer(ephemeral=ephemeral, thinking=True)
            result = await asyncio.to_thread(self.watchlist_service.reset)
            await interaction.followup.send(
                embed=build_watchlist_mutation_embed(result, lang=lang),
                ephemeral=ephemeral,
            )

        @watchlist_group.command(
            name="regime",
            description=_ls("bot.cmd.watchlist.regime.desc"),
        )
        @app_commands.describe(
            symbol=_ls("bot.cmd.watchlist.regime.param.symbol"),
            regime_symbol=_ls("bot.cmd.watchlist.regime.param.regime_symbol"),
            validate=_ls("bot.cmd.watchlist.regime.param.validate"),
        )
        async def watchlist_regime_cmd(
            interaction: discord.Interaction,
            symbol: str,
            regime_symbol: str | None = None,
            validate: bool = True,
        ) -> None:
            if not await self._authorize(interaction):
                return
            lang = self._lang_for(interaction)
            is_mut = regime_symbol is not None and bool(regime_symbol.strip())
            ephemeral = self.config.resolve_ephemeral(is_ops=is_mut)
            await interaction.response.defer(ephemeral=ephemeral, thinking=True)
            updated_by = f"discord:{interaction.user.id}"
            if not is_mut or regime_symbol is None:
                result = await asyncio.to_thread(
                    self.watchlist_service.inspect_symbol_regime,
                    symbol,
                    lang=lang,
                )
            elif regime_symbol.strip().lower() in {"auto", "clear", "reset"}:
                result = await asyncio.to_thread(
                    self.watchlist_service.clear_symbol_regime,
                    symbol,
                    updated_by=updated_by,
                    lang=lang,
                )
            elif validate:
                async with self.heavy_semaphore:
                    result = await asyncio.to_thread(
                        self.watchlist_service.set_symbol_regime,
                        symbol,
                        regime_symbol,
                        validate=True,
                        updated_by=updated_by,
                        lang=lang,
                    )
            else:
                result = await asyncio.to_thread(
                    self.watchlist_service.set_symbol_regime,
                    symbol,
                    regime_symbol,
                    validate=False,
                    updated_by=updated_by,
                    lang=lang,
                )
            await interaction.followup.send(
                embed=build_watchlist_regime_embed(result, lang=lang),
                ephemeral=ephemeral,
            )

        self.tree.add_command(watchlist_group)
        self._register_holdings_commands()
        self._register_params_commands()
        self._register_schedule_commands()
        self._register_autodelete_commands()

    def _register_holdings_commands(self) -> None:
        holdings_group = app_commands.Group(
            name="holdings",
            description=_ls("bot.cmd.holdings.desc"),
        )

        @holdings_group.command(
            name="list",
            description=_ls("bot.cmd.holdings.list.desc"),
        )
        async def holdings_list_cmd(interaction: discord.Interaction) -> None:
            if not await self._authorize(interaction):
                return
            lang = self._lang_for(interaction)
            ephemeral = self.config.resolve_ephemeral(is_ops=True)
            await interaction.response.defer(ephemeral=ephemeral, thinking=True)
            snapshot = await asyncio.to_thread(self.holdings_service.get_status)
            await interaction.followup.send(
                embed=build_holdings_status_embed(snapshot, lang=lang),
                ephemeral=ephemeral,
            )

        @holdings_group.command(
            name="add",
            description=_ls("bot.cmd.holdings.add.desc"),
        )
        @app_commands.describe(
            symbols=_ls("bot.cmd.holdings.add.param.symbols"),
            entry_price=_ls("bot.cmd.holdings.add.param.entry_price"),
            note=_ls("bot.cmd.holdings.add.param.note"),
            validate=_ls("bot.cmd.holdings.add.param.validate"),
        )
        async def holdings_add_cmd(
            interaction: discord.Interaction,
            symbols: str,
            entry_price: app_commands.Range[float, 0.01, 1_000_000.0] | None = None,
            note: str | None = None,
            validate: bool = True,
        ) -> None:
            if not await self._authorize(interaction):
                return
            lang = self._lang_for(interaction)
            ephemeral = self.config.resolve_ephemeral(is_ops=True)
            await interaction.response.defer(ephemeral=ephemeral, thinking=True)
            updated_by = f"discord:{interaction.user.id}"
            if validate:
                async with self.heavy_semaphore:
                    result = await asyncio.to_thread(
                        self.holdings_service.add_symbols,
                        symbols,
                        entry_price=entry_price,
                        note=note,
                        validate=True,
                        updated_by=updated_by,
                        lang=lang,
                    )
            else:
                result = await asyncio.to_thread(
                    self.holdings_service.add_symbols,
                    symbols,
                    entry_price=entry_price,
                    note=note,
                    validate=False,
                    updated_by=updated_by,
                    lang=lang,
                )
            await interaction.followup.send(
                embed=build_holdings_mutation_embed(result, lang=lang),
                ephemeral=ephemeral,
            )

        @holdings_group.command(
            name="remove",
            description=_ls("bot.cmd.holdings.remove.desc"),
        )
        @app_commands.describe(symbols=_ls("bot.cmd.holdings.remove.param.symbols"))
        async def holdings_remove_cmd(
            interaction: discord.Interaction,
            symbols: str,
        ) -> None:
            if not await self._authorize(interaction):
                return
            lang = self._lang_for(interaction)
            ephemeral = self.config.resolve_ephemeral(is_ops=True)
            await interaction.response.defer(ephemeral=ephemeral, thinking=True)
            result = await asyncio.to_thread(
                self.holdings_service.remove_symbols,
                symbols,
            )
            await interaction.followup.send(
                embed=build_holdings_mutation_embed(result, lang=lang),
                ephemeral=ephemeral,
            )

        @holdings_group.command(
            name="clear",
            description=_ls("bot.cmd.holdings.clear.desc"),
        )
        async def holdings_clear_cmd(interaction: discord.Interaction) -> None:
            if not await self._authorize(interaction):
                return
            lang = self._lang_for(interaction)
            ephemeral = self.config.resolve_ephemeral(is_ops=True)
            await interaction.response.defer(ephemeral=ephemeral, thinking=True)
            result = await asyncio.to_thread(self.holdings_service.clear)
            await interaction.followup.send(
                embed=build_holdings_mutation_embed(result, lang=lang),
                ephemeral=ephemeral,
            )

        self.tree.add_command(holdings_group)

    def _register_params_commands(self) -> None:
        params_group = app_commands.Group(
            name="params",
            description=_ls("bot.cmd.params.desc"),
        )

        @params_group.command(
            name="view",
            description=_ls("bot.cmd.params.view.desc"),
        )
        @app_commands.describe(
            symbol=_ls("bot.cmd.params.param.symbol"),
            timeframe=_ls("bot.cmd.params.param.timeframe"),
        )
        @app_commands.choices(
            timeframe=[
                app_commands.Choice(name="1h", value="1h"),
                app_commands.Choice(name="15m", value="15m"),
                app_commands.Choice(name="1d", value="1d"),
            ]
        )
        async def params_view_cmd(
            interaction: discord.Interaction,
            symbol: str | None = None,
            timeframe: str | None = None,
        ) -> None:
            if not await self._authorize(interaction):
                return
            lang = self._lang_for(interaction)
            ephemeral = self.config.resolve_ephemeral(is_ops=False)
            await interaction.response.defer(ephemeral=ephemeral, thinking=True)
            result = await asyncio.to_thread(
                self.params_service.view_params,
                symbol,
                timeframe,
                lang=lang,
            )
            await interaction.followup.send(
                embed=build_params_view_embed(result, lang=lang),
                ephemeral=ephemeral,
            )

        @params_group.command(
            name="tune",
            description=_ls("bot.cmd.params.tune.desc"),
        )
        @app_commands.describe(
            symbol=_ls("bot.cmd.params.param.symbol"),
            timeframe=_ls("bot.cmd.params.param.timeframe"),
            objective=_ls("bot.cmd.params.tune.param.objective"),
            apply=_ls("bot.cmd.params.tune.param.apply"),
        )
        @app_commands.choices(
            timeframe=[
                app_commands.Choice(name="1h", value="1h"),
                app_commands.Choice(name="15m", value="15m"),
                app_commands.Choice(name="1d", value="1d"),
            ],
            objective=[
                app_commands.Choice(name="sharpe_dd", value="sharpe_dd"),
                app_commands.Choice(name="sharpe", value="sharpe"),
                app_commands.Choice(name="calmar", value="calmar"),
                app_commands.Choice(name="return", value="return"),
            ],
        )
        async def params_tune_cmd(
            interaction: discord.Interaction,
            symbol: str | None = None,
            timeframe: str | None = None,
            objective: str = "sharpe_dd",
            apply: bool = True,
        ) -> None:
            if not await self._authorize(interaction):
                return
            lang = self._lang_for(interaction)
            ephemeral = self.config.resolve_ephemeral(is_ops=apply)
            await interaction.response.defer(ephemeral=ephemeral, thinking=True)
            updated_by = f"discord:{interaction.user.id}"
            async with self.heavy_semaphore:
                result = await asyncio.to_thread(
                    self.params_service.tune_params,
                    symbol,
                    timeframe,
                    objective=objective,
                    apply=apply,
                    updated_by=updated_by,
                    lang=lang,
                )
            await interaction.followup.send(
                embed=build_params_tune_embed(result, lang=lang),
                ephemeral=ephemeral,
            )

        @params_group.command(
            name="set",
            description=_ls("bot.cmd.params.set.desc"),
        )
        @app_commands.describe(
            symbol=_ls("bot.cmd.params.set.param.symbol"),
            timeframe=_ls("bot.cmd.params.param.timeframe"),
            entry_z=_ls("bot.cmd.quant.param.entry_z"),
            exit_z=_ls("bot.cmd.quant.param.exit_z"),
            kalman_q=_ls("bot.cmd.quant.param.kalman_q"),
            kalman_r=_ls("bot.cmd.quant.param.kalman_r"),
            kalman_window=_ls("bot.cmd.quant.param.kalman_window"),
        )
        @app_commands.choices(
            timeframe=[
                app_commands.Choice(name="1h", value="1h"),
                app_commands.Choice(name="15m", value="15m"),
                app_commands.Choice(name="1d", value="1d"),
            ]
        )
        async def params_set_cmd(
            interaction: discord.Interaction,
            symbol: str,
            timeframe: str | None = None,
            entry_z: app_commands.Range[float, -10.0, 0.0] | None = None,
            exit_z: app_commands.Range[float, -5.0, 10.0] | None = None,
            kalman_q: app_commands.Range[float, 1e-7, 1.0] | None = None,
            kalman_r: app_commands.Range[float, 1e-7, 1.0] | None = None,
            kalman_window: app_commands.Range[int, 5, 500] | None = None,
        ) -> None:
            if not await self._authorize(interaction):
                return
            lang = self._lang_for(interaction)
            ephemeral = self.config.resolve_ephemeral(is_ops=True)
            await interaction.response.defer(ephemeral=ephemeral, thinking=True)
            profile = await asyncio.to_thread(
                self.params_service.set_manual_params,
                symbol,
                timeframe,
                entry_z=entry_z,
                exit_z=exit_z,
                kalman_q=kalman_q,
                kalman_r=kalman_r,
                kalman_window=kalman_window,
                updated_by=f"discord:{interaction.user.id}",
                lang=lang,
            )
            await interaction.followup.send(
                embed=build_params_set_embed(profile, lang=lang),
                ephemeral=ephemeral,
            )

        @params_group.command(
            name="reset",
            description=_ls("bot.cmd.params.reset.desc"),
        )
        @app_commands.describe(
            symbol=_ls("bot.cmd.params.param.symbol"),
            timeframe=_ls("bot.cmd.params.param.timeframe"),
        )
        @app_commands.choices(
            timeframe=[
                app_commands.Choice(name="1h", value="1h"),
                app_commands.Choice(name="15m", value="15m"),
                app_commands.Choice(name="1d", value="1d"),
            ]
        )
        async def params_reset_cmd(
            interaction: discord.Interaction,
            symbol: str | None = None,
            timeframe: str | None = None,
        ) -> None:
            if not await self._authorize(interaction):
                return
            lang = self._lang_for(interaction)
            ephemeral = self.config.resolve_ephemeral(is_ops=True)
            await interaction.response.defer(ephemeral=ephemeral, thinking=True)
            target_sym, tf, removed = await asyncio.to_thread(
                self.params_service.reset_params,
                symbol,
                timeframe,
                lang=lang,
            )
            await interaction.followup.send(
                embed=build_params_reset_embed(target_sym, tf, removed, lang=lang),
                ephemeral=ephemeral,
            )

        self.tree.add_command(params_group)

    def _register_schedule_commands(self) -> None:
        schedule_group = app_commands.Group(
            name="schedule",
            description=_ls("bot.cmd.schedule.desc"),
        )

        def _timeframe_choices(*, include_all: bool = False) -> list[app_commands.Choice[str]]:
            choices = [
                app_commands.Choice(name="1h", value="1h"),
                app_commands.Choice(name="15m", value="15m"),
                app_commands.Choice(name="1d", value="1d"),
            ]
            if include_all:
                choices.append(
                    app_commands.Choice(
                        name=_ls("bot.choice.schedule.off_all"), value="all"
                    )
                )
            return choices

        def _resolve_report_channel(
            interaction: discord.Interaction,
            channel: discord.TextChannel | discord.Thread | None,
        ) -> discord.TextChannel | discord.Thread | None:
            candidate = channel if channel is not None else interaction.channel
            if isinstance(candidate, (discord.TextChannel, discord.Thread)):
                return candidate
            return None

        @schedule_group.command(
            name="set",
            description=_ls("bot.cmd.schedule.set.desc"),
        )
        @app_commands.describe(
            frequency=_ls("bot.cmd.schedule.param.frequency"),
            timeframe=_ls("bot.cmd.schedule.param.timeframe"),
            day_of_week=_ls("bot.cmd.schedule.param.day_of_week"),
            day_of_month=_ls("bot.cmd.schedule.param.day_of_month"),
            time_et=_ls("bot.cmd.schedule.param.time_et"),
            interval_days=_ls("bot.cmd.schedule.param.interval_days"),
            objective=_ls("bot.cmd.schedule.param.objective"),
            symbols=_ls("bot.cmd.schedule.param.symbols"),
            channel=_ls("bot.cmd.schedule.param.channel"),
            notify=_ls("bot.cmd.schedule.param.notify"),
            refresh_data=_ls("bot.cmd.schedule.param.refresh_data"),
            apply=_ls("bot.cmd.schedule.param.apply"),
        )
        @app_commands.choices(
            frequency=[
                app_commands.Choice(
                    name=_ls(f"bot.choice.schedule.freq.{freq}"), value=freq
                )
                for freq in SUPPORTED_SCHEDULE_FREQUENCIES
            ],
            timeframe=_timeframe_choices(),
            day_of_week=[
                app_commands.Choice(
                    name=_ls(f"bot.choice.schedule.day.{code}"), value=code
                )
                for code in WEEKDAY_CODES
            ],
            objective=[
                app_commands.Choice(name="sharpe_dd", value="sharpe_dd"),
                app_commands.Choice(name="sharpe", value="sharpe"),
                app_commands.Choice(name="calmar", value="calmar"),
                app_commands.Choice(name="return", value="return"),
            ],
        )
        async def schedule_set_cmd(
            interaction: discord.Interaction,
            frequency: str,
            timeframe: str | None = None,
            day_of_week: str = DEFAULT_SCHEDULE_WEEKDAY,
            day_of_month: app_commands.Range[int, 1, 31] = DEFAULT_SCHEDULE_DAY_OF_MONTH,
            time_et: str = DEFAULT_SCHEDULE_TIME_ET,
            interval_days: app_commands.Range[int, MIN_INTERVAL_DAYS, MAX_INTERVAL_DAYS] | None = None,
            objective: str = "sharpe_dd",
            symbols: str | None = None,
            channel: discord.TextChannel | discord.Thread | None = None,
            notify: bool = True,
            refresh_data: bool = True,
            apply: bool = True,
        ) -> None:
            if not await self._authorize(interaction):
                return
            lang = self._lang_for(interaction)
            tf = (timeframe or self.config.timeframe).strip().lower()

            target_channel: discord.TextChannel | discord.Thread | None = None
            report_channel_id: int | None = None
            if notify:
                target_channel = _resolve_report_channel(interaction, channel)
                if target_channel is None:
                    await interaction.response.send_message(
                        t("bot.err.schedule.invalid_channel", lang=lang),
                        ephemeral=True,
                    )
                    return
                if (
                    self.guard.allowed_channel_ids
                    and target_channel.id not in self.guard.allowed_channel_ids
                ):
                    await interaction.response.send_message(
                        f"⛔ {self.guard.denial_reason(interaction.user.id, target_channel.id, lang=lang)}",
                        ephemeral=True,
                    )
                    return
                report_channel_id = target_channel.id

            parsed_symbols: tuple[str, ...] = ()
            if symbols is not None and symbols.strip():
                valid_syms, invalid_syms = parse_symbol_tokens(symbols)
                if invalid_syms or not valid_syms:
                    bad = ", ".join(invalid_syms) if invalid_syms else symbols.strip()
                    await interaction.response.send_message(
                        t("bot.err.schedule.invalid_symbols", lang=lang, symbols=bad),
                        ephemeral=True,
                    )
                    return
                parsed_symbols = valid_syms

            try:
                clean_freq, clean_dow, clean_dom, clean_time, clean_interval, clean_obj = (
                    validate_schedule_params(
                        frequency,
                        day_of_week=day_of_week,
                        day_of_month=day_of_month,
                        time_et=time_et,
                        interval_days=interval_days,
                        objective=objective,
                    )
                )
            except ScheduleParseError as exc:
                await interaction.response.send_message(
                    t(
                        "bot.err.schedule.invalid_input",
                        lang=lang,
                        error=t(exc.key, lang=lang, **exc.params),
                    ),
                    ephemeral=True,
                )
                return
            except ValueError as exc:
                await interaction.response.send_message(
                    t("bot.err.schedule.invalid_input", lang=lang, error=str(exc)),
                    ephemeral=True,
                )
                return

            ephemeral = self.config.resolve_ephemeral(is_ops=True)
            await interaction.response.defer(ephemeral=ephemeral, thinking=True)
            schedule = await asyncio.to_thread(
                self.autotune_schedule_store.upsert_schedule,
                timeframe=tf,
                frequency=clean_freq,
                day_of_week=clean_dow,
                day_of_month=clean_dom,
                time_et=clean_time,
                interval_days=clean_interval,
                objective=clean_obj,
                symbols=parsed_symbols,
                channel_id=report_channel_id,
                apply=apply,
                refresh_data=refresh_data,
                enabled=True,
                updated_by=f"discord:{interaction.user.id}",
            )
            missing_perms = (
                self.autotune_scheduler.check_channel_permissions(target_channel)
                if target_channel is not None
                else []
            )
            embed = build_schedule_mutation_embed(
                action="set",
                timeframe=schedule.timeframe,
                schedule=schedule,
                missing_permissions=missing_perms,
                lang=lang,
            )
            await interaction.followup.send(embed=embed, ephemeral=ephemeral)

        @schedule_group.command(
            name="status",
            description=_ls("bot.cmd.schedule.status.desc"),
        )
        @app_commands.describe(
            timeframe=_ls("bot.cmd.schedule.param.timeframe_filter"),
        )
        @app_commands.choices(timeframe=_timeframe_choices())
        async def schedule_status_cmd(
            interaction: discord.Interaction,
            timeframe: str | None = None,
        ) -> None:
            if not await self._authorize(interaction):
                return
            lang = self._lang_for(interaction)
            ephemeral = self.config.resolve_ephemeral(is_ops=True)
            await interaction.response.defer(ephemeral=ephemeral, thinking=True)
            if timeframe is not None:
                found = await asyncio.to_thread(
                    self.autotune_schedule_store.get_schedule, timeframe
                )
                schedules = [found] if found is not None else []
            else:
                schedules = await asyncio.to_thread(
                    self.autotune_schedule_store.list_schedules
                )
            embed = build_schedule_status_embed(
                schedules,
                check_interval_seconds=self.config.autotune_schedule_check_interval_seconds,
                lang=lang,
            )
            await interaction.followup.send(embed=embed, ephemeral=ephemeral)

        @schedule_group.command(
            name="pause",
            description=_ls("bot.cmd.schedule.pause.desc"),
        )
        @app_commands.describe(timeframe=_ls("bot.cmd.schedule.param.timeframe"))
        @app_commands.choices(timeframe=_timeframe_choices())
        async def schedule_pause_cmd(
            interaction: discord.Interaction,
            timeframe: str | None = None,
        ) -> None:
            if not await self._authorize(interaction):
                return
            lang = self._lang_for(interaction)
            tf = (timeframe or self.config.timeframe).strip().lower()
            ephemeral = self.config.resolve_ephemeral(is_ops=True)
            await interaction.response.defer(ephemeral=ephemeral, thinking=True)
            updated = await asyncio.to_thread(
                self.autotune_schedule_store.set_enabled,
                tf,
                False,
                updated_by=f"discord:{interaction.user.id}",
            )
            embed = build_schedule_mutation_embed(
                action="pause",
                timeframe=tf,
                schedule=updated,
                lang=lang,
            )
            await interaction.followup.send(embed=embed, ephemeral=ephemeral)

        @schedule_group.command(
            name="resume",
            description=_ls("bot.cmd.schedule.resume.desc"),
        )
        @app_commands.describe(timeframe=_ls("bot.cmd.schedule.param.timeframe"))
        @app_commands.choices(timeframe=_timeframe_choices())
        async def schedule_resume_cmd(
            interaction: discord.Interaction,
            timeframe: str | None = None,
        ) -> None:
            if not await self._authorize(interaction):
                return
            lang = self._lang_for(interaction)
            tf = (timeframe or self.config.timeframe).strip().lower()
            ephemeral = self.config.resolve_ephemeral(is_ops=True)
            await interaction.response.defer(ephemeral=ephemeral, thinking=True)
            updated = await asyncio.to_thread(
                self.autotune_schedule_store.set_enabled,
                tf,
                True,
                updated_by=f"discord:{interaction.user.id}",
            )
            embed = build_schedule_mutation_embed(
                action="resume",
                timeframe=tf,
                schedule=updated,
                lang=lang,
            )
            await interaction.followup.send(embed=embed, ephemeral=ephemeral)

        @schedule_group.command(
            name="off",
            description=_ls("bot.cmd.schedule.off.desc"),
        )
        @app_commands.describe(timeframe=_ls("bot.cmd.schedule.param.timeframe_off"))
        @app_commands.choices(timeframe=_timeframe_choices(include_all=True))
        async def schedule_off_cmd(
            interaction: discord.Interaction,
            timeframe: str | None = None,
        ) -> None:
            if not await self._authorize(interaction):
                return
            lang = self._lang_for(interaction)
            tf = (timeframe or self.config.timeframe).strip().lower()
            ephemeral = self.config.resolve_ephemeral(is_ops=True)
            await interaction.response.defer(ephemeral=ephemeral, thinking=True)
            if tf == "all":
                removed_count = await asyncio.to_thread(
                    self.autotune_schedule_store.clear_all
                )
                embed = build_schedule_mutation_embed(
                    action="off_all",
                    timeframe="all",
                    removed_count=removed_count,
                    lang=lang,
                )
            else:
                removed = await asyncio.to_thread(
                    self.autotune_schedule_store.remove_schedule, tf
                )
                embed = build_schedule_mutation_embed(
                    action="off",
                    timeframe=tf,
                    schedule=removed,
                    lang=lang,
                )
            await interaction.followup.send(embed=embed, ephemeral=ephemeral)

        @schedule_group.command(
            name="run",
            description=_ls("bot.cmd.schedule.run.desc"),
        )
        @app_commands.describe(
            timeframe=_ls("bot.cmd.schedule.param.timeframe"),
            dry_run=_ls("bot.cmd.schedule.param.dry_run"),
        )
        @app_commands.choices(timeframe=_timeframe_choices())
        async def schedule_run_cmd(
            interaction: discord.Interaction,
            timeframe: str | None = None,
            dry_run: bool = False,
        ) -> None:
            if not await self._authorize(interaction):
                return
            lang = self._lang_for(interaction)
            tf = (timeframe or self.config.timeframe).strip().lower()
            schedule = await asyncio.to_thread(
                self.autotune_schedule_store.get_schedule, tf
            )
            if schedule is None:
                await interaction.response.send_message(
                    t("bot.err.schedule.not_found", lang=lang, timeframe=tf),
                    ephemeral=True,
                )
                return
            ephemeral = self.config.resolve_ephemeral(is_ops=not dry_run)
            await interaction.response.defer(ephemeral=ephemeral, thinking=True)
            execution = await self.autotune_scheduler.execute_schedule(
                self,
                schedule,
                dry_run=dry_run,
                is_manual=True,
                notify=False,
                lang=lang,
            )
            embed = build_scheduled_tune_report_embed(execution, lang=lang)
            await interaction.followup.send(embed=embed, ephemeral=ephemeral)

        self.tree.add_command(schedule_group)

    def _register_autodelete_commands(self) -> None:
        autodelete_group = app_commands.Group(
            name="autodelete",
            description=_ls("bot.cmd.autodelete.desc"),
        )

        def _resolve_target_channel(
            interaction: discord.Interaction,
            channel: discord.TextChannel | discord.Thread | None,
        ) -> discord.TextChannel | discord.Thread | None:
            candidate = channel if channel is not None else interaction.channel
            if isinstance(candidate, (discord.TextChannel, discord.Thread)):
                return candidate
            return None

        async def _ensure_target_channel_allowed(
            interaction: discord.Interaction,
            target: discord.TextChannel | discord.Thread | None,
            *,
            lang: str,
        ) -> discord.TextChannel | discord.Thread | None:
            if target is None:
                await interaction.response.send_message(
                    t("bot.msg.autodelete_invalid_channel", lang=lang),
                    ephemeral=True,
                )
                return None
            if (
                self.guard.allowed_channel_ids
                and target.id not in self.guard.allowed_channel_ids
            ):
                await interaction.response.send_message(
                    f"⛔ {self.guard.denial_reason(interaction.user.id, target.id, lang=lang)}",
                    ephemeral=True,
                )
                return None
            return target

        @autodelete_group.command(
            name="set",
            description=_ls("bot.cmd.autodelete.set.desc"),
        )
        @app_commands.describe(
            duration=_ls("bot.cmd.autodelete.set.param.duration"),
            channel=_ls("bot.cmd.autodelete.param.channel"),
        )
        async def autodelete_set_cmd(
            interaction: discord.Interaction,
            duration: str,
            channel: discord.TextChannel | discord.Thread | None = None,
        ) -> None:
            if not await self._authorize(interaction):
                return
            lang = self._lang_for(interaction)
            target = await _ensure_target_channel_allowed(
                interaction, _resolve_target_channel(interaction, channel), lang=lang
            )
            if target is None:
                return
            try:
                max_age_seconds = parse_duration_seconds(duration)
            except DurationParseError as exc:
                await interaction.response.send_message(
                    t(
                        "bot.msg.autodelete_invalid_duration",
                        lang=lang,
                        error=t(exc.key, lang=lang, **exc.params),
                    ),
                    ephemeral=True,
                )
                return
            except ValueError as exc:
                await interaction.response.send_message(
                    t("bot.msg.autodelete_invalid_duration", lang=lang, error=str(exc)),
                    ephemeral=True,
                )
                return

            ephemeral = self.config.resolve_ephemeral(is_ops=True)
            await interaction.response.defer(ephemeral=ephemeral, thinking=True)
            rule = await asyncio.to_thread(
                self.autodelete_store.set_rule,
                target.id,
                max_age_seconds,
                updated_by=f"discord:{interaction.user.id}",
            )
            missing_perms = self.autodelete_manager.check_channel_permissions(target)
            embed = build_autodelete_rule_embed(
                channel_id=target.id,
                action="set",
                rule=rule,
                missing_permissions=missing_perms,
                sweep_interval_seconds=self.config.autodelete_sweep_interval_seconds,
                lang=lang,
            )
            await interaction.followup.send(embed=embed, ephemeral=ephemeral)

        @autodelete_group.command(
            name="off",
            description=_ls("bot.cmd.autodelete.off.desc"),
        )
        @app_commands.describe(channel=_ls("bot.cmd.autodelete.param.channel"))
        async def autodelete_off_cmd(
            interaction: discord.Interaction,
            channel: discord.TextChannel | discord.Thread | None = None,
        ) -> None:
            if not await self._authorize(interaction):
                return
            lang = self._lang_for(interaction)
            target = await _ensure_target_channel_allowed(
                interaction, _resolve_target_channel(interaction, channel), lang=lang
            )
            if target is None:
                return
            ephemeral = self.config.resolve_ephemeral(is_ops=True)
            await interaction.response.defer(ephemeral=ephemeral, thinking=True)
            removed = await asyncio.to_thread(
                self.autodelete_store.remove_rule, target.id
            )
            embed = build_autodelete_rule_embed(
                channel_id=target.id,
                action="off",
                rule=removed,
                sweep_interval_seconds=self.config.autodelete_sweep_interval_seconds,
                lang=lang,
            )
            await interaction.followup.send(embed=embed, ephemeral=ephemeral)

        @autodelete_group.command(
            name="status",
            description=_ls("bot.cmd.autodelete.status.desc"),
        )
        async def autodelete_status_cmd(interaction: discord.Interaction) -> None:
            if not await self._authorize(interaction):
                return
            lang = self._lang_for(interaction)
            ephemeral = self.config.resolve_ephemeral(is_ops=True)
            await interaction.response.defer(ephemeral=ephemeral, thinking=True)
            rules = await asyncio.to_thread(self.autodelete_store.list_rules)
            embed = build_autodelete_status_embed(
                rules,
                sweep_interval_seconds=self.config.autodelete_sweep_interval_seconds,
                lang=lang,
            )
            await interaction.followup.send(embed=embed, ephemeral=ephemeral)

        @autodelete_group.command(
            name="run",
            description=_ls("bot.cmd.autodelete.run.desc"),
        )
        @app_commands.describe(
            channel=_ls("bot.cmd.autodelete.param.channel"),
            dry_run=_ls("bot.cmd.autodelete.run.param.dry_run"),
        )
        async def autodelete_run_cmd(
            interaction: discord.Interaction,
            channel: discord.TextChannel | discord.Thread | None = None,
            dry_run: bool = False,
        ) -> None:
            if not await self._authorize(interaction):
                return
            lang = self._lang_for(interaction)
            target = await _ensure_target_channel_allowed(
                interaction, _resolve_target_channel(interaction, channel), lang=lang
            )
            if target is None:
                return
            rule = await asyncio.to_thread(self.autodelete_store.get_rule, target.id)
            if rule is None:
                await interaction.response.send_message(
                    t(
                        "bot.msg.autodelete_no_rule",
                        lang=lang,
                        channel=f"<#{target.id}>",
                    ),
                    ephemeral=True,
                )
                return
            ephemeral = self.config.resolve_ephemeral(is_ops=True)
            await interaction.response.defer(ephemeral=ephemeral, thinking=True)
            result = await self.autodelete_manager.sweep_channel(
                target, rule, dry_run=dry_run
            )
            embed = build_autodelete_sweep_embed(result, lang=lang)
            await interaction.followup.send(embed=embed, ephemeral=ephemeral)

        self.tree.add_command(autodelete_group)

        macro_group = app_commands.Group(
            name="macro",
            description=_ls("bot.cmd.macro.desc"),
        )

        @macro_group.command(
            name="status",
            description=_ls("bot.cmd.macro.status.desc"),
        )
        @app_commands.describe(days=_ls("bot.cmd.macro.status.param.days"))
        async def macro_status_cmd(
            interaction: discord.Interaction,
            days: app_commands.Range[int, 1, 90] = 14,
        ) -> None:
            if not await self._authorize(interaction):
                return
            lang = self._lang_for(interaction)
            ephemeral = self.config.resolve_ephemeral(is_ops=False)
            await interaction.response.defer(ephemeral=ephemeral, thinking=True)
            try:
                overview = await asyncio.to_thread(
                    self.quant_service.get_macro_overview,
                    days=int(days),
                    allow_network=True,
                )
                embed = build_macro_status_embed(overview, lang=lang)
                await interaction.followup.send(embed=embed, ephemeral=ephemeral)
            except Exception as exc:
                safe_err = redact_secrets(str(exc), extra_secrets=(self.config.bot_token,))
                logger.exception("Error handling /macro status: %s", safe_err)
                await interaction.followup.send(
                    f"❌ {safe_err[:1500]}",
                    ephemeral=True,
                )

        @macro_group.command(
            name="shield",
            description=_ls("bot.cmd.macro.shield.desc"),
        )
        @app_commands.describe(
            hours=_ls("bot.cmd.macro.shield.param.hours"),
            reason=_ls("bot.cmd.macro.shield.param.reason"),
        )
        async def macro_shield_cmd(
            interaction: discord.Interaction,
            hours: app_commands.Range[float, 0.0, 720.0] = 24.0,
            reason: str = "rumor / sensitive news",
        ) -> None:
            if not await self._authorize(interaction):
                return
            lang = self._lang_for(interaction)
            ephemeral = self.config.resolve_ephemeral(is_ops=True)
            eff_hours = float(hours) if float(hours) > 0.0 else None
            state = await asyncio.to_thread(
                self.quant_service.enable_manual_macro_shield,
                hours=eff_hours,
                reason=reason,
            )
            embed = build_macro_shield_embed(state, lang=lang)
            await interaction.response.send_message(embed=embed, ephemeral=ephemeral)

        @macro_group.command(
            name="clear",
            description=_ls("bot.cmd.macro.clear.desc"),
        )
        async def macro_clear_cmd(interaction: discord.Interaction) -> None:
            if not await self._authorize(interaction):
                return
            lang = self._lang_for(interaction)
            ephemeral = self.config.resolve_ephemeral(is_ops=True)
            state = await asyncio.to_thread(
                self.quant_service.clear_manual_macro_shield
            )
            embed = build_macro_shield_embed(state, lang=lang)
            await interaction.response.send_message(embed=embed, ephemeral=ephemeral)

        @macro_group.command(
            name="add",
            description=_ls("bot.cmd.macro.add.desc"),
        )
        @app_commands.describe(
            event_date=_ls("bot.cmd.macro.add.param.date"),
            name=_ls("bot.cmd.macro.add.param.name"),
            impact=_ls("bot.cmd.macro.add.param.impact"),
            time_et=_ls("bot.cmd.macro.add.param.time_et"),
        )
        @app_commands.choices(
            impact=[
                app_commands.Choice(name="HIGH", value="HIGH"),
                app_commands.Choice(name="MEDIUM", value="MEDIUM"),
            ]
        )
        async def macro_add_cmd(
            interaction: discord.Interaction,
            event_date: str,
            name: str,
            impact: app_commands.Choice[str] | None = None,
            time_et: str | None = None,
        ) -> None:
            if not await self._authorize(interaction):
                return
            lang = self._lang_for(interaction)
            try:
                parsed_date = date.fromisoformat(event_date.strip())
            except ValueError:
                await interaction.response.send_message(
                    t("bot.err.macro_date_invalid", lang=lang, raw=event_date),
                    ephemeral=True,
                )
                return
            ephemeral = self.config.resolve_ephemeral(is_ops=True)
            imp_val = impact.value if impact is not None else "HIGH"
            try:
                ev = await asyncio.to_thread(
                    self.quant_service.add_custom_macro_event,
                    parsed_date,
                    name,
                    impact=imp_val,
                    time_et=time_et,
                )
            except ValueError as exc:
                await interaction.response.send_message(
                    f"⚠️ {exc}", ephemeral=True
                )
                return
            embed = build_macro_event_embed("add", event=ev, lang=lang)
            await interaction.response.send_message(embed=embed, ephemeral=ephemeral)

        @macro_group.command(
            name="remove",
            description=_ls("bot.cmd.macro.remove.desc"),
        )
        @app_commands.describe(event_date=_ls("bot.cmd.macro.remove.param.date"))
        async def macro_remove_cmd(
            interaction: discord.Interaction,
            event_date: str,
        ) -> None:
            if not await self._authorize(interaction):
                return
            lang = self._lang_for(interaction)
            try:
                parsed_date = date.fromisoformat(event_date.strip())
            except ValueError:
                await interaction.response.send_message(
                    t("bot.err.macro_date_invalid", lang=lang, raw=event_date),
                    ephemeral=True,
                )
                return
            ephemeral = self.config.resolve_ephemeral(is_ops=True)
            removed = await asyncio.to_thread(
                self.quant_service.remove_custom_macro_event,
                parsed_date,
            )
            embed = build_macro_event_embed(
                "remove",
                removed_count=removed,
                date_str=parsed_date.isoformat(),
                lang=lang,
            )
            await interaction.response.send_message(embed=embed, ephemeral=ephemeral)

        self.tree.add_command(macro_group)

    async def _sync_commands(self) -> int:
        """Sync slash commands (and localized descriptions) to guild or globally."""
        async with self._sync_lock:
            mode = self._effective_language_mode()
            if self.config.guild_id is not None:
                guild_obj = discord.Object(id=self.config.guild_id)
                self.tree.copy_global_to(guild=guild_obj)
                synced = await self.tree.sync(guild=guild_obj)
                logger.info(
                    "Synced %d slash command(s) to guild %s (lang_mode=%s).",
                    len(synced),
                    self.config.guild_id,
                    mode,
                )
            else:
                synced = await self.tree.sync()
                logger.info(
                    "Synced %d global slash command(s) (lang_mode=%s).",
                    len(synced),
                    mode,
                )
            return len(synced)

    async def setup_hook(self) -> None:
        await self.tree.set_translator(
            RadarCommandTranslator(mode_provider=self._effective_language_mode)
        )
        await self._sync_commands()
        self.autodelete_manager.start(self)
        self.autotune_scheduler.start(self)

    async def close(self) -> None:
        await self.autodelete_manager.stop()
        await self.autotune_scheduler.stop()
        await super().close()

    async def on_ready(self) -> None:
        logger.info(
            "Discord Gateway Bot ready as %s (watching service=%s, mode=%s, tf=%s).",
            self.user,
            self.config.service_name,
            self.config.systemd_mode,
            self.config.timeframe,
        )
