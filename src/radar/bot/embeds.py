"""Discord Embed builders and interactive confirmation UI views."""

from __future__ import annotations

import asyncio
import math
from datetime import datetime, timedelta, timezone
from typing import Any, Sequence

import discord

from radar.backtest.optimizer import SymbolTuneResult
from radar.bot.autodelete import (
    AUTODELETE_SWEEP_INTERVAL_SECONDS,
    AutoDeleteRule,
    AutoDeleteSweepResult,
    parse_iso_datetime,
)
from radar.bot.scheduler import (
    AUTOTUNE_SCHEDULE_CHECK_INTERVAL_SECONDS,
    AutoTuneSchedule,
    ScheduledTuneExecution,
)
from radar.bot.config import _regime_color, format_bytes_human, format_duration_compact
from radar.bot.inspectors import (
    AuditSummary,
    ServiceStatusSnapshot,
    SystemdServiceInspector,
)
from radar.bot.services import (
    BacktestCommandResult,
    HoldingsMutationResult,
    HoldingsStatusSnapshot,
    MacroOverviewSnapshot,
    MultiBacktestCommandResult,
    ParamsTuneCommandResult,
    RadarSnapshot,
    RadarSymbolRow,
    SymbolParamsViewResult,
    WatchlistMutationResult,
    WatchlistRegimeResult,
    WatchlistStatusSnapshot,
)
from radar.data import TIMEZONE_ET, MacroEvent, ManualShieldState, SymbolParamProfile
from radar.execution import PaperAccountSnapshot
from radar.i18n import (
    DEFAULT_LANGUAGE,
    LanguageState,
    get_regime_label,
    normalize_language,
    t,
)
from radar.scanner import (
    DISCORD_COLOR_ALERT_RED,
    DISCORD_COLOR_CALM,
    DISCORD_COLOR_HEARTBEAT_OK,
    DISCORD_COLOR_NOISY,
)


def build_status_embed(
    status: ServiceStatusSnapshot,
    audit: AuditSummary | None,
    cooldowns: Sequence[tuple[str, str, timedelta]],
    timeframe: str,
    *,
    lang: str = DEFAULT_LANGUAGE,
) -> discord.Embed:
    """Build the Discord Embed for ``/status``."""
    clean_lang = normalize_language(lang)
    color = DISCORD_COLOR_CALM if status.is_active else DISCORD_COLOR_ALERT_RED
    badge = "🟢" if status.is_active else "🔴"
    embed = discord.Embed(
        title=t("bot.embed.status.title", lang=clean_lang, badge=badge),
        color=color,
        timestamp=datetime.now(timezone.utc),
    )
    embed.add_field(
        name=t("bot.embed.status.field_service", lang=clean_lang),
        value=(
            f"`{status.service_name}.service` ({status.systemd_mode})\n"
            + t(
                "bot.embed.status.service_state",
                lang=clean_lang,
                active=status.active_state,
                sub=status.sub_state,
            )
        ),
        inline=True,
    )
    pid_str = f"`{status.main_pid}`" if status.main_pid is not None else "`N/A`"
    restarts_str = f"`{status.n_restarts}`" if status.n_restarts is not None else "`N/A`"
    embed.add_field(
        name=t("bot.embed.status.field_runtime", lang=clean_lang),
        value=(
            t("bot.embed.status.runtime_uptime", lang=clean_lang, uptime=status.uptime_str)
            + f"\nPID: {pid_str} | RAM: `{format_bytes_human(status.memory_bytes)}`\n"
            + t(
                "bot.embed.status.runtime_restarts",
                lang=clean_lang,
                restarts=restarts_str,
                timeframe=timeframe,
            )
        ),
        inline=True,
    )

    if status.error_message:
        embed.add_field(
            name=t("bot.embed.status.field_systemd_note", lang=clean_lang),
            value=f"```{status.error_message[:900]}```",
            inline=False,
        )

    if audit is not None and audit.last_event_utc is not None:
        et_str = audit.last_event_utc.astimezone(TIMEZONE_ET).strftime(
            "%Y-%m-%d %H:%M:%S ET"
        )
        if audit.last_event_type == "heartbeat":
            audit_val = t(
                "bot.embed.status.audit_heartbeat",
                lang=clean_lang,
                et_str=et_str,
                errors=audit.error_count,
            )
        else:
            reg_str = (
                get_regime_label(audit.regime, lang=clean_lang)
                if audit.regime is not None
                else (audit.regime_label or "N/A")
            )
            crash_str = (
                f" (`P_crash={audit.prob_crash * 100:.1f}%`)"
                if audit.prob_crash is not None
                else ""
            )
            audit_val = "\n".join(
                (
                    t("bot.embed.status.audit_scan_line1", lang=clean_lang, et_str=et_str),
                    t(
                        "bot.embed.status.audit_scan_line2",
                        lang=clean_lang,
                        regime=reg_str,
                        crash_str=crash_str,
                    ),
                    t(
                        "bot.embed.status.audit_scan_line3",
                        lang=clean_lang,
                        evaluated=audit.evaluated_symbols,
                        signals=audit.actionable_signals,
                        errors=audit.error_count,
                    ),
                )
            )
    else:
        audit_val = t("bot.embed.status.audit_empty", lang=clean_lang)
    embed.add_field(
        name=t("bot.embed.status.field_audit", lang=clean_lang),
        value=audit_val,
        inline=False,
    )

    if cooldowns:
        cd_lines = [
            t(
                "bot.embed.status.cooldown_item",
                lang=clean_lang,
                symbol=sym,
                signal=sig,
                remaining=format_duration_compact(rem),
            )
            for sym, sig, rem in cooldowns[:10]
        ]
        if len(cooldowns) > 10:
            cd_lines.append(
                t("bot.embed.status.cooldown_more", lang=clean_lang, count=len(cooldowns) - 10)
            )
        cd_val = "\n".join(cd_lines)
    else:
        cd_val = t("bot.embed.status.cooldown_empty", lang=clean_lang)
    embed.add_field(
        name=t("bot.embed.status.field_cooldowns", lang=clean_lang),
        value=cd_val,
        inline=False,
    )
    return embed


def _format_signed_pct(value: float | None) -> str:
    """Format percentage without negative-zero artifacts (e.g. ``-0.00%`` -> ``+0.00%``)."""
    if value is None or not math.isfinite(value):
        return "-"
    cleaned = 0.0 if abs(value) < 0.005 else value
    return f"{cleaned:+.2f}%"


def _radar_row_note(
    row: RadarSymbolRow,
    *,
    reg_allows_long: bool,
    snapshot: RadarSnapshot,
    lang: str,
) -> str:
    """Map a radar row's gate status to a compact table label (<= 7 chars)."""
    status = row.gate_status
    if status == "BUY":
        return t("bot.embed.radar.note_buy", lang=lang)
    if status == "EXIT":
        return t("bot.embed.radar.note_exit", lang=lang)
    if status == "BULL_RIDE":
        return t("bot.embed.radar.note_bull_ride", lang=lang)
    if status == "BLOCKED_HMM":
        return t("bot.embed.radar.note_blocked_hmm", lang=lang)
    if status == "BLOCKED_SHOCK":
        if row.gate_reason == "live_gap_down":
            return t("bot.embed.radar.note_blocked_gap", lang=lang)
        return t("bot.embed.radar.note_blocked_shock", lang=lang)
    if status == "BLOCKED_EARNINGS":
        return t("bot.embed.radar.note_blocked_earnings", lang=lang)
    if status == "BLOCKED_NEWS":
        return t("bot.embed.radar.note_blocked_news", lang=lang)
    if status == "BLOCKED_MACRO":
        return t("bot.embed.radar.note_blocked_macro", lang=lang)
    if status == "BLOCKED_STRESS":
        return t("bot.embed.radar.note_blocked_stress", lang=lang)
    if status == "COOLDOWN":
        return t("bot.embed.radar.note_cooldown", lang=lang)

    # Backward compatibility for manually constructed RadarSymbolRow fixtures.
    if row.kalman_zscore is None:
        return ""
    entry_z = row.entry_zscore if row.entry_zscore is not None else snapshot.entry_zscore
    exit_z = row.exit_zscore if row.exit_zscore is not None else snapshot.exit_zscore
    if row.kalman_zscore <= entry_z:
        return (
            t("bot.embed.radar.note_buy", lang=lang)
            if reg_allows_long
            else t("bot.embed.radar.note_blocked_hmm", lang=lang)
        )
    if row.kalman_zscore >= exit_z:
        return t("bot.embed.radar.note_exit", lang=lang)
    return ""


def _format_radar_signal_reason(
    row: RadarSymbolRow,
    *,
    snapshot: RadarSnapshot,
    regime_prob_crash_map: dict[str, float],
    lang: str,
) -> str | None:
    """Build a human-readable explanation line for BUY / BLOCKED / COOLDOWN / EXIT rows."""
    if row.status != "OK" or row.kalman_zscore is None:
        return None
    z_str = f"{row.kalman_zscore:+.2f}"
    entry_z = row.entry_zscore if row.entry_zscore is not None else snapshot.entry_zscore
    exit_z = row.exit_zscore if row.exit_zscore is not None else snapshot.exit_zscore
    entry_str = f"{entry_z:+.2f}"
    exit_str = f"{exit_z:+.2f}"
    trend_str = f"{row.kalman_trend:.2f}" if row.kalman_trend is not None else "-"
    rsym = row.regime_symbol or snapshot.regime.symbol
    r_state = row.regime if row.regime is not None else snapshot.regime.regime

    status = row.gate_status
    if status == "BUY":
        return t(
            "bot.embed.radar.reason_buy_ready",
            lang=lang,
            symbol=row.symbol,
            z=z_str,
            entry_z=entry_str,
            trend=trend_str,
            regime_symbol=rsym,
            regime=r_state,
        )
    if status == "BLOCKED_HMM":
        if row.gate_reason == "hmm_prob_crash":
            prob_pct = regime_prob_crash_map.get(rsym, snapshot.regime.prob_crash) * 100.0
            return t(
                "bot.embed.radar.reason_hmm_prob",
                lang=lang,
                symbol=row.symbol,
                z=z_str,
                entry_z=entry_str,
                regime_symbol=rsym,
                prob=f"{prob_pct:.1f}",
                threshold=f"{snapshot.hmm_crash_prob_threshold * 100.0:.0f}",
            )
        return t(
            "bot.embed.radar.reason_hmm_crash",
            lang=lang,
            symbol=row.symbol,
            z=z_str,
            entry_z=entry_str,
            regime_symbol=rsym,
        )
    if status == "BLOCKED_SHOCK":
        if row.gate_reason == "live_gap_down":
            return t(
                "bot.embed.radar.reason_live_gap_down",
                lang=lang,
                symbol=row.symbol,
                z=z_str,
                entry_z=entry_str,
                chg=_format_signed_pct(row.daily_change_pct),
                threshold=f"{snapshot.shock_gap_down_pct * 100.0:.1f}",
            )
        if row.gate_reason == "zscore_floor":
            return t(
                "bot.embed.radar.reason_zscore_floor",
                lang=lang,
                symbol=row.symbol,
                z=z_str,
                entry_z=entry_str,
            )
        return t(
            "bot.embed.radar.reason_shock_cooldown",
            lang=lang,
            symbol=row.symbol,
            z=z_str,
            entry_z=entry_str,
            detail=row.gate_reason or "shock_cooldown",
        )
    if status == "BLOCKED_EARNINGS":
        return t(
            "bot.embed.radar.reason_earnings",
            lang=lang,
            symbol=row.symbol,
            z=z_str,
            entry_z=entry_str,
            detail=row.gate_detail or "earnings_blackout",
        )
    if status == "BLOCKED_NEWS":
        headline = (row.gate_detail or "").strip()
        if len(headline) > 100:
            headline = headline[:97] + "..."
        return t(
            "bot.embed.radar.reason_bad_news",
            lang=lang,
            symbol=row.symbol,
            z=z_str,
            entry_z=entry_str,
            detail=headline or (row.gate_reason or "bad_news"),
        )
    if status == "BLOCKED_MACRO":
        return t(
            "bot.embed.radar.reason_macro",
            lang=lang,
            symbol=row.symbol,
            z=z_str,
            entry_z=entry_str,
            detail=row.gate_detail or (row.gate_reason or "macro_shield"),
        )
    if status == "BLOCKED_STRESS":
        return t(
            "bot.embed.radar.reason_stress",
            lang=lang,
            symbol=row.symbol,
            z=z_str,
            entry_z=entry_str,
            detail=row.gate_detail or "market_stress",
        )
    if status == "COOLDOWN":
        rem_sec = 0
        if row.gate_detail:
            try:
                rem_sec = max(0, int(row.gate_detail))
            except ValueError:
                rem_sec = 0
        rem_str = format_duration_compact(timedelta(seconds=rem_sec))
        return t(
            "bot.embed.radar.reason_cooldown",
            lang=lang,
            symbol=row.symbol,
            z=z_str,
            entry_z=entry_str,
            remaining=rem_str,
        )
    if status == "BULL_RIDE":
        base_z = (
            row.base_exit_zscore
            if row.base_exit_zscore is not None
            else snapshot.exit_zscore
        )
        return t(
            "bot.embed.radar.reason_bull_ride",
            lang=lang,
            symbol=row.symbol,
            z=z_str,
            base_exit_z=f"{base_z:+.2f}",
            exit_z=exit_str,
            trend=trend_str,
        )
    if status == "EXIT":
        if (
            row.base_exit_zscore is not None
            and abs(exit_z - row.base_exit_zscore) > 1e-6
        ):
            return t(
                "bot.embed.radar.reason_exit_bull",
                lang=lang,
                symbol=row.symbol,
                z=z_str,
                exit_z=exit_str,
                base_exit_z=f"{row.base_exit_zscore:+.2f}",
                trend=trend_str,
            )
        return t(
            "bot.embed.radar.reason_exit",
            lang=lang,
            symbol=row.symbol,
            z=z_str,
            exit_z=exit_str,
            trend=trend_str,
        )
    return None


def build_radar_embed(
    snapshot: RadarSnapshot,
    *,
    lang: str = DEFAULT_LANGUAGE,
) -> discord.Embed:
    """Build the Discord Embed for ``/radar``."""
    clean_lang = normalize_language(lang)
    reg = snapshot.regime
    regime_label = get_regime_label(reg.regime, lang=clean_lang)
    bar_et = reg.bar_timestamp.tz_convert(TIMEZONE_ET).strftime("%Y-%m-%d %H:%M ET")
    embed = discord.Embed(
        title=t(
            "bot.embed.radar.title",
            lang=clean_lang,
            timeframe=snapshot.timeframe,
            symbol=reg.symbol,
        ),
        color=_regime_color(reg.regime),
        timestamp=snapshot.generated_at_utc,
    )
    long_status = (
        t("bot.embed.radar.long_allowed", lang=clean_lang)
        if reg.allows_long
        else t("bot.embed.radar.long_blocked", lang=clean_lang)
    )
    is_multi_regime = snapshot.regime_mode == "auto" and len(snapshot.regimes) > 1
    long_line = (
        t(
            "bot.embed.radar.long_line_auto",
            lang=clean_lang,
            symbol=reg.symbol,
            status=long_status,
        )
        if is_multi_regime
        else t("bot.embed.radar.long_line", lang=clean_lang, status=long_status)
    )
    embed.add_field(
        name=t("bot.embed.radar.field_tier1", lang=clean_lang, symbol=reg.symbol, bar_et=bar_et),
        value=(
            f"**{regime_label}** ({reg.active_probability * 100:.1f}%)\n"
            + t(
                "bot.embed.radar.probs_line",
                lang=clean_lang,
                calm=f"{reg.prob_calm * 100:.1f}",
                noisy=f"{reg.prob_noisy * 100:.1f}",
                crash=f"{reg.prob_crash * 100:.1f}",
            )
            + "\n"
            + long_line
        ),
        inline=False,
    )

    if is_multi_regime:
        sector_regimes = [r for r in snapshot.regimes if r.symbol != reg.symbol]
        if sector_regimes:
            embed.add_field(
                name=t(
                    "bot.embed.radar.field_sectors",
                    lang=clean_lang,
                    count=len(sector_regimes),
                ),
                value="\n".join(
                    f"• `{r.symbol}`: **{get_regime_label(r.regime, lang=clean_lang)}** "
                    f"(`P_crash={r.prob_crash * 100:.1f}%`)"
                    for r in sector_regimes
                )[:1020],
                inline=False,
            )

    macro_banner_lines: list[str] = []
    if snapshot.macro_status is not None and snapshot.macro_status.is_blocked:
        macro_banner_lines.append(
            t(
                "bot.embed.radar.banner_macro",
                lang=clean_lang,
                reason=snapshot.macro_status.reason or "macro_shield",
            )
        )
    if snapshot.market_stress is not None and snapshot.market_stress.is_stressed:
        macro_banner_lines.append(
            t(
                "bot.embed.radar.banner_stress",
                lang=clean_lang,
                reasons=", ".join(snapshot.market_stress.trigger_reasons),
            )
        )
    if macro_banner_lines:
        embed.add_field(
            name=t("bot.embed.radar.field_macro_shield", lang=clean_lang),
            value="\n".join(macro_banner_lines)[:1024],
            inline=False,
        )

    if is_multi_regime:
        header = t("bot.embed.radar.table_header_etf", lang=clean_lang)
        table_lines = [header, "-" * 48]
    else:
        header = t("bot.embed.radar.table_header", lang=clean_lang)
        table_lines = [header, "-" * 42]

    regime_prob_crash_map = {r.symbol: r.prob_crash for r in snapshot.regimes}
    regime_prob_crash_map.setdefault(reg.symbol, reg.prob_crash)
    reason_lines: list[str] = []

    for row in snapshot.rows:
        etf_col = (row.regime_symbol or reg.symbol)[:5]
        row_allows_long = (
            row.regime_allows_long
            if row.regime_allows_long is not None
            else reg.allows_long
        )
        if (
            row.status != "OK"
            or row.kalman_zscore is None
            or row.close_price is None
            or row.kalman_trend is None
        ):
            if is_multi_regime:
                table_lines.append(
                    f"{row.symbol:<6} {etf_col:<5} {'-':>7} {'-':>7} {'-':>6}  {row.status}"
                )
            else:
                table_lines.append(
                    f"{row.symbol:<6} {'-':>7} {'-':>7} {'-':>6}  {row.status}"
                )
            continue

        note = _radar_row_note(
            row,
            reg_allows_long=row_allows_long,
            snapshot=snapshot,
            lang=clean_lang,
        )
        sym_label = (
            f"{row.symbol}*"
            if row.param_source in {"auto_tuned", "manual"}
            else row.symbol
        )
        display_price = (
            row.live_price if row.live_price is not None else row.close_price
        )
        display_pct = (
            row.daily_change_pct
            if row.daily_change_pct is not None
            else row.deviation_pct
        )
        pct_str = _format_signed_pct(display_pct)
        if is_multi_regime:
            table_lines.append(
                f"{sym_label:<6} {etf_col:<5} {display_price:>7.2f} {pct_str:>7} "
                f"{row.kalman_zscore:>+6.2f}  {note}"
            )
        else:
            table_lines.append(
                f"{sym_label:<6} {display_price:>7.2f} {pct_str:>7} "
                f"{row.kalman_zscore:>+6.2f}  {note}"
            )

        reason = _format_radar_signal_reason(
            row,
            snapshot=snapshot,
            regime_prob_crash_map=regime_prob_crash_map,
            lang=clean_lang,
        )
        if reason is not None:
            reason_lines.append(reason)

    table_text = "\n".join(table_lines)
    if len(table_text) > 980:
        table_text = table_text[:975] + "\n..."
    embed.add_field(
        name=t(
            "bot.embed.radar.field_tier2",
            lang=clean_lang,
            entry_z=f"{snapshot.entry_zscore:+.1f}",
            exit_z=f"{snapshot.exit_zscore:+.1f}",
        ),
        value=f"```text\n{table_text}\n```",
        inline=False,
    )

    if reason_lines:
        reasons_text = "\n".join(reason_lines)
        if len(reasons_text) > 1000:
            reasons_text = reasons_text[:995] + "\n..."
        embed.add_field(
            name=t("bot.embed.radar.field_signals", lang=clean_lang),
            value=reasons_text,
            inline=False,
        )

    footer_key = (
        "bot.embed.radar.footer_live"
        if snapshot.live_quotes_used
        else "bot.embed.radar.footer_cache"
    )
    embed.set_footer(
        text=t(footer_key, lang=clean_lang, bar_et=bar_et)
    )
    return embed


def build_backtest_embed(
    bt_result: BacktestCommandResult,
    *,
    lang: str = DEFAULT_LANGUAGE,
) -> discord.Embed:
    """Build the Discord Embed for ``/backtest``."""
    clean_lang = normalize_language(lang)
    ab = bt_result.ab_result
    cfg = ab.config
    eval_df = ab.aligned_df.iloc[ab.eval_start_idx :]
    start_str = eval_df.index.min().strftime("%Y-%m-%d")
    end_str = eval_df.index.max().strftime("%Y-%m-%d")
    ma = ab.scenario_a.metrics
    mb = ab.scenario_b.metrics
    mbh = ab.buy_and_hold.metrics

    embed = discord.Embed(
        title=t(
            "bot.embed.backtest.title",
            lang=clean_lang,
            symbol=cfg.target_symbol,
            timeframe=cfg.timeframe,
        ),
        description=t(
            "bot.embed.backtest.description",
            lang=clean_lang,
            start=start_str,
            end=end_str,
            bars=len(eval_df),
            slippage=f"{cfg.slippage_rate * 100:.2f}",
            regime_symbol=cfg.regime_symbol,
            window=(
                f"rolling/{cfg.hmm_rolling_window}"
                if cfg.hmm_window_type == "rolling"
                else "expanding"
            ),
            entry_z=f"{cfg.entry_zscore:+.2f}",
            exit_z=f"{cfg.exit_zscore:+.2f}",
            exit_on_crash="ON" if cfg.exit_on_crash_regime else "OFF",
        ),
        color=DISCORD_COLOR_HEARTBEAT_OK,
        timestamp=datetime.now(timezone.utc),
    )
    for label, m in (
        (t("bot.embed.backtest.scenario_a", lang=clean_lang), ma),
        (t("bot.embed.backtest.scenario_b", lang=clean_lang), mb),
        (t("bot.embed.backtest.scenario_bh", lang=clean_lang), mbh),
    ):
        embed.add_field(
            name=label,
            value=t(
                "bot.embed.backtest.metrics",
                lang=clean_lang,
                ret=f"{m['total_return_pct']:+.2f}",
                sharpe=f"{m['sharpe_ratio']:.2f}",
                maxdd=f"{m['max_drawdown_pct']:.2f}",
                wr=f"{m['win_rate_pct']:.1f}",
                trades=int(m["num_trades"]),
            ),
            inline=True,
        )
    embed.set_footer(
        text=t("bot.embed.backtest.footer", lang=clean_lang, blocked=bt_result.blocked_buys)
    )
    return embed


def build_multi_backtest_embed(
    multi_result: MultiBacktestCommandResult,
    *,
    lang: str = DEFAULT_LANGUAGE,
) -> discord.Embed:
    """Build the Discord summary Embed for multi-symbol ``/backtest`` runs."""
    clean_lang = normalize_language(lang)
    results = multi_result.results
    window_str = (
        f"rolling/{multi_result.rolling_window}"
        if multi_result.window_type == "rolling"
        else "expanding"
    )
    color = DISCORD_COLOR_HEARTBEAT_OK if results else DISCORD_COLOR_ALERT_RED
    embed = discord.Embed(
        title=t(
            "bot.embed.mbt.title",
            lang=clean_lang,
            count=len(results),
            timeframe=multi_result.timeframe,
        ),
        description=t(
            "bot.embed.mbt.description",
            lang=clean_lang,
            slippage=f"{multi_result.slippage_bps / 100.0:.2f}",
            regime_symbol=multi_result.regime_label,
            window=window_str,
            entry_z=f"{multi_result.entry_zscore:+.2f}",
            exit_z=f"{multi_result.exit_zscore:+.2f}",
            exit_on_crash="ON" if multi_result.exit_on_crash else "OFF",
        ),
        color=color,
        timestamp=datetime.now(timezone.utc),
    )

    if results:
        header_lines = [
            t("bot.embed.mbt.table_header", lang=clean_lang),
            "-" * 60,
        ]
        row_lines: list[str] = []
        a_rets: list[float] = []
        b_rets: list[float] = []
        bh_rets: list[float] = []
        b_wrs: list[float] = []
        b_dds: list[float] = []
        total_blocked = 0
        for res in results:
            cfg = res.config
            ma = res.scenario_a.metrics
            mb = res.scenario_b.metrics
            mbh = res.buy_and_hold.metrics
            blk = multi_result.blocked_by_symbol.get(cfg.target_symbol, 0)
            a_ret = float(ma["total_return_pct"])
            b_ret = float(mb["total_return_pct"])
            bh_ret = float(mbh["total_return_pct"])
            b_wr = float(mb["win_rate_pct"])
            b_dd = float(mb["max_drawdown_pct"])
            a_rets.append(a_ret)
            b_rets.append(b_ret)
            bh_rets.append(bh_ret)
            b_wrs.append(b_wr)
            b_dds.append(b_dd)
            total_blocked += blk
            row_lines.append(
                f"{cfg.target_symbol:<5} {cfg.regime_symbol:<4} "
                f"{a_ret:>+7.1f}% {b_ret:>+7.1f}% {bh_ret:>+7.1f}% "
                f"{b_wr:>5.1f}% {b_dd:>6.1f}% {blk:>3d}"
            )
        footer_lines: list[str] = []
        if len(results) > 1:
            n = float(len(results))
            footer_lines = [
                "-" * 60,
                (
                    f"{'AVG':<5} {'-':<4} "
                    f"{sum(a_rets) / n:>+7.1f}% {sum(b_rets) / n:>+7.1f}% {sum(bh_rets) / n:>+7.1f}% "
                    f"{sum(b_wrs) / n:>5.1f}% {sum(b_dds) / n:>6.1f}% {total_blocked:>3d}"
                ),
            ]

        max_body_chars = 980
        full_table = "\n".join([*header_lines, *row_lines, *footer_lines])
        if len(full_table) <= max_body_chars:
            table_text = full_table
        else:
            reserved = len("\n".join([*header_lines, *footer_lines])) + len("\n... (+99 more)\n")
            kept_rows: list[str] = []
            used = reserved
            for line in row_lines:
                needed = len(line) + 1
                if used + needed > max_body_chars:
                    break
                kept_rows.append(line)
                used += needed
            omitted = len(row_lines) - len(kept_rows)
            more_line = [f"... (+{omitted} more)"] if omitted > 0 else []
            table_text = "\n".join([*header_lines, *kept_rows, *more_line, *footer_lines])

        embed.add_field(
            name=t("bot.embed.mbt.field_table", lang=clean_lang),
            value=f"```text\n{table_text}\n```",
            inline=False,
        )
    else:
        embed.add_field(
            name=t("bot.embed.mbt.field_table", lang=clean_lang),
            value=t("bot.embed.mbt.empty", lang=clean_lang),
            inline=False,
        )

    if multi_result.failed_symbols:
        err_lines = [
            f"• `{sym}`: {reason[:120]}" for sym, reason in multi_result.failed_symbols[:10]
        ]
        if len(multi_result.failed_symbols) > 10:
            err_lines.append(
                t(
                    "bot.embed.status.cooldown_more",
                    lang=clean_lang,
                    count=len(multi_result.failed_symbols) - 10,
                )
            )
        embed.add_field(
            name=t(
                "bot.embed.mbt.field_failed",
                lang=clean_lang,
                count=len(multi_result.failed_symbols),
            ),
            value="\n".join(err_lines)[:1020],
            inline=False,
        )

    embed.set_footer(text=t("bot.embed.mbt.footer", lang=clean_lang))
    return embed


def build_portfolio_embed(
    snapshot: PaperAccountSnapshot,
    *,
    lang: str = DEFAULT_LANGUAGE,
) -> discord.Embed:
    """Build the Discord Embed for ``/portfolio``."""
    clean_lang = normalize_language(lang)
    color = DISCORD_COLOR_CALM if snapshot.daily_pnl >= 0 else DISCORD_COLOR_ALERT_RED
    embed = discord.Embed(
        title=t("bot.embed.portfolio.title", lang=clean_lang),
        color=color,
        timestamp=datetime.now(timezone.utc),
    )
    embed.add_field(
        name=t("bot.embed.portfolio.field_summary", lang=clean_lang),
        value=t(
            "bot.embed.portfolio.summary_value",
            lang=clean_lang,
            equity=f"{snapshot.equity:,.2f}",
            cash=f"{snapshot.cash:,.2f}",
            buying_power=f"{snapshot.buying_power:,.2f}",
            daily_pnl=f"{snapshot.daily_pnl:+,.2f}",
            daily_pnl_pct=f"{snapshot.daily_pnl_pct:+.2f}",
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
        pos_val = t("bot.embed.portfolio.positions_empty", lang=clean_lang)
    embed.add_field(
        name=t("bot.embed.portfolio.field_positions", lang=clean_lang, count=len(snapshot.positions)),
        value=pos_val,
        inline=False,
    )

    open_orders = (
        ", ".join(sorted(snapshot.open_order_symbols))
        if snapshot.open_order_symbols
        else t("bot.embed.portfolio.pending_empty", lang=clean_lang)
    )
    embed.add_field(
        name=t("bot.embed.portfolio.field_pending", lang=clean_lang),
        value=open_orders,
        inline=False,
    )
    return embed


def build_watchlist_status_embed(
    snapshot: WatchlistStatusSnapshot,
    *,
    lang: str = DEFAULT_LANGUAGE,
) -> discord.Embed:
    """Build the Discord Embed for ``/watchlist list``."""
    clean_lang = normalize_language(lang)
    embed = discord.Embed(
        title=t(
            "bot.embed.wl_status.title",
            lang=clean_lang,
            count=len(snapshot.symbols),
            max_size=snapshot.max_size,
        ),
        color=DISCORD_COLOR_HEARTBEAT_OK,
        timestamp=datetime.now(timezone.utc),
    )
    symbols_line = (
        " ".join(f"`{sym}`" for sym in snapshot.symbols)
        if snapshot.symbols
        else t("bot.embed.wl_status.empty", lang=clean_lang)
    )
    embed.add_field(
        name=t("bot.embed.wl_status.field_effective", lang=clean_lang),
        value=symbols_line[:1020],
        inline=False,
    )

    if snapshot.is_customized:
        parts: list[str] = []
        if snapshot.added_overlay:
            parts.append(
                t(
                    "bot.embed.wl_status.overlay_added",
                    lang=clean_lang,
                    items=", ".join(f"`+{s}`" for s in snapshot.added_overlay),
                )
            )
        if snapshot.removed_overlay:
            parts.append(
                t(
                    "bot.embed.wl_status.overlay_removed",
                    lang=clean_lang,
                    items=", ".join(f"`-{s}`" for s in snapshot.removed_overlay),
                )
            )
        overlay_val = "\n".join(parts)
    else:
        overlay_val = t("bot.embed.wl_status.overlay_default", lang=clean_lang)
    embed.add_field(
        name=t("bot.embed.wl_status.field_overlay", lang=clean_lang),
        value=overlay_val[:1020],
        inline=False,
    )

    if snapshot.regime_mode == "auto" and snapshot.regime_map:
        pairs: list[str] = []
        for sym in snapshot.symbols:
            mapping = snapshot.regime_map.get(sym)
            if mapping is None:
                continue
            mark = "*" if mapping.source == "override" else ""
            pairs.append(f"`{sym}->{mapping.regime_symbol}{mark}`")
        if pairs:
            embed.add_field(
                name=t("bot.embed.wl_status.field_regime_map", lang=clean_lang),
                value=(" ".join(pairs))[:1020],
                inline=False,
            )

    if snapshot.missing_cache_symbols:
        cache_val = t(
            "bot.embed.wl_status.cache_missing",
            lang=clean_lang,
            timeframe=snapshot.timeframe,
            cached=len(snapshot.cached_symbols),
            total=len(snapshot.symbols),
            items=", ".join(f"`{s}`" for s in snapshot.missing_cache_symbols[:15]),
        )
    else:
        cache_val = t(
            "bot.embed.wl_status.cache_ok",
            lang=clean_lang,
            total=len(snapshot.symbols),
            timeframe=snapshot.timeframe,
        )
    embed.add_field(
        name=t("bot.embed.wl_status.field_cache", lang=clean_lang),
        value=cache_val[:1020],
        inline=False,
    )
    embed.set_footer(text=t("bot.embed.wl_status.footer", lang=clean_lang))
    return embed


def build_watchlist_mutation_embed(
    result: WatchlistMutationResult,
    *,
    lang: str = DEFAULT_LANGUAGE,
) -> discord.Embed:
    """Build the Discord Embed for ``/watchlist add|remove|reset``."""
    clean_lang = normalize_language(lang)
    action_titles = {
        "add": t("bot.embed.wl_mut.title_add", lang=clean_lang),
        "remove": t("bot.embed.wl_mut.title_remove", lang=clean_lang),
        "reset": t("bot.embed.wl_mut.title_reset", lang=clean_lang),
    }
    has_issues = bool(result.invalid or result.failed_validation)
    color = (
        DISCORD_COLOR_ALERT_RED
        if (has_issues and not result.changed and result.action != "reset")
        else DISCORD_COLOR_CALM
    )
    embed = discord.Embed(
        title=action_titles.get(
            result.action, t("bot.embed.wl_mut.title_default", lang=clean_lang)
        ),
        color=color,
        timestamp=datetime.now(timezone.utc),
    )

    none_label = t("bot.embed.wl_mut.none", lang=clean_lang)
    if result.action == "add":
        changed_str = (
            ", ".join(f"`+{s}`" for s in result.changed) if result.changed else none_label
        )
        suffix = (
            t(
                "bot.embed.wl_mut.prefetched_suffix",
                lang=clean_lang,
                timeframe=result.prefetched_timeframe,
            )
            if result.changed and result.prefetched_timeframe
            else ""
        )
        embed.add_field(
            name=t("bot.embed.wl_mut.field_added", lang=clean_lang),
            value=f"{changed_str}{suffix}",
            inline=False,
        )
        if result.skipped:
            embed.add_field(
                name=t("bot.embed.wl_mut.field_skipped", lang=clean_lang),
                value=", ".join(f"`{s}`" for s in result.skipped)[:1020],
                inline=False,
            )
    elif result.action == "remove":
        changed_str = (
            ", ".join(f"`-{s}`" for s in result.changed) if result.changed else none_label
        )
        embed.add_field(
            name=t("bot.embed.wl_mut.field_removed", lang=clean_lang),
            value=changed_str,
            inline=False,
        )
        if result.skipped:
            embed.add_field(
                name=t("bot.embed.wl_mut.field_not_found", lang=clean_lang),
                value=", ".join(f"`{s}`" for s in result.skipped)[:1020],
                inline=False,
            )
    else:
        embed.add_field(
            name=t("bot.embed.wl_mut.field_status", lang=clean_lang),
            value=t("bot.embed.wl_mut.reset_status", lang=clean_lang),
            inline=False,
        )

    if result.invalid:
        embed.add_field(
            name=t("bot.embed.wl_mut.field_invalid", lang=clean_lang),
            value=", ".join(f"`{s}`" for s in result.invalid)[:1020],
            inline=False,
        )
    if result.failed_validation:
        err_lines = [
            f"• `{sym}`: {reason[:160]}" for sym, reason in result.failed_validation[:10]
        ]
        embed.add_field(
            name=t("bot.embed.wl_mut.field_api_failed", lang=clean_lang),
            value="\n".join(err_lines)[:1020],
            inline=False,
        )

    wl_line = (
        " ".join(f"`{sym}`" for sym in result.watchlist)
        if result.watchlist
        else t("bot.embed.wl_status.empty", lang=clean_lang)
    )
    embed.add_field(
        name=t(
            "bot.embed.wl_mut.field_current",
            lang=clean_lang,
            count=len(result.watchlist),
        ),
        value=wl_line[:1020],
        inline=False,
    )
    return embed


def build_watchlist_regime_embed(
    result: WatchlistRegimeResult,
    *,
    lang: str = DEFAULT_LANGUAGE,
) -> discord.Embed:
    """Build the Discord Embed for ``/watchlist regime``."""
    clean_lang = normalize_language(lang)
    m = result.mapping
    has_failure = bool(result.failed_validation)
    color = DISCORD_COLOR_ALERT_RED if has_failure else DISCORD_COLOR_CALM
    if result.action == "view":
        color = DISCORD_COLOR_HEARTBEAT_OK
        title = t("bot.embed.wl_regime.title_view", lang=clean_lang, symbol=m.symbol)
    elif result.action == "set":
        title = t("bot.embed.wl_regime.title_set", lang=clean_lang, symbol=m.symbol)
    else:
        title = t("bot.embed.wl_regime.title_clear", lang=clean_lang, symbol=m.symbol)

    embed = discord.Embed(
        title=title,
        color=color,
        timestamp=datetime.now(timezone.utc),
    )
    sector_str = m.sector or t("bot.embed.wl_regime.sector_unknown", lang=clean_lang)
    embed.add_field(
        name=t("bot.embed.wl_regime.field_mapping", lang=clean_lang),
        value=t(
            "bot.embed.wl_regime.mapping_value",
            lang=clean_lang,
            symbol=m.symbol,
            regime_symbol=m.regime_symbol,
            sector=sector_str,
            source=m.source,
        ),
        inline=False,
    )
    if result.action == "clear" and not result.cleared_override:
        embed.add_field(
            name=t("bot.embed.wl_mut.field_status", lang=clean_lang),
            value=t("bot.embed.wl_regime.no_override", lang=clean_lang, symbol=m.symbol),
            inline=False,
        )
    if result.failed_validation:
        err_lines = [
            f"• `{sym}`: {reason[:160]}" for sym, reason in result.failed_validation[:5]
        ]
        embed.add_field(
            name=t("bot.embed.wl_mut.field_api_failed", lang=clean_lang),
            value="\n".join(err_lines)[:1020],
            inline=False,
        )
    embed.set_footer(text=t("bot.embed.wl_regime.footer", lang=clean_lang))
    return embed


def build_language_embed(
    state: LanguageState,
    *,
    effective_bot_lang: str,
    effective_scanner_lang: str,
    updated: bool = False,
    cli_override: bool = False,
    sync_status: str | None = None,
    lang: str = DEFAULT_LANGUAGE,
) -> discord.Embed:
    """Build the Discord Embed for ``/language``."""
    clean_lang = normalize_language(lang)
    mode_label = t(f"bot.embed.lang.mode_{state.mode}", lang=clean_lang)
    if cli_override:
        desc = t("bot.embed.lang.desc_cli_override", lang=clean_lang)
    elif updated:
        desc = t("bot.embed.lang.desc_updated", lang=clean_lang, mode_label=mode_label)
    else:
        desc = t("bot.embed.lang.desc_current", lang=clean_lang)
    embed = discord.Embed(
        title=t("bot.embed.lang.title", lang=clean_lang),
        description=desc,
        color=DISCORD_COLOR_CALM if updated else DISCORD_COLOR_HEARTBEAT_OK,
        timestamp=datetime.now(timezone.utc),
    )
    embed.add_field(
        name=t("bot.embed.lang.field_mode", lang=clean_lang),
        value=f"`{state.mode}` — {mode_label}",
        inline=False,
    )
    embed.add_field(
        name=t("bot.embed.lang.field_bot_lang", lang=clean_lang),
        value=t(f"bot.embed.lang.lang_name_{effective_bot_lang}", lang=clean_lang),
        inline=True,
    )
    embed.add_field(
        name=t("bot.embed.lang.field_scanner_lang", lang=clean_lang),
        value=t(f"bot.embed.lang.lang_name_{effective_scanner_lang}", lang=clean_lang),
        inline=True,
    )
    if cli_override:
        source_val = t("bot.embed.lang.source_cli", lang=clean_lang)
    elif state.is_customized:
        source_val = t(
            "bot.embed.lang.source_custom",
            lang=clean_lang,
            updated_by=state.updated_by or "discord",
        )
    else:
        source_val = t("bot.embed.lang.source_env", lang=clean_lang)
    embed.add_field(
        name=t("bot.embed.lang.field_source", lang=clean_lang),
        value=source_val,
        inline=False,
    )
    if sync_status in {"guild", "global", "failed"}:
        embed.add_field(
            name=t("bot.embed.lang.field_sync", lang=clean_lang),
            value=t(f"bot.embed.lang.sync_{sync_status}", lang=clean_lang),
            inline=False,
        )
    embed.set_footer(text=t("bot.embed.lang.footer", lang=clean_lang))
    return embed


def build_autodelete_rule_embed(
    *,
    channel_id: int,
    action: str,
    rule: AutoDeleteRule | None,
    missing_permissions: Sequence[str] = (),
    sweep_interval_seconds: int = AUTODELETE_SWEEP_INTERVAL_SECONDS,
    lang: str = DEFAULT_LANGUAGE,
) -> discord.Embed:
    """Build the Discord Embed for ``/autodelete set`` and ``/autodelete off``."""
    clean_lang = normalize_language(lang)
    if action == "set" and rule is not None:
        title = t("bot.embed.autodelete.title_set", lang=clean_lang)
        color = DISCORD_COLOR_NOISY if missing_permissions else DISCORD_COLOR_HEARTBEAT_OK
        embed = discord.Embed(
            title=title,
            description=t(
                "bot.embed.autodelete.desc_set",
                lang=clean_lang,
                channel=f"<#{channel_id}>",
                duration=format_duration_compact(timedelta(seconds=rule.max_age_seconds)),
            ),
            color=color,
            timestamp=datetime.now(timezone.utc),
        )
        embed.add_field(
            name=t("bot.embed.autodelete.field_interval", lang=clean_lang),
            value=f"`{format_duration_compact(timedelta(seconds=sweep_interval_seconds))}`",
            inline=True,
        )
        embed.add_field(
            name=t("bot.embed.autodelete.field_scope", lang=clean_lang),
            value=t("bot.embed.autodelete.scope_all_except_pinned", lang=clean_lang),
            inline=True,
        )
        if missing_permissions:
            perms_str = ", ".join(f"`{p}`" for p in missing_permissions)
            embed.add_field(
                name=t("bot.embed.autodelete.field_perm_warn", lang=clean_lang),
                value=t(
                    "bot.embed.autodelete.perm_warn_value",
                    lang=clean_lang,
                    perms=perms_str,
                ),
                inline=False,
            )
    elif action == "off" and rule is not None:
        embed = discord.Embed(
            title=t("bot.embed.autodelete.title_off", lang=clean_lang),
            description=t(
                "bot.embed.autodelete.desc_off",
                lang=clean_lang,
                channel=f"<#{channel_id}>",
            ),
            color=DISCORD_COLOR_CALM,
            timestamp=datetime.now(timezone.utc),
        )
    else:
        embed = discord.Embed(
            title=t("bot.embed.autodelete.title_off", lang=clean_lang),
            description=t(
                "bot.embed.autodelete.desc_not_configured",
                lang=clean_lang,
                channel=f"<#{channel_id}>",
            ),
            color=DISCORD_COLOR_NOISY,
            timestamp=datetime.now(timezone.utc),
        )
    embed.set_footer(text=t("bot.embed.autodelete.footer", lang=clean_lang))
    return embed


def build_autodelete_status_embed(
    rules: Sequence[AutoDeleteRule],
    *,
    sweep_interval_seconds: int = AUTODELETE_SWEEP_INTERVAL_SECONDS,
    lang: str = DEFAULT_LANGUAGE,
) -> discord.Embed:
    """Build the Discord Embed for ``/autodelete status``."""
    clean_lang = normalize_language(lang)
    embed = discord.Embed(
        title=t("bot.embed.autodelete.title_status", lang=clean_lang, count=len(rules)),
        color=DISCORD_COLOR_CALM if rules else DISCORD_COLOR_NOISY,
        timestamp=datetime.now(timezone.utc),
    )
    if not rules:
        embed.description = t("bot.embed.autodelete.status_empty", lang=clean_lang)
        embed.set_footer(text=t("bot.embed.autodelete.footer", lang=clean_lang))
        return embed

    embed.description = t(
        "bot.embed.autodelete.status_desc",
        lang=clean_lang,
        interval=format_duration_compact(timedelta(seconds=sweep_interval_seconds)),
    )
    for rule in rules[:20]:
        age_str = format_duration_compact(timedelta(seconds=rule.max_age_seconds))
        last_dt = parse_iso_datetime(rule.last_sweep_at_utc)
        last_str = (
            last_dt.astimezone(TIMEZONE_ET).strftime("%Y-%m-%d %H:%M ET")
            if last_dt is not None
            else t("bot.embed.autodelete.never", lang=clean_lang)
        )
        state_icon = "🟢" if rule.enabled else "⏸️"
        lines = [
            f"{state_icon} <#{rule.channel_id}> (`{rule.channel_id}`)",
            t(
                "bot.embed.autodelete.status_rule_line",
                lang=clean_lang,
                duration=age_str,
                last=last_str,
                deleted=rule.total_deleted_count,
            ),
        ]
        if rule.last_error:
            safe_err = rule.last_error[:200].replace("`", "'")
            lines.append(
                t(
                    "bot.embed.autodelete.status_error_line",
                    lang=clean_lang,
                    error=safe_err,
                )
            )
        embed.add_field(
            name=t("bot.embed.autodelete.field_channel_rule", lang=clean_lang, channel_id=rule.channel_id),
            value="\n".join(lines)[:1024],
            inline=False,
        )
    if len(rules) > 20:
        embed.add_field(
            name=t("bot.embed.autodelete.field_more", lang=clean_lang),
            value=t("bot.embed.autodelete.more_value", lang=clean_lang, count=len(rules) - 20),
            inline=False,
        )
    embed.set_footer(text=t("bot.embed.autodelete.footer", lang=clean_lang))
    return embed


def build_autodelete_sweep_embed(
    result: AutoDeleteSweepResult,
    *,
    lang: str = DEFAULT_LANGUAGE,
) -> discord.Embed:
    """Build the Discord Embed for ``/autodelete run``."""
    clean_lang = normalize_language(lang)
    mode = "DRY-RUN" if result.dry_run else "LIVE"
    if result.error:
        color = DISCORD_COLOR_ALERT_RED
        title = t("bot.embed.autodelete.title_run_error", lang=clean_lang, mode=mode)
    elif result.has_more:
        color = DISCORD_COLOR_NOISY
        title = t("bot.embed.autodelete.title_run_ok", lang=clean_lang, mode=mode)
    else:
        color = DISCORD_COLOR_HEARTBEAT_OK
        title = t("bot.embed.autodelete.title_run_ok", lang=clean_lang, mode=mode)

    embed = discord.Embed(
        title=title,
        description=t(
            "bot.embed.autodelete.desc_run",
            lang=clean_lang,
            channel=f"<#{result.channel_id}>",
            duration=format_duration_compact(timedelta(seconds=result.max_age_seconds)),
        ),
        color=color,
        timestamp=datetime.now(timezone.utc),
    )
    embed.add_field(
        name=t("bot.embed.autodelete.field_summary", lang=clean_lang),
        value=t(
            "bot.embed.autodelete.run_summary_value",
            lang=clean_lang,
            scanned=result.scanned_count,
            eligible=result.eligible_count,
            pinned=result.skipped_pinned_count,
        ),
        inline=True,
    )
    if result.dry_run:
        embed.add_field(
            name=t("bot.embed.autodelete.field_deleted", lang=clean_lang),
            value=t(
                "bot.embed.autodelete.run_dry_note",
                lang=clean_lang,
                eligible=result.eligible_count,
            ),
            inline=True,
        )
    else:
        embed.add_field(
            name=t("bot.embed.autodelete.field_deleted", lang=clean_lang),
            value=t(
                "bot.embed.autodelete.run_deleted_value",
                lang=clean_lang,
                total=result.deleted_count,
                bulk=result.bulk_deleted_count,
                single=result.single_deleted_count,
            ),
            inline=True,
        )
    if result.has_more:
        embed.add_field(
            name=t("bot.embed.autodelete.field_more_note", lang=clean_lang),
            value=t("bot.embed.autodelete.run_has_more", lang=clean_lang),
            inline=False,
        )
    if result.error:
        embed.add_field(
            name=t("bot.embed.autodelete.field_error", lang=clean_lang),
            value=f"```{result.error[:900]}```",
            inline=False,
        )
    embed.set_footer(text=t("bot.embed.autodelete.footer", lang=clean_lang))
    return embed


def _format_truncated_table(lines: Sequence[str], max_chars: int = 980) -> str:
    """Join table lines without slicing mid-row, appending an omission count if needed."""
    full_text = "\n".join(lines)
    if len(full_text) <= max_chars:
        return full_text
    header_lines = list(lines[:2])
    body_lines = list(lines[2:])
    kept = list(header_lines)
    current_len = len("\n".join(kept))
    for idx, line in enumerate(body_lines):
        remaining = len(body_lines) - idx
        footer = f"... (+{remaining} more)"
        projected = current_len + 1 + len(line) + 1 + len(footer)
        if projected > max_chars:
            kept.append(footer)
            break
        kept.append(line)
        current_len += 1 + len(line)
    return "\n".join(kept)


def _format_tune_results_table(results: Sequence[SymbolTuneResult]) -> str:
    """Format multi-symbol auto-tune summary rows into a truncated text table."""
    lines = [
        f"{'SYM':<6} {'ST':<4} {'Q':>8} {'W':>3} {'ENT':>6} {'EX':>5} {'VAL':>6} {'DEF':>6}",
        "-" * 50,
    ]
    for r in results:
        p = r.profile.params
        st = "OK" if r.accepted else "DEF"
        val_s = (
            r.best_candidate.val_score
            if r.best_candidate is not None and r.best_candidate.val_score is not None
            else r.baseline_val_score
        )
        lines.append(
            f"{r.symbol:<6} {st:<4} {p.kalman_process_var:>8.1e} "
            f"{p.kalman_zscore_window:>3d} {p.entry_zscore:>+6.2f} {p.exit_zscore:>+5.2f} "
            f"{val_s:>+6.2f} {r.baseline_val_score:>+6.2f}"
        )
    return _format_truncated_table(lines)


def _param_source_label(source: str, *, lang: str) -> str:
    key_map = {
        "auto_tuned": "params.source.auto_tuned",
        "manual": "params.source.manual",
        "fallback_default": "params.source.fallback_default",
        "override": "params.source.override",
    }
    return t(key_map.get(source, "params.source.default"), lang=lang)


def build_params_view_embed(
    view_result: SymbolParamsViewResult,
    *,
    lang: str = DEFAULT_LANGUAGE,
) -> discord.Embed:
    """Build the Discord Embed for ``/params view`` (single symbol or watchlist)."""
    clean_lang = normalize_language(lang)
    tf = view_result.timeframe

    if view_result.symbol is not None and view_result.resolved_list:
        res = view_result.resolved_list[0]
        p = res.params
        dp = view_result.default_params
        prof = res.profile
        reg_mapping = view_result.regime_map.get(res.symbol)
        reg_sym = reg_mapping.regime_symbol if reg_mapping is not None else "SPY"

        color = (
            DISCORD_COLOR_CALM
            if res.source == "auto_tuned"
            else (
                DISCORD_COLOR_HEARTBEAT_OK
                if res.source == "manual"
                else (
                    DISCORD_COLOR_NOISY
                    if res.source == "fallback_default"
                    else 0x95A5A6
                )
            )
        )
        embed = discord.Embed(
            title=t(
                "bot.embed.params.view_single_title",
                lang=clean_lang,
                symbol=res.symbol,
                timeframe=tf,
            ),
            color=color,
            timestamp=datetime.now(timezone.utc),
        )
        src_text = _param_source_label(res.source, lang=clean_lang)
        if res.is_stale and res.age_days is not None:
            src_text += "\n" + t(
                "bot.embed.params.stale_warning",
                lang=clean_lang,
                days=f"{res.age_days:.0f}",
            )
        embed.add_field(
            name=t("bot.embed.params.field_source", lang=clean_lang),
            value=src_text,
            inline=True,
        )
        embed.add_field(
            name=t("bot.embed.params.field_regime", lang=clean_lang),
            value=f"`{reg_sym}`",
            inline=True,
        )
        embed.add_field(
            name=t("bot.embed.params.field_active_params", lang=clean_lang),
            value=(
                f"```text\n"
                f"Q      : {p.kalman_process_var:.1e}  (default: {dp.kalman_process_var:.1e})\n"
                f"R      : {p.kalman_measurement_var:.1e}  (default: {dp.kalman_measurement_var:.1e})\n"
                f"Q/R    : {p.qr_ratio:.3f}\n"
                f"Window : {p.kalman_zscore_window:<5d} (default: {dp.kalman_zscore_window})\n"
                f"EntryZ : {p.entry_zscore:+.2f} (default: {dp.entry_zscore:+.2f})\n"
                f"ExitZ  : {p.exit_zscore:+.2f} (default: {dp.exit_zscore:+.2f})\n"
                f"```"
            ),
            inline=False,
        )
        if prof is not None:
            if prof.metrics is not None:
                m = prof.metrics
                embed.add_field(
                    name=t(
                        "bot.embed.params.field_validation",
                        lang=clean_lang,
                        objective=m.objective,
                    ),
                    value=(
                        f"```text\n"
                        f"Train ({m.train_bars}b): score={m.train_score:+.2f} | ret={m.train_return_pct:+.1f}% | dd={m.train_max_dd_pct:.1f}% | tr={m.train_trades}\n"
                        f"Val   ({m.val_bars}b): score={m.val_score:+.2f} | ret={m.val_return_pct:+.1f}% | dd={m.val_max_dd_pct:.1f}% | tr={m.val_trades}\n"
                        f"Def   ({m.val_bars}b): score={m.baseline_val_score:+.2f} | ret={m.baseline_val_return_pct:+.1f}% | dd={m.baseline_val_max_dd_pct:.1f}% | tr={m.baseline_val_trades}\n"
                        f"```"
                    ),
                    inline=False,
                )
            meta_parts: list[str] = []
            if prof.updated_at_utc:
                meta_parts.append(f"`{prof.updated_at_utc[:19]} UTC`")
            if prof.updated_by:
                meta_parts.append(f"`{prof.updated_by}`")
            if prof.reason:
                meta_parts.append(prof.reason)
            if meta_parts:
                embed.add_field(
                    name=t("bot.embed.params.field_notes", lang=clean_lang),
                    value="\n".join(meta_parts)[:1024],
                    inline=False,
                )
        embed.set_footer(text=t("bot.embed.params.footer", lang=clean_lang))
        return embed

    embed = discord.Embed(
        title=t(
            "bot.embed.params.view_all_title",
            lang=clean_lang,
            timeframe=tf,
            count=len(view_result.resolved_list),
        ),
        color=DISCORD_COLOR_HEARTBEAT_OK,
        timestamp=datetime.now(timezone.utc),
    )
    lines = [
        f"{'SYM':<6} {'SRC':<9} {'Q':>8} {'W':>3} {'ENTRY':>6} {'EXIT':>5} {'AGE':>5}",
        "-" * 48,
    ]
    short_src = {
        "auto_tuned": "TUNED",
        "manual": "MANUAL",
        "fallback_default": "FALLBK",
        "default": "DEFAULT",
    }
    for res in view_result.resolved_list:
        p = res.params
        tag = short_src.get(res.source, "DEFAULT")
        if res.is_stale:
            tag = "STALE!"
        age_str = f"{res.age_days:.0f}d" if res.age_days is not None else "-"
        lines.append(
            f"{res.symbol:<6} {tag:<9} {p.kalman_process_var:>8.1e} "
            f"{p.kalman_zscore_window:>3d} {p.entry_zscore:>+6.2f} {p.exit_zscore:>+5.2f} {age_str:>5}"
        )
    table_text = _format_truncated_table(lines)
    embed.add_field(
        name=t("bot.embed.params.field_table", lang=clean_lang),
        value=f"```text\n{table_text}\n```",
        inline=False,
    )
    embed.set_footer(text=t("bot.embed.params.footer", lang=clean_lang))
    return embed


def build_params_tune_embed(
    tune_result: ParamsTuneCommandResult,
    *,
    lang: str = DEFAULT_LANGUAGE,
) -> discord.Embed:
    """Build the Discord Embed for ``/params tune``."""
    clean_lang = normalize_language(lang)
    accepted_count = sum(1 for r in tune_result.results if r.accepted)
    color = (
        DISCORD_COLOR_CALM
        if accepted_count > 0
        else (
            DISCORD_COLOR_ALERT_RED
            if tune_result.failed_symbols and not tune_result.results
            else DISCORD_COLOR_NOISY
        )
    )
    mode_tag = t(
        "bot.embed.params.mode_saved"
        if tune_result.applied
        else "bot.embed.params.mode_preview",
        lang=clean_lang,
    )
    embed = discord.Embed(
        title=t(
            "bot.embed.params.tune_title",
            lang=clean_lang,
            timeframe=tune_result.timeframe,
            mode=mode_tag,
        ),
        description=t(
            "bot.embed.params.tune_desc",
            lang=clean_lang,
            objective=tune_result.objective,
            accepted=accepted_count,
            total=len(tune_result.results),
        ),
        color=color,
        timestamp=datetime.now(timezone.utc),
    )

    if len(tune_result.results) == 1:
        r = tune_result.results[0]
        p = r.profile.params
        status_str = "✅ ACCEPTED" if r.accepted else "⚠️ FALLBACK DEFAULT"
        lines = [
            f"**{r.symbol}** (`{r.regime_symbol}`) — {status_str}",
            r.reason,
            (
                f"```text\n"
                f"Q={p.kalman_process_var:.1e} R={p.kalman_measurement_var:.1e} "
                f"W={p.kalman_zscore_window} Entry={p.entry_zscore:+.2f} Exit={p.exit_zscore:+.2f}\n"
                f"```"
            ),
        ]
        if r.best_candidate is not None and r.best_candidate.val_metrics is not None:
            vm = r.best_candidate.val_metrics
            bm = r.baseline_val_metrics
            lines.append(
                f"```text\n"
                f"Val Cand ({r.val_bars}b): score={(r.best_candidate.val_score or 0.0):+.2f} | ret={vm.get('total_return_pct', 0.0):+.1f}% | dd={vm.get('max_drawdown_pct', 0.0):.1f}% | tr={int(round(vm.get('num_trades', 0.0)))}\n"
                f"Val Def  ({r.val_bars}b): score={r.baseline_val_score:+.2f} | ret={bm.get('total_return_pct', 0.0):+.1f}% | dd={bm.get('max_drawdown_pct', 0.0):.1f}% | tr={int(round(bm.get('num_trades', 0.0)))}\n"
                f"```"
            )
        embed.add_field(
            name=t("bot.embed.params.field_result", lang=clean_lang),
            value="\n".join(lines)[:1024],
            inline=False,
        )
    elif tune_result.results:
        table = _format_tune_results_table(tune_result.results)
        embed.add_field(
            name=t("bot.embed.params.field_table", lang=clean_lang),
            value=f"```text\n{table}\n```",
            inline=False,
        )

    if tune_result.failed_symbols:
        fail_text = "\n".join(
            f"• `{sym}`: {err[:120]}" for sym, err in tune_result.failed_symbols
        )[:1024]
        embed.add_field(
            name=t("bot.embed.params.field_failed", lang=clean_lang),
            value=fail_text,
            inline=False,
        )

    embed.set_footer(text=t("bot.embed.params.footer", lang=clean_lang))
    return embed


def build_params_set_embed(
    profile: SymbolParamProfile,
    *,
    lang: str = DEFAULT_LANGUAGE,
) -> discord.Embed:
    """Build confirmation Embed for ``/params set``."""
    clean_lang = normalize_language(lang)
    p = profile.params
    embed = discord.Embed(
        title=t(
            "bot.embed.params.set_title",
            lang=clean_lang,
            symbol=profile.symbol,
            timeframe=profile.timeframe,
        ),
        color=DISCORD_COLOR_HEARTBEAT_OK,
        timestamp=datetime.now(timezone.utc),
    )
    embed.add_field(
        name=t("bot.embed.params.field_active_params", lang=clean_lang),
        value=(
            f"```text\n"
            f"Q={p.kalman_process_var:.1e} R={p.kalman_measurement_var:.1e} "
            f"W={p.kalman_zscore_window} Entry={p.entry_zscore:+.2f} Exit={p.exit_zscore:+.2f}\n"
            f"```"
        ),
        inline=False,
    )
    embed.set_footer(text=t("bot.embed.params.footer", lang=clean_lang))
    return embed


def build_params_reset_embed(
    symbol: str | None,
    timeframe: str,
    removed: int,
    *,
    lang: str = DEFAULT_LANGUAGE,
) -> discord.Embed:
    """Build confirmation Embed for ``/params reset``."""
    clean_lang = normalize_language(lang)
    scope = symbol if symbol is not None else t("bot.embed.params.scope_all", lang=clean_lang)
    return discord.Embed(
        title=t("bot.embed.params.reset_title", lang=clean_lang),
        description=t(
            "bot.embed.params.reset_desc",
            lang=clean_lang,
            scope=scope,
            timeframe=timeframe,
            removed=removed,
        ),
        color=DISCORD_COLOR_CALM if removed > 0 else 0x95A5A6,
        timestamp=datetime.now(timezone.utc),
    )


def _format_schedule_cadence(schedule: AutoTuneSchedule, *, lang: str) -> str:
    freq = schedule.frequency
    if freq == "daily":
        return t("bot.embed.schedule.cadence_daily", lang=lang, time_et=schedule.time_et)
    if freq == "weekly":
        wd_key = f"bot.embed.schedule.weekday_{schedule.day_of_week or 'sun'}"
        return t(
            "bot.embed.schedule.cadence_weekly",
            lang=lang,
            weekday=t(wd_key, lang=lang),
            time_et=schedule.time_et,
        )
    if freq == "biweekly":
        wd_key = f"bot.embed.schedule.weekday_{schedule.day_of_week or 'sun'}"
        return t(
            "bot.embed.schedule.cadence_biweekly",
            lang=lang,
            weekday=t(wd_key, lang=lang),
            time_et=schedule.time_et,
        )
    if freq == "monthly":
        return t(
            "bot.embed.schedule.cadence_monthly",
            lang=lang,
            day=schedule.day_of_month or 1,
            time_et=schedule.time_et,
        )
    if freq == "quarterly":
        return t(
            "bot.embed.schedule.cadence_quarterly",
            lang=lang,
            day=schedule.day_of_month or 1,
            time_et=schedule.time_et,
        )
    return t(
        "bot.embed.schedule.cadence_custom",
        lang=lang,
        days=schedule.interval_days or 1,
        time_et=schedule.time_et,
    )


def _format_next_run_et_and_countdown(
    next_run_iso: str, *, now_utc: datetime | None = None
) -> tuple[str, str]:
    ref = now_utc or datetime.now(timezone.utc)
    if ref.tzinfo is None:
        ref = ref.replace(tzinfo=timezone.utc)
    else:
        ref = ref.astimezone(timezone.utc)
    next_dt = parse_iso_datetime(next_run_iso)
    if next_dt is None:
        return "N/A", "N/A"
    next_et = next_dt.astimezone(TIMEZONE_ET).strftime("%Y-%m-%d %H:%M ET")
    remaining = max(timedelta(0), next_dt - ref)
    return next_et, format_duration_compact(remaining)


def build_schedule_mutation_embed(
    *,
    action: str,
    timeframe: str,
    schedule: AutoTuneSchedule | None = None,
    removed_count: int = 0,
    missing_permissions: Sequence[str] = (),
    now_utc: datetime | None = None,
    lang: str = DEFAULT_LANGUAGE,
) -> discord.Embed:
    """Build Discord Embed for ``/schedule set|pause|resume|off``."""
    clean_lang = normalize_language(lang)
    yes_txt = t("bot.embed.schedule.yes", lang=clean_lang)
    no_txt = t("bot.embed.schedule.no", lang=clean_lang)

    if action == "set" and schedule is not None:
        cadence = _format_schedule_cadence(schedule, lang=clean_lang)
        next_et, countdown = _format_next_run_et_and_countdown(
            schedule.next_run_at_utc, now_utc=now_utc
        )
        color = DISCORD_COLOR_NOISY if missing_permissions else DISCORD_COLOR_HEARTBEAT_OK
        embed = discord.Embed(
            title=t(
                "bot.embed.schedule.title_set",
                lang=clean_lang,
                timeframe=schedule.timeframe,
            ),
            description=t(
                "bot.embed.schedule.desc_set",
                lang=clean_lang,
                cadence=cadence,
                next_run=next_et,
                countdown=countdown,
            ),
            color=color,
            timestamp=datetime.now(timezone.utc),
        )
        embed.add_field(
            name=t("bot.embed.schedule.field_options", lang=clean_lang),
            value=t(
                "bot.embed.schedule.options_value",
                lang=clean_lang,
                objective=schedule.objective,
                apply=yes_txt if schedule.apply else no_txt,
                refresh=yes_txt if schedule.refresh_data else no_txt,
            ),
            inline=False,
        )
        symbols_val = (
            " ".join(f"`{s}`" for s in schedule.symbols)
            if schedule.symbols
            else t("bot.embed.schedule.symbols_watchlist", lang=clean_lang)
        )
        embed.add_field(
            name=t("bot.embed.schedule.field_symbols", lang=clean_lang),
            value=symbols_val[:1024],
            inline=True,
        )
        channel_val = (
            f"<#{schedule.channel_id}>"
            if schedule.channel_id is not None
            else t("bot.embed.schedule.notify_off", lang=clean_lang)
        )
        embed.add_field(
            name=t("bot.embed.schedule.field_report_channel", lang=clean_lang),
            value=channel_val,
            inline=True,
        )
        if missing_permissions:
            perms_str = ", ".join(f"`{p}`" for p in missing_permissions)
            embed.add_field(
                name=t("bot.embed.schedule.field_perm_warn", lang=clean_lang),
                value=t(
                    "bot.embed.schedule.perm_warn_value",
                    lang=clean_lang,
                    perms=perms_str,
                ),
                inline=False,
            )
    elif action == "pause" and schedule is not None:
        embed = discord.Embed(
            title=t(
                "bot.embed.schedule.title_pause",
                lang=clean_lang,
                timeframe=schedule.timeframe,
            ),
            description=t(
                "bot.embed.schedule.desc_pause",
                lang=clean_lang,
                timeframe=schedule.timeframe,
            ),
            color=DISCORD_COLOR_NOISY,
            timestamp=datetime.now(timezone.utc),
        )
    elif action == "resume" and schedule is not None:
        next_et, countdown = _format_next_run_et_and_countdown(
            schedule.next_run_at_utc, now_utc=now_utc
        )
        embed = discord.Embed(
            title=t(
                "bot.embed.schedule.title_resume",
                lang=clean_lang,
                timeframe=schedule.timeframe,
            ),
            description=t(
                "bot.embed.schedule.desc_resume",
                lang=clean_lang,
                timeframe=schedule.timeframe,
                next_run=next_et,
                countdown=countdown,
            ),
            color=DISCORD_COLOR_HEARTBEAT_OK,
            timestamp=datetime.now(timezone.utc),
        )
    elif action == "off_all":
        embed = discord.Embed(
            title=t("bot.embed.schedule.title_off_all", lang=clean_lang),
            description=t(
                "bot.embed.schedule.desc_off_all",
                lang=clean_lang,
                count=removed_count,
            ),
            color=DISCORD_COLOR_CALM if removed_count > 0 else DISCORD_COLOR_NOISY,
            timestamp=datetime.now(timezone.utc),
        )
    elif action == "off" and schedule is not None:
        embed = discord.Embed(
            title=t(
                "bot.embed.schedule.title_off",
                lang=clean_lang,
                timeframe=schedule.timeframe,
            ),
            description=t(
                "bot.embed.schedule.desc_off",
                lang=clean_lang,
                timeframe=schedule.timeframe,
            ),
            color=DISCORD_COLOR_CALM,
            timestamp=datetime.now(timezone.utc),
        )
    else:
        embed = discord.Embed(
            title=t(
                "bot.embed.schedule.title_not_found",
                lang=clean_lang,
                timeframe=timeframe,
            ),
            description=t(
                "bot.embed.schedule.desc_not_found",
                lang=clean_lang,
                timeframe=timeframe,
            ),
            color=DISCORD_COLOR_NOISY,
            timestamp=datetime.now(timezone.utc),
        )

    embed.set_footer(text=t("bot.embed.schedule.footer", lang=clean_lang))
    return embed


def build_schedule_status_embed(
    schedules: Sequence[AutoTuneSchedule],
    *,
    check_interval_seconds: int = AUTOTUNE_SCHEDULE_CHECK_INTERVAL_SECONDS,
    now_utc: datetime | None = None,
    lang: str = DEFAULT_LANGUAGE,
) -> discord.Embed:
    """Build Discord Embed for ``/schedule status``."""
    clean_lang = normalize_language(lang)
    yes_txt = t("bot.embed.schedule.yes", lang=clean_lang)
    no_txt = t("bot.embed.schedule.no", lang=clean_lang)
    embed = discord.Embed(
        title=t("bot.embed.schedule.title_status", lang=clean_lang, count=len(schedules)),
        color=DISCORD_COLOR_CALM if schedules else DISCORD_COLOR_NOISY,
        timestamp=datetime.now(timezone.utc),
    )
    if not schedules:
        embed.description = t("bot.embed.schedule.status_empty", lang=clean_lang)
        embed.set_footer(text=t("bot.embed.schedule.footer", lang=clean_lang))
        return embed

    embed.description = t(
        "bot.embed.schedule.status_desc",
        lang=clean_lang,
        interval=format_duration_compact(timedelta(seconds=check_interval_seconds)),
    )
    for sched in schedules:
        state_lbl = t(
            "bot.embed.schedule.state_active"
            if sched.enabled
            else "bot.embed.schedule.state_paused",
            lang=clean_lang,
        )
        cadence = _format_schedule_cadence(sched, lang=clean_lang)
        next_et, countdown = _format_next_run_et_and_countdown(
            sched.next_run_at_utc, now_utc=now_utc
        )
        symbols_str = (
            ", ".join(f"`{s}`" for s in sched.symbols)
            if sched.symbols
            else t("bot.embed.schedule.symbols_watchlist", lang=clean_lang)
        )
        channel_str = (
            f"<#{sched.channel_id}>"
            if sched.channel_id is not None
            else t("bot.embed.schedule.notify_off", lang=clean_lang)
        )
        last_dt = parse_iso_datetime(sched.last_run_at_utc)
        last_str = (
            last_dt.astimezone(TIMEZONE_ET).strftime("%Y-%m-%d %H:%M ET")
            if last_dt is not None
            else t("bot.embed.schedule.never", lang=clean_lang)
        )
        last_status = sched.last_run_status or "-"
        if sched.last_run_summary:
            last_status = f"{last_status}: {sched.last_run_summary}"
        lines = [
            t(
                "bot.embed.schedule.status_line_cadence",
                lang=clean_lang,
                cadence=cadence,
                next_run=next_et,
                countdown=countdown,
            ),
            t(
                "bot.embed.schedule.status_line_meta",
                lang=clean_lang,
                objective=sched.objective,
                symbols=symbols_str,
                channel=channel_str,
                apply=yes_txt if sched.apply else no_txt,
                refresh=yes_txt if sched.refresh_data else no_txt,
            ),
            t(
                "bot.embed.schedule.status_line_last",
                lang=clean_lang,
                last=last_str,
                status=last_status,
                runs=sched.run_count,
            ),
        ]
        if sched.last_error:
            safe_err = sched.last_error[:200].replace("`", "'")
            lines.append(
                t(
                    "bot.embed.schedule.status_error_line",
                    lang=clean_lang,
                    error=safe_err,
                )
            )
        embed.add_field(
            name=t(
                "bot.embed.schedule.field_item",
                lang=clean_lang,
                state=state_lbl,
                timeframe=sched.timeframe,
            ),
            value="\n".join(lines)[:1024],
            inline=False,
        )
    embed.set_footer(text=t("bot.embed.schedule.footer", lang=clean_lang))
    return embed


def build_scheduled_tune_report_embed(
    execution: ScheduledTuneExecution,
    *,
    now_utc: datetime | None = None,
    lang: str = DEFAULT_LANGUAGE,
) -> discord.Embed:
    """Build Discord Embed summarizing a scheduled or manual ``/schedule run`` execution."""
    clean_lang = normalize_language(lang)
    sched = execution.schedule
    tune_res = execution.tune_result
    dur_str = format_duration_compact(timedelta(seconds=execution.duration_sec))
    if execution.dry_run:
        mode = t("bot.embed.schedule.report_mode_dry", lang=clean_lang)
    elif execution.is_manual:
        mode = t("bot.embed.schedule.report_mode_manual", lang=clean_lang)
    else:
        mode = t("bot.embed.schedule.report_mode_auto", lang=clean_lang)

    if execution.error is not None and tune_res is None:
        embed = discord.Embed(
            title=t(
                "bot.embed.schedule.report_title_error",
                lang=clean_lang,
                timeframe=sched.timeframe,
                mode=mode,
            ),
            description=t(
                "bot.embed.schedule.report_desc_error",
                lang=clean_lang,
                duration=dur_str,
            ),
            color=DISCORD_COLOR_ALERT_RED,
            timestamp=datetime.now(timezone.utc),
        )
        embed.add_field(
            name=t("bot.embed.autodelete.field_error", lang=clean_lang),
            value=f"```{execution.error[:900]}```",
            inline=False,
        )
    else:
        results = tune_res.results if tune_res is not None else ()
        failed = tune_res.failed_symbols if tune_res is not None else ()
        accepted = sum(1 for r in results if r.accepted)
        if failed and not results:
            title_key = "bot.embed.schedule.report_title_error"
            color = DISCORD_COLOR_ALERT_RED
        elif failed:
            title_key = "bot.embed.schedule.report_title_partial"
            color = DISCORD_COLOR_NOISY
        else:
            title_key = "bot.embed.schedule.report_title_ok"
            color = DISCORD_COLOR_CALM if accepted > 0 else DISCORD_COLOR_NOISY
        embed = discord.Embed(
            title=t(
                title_key,
                lang=clean_lang,
                timeframe=sched.timeframe,
                mode=mode,
            ),
            description=t(
                "bot.embed.schedule.report_desc",
                lang=clean_lang,
                objective=sched.objective,
                accepted=accepted,
                total=len(results),
                duration=dur_str,
            ),
            color=color,
            timestamp=datetime.now(timezone.utc),
        )
        if results:
            table = _format_tune_results_table(results)
            embed.add_field(
                name=t("bot.embed.params.field_table", lang=clean_lang),
                value=f"```text\n{table}\n```",
                inline=False,
            )
        if failed:
            fail_text = "\n".join(
                f"• `{sym}`: {err[:120]}" for sym, err in failed
            )[:1024]
            embed.add_field(
                name=t("bot.embed.params.field_failed", lang=clean_lang),
                value=fail_text,
                inline=False,
            )

    if sched.enabled:
        next_et, countdown = _format_next_run_et_and_countdown(
            sched.next_run_at_utc, now_utc=now_utc
        )
        embed.add_field(
            name=t("bot.embed.schedule.field_next_scheduled", lang=clean_lang),
            value=f"`{next_et}` ({countdown})",
            inline=False,
        )
    embed.set_footer(text=t("bot.embed.schedule.footer", lang=clean_lang))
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
        lang: str = DEFAULT_LANGUAGE,
    ) -> None:
        super().__init__(timeout=timeout)
        self.requester_id = requester_id
        self.service_inspector = service_inspector
        self.restart_lock = restart_lock
        self.lang = normalize_language(lang)
        self.message: discord.InteractionMessage | None = None
        self.confirm_button.label = t("bot.view.restart.confirm_label", lang=self.lang)
        self.cancel_button.label = t("bot.view.restart.cancel_label", lang=self.lang)

    async def interaction_check(self, interaction: discord.Interaction, /) -> bool:
        if interaction.user.id != self.requester_id:
            await interaction.response.send_message(
                t("bot.view.restart.only_requester", lang=self.lang),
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
                    content=t("bot.view.restart.timeout", lang=self.lang), view=self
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
                content=t("bot.view.restart.busy", lang=self.lang),
                view=self,
            )
            self.stop()
            return

        await interaction.response.edit_message(
            content=t(
                "bot.view.restart.restarting",
                lang=self.lang,
                service=self.service_inspector.service_name,
            ),
            view=self,
        )
        async with self.restart_lock:
            ok, msg = await asyncio.to_thread(
                self.service_inspector.restart_service, lang=self.lang
            )
        prefix = "✅" if ok else "❌"
        await interaction.edit_original_response(content=f"{prefix} {msg}", view=self)
        self.stop()

    @discord.ui.button(label="Cancel", style=discord.ButtonStyle.secondary)
    async def cancel_button(
        self, interaction: discord.Interaction, button: discord.ui.Button[Any]
    ) -> None:
        self._disable_all()
        await interaction.response.edit_message(
            content=t("bot.view.restart.cancelled", lang=self.lang), view=self
        )
        self.stop()


def build_holdings_status_embed(
    snapshot: HoldingsStatusSnapshot,
    *,
    lang: str = DEFAULT_LANGUAGE,
) -> discord.Embed:
    """Build the Discord Embed for ``/holdings list``."""
    clean_lang = normalize_language(lang)
    count = len(snapshot.holdings)
    embed = discord.Embed(
        title=t(
            "bot.embed.holdings.title_status",
            lang=clean_lang,
            count=count,
            max_size=snapshot.max_size,
        ),
        color=DISCORD_COLOR_CALM if count > 0 else DISCORD_COLOR_NOISY,
        timestamp=datetime.now(timezone.utc),
    )
    bull_status = (
        t("bot.embed.holdings.bull_on", lang=clean_lang)
        if snapshot.bull_exit_enabled
        else t("bot.embed.holdings.bull_off", lang=clean_lang)
    )
    header_desc = t(
        "bot.embed.holdings.status_desc",
        lang=clean_lang,
        bull_status=bull_status,
        boost=f"{snapshot.bull_exit_boost:.2f}",
        timeframe=snapshot.timeframe,
    )
    if not snapshot.holdings:
        embed.description = (
            header_desc
            + "\n\n"
            + t("bot.embed.holdings.status_empty", lang=clean_lang)
        )
        embed.set_footer(text=t("bot.embed.holdings.footer", lang=clean_lang))
        return embed

    embed.description = header_desc
    cached_set = set(snapshot.cached_symbols)
    lines: list[str] = []
    for rec in snapshot.holdings[:30]:
        badge = (
            t("bot.embed.holdings.cache_ok", lang=clean_lang)
            if rec.symbol in cached_set
            else t("bot.embed.holdings.cache_missing", lang=clean_lang)
        )
        note_suffix = f" • _{rec.note}_" if rec.note else ""
        if rec.avg_entry_price is not None:
            lines.append(
                t(
                    "bot.embed.holdings.item_with_price",
                    lang=clean_lang,
                    symbol=rec.symbol,
                    price=f"{rec.avg_entry_price:,.2f}",
                    note_suffix=note_suffix,
                    cache_badge=badge,
                )
            )
        else:
            lines.append(
                t(
                    "bot.embed.holdings.item_no_price",
                    lang=clean_lang,
                    symbol=rec.symbol,
                    note_suffix=note_suffix,
                    cache_badge=badge,
                )
            )
    embed.add_field(
        name=t("bot.embed.holdings.field_positions", lang=clean_lang),
        value="\n".join(lines)[:1024],
        inline=False,
    )
    embed.set_footer(text=t("bot.embed.holdings.footer", lang=clean_lang))
    return embed


def build_holdings_mutation_embed(
    result: HoldingsMutationResult,
    *,
    lang: str = DEFAULT_LANGUAGE,
) -> discord.Embed:
    """Build the Discord Embed for ``/holdings add|remove|clear``."""
    clean_lang = normalize_language(lang)
    has_errors = bool(result.invalid or result.failed_validation)
    color = (
        DISCORD_COLOR_NOISY
        if has_errors and not result.changed
        else DISCORD_COLOR_CALM
    )
    count = len(result.holdings)

    if result.action == "clear":
        embed = discord.Embed(
            title=t("bot.embed.holdings.title_clear", lang=clean_lang),
            description=t(
                "bot.embed.holdings.clear_desc",
                lang=clean_lang,
                removed=result.cleared_count,
            ),
            color=DISCORD_COLOR_CALM,
            timestamp=datetime.now(timezone.utc),
        )
        embed.set_footer(text=t("bot.embed.holdings.footer", lang=clean_lang))
        return embed

    title_key = (
        "bot.embed.holdings.title_add"
        if result.action == "add"
        else "bot.embed.holdings.title_remove"
    )
    embed = discord.Embed(
        title=t(title_key, lang=clean_lang, count=count),
        color=color,
        timestamp=datetime.now(timezone.utc),
    )
    if result.changed:
        field_key = (
            "bot.embed.holdings.field_changed"
            if result.action == "add"
            else "bot.embed.holdings.field_removed"
        )
        embed.add_field(
            name=t(field_key, lang=clean_lang),
            value=", ".join(f"`{s}`" for s in result.changed)[:1024],
            inline=False,
        )
    if result.skipped:
        embed.add_field(
            name=t("bot.embed.holdings.field_skipped", lang=clean_lang),
            value=", ".join(f"`{s}`" for s in result.skipped)[:1024],
            inline=False,
        )
    if result.invalid or result.failed_validation:
        bad_lines: list[str] = [f"`{tok}`" for tok in result.invalid]
        for sym, err in result.failed_validation:
            bad_lines.append(f"`{sym}`: {err[:160]}")
        embed.add_field(
            name=t("bot.embed.holdings.field_invalid", lang=clean_lang),
            value="\n".join(bad_lines)[:1024],
            inline=False,
        )
    if result.holdings:
        active_str = ", ".join(
            (
                f"`{r.symbol}` (`${r.avg_entry_price:,.2f}`)"
                if r.avg_entry_price is not None
                else f"`{r.symbol}`"
            )
            for r in result.holdings
        )
        embed.add_field(
            name=t("bot.embed.holdings.field_positions", lang=clean_lang),
            value=active_str[:1024],
            inline=False,
        )
    embed.set_footer(text=t("bot.embed.holdings.footer", lang=clean_lang))
    return embed


def build_macro_status_embed(
    overview: MacroOverviewSnapshot,
    *,
    lang: str = DEFAULT_LANGUAGE,
) -> discord.Embed:
    """Build the Discord Embed for ``/macro status``."""
    clean_lang = normalize_language(lang)
    st = overview.status
    stress = overview.stress
    is_alert = bool(st.is_blocked or (stress is not None and stress.is_stressed))
    color = DISCORD_COLOR_ALERT_RED if is_alert else DISCORD_COLOR_CALM
    state_label = (
        t("bot.embed.macro.state_blocked", lang=clean_lang)
        if is_alert
        else t("bot.embed.macro.state_clear", lang=clean_lang)
    )
    embed = discord.Embed(
        title=t("bot.embed.macro.title_status", lang=clean_lang, state=state_label),
        description=t(
            "bot.embed.macro.desc_status",
            lang=clean_lang,
            days=overview.days,
            reason=st.reason or (
                ", ".join(stress.trigger_reasons)
                if stress is not None and stress.is_stressed
                else t("bot.embed.macro.none", lang=clean_lang)
            ),
        ),
        color=color,
        timestamp=overview.generated_at_utc,
    )

    if st.manual_shield.active:
        exp_str = (
            st.manual_shield.expires_at_utc.astimezone(TIMEZONE_ET).strftime(
                "%Y-%m-%d %H:%M ET"
            )
            if st.manual_shield.expires_at_utc is not None
            else t("bot.embed.macro.until_cleared", lang=clean_lang)
        )
        manual_val = t(
            "bot.embed.macro.manual_active",
            lang=clean_lang,
            reason=st.manual_shield.reason or "manual",
            expires=exp_str,
        )
    else:
        manual_val = t("bot.embed.macro.manual_inactive", lang=clean_lang)
    embed.add_field(
        name=t("bot.embed.macro.field_manual", lang=clean_lang),
        value=manual_val,
        inline=False,
    )

    if stress is not None:
        vix_str = (
            f"`{stress.vix_level:.1f}`"
            + (
                f" (`{stress.vix_change_pct:+.1f}%`)"
                if stress.vix_change_pct is not None
                else ""
            )
            if stress.vix_level is not None
            else "N/A"
        )
        spy_str = (
            f"`{stress.spy_change_pct:+.2f}%`"
            if stress.spy_change_pct is not None
            else "N/A"
        )
        tlt_str = (
            f"`{stress.tlt_change_pct:+.2f}%`"
            if stress.tlt_change_pct is not None
            else "N/A"
        )
        missing_signals: list[str] = []
        if stress.vix_level is None:
            missing_signals.append("VIX")
        elif stress.vix_change_pct is None:
            missing_signals.append("VIX%")
        if stress.spy_change_pct is None:
            missing_signals.append("SPY")
        if stress.tlt_change_pct is None:
            missing_signals.append("TLT")

        if stress.is_stressed:
            stress_state = "⚠️ " + ", ".join(stress.trigger_reasons)
        elif (
            stress.vix_level is None
            and stress.spy_change_pct is None
            and stress.tlt_change_pct is None
        ):
            stress_state = t("bot.embed.macro.stress_no_data", lang=clean_lang)
        elif missing_signals:
            stress_state = t(
                "bot.embed.macro.stress_partial",
                lang=clean_lang,
                missing=", ".join(missing_signals),
            )
        else:
            stress_state = t("bot.embed.macro.stress_normal", lang=clean_lang)
        embed.add_field(
            name=t("bot.embed.macro.field_stress", lang=clean_lang),
            value=f"VIX: {vix_str} | SPY: {spy_str} | TLT: {tlt_str}\n{stress_state}",
            inline=False,
        )

    if overview.events:
        ev_lines: list[str] = []
        for ev in overview.events[:10]:
            tag = f"[{ev.category}]"
            t_part = f" {ev.time_et} ET" if ev.time_et else ""
            src_mark = " ★" if ev.source == "custom" else ""
            ev_lines.append(
                f"• `{ev.event_date.isoformat()}{t_part}` {tag} **{ev.name}** ({ev.impact}){src_mark}"
            )
        embed.add_field(
            name=t(
                "bot.embed.macro.field_calendar",
                lang=clean_lang,
                count=len(overview.events),
            ),
            value="\n".join(ev_lines)[:1024],
            inline=False,
        )
    else:
        embed.add_field(
            name=t("bot.embed.macro.field_calendar", lang=clean_lang, count=0),
            value=t("bot.embed.macro.calendar_empty", lang=clean_lang),
            inline=False,
        )

    if overview.macro_news:
        news_lines: list[str] = []
        for item in overview.macro_news[:4]:
            icon = "🚨" if item.is_critical else ("⚠️" if item.is_high_risk else "ℹ️")
            hl = (item.top_headline or "-")[:95]
            news_lines.append(f"{icon} `{item.symbol}` (score={item.score}): {hl}")
        embed.add_field(
            name=t("bot.embed.macro.field_news", lang=clean_lang),
            value="\n".join(news_lines)[:1024],
            inline=False,
        )

    embed.set_footer(text=t("bot.embed.macro.footer", lang=clean_lang))
    return embed


def build_macro_shield_embed(
    state: ManualShieldState,
    *,
    lang: str = DEFAULT_LANGUAGE,
) -> discord.Embed:
    """Build confirmation embed for ``/macro shield`` and ``/macro clear``."""
    clean_lang = normalize_language(lang)
    if state.active:
        exp_str = (
            state.expires_at_utc.astimezone(TIMEZONE_ET).strftime("%Y-%m-%d %H:%M ET")
            if state.expires_at_utc is not None
            else t("bot.embed.macro.until_cleared", lang=clean_lang)
        )
        embed = discord.Embed(
            title=t("bot.embed.macro.title_shield_on", lang=clean_lang),
            description=t(
                "bot.embed.macro.desc_shield_on",
                lang=clean_lang,
                reason=state.reason or "manual",
                expires=exp_str,
            ),
            color=DISCORD_COLOR_NOISY,
            timestamp=datetime.now(timezone.utc),
        )
    else:
        embed = discord.Embed(
            title=t("bot.embed.macro.title_shield_off", lang=clean_lang),
            description=t("bot.embed.macro.desc_shield_off", lang=clean_lang),
            color=DISCORD_COLOR_CALM,
            timestamp=datetime.now(timezone.utc),
        )
    embed.set_footer(text=t("bot.embed.macro.footer", lang=clean_lang))
    return embed


def build_macro_event_embed(
    action: str,
    *,
    event: MacroEvent | None = None,
    removed_count: int = 0,
    date_str: str = "",
    lang: str = DEFAULT_LANGUAGE,
) -> discord.Embed:
    """Build confirmation embed for ``/macro add`` and ``/macro remove``."""
    clean_lang = normalize_language(lang)
    if action == "add" and event is not None:
        embed = discord.Embed(
            title=t("bot.embed.macro.title_event_added", lang=clean_lang),
            description=t(
                "bot.embed.macro.desc_event_added",
                lang=clean_lang,
                date=event.event_date.isoformat(),
                name=event.name,
                impact=event.impact,
                time_et=event.time_et or "-",
            ),
            color=DISCORD_COLOR_HEARTBEAT_OK,
            timestamp=datetime.now(timezone.utc),
        )
    else:
        embed = discord.Embed(
            title=t("bot.embed.macro.title_event_removed", lang=clean_lang),
            description=t(
                "bot.embed.macro.desc_event_removed",
                lang=clean_lang,
                count=removed_count,
                date=date_str,
            ),
            color=0x95A5A6,
            timestamp=datetime.now(timezone.utc),
        )
    embed.set_footer(text=t("bot.embed.macro.footer", lang=clean_lang))
    return embed
