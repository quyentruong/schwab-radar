"""Discord Webhook embed builders and retry-capable notifier."""

from __future__ import annotations

import logging
import math
import time
from datetime import datetime, timezone
from typing import Any, Sequence

import pandas as pd
import requests

from radar.data import (
    TIMEZONE_ET,
    ConfigurationError,
    MarketStressSnapshot,
    NewsRiskAssessment,
)
from radar.execution import UNFILLED_TERMINAL_ORDER_STATUSES, TradeExecutionResult
from radar.i18n import (
    DEFAULT_LANGUAGE,
    get_regime_label,
    normalize_language,
    t,
)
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


def _format_trade_result_field(
    trade_result: TradeExecutionResult,
    *,
    lang: str = DEFAULT_LANGUAGE,
) -> dict[str, Any]:
    """Format an Alpaca Paper order/skip/fail outcome into a Discord Embed field."""
    lines: list[str] = [t("scanner.trade.action", lang=lang, action=trade_result.action)]
    if trade_result.order_id:
        lines.append(
            t(
                "scanner.trade.order_id",
                lang=lang,
                order_id=trade_result.order_id[:16],
                status=trade_result.status or "accepted",
            )
        )
    has_fill_price = (
        trade_result.filled_avg_price is not None
        and math.isfinite(trade_result.filled_avg_price)
        and trade_result.filled_avg_price > 0
    )
    has_fill_qty = (
        trade_result.filled_qty is not None
        and math.isfinite(trade_result.filled_qty)
        and trade_result.filled_qty > 0
    )
    showed_filled_qty_notional = False
    if has_fill_price and trade_result.filled_avg_price is not None:
        slip_suffix = ""
        if (
            trade_result.reference_price is not None
            and math.isfinite(trade_result.reference_price)
            and trade_result.reference_price > 0
        ):
            slip_pct = (
                trade_result.filled_avg_price / trade_result.reference_price - 1.0
            ) * 100.0
            slip_suffix = t(
                "scanner.trade.fill_slip_suffix",
                lang=lang,
                slip=f"{slip_pct:+.2f}",
            )
        lines.append(
            t(
                "scanner.trade.avg_fill_price",
                lang=lang,
                price=f"{trade_result.filled_avg_price:,.2f}",
                slip_suffix=slip_suffix,
            )
        )
        if has_fill_qty and trade_result.filled_qty is not None:
            filled_notional = (
                trade_result.notional
                if trade_result.notional is not None
                else trade_result.filled_qty * trade_result.filled_avg_price
            )
            lines.append(
                t(
                    "scanner.trade.filled_qty_notional",
                    lang=lang,
                    qty=f"{trade_result.filled_qty:g}",
                    notional=f"{filled_notional:,.2f}",
                )
            )
            showed_filled_qty_notional = True
    elif (
        trade_result.executed
        and (trade_result.status or "").strip().lower()
        not in UNFILLED_TERMINAL_ORDER_STATUSES
    ):
        if (
            trade_result.reference_price is not None
            and math.isfinite(trade_result.reference_price)
            and trade_result.reference_price > 0
        ):
            lines.append(
                t(
                    "scanner.trade.avg_fill_pending_ref",
                    lang=lang,
                    ref_price=f"{trade_result.reference_price:,.2f}",
                )
            )
        else:
            lines.append(t("scanner.trade.avg_fill_pending", lang=lang))

    if not showed_filled_qty_notional:
        if trade_result.notional is not None:
            lines.append(
                t(
                    "scanner.trade.notional",
                    lang=lang,
                    notional=f"{trade_result.notional:,.2f}",
                )
            )
        if trade_result.qty is not None:
            lines.append(t("scanner.trade.qty", lang=lang, qty=f"{trade_result.qty:g}"))
    if trade_result.unrealized_pl is not None:
        pct_str = (
            f" ({trade_result.unrealized_plpc * 100:+.2f}%)"
            if trade_result.unrealized_plpc is not None
            else ""
        )
        lines.append(
            t(
                "scanner.trade.est_pnl",
                lang=lang,
                pnl=f"{trade_result.unrealized_pl:+,.2f}",
                pct_suffix=pct_str,
            )
        )
    if trade_result.reason:
        lines.append(t("scanner.trade.detail", lang=lang, reason=trade_result.reason))
    if trade_result.account_equity is not None and trade_result.account_cash is not None:
        pos_str = (
            t(
                "scanner.trade.positions_suffix",
                lang=lang,
                count=trade_result.open_positions_count,
            )
            if trade_result.open_positions_count is not None
            else ""
        )
        lines.append(
            t(
                "scanner.trade.account_line",
                lang=lang,
                equity=f"{trade_result.account_equity:,.2f}",
                cash=f"{trade_result.account_cash:,.2f}",
                pos_str=pos_str,
            )
        )
    return {
        "name": t("scanner.trade.field_name", lang=lang),
        "value": "\n".join(lines)[:1024],
        "inline": False,
    }


def _to_et_str(bar_timestamp: object) -> str:
    if isinstance(bar_timestamp, pd.Timestamp):
        return bar_timestamp.tz_convert(TIMEZONE_ET).strftime("%Y-%m-%d %H:%M %Z")
    if isinstance(bar_timestamp, datetime):
        return bar_timestamp.astimezone(TIMEZONE_ET).strftime("%Y-%m-%d %H:%M %Z")
    return str(bar_timestamp)


_EXIT_REASON_I18N_KEYS: dict[str, str] = {
    "kalman_exit": "scanner.signal.exit_reason_kalman",
    "bull_climax_exit": "scanner.signal.exit_reason_bull_climax",
    "bull_trend_lock_exit": "scanner.signal.exit_reason_bull_trend_lock",
    "bull_atr_lock_exit": "scanner.signal.exit_reason_bull_atr_lock",
    "bull_event_lock_exit": "scanner.signal.exit_reason_bull_event_lock",
    "hmm_crash_exit": "scanner.signal.exit_reason_hmm_crash",
    "shock_exit": "scanner.signal.exit_reason_shock",
    "bad_news_exit": "scanner.signal.exit_reason_bad_news",
    "atr_stop_exit": "scanner.signal.exit_reason_atr_stop",
}

_PROFIT_TAKE_EXIT_REASONS: frozenset[str] = frozenset(
    {
        "kalman_exit",
        "bull_climax_exit",
        "bull_trend_lock_exit",
        "bull_atr_lock_exit",
        "bull_event_lock_exit",
    }
)


def build_signal_embed(
    signal_event: SignalEvent,
    cooldown_hours: float = 4.0,
    trade_result: TradeExecutionResult | None = None,
    *,
    lang: str = DEFAULT_LANGUAGE,
) -> dict[str, Any]:
    """Build a Discord Embed dict for a triggered Tier 1 + Tier 2 trading signal."""
    clean_lang = normalize_language(lang)
    reg = signal_event.regime
    regime_label = get_regime_label(reg.regime, lang=clean_lang)
    bar_et_str = _to_et_str(signal_event.bar_timestamp)

    if signal_event.signal_type == "EXIT":
        reason_code = signal_event.exit_reason or "kalman_exit"
        reason_label = t(
            _EXIT_REASON_I18N_KEYS.get(reason_code, "scanner.signal.exit_reason_kalman"),
            lang=clean_lang,
        )
        if reason_code not in _PROFIT_TAKE_EXIT_REASONS:
            title = t(
                "scanner.signal.exit_title_emergency",
                lang=clean_lang,
                symbol=signal_event.symbol,
                reason=reason_label,
            )
        else:
            title = t("scanner.signal.exit_title", lang=clean_lang, symbol=signal_event.symbol)
        color = DISCORD_COLOR_ALERT_RED
        if (
            signal_event.base_exit_threshold is not None
            and abs(signal_event.entry_threshold - signal_event.base_exit_threshold) > 1e-6
        ):
            threshold_desc = t(
                "scanner.signal.exit_threshold_bull",
                lang=clean_lang,
                zscore=f"{signal_event.kalman_zscore:+.2f}",
                threshold=f"{signal_event.entry_threshold:+.2f}",
                base_threshold=f"{signal_event.base_exit_threshold:+.2f}",
            )
        else:
            threshold_desc = t(
                "scanner.signal.exit_threshold",
                lang=clean_lang,
                zscore=f"{signal_event.kalman_zscore:+.2f}",
                threshold=f"{signal_event.entry_threshold:+.2f}",
            )
    else:
        emoji = "🟢" if reg.regime == 0 else "🟠"
        title = t(
            "scanner.signal.buy_title",
            lang=clean_lang,
            emoji=emoji,
            symbol=signal_event.symbol,
        )
        color = DISCORD_COLOR_CALM if reg.regime == 0 else DISCORD_COLOR_NOISY
        threshold_desc = t(
            "scanner.signal.buy_threshold",
            lang=clean_lang,
            zscore=f"{signal_event.kalman_zscore:+.2f}",
            threshold=f"{signal_event.entry_threshold:+.2f}",
        )

    change_str = (
        f" ({signal_event.daily_change_pct:+.2f}%)"
        if signal_event.daily_change_pct is not None
        and math.isfinite(signal_event.daily_change_pct)
        else ""
    )
    price_val = f"**${signal_event.current_price:,.2f}**{change_str}"
    if abs(signal_event.current_price - signal_event.bar_close_price) > 1e-4:
        price_val += "\n" + t(
            "scanner.signal.closed_bar",
            lang=clean_lang,
            price=f"{signal_event.bar_close_price:,.2f}",
        )

    regime_val = (
        f"**{regime_label}** ({reg.active_probability * 100:.1f}%)\n"
        + t(
            "scanner.signal.regime_probs",
            lang=clean_lang,
            calm=f"{reg.prob_calm * 100:.1f}",
            noisy=f"{reg.prob_noisy * 100:.1f}",
            crash=f"{reg.prob_crash * 100:.1f}",
        )
    )

    if (
        signal_event.kalman_prior_trend is not None
        and math.isfinite(signal_event.kalman_prior_trend)
        and signal_event.kalman_prior_trend > 0
    ):
        close_vs_prior_pct = (
            signal_event.bar_close_price / signal_event.kalman_prior_trend - 1.0
        ) * 100.0
        if signal_event.kalman_trend_slope_pct is not None and math.isfinite(
            signal_event.kalman_trend_slope_pct
        ):
            slope_arrow = "↗" if signal_event.kalman_trend_slope_pct >= 0 else "↘"
            slope_suffix = f" ({slope_arrow} {signal_event.kalman_trend_slope_pct:+.2f}%)"
        else:
            slope_suffix = ""
        window_str = (
            str(signal_event.kalman_zscore_window)
            if signal_event.kalman_zscore_window is not None
            else "20"
        )
        if signal_event.signal_type == "BUY":
            hint_suffix = " — " + t(
                "scanner.signal.kalman_buy_hint", lang=clean_lang, window=window_str
            )
        elif signal_event.exit_reason in (None, "kalman_exit", "bull_climax_exit"):
            hint_suffix = " — " + t(
                "scanner.signal.kalman_exit_hint", lang=clean_lang, window=window_str
            )
        else:
            hint_suffix = ""
        kalman_val = t(
            "scanner.signal.kalman_value_detailed",
            lang=clean_lang,
            threshold_desc=threshold_desc,
            hint_suffix=hint_suffix,
            bar_close=f"{signal_event.bar_close_price:,.2f}",
            prior=f"{signal_event.kalman_prior_trend:,.2f}",
            close_vs_prior=f"{close_vs_prior_pct:+.2f}",
            trend=f"{signal_event.kalman_trend:,.2f}",
            slope_suffix=slope_suffix,
            dev=f"{signal_event.trend_deviation_pct:+.2f}",
        )
    else:
        kalman_val = t(
            "scanner.signal.kalman_value",
            lang=clean_lang,
            threshold_desc=threshold_desc,
            trend=f"{signal_event.kalman_trend:,.2f}",
            dev=f"{signal_event.trend_deviation_pct:+.2f}",
        )
    if signal_event.param_source in {"auto_tuned", "manual"}:
        src_key = (
            "params.source.auto_tuned"
            if signal_event.param_source == "auto_tuned"
            else "params.source.manual"
        )
        kalman_val += f"\n⚙️ {t('scanner.signal.param_source', lang=clean_lang, source=t(src_key, lang=clean_lang))}"

    fields: list[dict[str, Any]] = [
        {"name": t("scanner.signal.field_price", lang=clean_lang), "value": price_val, "inline": True},
        {"name": t("scanner.signal.field_candle", lang=clean_lang), "value": bar_et_str, "inline": True},
        {"name": t("scanner.signal.field_tier1", lang=clean_lang), "value": regime_val, "inline": False},
        {"name": t("scanner.signal.field_tier2", lang=clean_lang), "value": kalman_val, "inline": False},
    ]
    if signal_event.signal_type == "EXIT" and signal_event.exit_reason and signal_event.exit_reason != "kalman_exit":
        reason_text = t(
            _EXIT_REASON_I18N_KEYS.get(
                signal_event.exit_reason, "scanner.signal.exit_reason_kalman"
            ),
            lang=clean_lang,
        )
        fields.insert(
            2,
            {
                "name": t("scanner.signal.exit_reason_field", lang=clean_lang),
                "value": f"**{reason_text}**",
                "inline": True,
            },
        )
    if trade_result is not None:
        fields.append(_format_trade_result_field(trade_result, lang=clean_lang))
        mode_tag = t("scanner.signal.mode_paper", lang=clean_lang)
    else:
        mode_tag = t("scanner.signal.mode_alert_only", lang=clean_lang)

    return {
        "title": title,
        "description": t(
            "scanner.signal.description",
            lang=clean_lang,
            regime_symbol=reg.symbol,
            timeframe=signal_event.timeframe,
        ),
        "color": color,
        "fields": fields,
        "footer": {
            "text": t(
                "scanner.signal.footer",
                lang=clean_lang,
                mode=mode_tag,
                cooldown=f"{cooldown_hours:g}",
            )
        },
        "timestamp": datetime.now(timezone.utc).isoformat(),
    }


def build_trade_execution_embed(
    trade_result: TradeExecutionResult,
    regime: RegimeSnapshot,
    *,
    lang: str = DEFAULT_LANGUAGE,
) -> dict[str, Any]:
    """Build a Discord Embed reporting an automated Paper position exit."""
    clean_lang = normalize_language(lang)
    regime_label = get_regime_label(regime.regime, lang=clean_lang)
    bar_et_str = _to_et_str(regime.bar_timestamp)
    emoji = "💰" if trade_result.executed else "⚠️"
    color = DISCORD_COLOR_NOISY if trade_result.executed else DISCORD_COLOR_ALERT_RED
    return {
        "title": t(
            "scanner.exec.title",
            lang=clean_lang,
            emoji=emoji,
            action=trade_result.action,
            symbol=trade_result.symbol,
        ),
        "description": t(
            "scanner.exec.description",
            lang=clean_lang,
            regime_symbol=regime.symbol,
            regime_label=regime_label,
            prob_crash=f"{regime.prob_crash * 100:.1f}",
        ),
        "color": color,
        "fields": [
            {"name": t("scanner.signal.field_candle", lang=clean_lang), "value": bar_et_str, "inline": True},
            _format_trade_result_field(trade_result, lang=clean_lang),
        ],
        "footer": {"text": t("scanner.exec.footer", lang=clean_lang)},
        "timestamp": datetime.now(timezone.utc).isoformat(),
    }


def build_heartbeat_embed(
    report: HeartbeatReport,
    watchlist: Sequence[str],
    timeframe: str,
    entry_zscore: float,
    *,
    lang: str = DEFAULT_LANGUAGE,
) -> dict[str, Any]:
    """Build a Discord Embed dict for the 09:25 AM ET daily health check."""
    clean_lang = normalize_language(lang)
    checked_et = report.checked_at_utc.astimezone(TIMEZONE_ET)
    watchlist_str = ", ".join(watchlist)
    provider_label = report.provider.upper()

    if report.healthy:
        if report.market_open_today is True:
            if (
                report.session_close_et is not None
                and report.session_close_et < MARKET_CLOSE_ET
            ):
                market_str = t(
                    "scanner.hb.market_early_close",
                    lang=clean_lang,
                    close_time=report.session_close_et.strftime("%H:%M"),
                )
            else:
                market_str = t("scanner.hb.market_open", lang=clean_lang)
        elif report.market_open_today is False:
            market_str = t("scanner.hb.market_closed", lang=clean_lang)
        else:
            market_str = t("scanner.hb.market_regular", lang=clean_lang)

        spy_str = (
            f"`${report.spy_price:,.2f}` ({report.api_latency_ms:.0f} ms)"
            if report.spy_price is not None and report.api_latency_ms is not None
            else "OK"
        )
        color = (
            DISCORD_COLOR_NOISY
            if (
                report.token_expiring_soon
                or (report.macro_status is not None and report.macro_status.is_blocked)
                or (report.market_stress is not None and report.market_stress.is_stressed)
            )
            else DISCORD_COLOR_HEARTBEAT_OK
        )
        title = (
            t("scanner.hb.title_expiring", lang=clean_lang, provider=provider_label)
            if report.token_expiring_soon
            else t("scanner.hb.title_healthy", lang=clean_lang, provider=provider_label)
        )
        token_icon = "⚠️" if report.token_expiring_soon else "✅"

        fields: list[dict[str, Any]] = [
            {
                "name": t("scanner.hb.field_auth", lang=clean_lang, provider=provider_label),
                "value": f"{token_icon} {report.token_status}",
                "inline": True,
            },
            {"name": t("scanner.hb.field_quote", lang=clean_lang), "value": spy_str, "inline": True},
            {"name": t("scanner.hb.field_market", lang=clean_lang), "value": market_str, "inline": True},
        ]
        if report.paper_snapshot is not None:
            ps = report.paper_snapshot
            pos_summary = (
                ", ".join(
                    f"{sym} (`${p.unrealized_pl:+,.0f}`)"
                    for sym, p in sorted(ps.positions.items())
                )
                if ps.positions
                else t("scanner.hb.portfolio_none", lang=clean_lang)
            )
            fields.append(
                {
                    "name": t("scanner.hb.field_portfolio", lang=clean_lang),
                    "value": t(
                        "scanner.hb.portfolio_value",
                        lang=clean_lang,
                        equity=f"{ps.equity:,.2f}",
                        cash=f"{ps.cash:,.2f}",
                        daily_pnl=f"{ps.daily_pnl:+,.2f}",
                        daily_pnl_pct=f"{ps.daily_pnl_pct:+.2f}",
                        count=len(ps.positions),
                        positions=pos_summary,
                    )[:1024],
                    "inline": False,
                }
            )
        fields.append(
            {
                "name": t("scanner.hb.field_config", lang=clean_lang),
                "value": t(
                    "scanner.hb.config_value",
                    lang=clean_lang,
                    provider=report.provider,
                    timeframe=timeframe,
                    entry_z=f"{entry_zscore:+.2f}",
                    watchlist=watchlist_str,
                ),
                "inline": False,
            }
        )
        macro_lines: list[str] = []
        ms = report.macro_status
        if ms is not None:
            if ms.manual_shield.active:
                reason_txt = ms.manual_shield.reason or "manual"
                macro_lines.append(
                    t("scanner.hb.macro_manual_on", lang=clean_lang, reason=reason_txt)
                )
            if ms.active_events:
                ev_txt = ", ".join(
                    f"**{ev.name}**" + (f" ({ev.time_et} ET)" if ev.time_et else "")
                    for ev in ms.active_events
                )
                macro_lines.append(
                    t("scanner.hb.macro_today", lang=clean_lang, events=ev_txt)
                )
            if ms.upcoming_events:
                up_txt = ", ".join(
                    f"{ev.event_date.isoformat()} {ev.name}"
                    + (f" ({ev.time_et} ET)" if ev.time_et else "")
                    for ev in ms.upcoming_events[:3]
                )
                macro_lines.append(
                    t("scanner.hb.macro_tomorrow", lang=clean_lang, events=up_txt)
                )
        st = report.market_stress
        if st is not None and st.is_stressed:
            macro_lines.append(
                t(
                    "scanner.hb.macro_stress",
                    lang=clean_lang,
                    reasons=", ".join(st.trigger_reasons),
                )
            )
        elif st is not None and st.vix_level is not None:
            chg_txt = (
                f" ({st.vix_change_pct:+.1f}%)"
                if st.vix_change_pct is not None
                else ""
            )
            macro_lines.append(
                t(
                    "scanner.hb.macro_vix_ok",
                    lang=clean_lang,
                    vix=f"{st.vix_level:.1f}",
                    chg=chg_txt,
                )
            )
        if macro_lines:
            fields.append(
                {
                    "name": t("scanner.hb.field_macro", lang=clean_lang),
                    "value": "\n".join(macro_lines)[:1024],
                    "inline": False,
                }
            )
        mode_footer = (
            t("scanner.signal.mode_paper", lang=clean_lang)
            if report.paper_snapshot is not None
            else t("scanner.signal.mode_alert_only", lang=clean_lang)
        )
        return {
            "title": title,
            "description": t("scanner.hb.desc_healthy", lang=clean_lang),
            "color": color,
            "fields": fields,
            "footer": {
                "text": t(
                    "scanner.hb.footer_healthy",
                    lang=clean_lang,
                    checked_at=checked_et.strftime("%Y-%m-%d %H:%M:%S %Z"),
                    mode=mode_footer,
                )
            },
            "timestamp": report.checked_at_utc.isoformat(),
        }

    return {
        "title": t("scanner.hb.title_failed", lang=clean_lang, provider=provider_label),
        "description": t("scanner.hb.desc_failed", lang=clean_lang, provider=provider_label),
        "color": DISCORD_COLOR_ALERT_RED,
        "fields": [
            {
                "name": t("scanner.hb.field_auth_status", lang=clean_lang),
                "value": f"❌ {report.token_status}",
                "inline": True,
            },
            {
                "name": t("scanner.hb.field_checked_at", lang=clean_lang),
                "value": checked_et.strftime("%Y-%m-%d %H:%M:%S %Z"),
                "inline": True,
            },
            {
                "name": t("scanner.hb.field_error", lang=clean_lang),
                "value": f"```{(report.error_message or t('scanner.hb.unknown_error', lang=clean_lang))[:900]}```",
                "inline": False,
            },
        ],
        "footer": {"text": t("scanner.hb.footer_failed", lang=clean_lang)},
        "timestamp": report.checked_at_utc.isoformat(),
    }


def build_bad_news_embed(
    assessment: NewsRiskAssessment,
    *,
    triggered_exit: bool = False,
    cooldown_hours: float = 4.0,
    lang: str = DEFAULT_LANGUAGE,
) -> dict[str, Any]:
    """Build a Discord Embed alerting operators about high-risk/critical negative news."""
    clean_lang = normalize_language(lang)
    title_key = (
        "scanner.news.title_critical"
        if assessment.is_critical
        else "scanner.news.title_high"
    )
    color = DISCORD_COLOR_ALERT_RED if assessment.is_critical else DISCORD_COLOR_NOISY
    headline = assessment.top_headline or "-"
    headline_val = (
        f"[{headline[:300]}]({assessment.top_url})"
        if assessment.top_url
        else headline[:300]
    )
    keywords_str = ", ".join(f"`{k}`" for k in assessment.matched_keywords[:8]) or "-"
    action_str = (
        t("scanner.news.action_exit", lang=clean_lang)
        if triggered_exit
        else t(
            "scanner.news.action_blocked",
            lang=clean_lang,
            cooldown=f"{cooldown_hours:g}",
        )
    )
    return {
        "title": t(title_key, lang=clean_lang, symbol=assessment.symbol),
        "description": t(
            "scanner.news.description",
            lang=clean_lang,
            symbol=assessment.symbol,
            score=assessment.score,
        ),
        "color": color,
        "fields": [
            {
                "name": t("scanner.news.field_headline", lang=clean_lang),
                "value": headline_val[:1024],
                "inline": False,
            },
            {
                "name": t("scanner.news.field_keywords", lang=clean_lang),
                "value": keywords_str[:1024],
                "inline": True,
            },
            {
                "name": t("scanner.news.field_source", lang=clean_lang),
                "value": assessment.source,
                "inline": True,
            },
            {
                "name": t("scanner.news.field_action", lang=clean_lang),
                "value": action_str,
                "inline": False,
            },
        ],
        "footer": {
            "text": t("scanner.news.footer", lang=clean_lang, source=assessment.source)
        },
        "timestamp": datetime.now(timezone.utc).isoformat(),
    }


def build_market_stress_embed(
    snapshot: MarketStressSnapshot,
    *,
    cooldown_hours: float = 4.0,
    lang: str = DEFAULT_LANGUAGE,
) -> dict[str, Any]:
    """Build a Discord Embed alerting operators about VIX / Bond-Stock market stress."""
    clean_lang = normalize_language(lang)
    vix_str = (
        f"`{snapshot.vix_level:.1f}`"
        + (f" (`{snapshot.vix_change_pct:+.1f}%`)" if snapshot.vix_change_pct is not None else "")
        if snapshot.vix_level is not None
        else "N/A"
    )
    spy_str = (
        f"`{snapshot.spy_change_pct:+.2f}%`"
        if snapshot.spy_change_pct is not None
        else "N/A"
    )
    tlt_str = (
        f"`{snapshot.tlt_change_pct:+.2f}%`"
        if snapshot.tlt_change_pct is not None
        else "N/A"
    )
    reasons_str = "\n".join(f"• `{r}`" for r in snapshot.trigger_reasons) or "-"
    return {
        "title": t("scanner.stress.title", lang=clean_lang),
        "description": t("scanner.stress.description", lang=clean_lang),
        "color": DISCORD_COLOR_ALERT_RED,
        "fields": [
            {
                "name": t("scanner.stress.field_triggers", lang=clean_lang),
                "value": reasons_str[:1024],
                "inline": False,
            },
            {
                "name": "VIX",
                "value": vix_str,
                "inline": True,
            },
            {
                "name": "SPY",
                "value": spy_str,
                "inline": True,
            },
            {
                "name": "TLT",
                "value": tlt_str,
                "inline": True,
            },
            {
                "name": t("scanner.stress.field_action", lang=clean_lang),
                "value": t(
                    "scanner.stress.action_value",
                    lang=clean_lang,
                    cooldown=f"{cooldown_hours:g}",
                ),
                "inline": False,
            },
        ],
        "footer": {
            "text": t("scanner.stress.footer", lang=clean_lang, source=snapshot.source)
        },
        "timestamp": snapshot.checked_at_utc.isoformat(),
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
        language: str = DEFAULT_LANGUAGE,
    ) -> None:
        self.webhook_url = webhook_url.strip()
        self.username = username
        self.timeout = timeout
        self.max_retries = max(1, max_retries)
        self.dry_run = dry_run
        self._language = normalize_language(language)
        self._owns_session = session is None
        self._session = session or requests.Session()

    @property
    def language(self) -> str:
        """Current concrete display language (``'en'`` or ``'vi'``)."""
        return self._language

    @language.setter
    def language(self, value: str) -> None:
        self._language = normalize_language(value)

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
        *,
        lang: str | None = None,
    ) -> bool:
        """Format and send a trading signal Embed (with optional paper execution result)."""
        return self.send_embed(
            build_signal_embed(
                signal_event,
                cooldown_hours=cooldown_hours,
                trade_result=trade_result,
                lang=lang if lang is not None else self._language,
            )
        )

    def send_trade_execution(
        self,
        trade_result: TradeExecutionResult,
        regime: RegimeSnapshot,
        *,
        lang: str | None = None,
    ) -> bool:
        """Format and send a standalone paper trade execution Embed."""
        return self.send_embed(
            build_trade_execution_embed(
                trade_result,
                regime,
                lang=lang if lang is not None else self._language,
            )
        )

    def send_bad_news_alert(
        self,
        assessment: NewsRiskAssessment,
        *,
        triggered_exit: bool = False,
        cooldown_hours: float = 4.0,
        lang: str | None = None,
    ) -> bool:
        """Format and send a high-risk/critical bad-news Discord Embed."""
        return self.send_embed(
            build_bad_news_embed(
                assessment,
                triggered_exit=triggered_exit,
                cooldown_hours=cooldown_hours,
                lang=lang if lang is not None else self._language,
            )
        )

    def send_market_stress_alert(
        self,
        snapshot: MarketStressSnapshot,
        *,
        cooldown_hours: float = 4.0,
        lang: str | None = None,
    ) -> bool:
        """Format and send a VIX / Bond-Stock Market Stress warning Embed."""
        return self.send_embed(
            build_market_stress_embed(
                snapshot,
                cooldown_hours=cooldown_hours,
                lang=lang if lang is not None else self._language,
            )
        )

    def send_heartbeat(
        self,
        report: HeartbeatReport,
        watchlist: Sequence[str],
        timeframe: str,
        entry_zscore: float,
        *,
        lang: str | None = None,
    ) -> bool:
        """Format and send the morning Heartbeat health Embed."""
        return self.send_embed(
            build_heartbeat_embed(
                report=report,
                watchlist=watchlist,
                timeframe=timeframe,
                entry_zscore=entry_zscore,
                lang=lang if lang is not None else self._language,
            )
        )
