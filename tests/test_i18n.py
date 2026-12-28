"""Tests for radar.i18n catalogs, LanguageStore, Discord translator, and localized embeds."""

from __future__ import annotations

import asyncio
import json
import string
from datetime import datetime, time, timedelta, timezone
from pathlib import Path
from typing import Any, cast

import discord
import pandas as pd
import pytest
from discord import app_commands

from radar.bot import embeds as bot_embeds
from radar.bot.client import SchwabRadarBot
from radar.bot.config import AuthorizationGuard, BotConfig
from radar.bot.inspectors import AuditSummary, ServiceStatusSnapshot, SystemdServiceInspector
from radar.bot.services import QuantRadarService
from radar.bot.translator import RadarCommandTranslator
from radar.execution import TradeExecutionResult
from radar.i18n import (
    DEFAULT_LANGUAGE,
    DEFAULT_LANGUAGE_MODE,
    LanguageStore,
    get_regime_label,
    load_catalog,
    load_language_mode_from_env,
    normalize_language,
    normalize_language_mode,
    resolve_effective_language,
    t,
)
from radar.scanner import models as scanner_models
from radar.scanner import notifier as scanner_notifier


def _extract_placeholders(template: str) -> set[str]:
    formatter = string.Formatter()
    return {
        field_name
        for _, field_name, _, _ in formatter.parse(template)
        if field_name is not None
    }


def test_locale_catalogs_key_and_placeholder_parity() -> None:
    en = load_catalog("en")
    vi = load_catalog("vi")

    assert set(en.keys()) == set(vi.keys()), (
        f"Missing in vi: {set(en.keys()) - set(vi.keys())} | "
        f"Extra in vi: {set(vi.keys()) - set(en.keys())}"
    )

    for key in en:
        assert en[key].strip(), f"Empty en value for key '{key}'"
        assert vi[key].strip(), f"Empty vi value for key '{key}'"
        assert _extract_placeholders(en[key]) == _extract_placeholders(vi[key]), (
            f"Placeholder mismatch for '{key}': "
            f"en={_extract_placeholders(en[key])} vs vi={_extract_placeholders(vi[key])}"
        )
        if key.startswith(("bot.cmd.", "bot.choice.")):
            assert len(en[key]) <= 100, f"en key '{key}' exceeds Discord 100-char limit"
            assert len(vi[key]) <= 100, f"vi key '{key}' exceeds Discord 100-char limit"


def test_language_normalization_and_resolution(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    assert DEFAULT_LANGUAGE == "en"
    assert DEFAULT_LANGUAGE_MODE == "auto"

    assert normalize_language(None) == "en"
    assert normalize_language("vi") == "vi"
    assert normalize_language("vi-VN") == "vi"
    assert normalize_language("en-US") == "en"
    with pytest.raises(ValueError):
        normalize_language("fr")

    assert normalize_language_mode(None) == "auto"
    assert normalize_language_mode("auto") == "auto"
    assert normalize_language_mode("Vietnamese") == "vi"
    assert normalize_language_mode("en_GB") == "en"
    with pytest.raises(ValueError):
        normalize_language_mode("jp")

    assert resolve_effective_language("auto", discord_locale=discord.Locale.vietnamese) == "vi"
    assert resolve_effective_language("auto", discord_locale=discord.Locale.american_english) == "en"
    assert resolve_effective_language("auto", discord_locale=None) == "en"
    assert resolve_effective_language("vi", discord_locale=discord.Locale.american_english) == "vi"
    assert resolve_effective_language("en", discord_locale=discord.Locale.vietnamese) == "en"

    env_file = tmp_path / ".env"
    env_file.write_text("RADAR_LANG=vi\n", encoding="utf-8")
    monkeypatch.delenv("RADAR_LANG", raising=False)
    assert load_language_mode_from_env(env_path=env_file) == "vi"

    env_default = tmp_path / "default.env"
    env_default.write_text("", encoding="utf-8")
    assert load_language_mode_from_env(env_path=env_default) == "auto"


def test_t_and_regime_labels() -> None:
    assert "Calm Growth" in get_regime_label(0, lang="en")
    assert "Tăng trưởng êm đềm" in get_regime_label(0, lang="vi")
    assert "State 9" in get_regime_label(9, lang="en")
    assert "Trạng thái 9" in get_regime_label(9, lang="vi")
    assert t("non.existent.key", lang="vi") == "non.existent.key"


def test_language_store_atomic_persistence_and_hot_reload(tmp_path: Path) -> None:
    state_path = tmp_path / "language.json"
    bot_store = LanguageStore(state_path=state_path, base_mode="auto")
    scanner_store = LanguageStore(state_path=state_path, base_mode="auto")

    initial = bot_store.get_state()
    assert initial.mode == "auto"
    assert initial.is_customized is False

    updated = bot_store.set_mode("vi", updated_by="discord:42")
    assert updated.mode == "vi"
    assert updated.is_customized is True
    assert updated.updated_by == "discord:42"
    assert state_path.exists()

    # Cross-process hot reload
    assert scanner_store.get_mode() == "vi"
    assert scanner_store.get_state().is_customized is True

    # Invalid file content falls back safely to base_mode
    state_path.write_text(json.dumps({"mode": "invalid"}), encoding="utf-8")
    assert scanner_store.get_mode() == "auto"

    # Reset removes override file
    reset_state = bot_store.reset()
    assert reset_state.mode == "auto"
    assert reset_state.is_customized is False
    assert not state_path.exists()


def test_discord_command_translator() -> None:
    translator = RadarCommandTranslator()
    ls = app_commands.locale_str("Check status", key="bot.cmd.status.desc")

    async def _dummy(interaction: discord.Interaction) -> None:
        pass

    dummy_cmd = app_commands.Command(name="status", description="status", callback=_dummy)
    ctx = app_commands.TranslationContext(
        location=app_commands.TranslationContextLocation.command_description,
        data=dummy_cmd,
    )

    vi_text = asyncio.run(translator.translate(ls, discord.Locale.vietnamese, ctx))
    en_text = asyncio.run(translator.translate(ls, discord.Locale.american_english, ctx))
    ja_text = asyncio.run(translator.translate(ls, discord.Locale.japanese, ctx))

    assert vi_text is not None and "Kiểm tra trạng thái" in vi_text
    assert en_text is not None and "Check schwab-radar" in en_text
    assert ja_text is None

    # Fixed mode overrides Discord client locale for command descriptions
    vi_translator = RadarCommandTranslator(mode_provider=lambda: "vi")
    vi_for_en = asyncio.run(
        vi_translator.translate(ls, discord.Locale.american_english, ctx)
    )
    vi_for_ja = asyncio.run(vi_translator.translate(ls, discord.Locale.japanese, ctx))
    assert vi_for_en is not None and "Kiểm tra trạng thái" in vi_for_en
    assert vi_for_ja is not None and "Kiểm tra trạng thái" in vi_for_ja

    en_translator = RadarCommandTranslator(mode_provider=lambda: "en")
    en_for_vi = asyncio.run(en_translator.translate(ls, discord.Locale.vietnamese, ctx))
    assert en_for_vi is not None and "Check schwab-radar" in en_for_vi


def test_scanner_embeds_localized_en_and_vi() -> None:
    regime = scanner_models.RegimeSnapshot(
        symbol="SPY",
        bar_timestamp=pd.Timestamp("2026-01-05T15:30:00Z"),
        regime=0,
        label="ignored-for-display",
        prob_calm=0.85,
        prob_noisy=0.10,
        prob_crash=0.05,
    )
    event = scanner_models.SignalEvent(
        symbol="NVDA",
        signal_type="BUY",
        timeframe="1h",
        bar_timestamp=pd.Timestamp("2026-01-05T15:30:00Z"),
        current_price=135.50,
        bar_close_price=135.25,
        daily_change_pct=-2.15,
        kalman_trend=140.0,
        kalman_zscore=-1.92,
        trend_deviation_pct=-3.21,
        entry_threshold=-1.5,
        regime=regime,
        kalman_prior_trend=141.50,
        kalman_trend_slope_pct=-0.35,
        kalman_zscore_window=20,
    )
    trade = TradeExecutionResult(
        symbol="NVDA",
        action="BUY",
        side="buy",
        executed=True,
        order_id="ord-1234567890abcdef",
        status="accepted",
        notional=5000.0,
        reference_price=135.50,
        account_equity=100000.0,
        account_cash=95000.0,
        open_positions_count=1,
    )

    embed_en = scanner_notifier.build_signal_embed(event, trade_result=trade, lang="en")
    embed_vi = scanner_notifier.build_signal_embed(event, trade_result=trade, lang="vi")
    assert "BUY ALERT: NVDA" in embed_en["title"]
    assert "Calm Growth" in embed_en["fields"][2]["value"]
    assert "Close vs Kalman Prior" in embed_en["fields"][3]["value"]
    assert "Pending fill" in embed_en["fields"][4]["value"]
    assert "CẢNH BÁO MUA: NVDA" in embed_vi["title"]
    assert "Tăng trưởng êm đềm" in embed_vi["fields"][2]["value"]
    assert "Đóng nến vs Dự báo Kalman" in embed_vi["fields"][3]["value"]
    assert "Thực thi Alpaca Paper" == embed_vi["fields"][4]["name"]
    assert "Đang chờ khớp" in embed_vi["fields"][4]["value"]

    trade_filled = TradeExecutionResult(
        symbol="NVDA",
        action="BUY_SUBMITTED",
        side="BUY",
        executed=True,
        order_id="ord-1234567890abcdef",
        status="filled",
        notional=1999.96,
        qty=14.75,
        filled_avg_price=135.59,
        filled_qty=14.75,
        reference_price=135.50,
        account_equity=100000.0,
        account_cash=98000.04,
        open_positions_count=1,
    )
    filled_en = scanner_notifier.build_signal_embed(event, trade_result=trade_filled, lang="en")
    filled_vi = scanner_notifier.build_signal_embed(event, trade_result=trade_filled, lang="vi")
    assert "Avg Fill Price" in filled_en["fields"][4]["value"]
    assert "$135.59" in filled_en["fields"][4]["value"]
    assert "Filled Qty" in filled_en["fields"][4]["value"]
    assert "Giá khớp TB" in filled_vi["fields"][4]["value"]
    assert "$135.59" in filled_vi["fields"][4]["value"]
    assert "Khối lượng khớp" in filled_vi["fields"][4]["value"]

    # Unfilled terminal status (rejected) must NOT show "Pending fill" / "Đang chờ khớp"
    trade_rejected = TradeExecutionResult(
        symbol="NVDA",
        action="FAILED",
        side="BUY",
        executed=False,
        order_id="ord-rej-1",
        status="rejected",
        notional=2000.0,
        reference_price=135.50,
        reason="Order rejected",
    )
    rej_en = scanner_notifier.build_signal_embed(event, trade_result=trade_rejected, lang="en")
    rej_vi = scanner_notifier.build_signal_embed(event, trade_result=trade_rejected, lang="vi")
    assert "Pending fill" not in rej_en["fields"][4]["value"]
    assert "Đang chờ khớp" not in rej_vi["fields"][4]["value"]

    # Emergency exit must NOT display the "Stretch vs 20-bar pace" / "Bật tăng mạnh" hint
    crash_event = scanner_models.SignalEvent(
        symbol="NVDA",
        signal_type="EXIT",
        timeframe="1h",
        bar_timestamp=pd.Timestamp("2026-01-05T15:30:00Z"),
        current_price=130.0,
        bar_close_price=130.0,
        daily_change_pct=-5.0,
        kalman_trend=134.0,
        kalman_zscore=-2.80,
        trend_deviation_pct=-2.99,
        entry_threshold=1.0,
        regime=regime,
        exit_reason="hmm_crash_exit",
        base_exit_threshold=1.0,
        kalman_prior_trend=138.0,
        kalman_trend_slope_pct=-0.85,
        kalman_zscore_window=20,
    )
    crash_en = scanner_notifier.build_signal_embed(crash_event, lang="en")
    crash_vi = scanner_notifier.build_signal_embed(crash_event, lang="vi")
    # Field index 4 holds Tier 2 because field 2 is "Exit Trigger" for non-kalman exits
    assert "Stretch vs" not in crash_en["fields"][4]["value"]
    assert "Bật tăng mạnh" not in crash_vi["fields"][4]["value"]

    exec_vi = scanner_notifier.build_trade_execution_embed(trade, regime, lang="vi")
    assert "LỆNH PAPER BUY: NVDA" in exec_vi["title"]

    report = scanner_models.HeartbeatReport(
        checked_at_utc=datetime(2026, 1, 5, 14, 25, tzinfo=timezone.utc),
        healthy=True,
        token_status="Valid",
        spy_price=590.25,
        api_latency_ms=42.0,
        market_open_today=True,
        session_close_et=time(16, 0),
        provider="alpaca",
    )
    hb_en = scanner_notifier.build_heartbeat_embed(report, ("SPY", "NVDA"), "1h", -1.5, lang="en")
    hb_vi = scanner_notifier.build_heartbeat_embed(report, ("SPY", "NVDA"), "1h", -1.5, lang="vi")
    assert "Healthy" in hb_en["title"]
    assert "Hoạt động tốt" in hb_vi["title"]


def test_bot_embeds_auth_and_restart_view_localized(tmp_path: Path) -> None:
    guard = AuthorizationGuard(frozenset({1}), frozenset({10}))
    assert "not in" in guard.denial_reason(2, 10, lang="en")
    assert "không nằm trong" in guard.denial_reason(2, 10, lang="vi")

    svc_status = ServiceStatusSnapshot(
        service_name="schwab-radar",
        systemd_mode="user",
        active_state="active",
        sub_state="running",
        main_pid=1234,
        memory_bytes=1024 * 1024 * 48,
        uptime_str="1h 05m",
        exec_main_status=0,
        n_restarts=0,
    )
    status_en = bot_embeds.build_status_embed(
        svc_status, None, [("NVDA", "BUY", timedelta(hours=2))], "1h", lang="en"
    )
    status_vi = bot_embeds.build_status_embed(
        svc_status, None, [("NVDA", "BUY", timedelta(hours=2))], "1h", lang="vi"
    )
    assert "Service Status" in (status_en.title or "")
    assert "Trạng thái Service" in (status_vi.title or "")

    store = LanguageStore(state_path=tmp_path / "language.json", base_mode="auto")
    state = store.set_mode("vi", updated_by="discord:1")
    lang_embed = bot_embeds.build_language_embed(
        state,
        effective_bot_lang="vi",
        effective_scanner_lang="vi",
        updated=True,
        lang="vi",
    )
    assert "Ngôn ngữ tin nhắn Discord" in (lang_embed.title or "")
    assert "vi" in (lang_embed.fields[0].value or "")

    async def _check_view_labels() -> tuple[str | None, str | None, str | None, str | None]:
        inspector = SystemdServiceInspector()
        view_en = bot_embeds.RestartConfirmView(
            requester_id=1,
            service_inspector=inspector,
            restart_lock=asyncio.Lock(),
            lang="en",
        )
        view_vi = bot_embeds.RestartConfirmView(
            requester_id=1,
            service_inspector=inspector,
            restart_lock=asyncio.Lock(),
            lang="vi",
        )
        return (
            view_en.confirm_button.label,
            view_en.cancel_button.label,
            view_vi.confirm_button.label,
            view_vi.cancel_button.label,
        )

    c_en, x_en, c_vi, x_vi = asyncio.run(_check_view_labels())
    assert (c_en, x_en) == ("Confirm Restart", "Cancel")
    assert (c_vi, x_vi) == ("Xác nhận Restart", "Hủy")


def test_audit_summary_regime_and_cli_override_and_bot_lang_for(tmp_path: Path) -> None:
    svc_status = ServiceStatusSnapshot(
        service_name="schwab-radar",
        systemd_mode="user",
        active_state="active",
        sub_state="running",
        main_pid=100,
        memory_bytes=1024 * 1024 * 32,
        uptime_str="10m 00s",
        exec_main_status=0,
        n_restarts=0,
    )
    audit = AuditSummary(
        last_event_utc=datetime(2026, 1, 5, 15, 0, tzinfo=timezone.utc),
        last_event_type="scan",
        regime=0,
        regime_label="State 0: Tang truong em dem (Calm)",
        prob_crash=0.05,
        evaluated_symbols=5,
        actionable_signals=1,
        error_count=0,
    )
    status_en = bot_embeds.build_status_embed(svc_status, audit, [], "1h", lang="en")
    status_vi = bot_embeds.build_status_embed(svc_status, audit, [], "1h", lang="vi")
    assert "Calm Growth" in (status_en.fields[2].value or "")
    assert "Tang truong em dem" not in (status_en.fields[2].value or "")
    assert "Tăng trưởng êm đềm" in (status_vi.fields[2].value or "")

    # CLI override embed + bot._lang_for resolution
    class _FakeInteraction:
        def __init__(self, locale: discord.Locale) -> None:
            self.locale = locale

    cli_cfg = BotConfig(
        bot_token="tok",
        allowed_user_ids=frozenset({1}),
        data_dir=tmp_path,
        log_dir=tmp_path,
        cooldown_path=tmp_path / "alert_cooldowns.json",
        watchlist_path=tmp_path / "watchlist.json",
        language_mode="en",
        language_path=None,
    )
    auto_cfg = BotConfig(
        bot_token="tok",
        allowed_user_ids=frozenset({1}),
        data_dir=tmp_path,
        log_dir=tmp_path,
        cooldown_path=tmp_path / "alert_cooldowns.json",
        watchlist_path=tmp_path / "watchlist.json",
        language_mode="auto",
        language_path=tmp_path / "language.json",
    )

    async def _check_lang_for() -> tuple[str, str, str, str]:
        cli_bot = SchwabRadarBot(config=cli_cfg)
        auto_bot = SchwabRadarBot(config=auto_cfg)
        try:
            assert cli_bot.language_store is None
            res_cli_vi = cli_bot._lang_for(
                cast(discord.Interaction, _FakeInteraction(discord.Locale.vietnamese))
            )
            res_auto_vi = auto_bot._lang_for(
                cast(discord.Interaction, _FakeInteraction(discord.Locale.vietnamese))
            )
            res_auto_en = auto_bot._lang_for(
                cast(discord.Interaction, _FakeInteraction(discord.Locale.american_english))
            )
            assert auto_bot.language_store is not None
            auto_bot.language_store.set_mode("vi", updated_by="discord:1")
            res_fixed_vi = auto_bot._lang_for(
                cast(discord.Interaction, _FakeInteraction(discord.Locale.american_english))
            )
            return res_cli_vi, res_auto_vi, res_auto_en, res_fixed_vi
        finally:
            await cli_bot.close()
            await auto_bot.close()

    assert asyncio.run(_check_lang_for()) == ("en", "vi", "en", "vi")

    # Localized error messages in QuantRadarService (offline, no network calls)
    q_svc = QuantRadarService(config=auto_cfg)
    with pytest.raises(ValueError, match="Invalid ticker symbol"):
        q_svc.render_symbol_chart("   ", lang="en")
    with pytest.raises(ValueError, match="Mã cổ phiếu không hợp lệ"):
        q_svc.render_symbol_chart("   ", lang="vi")

    err_en = q_svc._missing_cache_error("SPY", "1h", {"SPY": "timeout"}, lang="en")
    err_vi = q_svc._missing_cache_error("SPY", "1h", {"SPY": "timeout"}, lang="vi")
    assert "Cached data not found" in str(err_en)
    assert "auto-fetch error: timeout" in str(err_en)
    assert "Không tìm thấy dữ liệu cache" in str(err_vi)
    assert "lỗi tự tải: timeout" in str(err_vi)

    cli_state = LanguageStore(state_path=tmp_path / "unused.json", base_mode="en").get_state()
    cli_embed = bot_embeds.build_language_embed(
        cli_state,
        effective_bot_lang="en",
        effective_scanner_lang="en",
        cli_override=True,
        lang="en",
    )
    assert "CLI `--lang` override" in (cli_embed.description or "")
    assert "CLI `--lang` override" in (cli_embed.fields[3].value or "")


def test_language_command_resync_and_http_error_feedback(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg = BotConfig(
        bot_token="tok",
        allowed_user_ids=frozenset({1}),
        guild_id=999,
        data_dir=tmp_path,
        log_dir=tmp_path,
        cooldown_path=tmp_path / "alert_cooldowns.json",
        watchlist_path=tmp_path / "watchlist.json",
        language_mode="auto",
        language_path=tmp_path / "language.json",
    )

    class _FakeResponse:
        async def defer(self, **kwargs: object) -> None:
            pass

    class _FakeFollowup:
        def __init__(self) -> None:
            self.embeds: list[discord.Embed] = []

        async def send(self, *, embed: discord.Embed, **kwargs: object) -> None:
            self.embeds.append(embed)

    class _FakeUser:
        id = 1

    class _FakeCmdInteraction:
        def __init__(self) -> None:
            self.user = _FakeUser()
            self.channel_id = None
            self.locale = discord.Locale.american_english
            self.response = _FakeResponse()
            self.followup = _FakeFollowup()

    class _FakeHTTPResp:
        status = 429
        reason = "Too Many Requests"

    async def _run() -> None:
        bot = SchwabRadarBot(config=cfg)
        try:
            lang_cmd = bot.tree.get_command("language")
            assert isinstance(lang_cmd, app_commands.Command)
            sync_calls: list[str] = []
            fail_next = False

            async def _fake_sync() -> int:
                sync_calls.append(bot._effective_language_mode())
                if fail_next:
                    raise discord.HTTPException(
                        cast(Any, _FakeHTTPResp()), "rate limited"
                    )
                return 10

            monkeypatch.setattr(bot, "_sync_commands", _fake_sync)

            # 1) auto -> vi triggers sync and reports guild sync note
            ix1 = _FakeCmdInteraction()
            await cast(Any, lang_cmd.callback)(ix1, mode="vi")
            assert sync_calls == ["vi"]
            assert any("Ctrl+R" in (f.value or "") for f in ix1.followup.embeds[0].fields)

            # 2) vi -> vi skips redundant sync
            ix2 = _FakeCmdInteraction()
            await cast(Any, lang_cmd.callback)(ix2, mode="vi")
            assert sync_calls == ["vi"]
            assert not any("Ctrl+R" in (f.value or "") for f in ix2.followup.embeds[0].fields)

            # 3) vi -> en with HTTPException saves mode and reports sync failure
            fail_next = True
            ix3 = _FakeCmdInteraction()
            await cast(Any, lang_cmd.callback)(ix3, mode="en")
            assert sync_calls == ["vi", "en"]
            assert bot._effective_language_mode() == "en"
            assert any(
                "re-syncing command descriptions failed" in (f.value or "")
                for f in ix3.followup.embeds[0].fields
            )

            # Verify /schedule command descriptions translate cleanly to EN/VI.
            translator = RadarCommandTranslator(mode_provider=lambda: "vi")
            ctx = cast(Any, None)
            translated = await translator.translate(
                app_commands.locale_str("desc", key="bot.cmd.schedule.desc"),
                discord.Locale.american_english,
                ctx,
            )
            assert translated is not None and "auto-tune" in translated.lower()
            assert len(translated) <= 100
        finally:
            await bot.close()

    asyncio.run(_run())
