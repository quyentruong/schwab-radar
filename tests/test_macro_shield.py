"""Tests for Layer 2c MacroShieldStore and Layer 2d MarketStressMonitor."""

from __future__ import annotations

from datetime import date, datetime, timedelta, timezone
from pathlib import Path

from radar.data import (
    BUILTIN_MACRO_EVENTS,
    MacroShieldStore,
    MarketStressConfig,
    MarketStressMonitor,
    NewsRiskAssessment,
    score_headline,
    select_highest_risk_news,
)
from radar.bot.config import BotConfig
from radar.bot.embeds import build_macro_event_embed, build_macro_shield_embed, build_macro_status_embed
from radar.bot.services import QuantRadarService
from radar.scanner import HeartbeatReport, build_heartbeat_embed


def test_builtin_macro_calendar_uses_weekdays_only() -> None:
    assert len(BUILTIN_MACRO_EVENTS) > 50
    for ev in BUILTIN_MACRO_EVENTS:
        assert ev.event_date.weekday() < 5, f"{ev} falls on a weekend"
        assert ev.category in {"FOMC", "CPI", "NFP", "PCE"}
        assert ev.impact == "HIGH"


def test_macro_shield_detects_active_and_upcoming_events(tmp_path: Path) -> None:
    store = MacroShieldStore(state_path=tmp_path / "macro_shield.json")

    # 2026-12-09 is a built-in FOMC Rate Decision date.
    fomc_day = datetime(2026, 12, 9, 15, 0, tzinfo=timezone.utc)
    status = store.evaluate(fomc_day, lookahead_days=1)
    assert status.is_blocked is True
    assert any(ev.category == "FOMC" for ev in status.active_events)
    assert status.reason is not None and "FOMC" in status.reason
    # 2026-12-10 is CPI day -> should show up in lookahead_days=1!
    assert any(ev.category == "CPI" for ev in status.upcoming_events)

    # Day before FOMC (2026-12-08): not blocked yet, but reminds upcoming.
    eve = datetime(2026, 12, 8, 15, 0, tzinfo=timezone.utc)
    eve_status = store.evaluate(eve, lookahead_days=1)
    assert eve_status.is_blocked is False
    assert any(ev.category == "FOMC" for ev in eve_status.upcoming_events)


def test_manual_shield_expiry_and_hot_reload(tmp_path: Path) -> None:
    path = tmp_path / "macro_shield.json"
    writer = MacroShieldStore(state_path=path, include_builtin=False)
    reader = MacroShieldStore(state_path=path, include_builtin=False)

    t0 = datetime(2026, 12, 15, 14, 0, tzinfo=timezone.utc)
    state = writer.set_manual_shield(hours=6.0, reason="Fed rumor", now_utc=t0)
    assert state.active is True
    assert state.expires_at_utc == t0 + timedelta(hours=6)

    # Separate instance hot-reloads without restarting.
    st_active = reader.evaluate(t0 + timedelta(hours=1))
    assert st_active.is_blocked is True
    assert st_active.manual_shield.reason == "Fed rumor"

    # Auto-expires after 6 hours.
    st_expired = reader.evaluate(t0 + timedelta(hours=6, seconds=1))
    assert st_expired.is_blocked is False
    assert st_expired.manual_shield.active is False

    # Indefinite manual shield until cleared.
    writer.set_manual_shield(hours=None, reason="tariff risk", now_utc=t0)
    assert reader.evaluate(t0 + timedelta(days=5)).is_blocked is True
    writer.clear_manual_shield()
    assert reader.evaluate(t0 + timedelta(days=5)).is_blocked is False


def test_custom_macro_events_add_and_remove(tmp_path: Path) -> None:
    store = MacroShieldStore(
        state_path=tmp_path / "macro_shield.json", include_builtin=False
    )
    target = date(2026, 12, 22)
    ev = store.add_custom_event(target, "Tariff deadline", impact="HIGH", time_et="16:00")
    assert ev.source == "custom"

    status = store.evaluate(datetime(2026, 12, 22, 16, 0, tzinfo=timezone.utc))
    assert status.is_blocked is True
    assert status.active_events[0].name == "Tariff deadline"

    removed = store.remove_custom_event(target)
    assert removed == 1
    assert (
        store.evaluate(datetime(2026, 12, 22, 16, 0, tzinfo=timezone.utc)).is_blocked
        is False
    )


def test_market_stress_vix_and_hawkish_bond_stock_shock(tmp_path: Path) -> None:
    clock_val = [1000.0]
    fetch_count = [0]
    vix_payload: list[tuple[float | None, float | None]] = [(16.0, 14.5)]

    def fake_vix() -> tuple[float | None, float | None]:
        fetch_count[0] += 1
        return vix_payload[0]

    # Default VIX jump threshold is 10%.
    assert MarketStressConfig().vix_daily_jump_pct == 10.0

    monitor = MarketStressMonitor(
        config=MarketStressConfig(
            vix_high_threshold=25.0,
            vix_daily_jump_pct=10.0,
            spy_drop_pct=1.2,
            tlt_drop_pct=1.0,
            cache_ttl_seconds=300.0,
        ),
        cache_path=tmp_path / "market_stress.json",
        vix_fetcher=fake_vix,
        clock=lambda: clock_val[0],
    )

    # VIX jump >= 10% triggers stress even when VIX < 25.
    snap = monitor.evaluate(spy_change_pct=-0.5, tlt_change_pct=-0.2)
    assert snap.is_stressed is True
    assert any("vix_spike" in r for r in snap.trigger_reasons)
    assert fetch_count[0] == 1

    # Screenshot regression case: VIX=18.8 (+11.6%) triggers vix_spike with default threshold.
    clock_val[0] += 301.0
    vix_payload[0] = (18.8, 11.6)
    snap_11_6 = monitor.evaluate(spy_change_pct=None, tlt_change_pct=None)
    assert snap_11_6.is_stressed is True
    assert any("vix_spike" in r for r in snap_11_6.trigger_reasons)
    assert fetch_count[0] == 2

    # Within TTL uses cache (no extra network call).
    snap_cached = monitor.evaluate(spy_change_pct=-0.5, tlt_change_pct=-0.2)
    assert snap_cached.source == "cache"
    assert fetch_count[0] == 2

    # After TTL: calm VIX, only SPY drops -> NOT stressed.
    clock_val[0] += 301.0
    vix_payload[0] = (15.0, 1.0)
    snap_calm = monitor.evaluate(spy_change_pct=-1.5, tlt_change_pct=0.4)
    assert snap_calm.is_stressed is False

    # Same calm VIX, BOTH SPY and TLT drop -> hawkish bond-stock shock!
    snap_hawkish = monitor.evaluate(spy_change_pct=-1.5, tlt_change_pct=-1.2)
    assert snap_hawkish.is_stressed is True
    assert any("hawkish_bond_stock_shock" in r for r in snap_hawkish.trigger_reasons)


def test_market_stress_fail_open_on_vix_error(tmp_path: Path) -> None:
    def boom() -> tuple[float | None, float | None]:
        raise RuntimeError("network down")

    monitor = MarketStressMonitor(
        cache_path=tmp_path / "stress.json",
        vix_fetcher=boom,
    )
    snap = monitor.evaluate(spy_change_pct=-0.2, tlt_change_pct=-0.1)
    assert snap.is_stressed is False
    assert snap.source == "unavailable"


def test_fed_rumor_compound_scoring_and_selector() -> None:
    sc1, kws1 = score_headline("Fed signals possible rate hike later this year")
    assert sc1 >= 3
    assert "rate hike" in kws1
    assert "macro_rumor" in kws1

    sc2, kws2 = score_headline("White House reportedly mulls new tariffs on imports")
    assert sc2 >= 3
    assert "macro_rumor" in kws2

    # Non-macro product rumor should NOT trigger macro_rumor bonus.
    sc_benign, kws_benign = score_headline("Rumors suggest new smartphone color option")
    assert sc_benign == 0
    assert "macro_rumor" not in kws_benign

    # select_highest_risk_news must ignore score=0 XLK and pick high-risk SPY!
    xlk_clean = NewsRiskAssessment(
        symbol="XLK", is_high_risk=False, is_critical=False, score=0
    )
    spy_bad = NewsRiskAssessment(
        symbol="SPY",
        is_high_risk=True,
        is_critical=False,
        score=6,
        top_headline="Fed warns of higher for longer rates",
    )
    picked = select_highest_risk_news(xlk_clean, spy_bad)
    assert picked is not None
    assert picked.symbol == "SPY"


def test_heartbeat_embed_and_bot_macro_embeds(tmp_path: Path) -> None:
    store = MacroShieldStore(state_path=tmp_path / "macro_shield.json")
    fomc_day = datetime(2026, 12, 9, 14, 25, tzinfo=timezone.utc)
    ms = store.evaluate(fomc_day, lookahead_days=1)

    report = HeartbeatReport(
        checked_at_utc=fomc_day,
        healthy=True,
        token_status="Valid",
        spy_price=590.0,
        api_latency_ms=42.0,
        market_open_today=True,
        provider="alpaca",
        macro_status=ms,
    )
    hb_embed = build_heartbeat_embed(report, ["NVDA"], "1h", -1.5, lang="vi")
    assert any("FOMC" in (f.get("value") or "") for f in hb_embed["fields"])
    assert hb_embed["color"] == 0xF39C12  # warning amber on sensitive macro day

    bot_cfg = BotConfig(
        bot_token="tok",
        allowed_user_ids=frozenset({1}),
        data_dir=tmp_path,
        macro_shield_path=tmp_path / "macro_shield.json",
        market_stress_cache_path=tmp_path / "market_stress.json",
    )
    service = QuantRadarService(
        bot_cfg,
        macro_shield_store=store,
        market_stress_monitor=MarketStressMonitor(
            cache_path=tmp_path / "market_stress.json",
            vix_fetcher=lambda: (18.0, 2.0),
        ),
    )
    ov = service.get_macro_overview(days=7, now_utc=fomc_day, allow_network=False)
    status_emb = build_macro_status_embed(ov, lang="vi")
    assert status_emb.title is not None and "BẢO VỆ" in status_emb.title
    # allow_network=False -> VIX, SPY, TLT are all None -> must show No Data, NOT Normal.
    stress_field_vi = next(
        f.value or "" for f in status_emb.fields if "Stress" in (f.name or "")
    )
    assert "Không có dữ liệu" in stress_field_vi
    assert "Bình thường" not in stress_field_vi

    on_state = service.enable_manual_macro_shield(
        hours=12.0, reason="Fed rumor", now_utc=fomc_day
    )
    assert build_macro_shield_embed(on_state, lang="en").title is not None

    ev = service.add_custom_macro_event(date(2026, 12, 18), "Policy speech")
    assert build_macro_event_embed("add", event=ev, lang="en").title is not None


def test_macro_overview_reads_symbol_indexed_quotes_and_partial_states(
    tmp_path: Path,
) -> None:
    import pandas as pd

    from radar.data import MarketStressSnapshot
    from radar.bot.services import MacroOverviewSnapshot

    store = MacroShieldStore(state_path=tmp_path / "macro_shield.json")
    ref_utc = datetime(2026, 12, 31, 17, 0, tzinfo=timezone.utc)

    class _IndexedQuoteLoader:
        def update_symbol_history(
            self,
            symbol: str,
            timeframe: str = "1d",
            extended_hours: bool = False,
            force_full: bool = False,
        ) -> pd.DataFrame:
            return pd.DataFrame()

        def get_realtime_quotes(self, symbols: tuple[str, ...]) -> pd.DataFrame:
            # Mirrors _finalize_quotes_df(): 'symbol' is the DataFrame index, NOT a column.
            rows = []
            for sym in symbols:
                rows.append(
                    {
                        "last_price": 590.0 if sym == "SPY" else 90.0,
                        "net_percent_change": -0.45 if sym == "SPY" else 0.25,
                    }
                )
            return pd.DataFrame(rows, index=pd.Index(symbols, name="symbol"))

        def close(self) -> None:
            pass

    bot_cfg = BotConfig(
        bot_token="tok",
        allowed_user_ids=frozenset({1}),
        data_dir=tmp_path,
        macro_shield_path=tmp_path / "macro_shield.json",
        market_stress_cache_path=tmp_path / "market_stress.json",
    )
    service = QuantRadarService(
        bot_cfg,
        loader_factory=lambda _store: _IndexedQuoteLoader(),
        macro_shield_store=store,
        market_stress_monitor=MarketStressMonitor(
            cache_path=tmp_path / "market_stress.json",
            vix_fetcher=lambda: (18.8, 2.5),
        ),
    )
    ov_full = service.get_macro_overview(days=7, now_utc=ref_utc, allow_network=True)
    assert ov_full.stress is not None
    assert ov_full.stress.spy_change_pct == -0.45
    assert ov_full.stress.tlt_change_pct == 0.25
    emb_full_en = build_macro_status_embed(ov_full, lang="en")
    stress_full_en = next(
        f.value or "" for f in emb_full_en.fields if "Stress" in (f.name or "")
    )
    assert "Normal" in stress_full_en
    assert "-0.45%" in stress_full_en
    assert "+0.25%" in stress_full_en

    # Partial state: VIX present, SPY & TLT missing -> must show Partial, NOT Normal.
    ov_partial = MacroOverviewSnapshot(
        status=ov_full.status,
        events=(),
        days=7,
        stress=MarketStressSnapshot(
            is_stressed=False,
            trigger_reasons=(),
            vix_level=18.8,
            vix_change_pct=5.2,
            spy_change_pct=None,
            tlt_change_pct=None,
            source="yahoo_vix",
            checked_at_utc=ref_utc,
        ),
        macro_news=(),
        generated_at_utc=ref_utc,
    )
    emb_partial_vi = build_macro_status_embed(ov_partial, lang="vi")
    stress_partial_vi = next(
        f.value or "" for f in emb_partial_vi.fields if "Stress" in (f.name or "")
    )
    assert "Thiếu dữ liệu" in stress_partial_vi
    assert "SPY, TLT" in stress_partial_vi
    assert "Bình thường" not in stress_partial_vi

    emb_partial_en = build_macro_status_embed(ov_partial, lang="en")
    stress_partial_en = next(
        f.value or "" for f in emb_partial_en.fields if "Stress" in (f.name or "")
    )
    assert "Partial" in stress_partial_en
    assert "SPY, TLT" in stress_partial_en
    assert "Normal" not in stress_partial_en


def test_scanner_blocks_buy_and_disables_bull_ride_on_macro_and_stress(
    tmp_path: Path,
) -> None:
    import numpy as np
    import pandas as pd

    from radar.quant import CrashGuardConfig
    from radar.scanner import DiscordNotifier, RegimeSnapshot, ScannerConfig, SignalScanner
    from radar.telemetry import (
        DECISION_BLOCKED_MACRO_SHIELD,
        DECISION_BLOCKED_MARKET_STRESS,
    )

    # Build a synthetic steady uptrend followed by a mild pullback so Kalman Z <= -1.5
    # without triggering Layer 1 ATR shock exit.
    idx = pd.date_range("2026-11-01", periods=60, freq="1h", tz="UTC")
    closes = np.linspace(100.0, 120.0, 60)
    closes[-1] = 117.5
    dip_df = pd.DataFrame(
        {
            "open": closes,
            "high": closes + 0.8,
            "low": closes - 0.8,
            "close": closes,
            "volume": np.full(60, 1_000_000.0),
        },
        index=idx,
    )
    regime_snap = RegimeSnapshot(
        symbol="SPY",
        bar_timestamp=idx[-1],
        regime=0,
        label="Calm Growth",
        prob_calm=0.92,
        prob_noisy=0.06,
        prob_crash=0.02,
    )

    macro_store = MacroShieldStore(
        state_path=tmp_path / "macro_shield.json", include_builtin=False
    )
    macro_status = macro_store.evaluate(
        datetime(2026, 12, 9, 15, 0, tzinfo=timezone.utc)
    )
    # Turn on manual shield
    macro_store.set_manual_shield(
        hours=12.0,
        reason="Fed rate hike rumor",
        now_utc=datetime(2026, 12, 9, 15, 0, tzinfo=timezone.utc),
    )
    active_macro = macro_store.evaluate(
        datetime(2026, 12, 9, 15, 0, tzinfo=timezone.utc)
    )

    cfg = ScannerConfig(
        watchlist=("NVDA",),
        timeframe="1h",
        data_dir=tmp_path,
        cooldown_state_path=tmp_path / "cooldowns.json",
        macro_shield_state_path=tmp_path / "macro_shield.json",
        market_stress_cache_path=tmp_path / "stress.json",
        crash_guard=CrashGuardConfig(enabled=False),
        alert_on_crash_exit=False,
        dry_run=True,
    )
    scanner = SignalScanner(
        config=cfg,
        loader=object(),
        notifier=DiscordNotifier(webhook_url="", dry_run=True),
        macro_shield_store=macro_store,
    )

    # 1) Macro Shield active -> BUY blocked with DECISION_BLOCKED_MACRO_SHIELD
    det_macro = scanner._evaluate_symbol_detail(
        symbol="NVDA",
        symbol_df=dip_df,
        regime=regime_snap,
        live_price=117.5,
        daily_change_pct=-1.0,
        ref_utc=idx[-1].to_pydatetime() + timedelta(hours=2),
        macro_status=active_macro,
    )
    assert det_macro.decision == DECISION_BLOCKED_MACRO_SHIELD
    assert det_macro.signal_event is None
    assert det_macro.macro_event is not None and "Fed rate hike rumor" in det_macro.macro_event

    # 2) Macro Shield clear, Market Stress active -> BUY blocked with DECISION_BLOCKED_MARKET_STRESS
    stress_monitor = MarketStressMonitor(
        cache_path=tmp_path / "stress.json",
        vix_fetcher=lambda: (27.5, 18.0),
    )
    stress_snap = stress_monitor.evaluate(spy_change_pct=-1.6, tlt_change_pct=-1.4)
    det_stress = scanner._evaluate_symbol_detail(
        symbol="NVDA",
        symbol_df=dip_df,
        regime=regime_snap,
        live_price=117.5,
        daily_change_pct=-1.0,
        ref_utc=idx[-1].to_pydatetime() + timedelta(hours=2),
        macro_status=macro_status,
        market_stress=stress_snap,
    )
    assert det_stress.decision == DECISION_BLOCKED_MARKET_STRESS
    assert det_stress.signal_event is None

    # 3) Owned position in strong uptrend with Z >= base exit_zscore:
    #    Macro Shield must disable Bull Profit-Ride so EXIT fires at base exit_zscore.
    ride_closes = np.linspace(100.0, 115.0, 60)
    ride_closes[-1] = 117.2
    ride_df = pd.DataFrame(
        {
            "open": ride_closes,
            "high": ride_closes + 0.5,
            "low": ride_closes - 0.5,
            "close": ride_closes,
            "volume": np.full(60, 1_000_000.0),
        },
        index=idx,
    )
    det_owned = scanner._evaluate_symbol_detail(
        symbol="NVDA",
        symbol_df=ride_df,
        regime=regime_snap,
        live_price=117.2,
        daily_change_pct=0.5,
        ref_utc=idx[-1].to_pydatetime() + timedelta(hours=2),
        is_manual_holding=True,
        position_entry_price=105.0,
        macro_status=active_macro,
    )
    assert det_owned.bull_exit_active is False
    assert det_owned.signal_event is not None
    assert det_owned.signal_event.signal_type == "EXIT"


def test_fetch_yahoo_vix_quote_prefers_meta_previous_close(monkeypatch: object) -> None:
    import json

    import pytest
    import requests

    from radar.data import fetch_yahoo_vix_quote

    assert isinstance(monkeypatch, pytest.MonkeyPatch)
    payload = {
        "chart": {
            "result": [
                {
                    "meta": {
                        "regularMarketPrice": 22.0,
                        # Authoritative prior session close (e.g. pre-market)
                        "previousClose": 20.0,
                        "chartPreviousClose": 15.0,
                    },
                    "indicators": {
                        "quote": [
                            {
                                # Closed daily bars before market open -> [-2] is 2 days ago
                                "close": [16.0, 20.0],
                            }
                        ]
                    },
                }
            ]
        }
    }

    def _fake_get(*_args: object, **_kwargs: object) -> requests.Response:
        resp = requests.Response()
        resp.status_code = 200
        resp._content = json.dumps(payload).encode("utf-8")
        return resp

    ok_session = requests.Session()
    monkeypatch.setattr(ok_session, "get", _fake_get)
    lvl, chg = fetch_yahoo_vix_quote(session=ok_session)
    assert lvl == 22.0
    assert chg is not None
    assert abs(chg - 10.0) < 1e-6  # (22 - 20) / 20 = +10%, NOT (22 - 16) / 16 = +37.5%

    # Confirm network error fails open cleanly.
    def _boom_get(*_args: object, **_kwargs: object) -> requests.Response:
        raise requests.ConnectionError("offline")

    err_session = requests.Session()
    monkeypatch.setattr(err_session, "get", _boom_get)
    assert fetch_yahoo_vix_quote(session=err_session) == (None, None)


def test_custom_event_rejects_invalid_time_et(tmp_path: Path) -> None:
    import pytest

    store = MacroShieldStore(
        state_path=tmp_path / "macro_shield.json", include_builtin=False
    )
    with pytest.raises(ValueError, match="time_et"):
        store.add_custom_event(date(2026, 12, 20), "Bad time", time_et="25:00")
    with pytest.raises(ValueError, match="time_et"):
        store.add_custom_event(date(2026, 12, 20), "Free text", time_et="2pm ET")


def test_radar_embed_shows_macro_and_stress_badges(tmp_path: Path) -> None:
    import pandas as pd

    from radar.bot.embeds import build_radar_embed
    from radar.bot.services import RadarSnapshot, RadarSymbolRow
    from radar.data import select_macro_news_for_symbol
    from radar.scanner import RegimeSnapshot

    # Verify DRY helper excludes target symbol itself and selects highest risk.
    news_map = {
        "NVDA": NewsRiskAssessment(symbol="NVDA", is_high_risk=True, is_critical=False, score=9),
        "XLK": NewsRiskAssessment(symbol="XLK", is_high_risk=False, is_critical=False, score=0),
        "SPY": NewsRiskAssessment(symbol="SPY", is_high_risk=True, is_critical=False, score=5),
        "TLT": NewsRiskAssessment(symbol="TLT", is_high_risk=True, is_critical=True, score=7),
    }
    picked = select_macro_news_for_symbol(
        news_map, symbol="NVDA", regime_symbol="XLK", default_regime_symbol="SPY"
    )
    assert picked is not None and picked.symbol == "TLT"

    macro_store = MacroShieldStore(state_path=tmp_path / "macro_shield.json")
    fomc_day = datetime(2026, 12, 9, 15, 0, tzinfo=timezone.utc)
    ms = macro_store.evaluate(fomc_day, lookahead_days=1)
    stress = MarketStressMonitor(
        cache_path=tmp_path / "stress.json",
        vix_fetcher=lambda: (28.0, 15.0),
    ).evaluate(now_utc=fomc_day, spy_change_pct=-1.5, tlt_change_pct=-1.1)

    bar_ts = pd.Timestamp("2026-12-09T14:00:00Z")
    reg = RegimeSnapshot(
        symbol="SPY",
        bar_timestamp=bar_ts,
        regime=0,
        label="Calm Growth",
        prob_calm=0.90,
        prob_noisy=0.08,
        prob_crash=0.02,
    )
    snap = RadarSnapshot(
        timeframe="1h",
        generated_at_utc=fomc_day,
        regime=reg,
        rows=(
            RadarSymbolRow(
                symbol="NVDA",
                status="OK",
                close_price=120.0,
                kalman_trend=125.0,
                kalman_zscore=-1.8,
                deviation_pct=-4.0,
                bar_timestamp=bar_ts,
                regime_symbol="SPY",
                regime=0,
                regime_allows_long=True,
                gate_status="BLOCKED_MACRO",
                gate_reason="macro_event:FOMC",
                gate_detail="macro_event:FOMC",
            ),
            RadarSymbolRow(
                symbol="AAPL",
                status="OK",
                close_price=210.0,
                kalman_trend=216.0,
                kalman_zscore=-1.7,
                deviation_pct=-2.8,
                bar_timestamp=bar_ts,
                regime_symbol="SPY",
                regime=0,
                regime_allows_long=True,
                gate_status="BLOCKED_STRESS",
                gate_reason="market_stress",
                gate_detail="vix_high",
            ),
        ),
        entry_zscore=-1.5,
        exit_zscore=1.0,
        macro_status=ms,
        market_stress=stress,
    )
    embed = build_radar_embed(snap, lang="vi")
    joined_fields = "\n".join(f"{f.name}: {f.value}" for f in embed.fields)
    assert "MACRO" in joined_fields
    assert "STRESS" in joined_fields
    assert "FOMC" in joined_fields
    assert "vix_high" in joined_fields


def test_run_scan_cycle_market_stress_alert_and_cooldown(tmp_path: Path) -> None:
    import numpy as np
    import pandas as pd

    from radar.scanner import AlertCooldownManager, DiscordNotifier, ScannerConfig, SignalScanner

    idx = pd.date_range("2026-10-01", periods=320, freq="1h", tz="UTC")
    rng = np.random.default_rng(7)
    rets = rng.normal(0.0005, 0.005, size=len(idx))
    closes = 500.0 * np.exp(np.cumsum(rets))
    spy_df = pd.DataFrame(
        {
            "open": closes,
            "high": closes * 1.002,
            "low": closes * 0.998,
            "close": closes,
            "volume": np.full(len(idx), 2_000_000.0),
        },
        index=idx,
    )
    frames = {"SPY": spy_df, "NVDA": spy_df.copy()}

    class _FakeLoader:
        def update_watchlist_history(
            self,
            symbols: tuple[str, ...],
            timeframes: tuple[str, ...],
            extended_hours: bool = False,
        ) -> dict[str, dict[str, pd.DataFrame]]:
            return {s: {timeframes[0]: frames[s]} for s in symbols if s in frames}

        def get_realtime_quotes(self, symbols: tuple[str, ...]) -> pd.DataFrame:
            return pd.DataFrame(
                {
                    "last_price": [500.0 for _ in symbols],
                    "net_percent_change": [-1.5 if s in {"SPY", "TLT"} else 0.0 for s in symbols],
                },
                index=pd.Index(symbols, name="symbol"),
            )

    sent_embeds: list[dict[str, object]] = []

    class _CaptureNotifier(DiscordNotifier):
        def send_embed(self, embed: dict[str, object]) -> bool:
            sent_embeds.append(embed)
            return True

    stress_mon = MarketStressMonitor(
        cache_path=tmp_path / "stress.json",
        vix_fetcher=lambda: (29.0, 20.0),
    )
    cd_path = tmp_path / "cooldowns.json"
    cd_mgr = AlertCooldownManager(cooldown_hours=4.0, state_path=cd_path)
    ref_utc = idx[-1].to_pydatetime() + timedelta(hours=2)

    # 1) dry_run=True -> alert dispatched to notifier stub, NO cooldown recorded.
    dry_cfg = ScannerConfig(
        watchlist=("NVDA",),
        regime_mode="fixed",
        timeframe="1h",
        data_dir=tmp_path,
        cooldown_state_path=cd_path,
        market_stress_cache_path=tmp_path / "stress.json",
        dry_run=True,
    )
    dry_scanner = SignalScanner(
        config=dry_cfg,
        loader=_FakeLoader(),
        notifier=_CaptureNotifier(webhook_url="", dry_run=False),
        cooldown_manager=cd_mgr,
        market_stress_monitor=stress_mon,
    )
    dry_scanner.run_scan_cycle(now_utc=ref_utc)
    assert len(sent_embeds) == 1
    assert cd_mgr.can_alert("MACRO", "MARKET_STRESS", now_utc=ref_utc) is True

    # 2) dry_run=False -> alert sent AND cooldown recorded so repeat cycle is suppressed.
    live_cfg = ScannerConfig(
        watchlist=("NVDA",),
        regime_mode="fixed",
        timeframe="1h",
        data_dir=tmp_path,
        cooldown_state_path=cd_path,
        market_stress_cache_path=tmp_path / "stress.json",
        dry_run=False,
    )
    live_scanner = SignalScanner(
        config=live_cfg,
        loader=_FakeLoader(),
        notifier=_CaptureNotifier(webhook_url="", dry_run=False),
        cooldown_manager=cd_mgr,
        market_stress_monitor=stress_mon,
    )
    live_scanner.run_scan_cycle(now_utc=ref_utc)
    assert len(sent_embeds) == 2
    assert cd_mgr.can_alert("MACRO", "MARKET_STRESS", now_utc=ref_utc) is False

    live_scanner.run_scan_cycle(now_utc=ref_utc + timedelta(minutes=30))
    assert len(sent_embeds) == 2  # suppressed by cooldown


