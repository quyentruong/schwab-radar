"""Unit tests for signal_scanner.py and 15m timeframe support in data_loader.py."""

from __future__ import annotations

import json
import logging
from datetime import datetime, time, timedelta, timezone
from pathlib import Path
from unittest.mock import MagicMock

import numpy as np
import pandas as pd
import pytest

import radar.data as dl
import radar.quant as rq
import radar.scanner as ss
import radar.scanner.notifier as ss_notifier


def _make_response(
    status_code: int = 200,
    json_data: object = None,
    text: str = "",
) -> MagicMock:
    resp = MagicMock()
    resp.status_code = status_code
    resp.text = text
    resp.headers = {}
    if json_data is not None:
        resp.json.return_value = json_data
    else:
        resp.json.side_effect = ValueError("No JSON")
    return resp


def _make_intraday_ohlcv(
    closes: np.ndarray,
    start_et: str = "2026-01-05 09:30",
    freq: str = "1h",
) -> pd.DataFrame:
    """Create a UTC-indexed OHLCV DataFrame from synthetic close prices."""
    idx_et = pd.date_range(start=start_et, periods=len(closes), freq=freq, tz=dl.TIMEZONE_ET)
    idx_utc = idx_et.tz_convert("UTC")
    idx_utc.name = "timestamp"
    return pd.DataFrame(
        {
            "open": closes * 0.999,
            "high": closes * 1.003,
            "low": closes * 0.997,
            "close": closes,
            "volume": np.full(len(closes), 500_000.0),
        },
        index=idx_utc,
    )


def _make_regime_and_dip_bars(
    crash_tail: bool = False,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Generate SPY bars with 3 clear regimes (ending calm or crash) and target bars ending in a dip."""
    rng = np.random.default_rng(99)
    calm_1 = rng.normal(0.0008, 0.0030, size=100)
    noisy_1 = rng.normal(0.0000, 0.0120, size=70)
    crash_1 = rng.normal(-0.0040, 0.0320, size=60)
    if crash_tail:
        tail = rng.normal(-0.0060, 0.0360, size=40)
    else:
        tail = rng.normal(0.0008, 0.0030, size=60)

    spy_rets = np.concatenate([calm_1, noisy_1, crash_1, tail])
    n_bars = len(spy_rets)
    spy_closes = 500.0 * np.exp(np.cumsum(spy_rets))

    # Target moves smoothly then drops abruptly on the final closed bar (Z <= -1.5).
    target_closes = 100.0 * np.exp(np.cumsum(rng.normal(0.0005, 0.003, size=n_bars)))
    target_closes[-1] = target_closes[-2] * 0.93

    # Build valid US RTH 1h bar timestamps ending on 2026-01-15 14:30 ET (closes 15:30 ET).
    rth_hours = [
        time(9, 30),
        time(10, 30),
        time(11, 30),
        time(12, 30),
        time(13, 30),
        time(14, 30),
        time(15, 30),
    ]
    stamps_et: list[datetime] = []
    day = datetime(2025, 11, 1, tzinfo=dl.TIMEZONE_ET)
    while len(stamps_et) < n_bars:
        if day.weekday() < 5:
            for t in rth_hours:
                stamps_et.append(datetime.combine(day.date(), t, tzinfo=dl.TIMEZONE_ET))
                if len(stamps_et) >= n_bars:
                    break
        day += timedelta(days=1)

    idx_utc = pd.DatetimeIndex(stamps_et).tz_convert("UTC")
    idx_utc.name = "timestamp"

    spy_df = pd.DataFrame(
        {
            "open": spy_closes,
            "high": spy_closes * 1.002,
            "low": spy_closes * 0.998,
            "close": spy_closes,
            "volume": np.full(n_bars, 1_000_000.0),
        },
        index=idx_utc,
    )
    target_df = pd.DataFrame(
        {
            "open": target_closes,
            "high": target_closes * 1.002,
            "low": target_closes * 0.998,
            "close": target_closes,
            "volume": np.full(n_bars, 1_000_000.0),
        },
        index=idx_utc,
    )
    return spy_df, target_df


# ---------------------------------------------------------------------------
# 15m Data Loader Support Tests
# ---------------------------------------------------------------------------


def test_data_loader_supports_15m_rth_bars(tmp_path: Path) -> None:
    # 2026-01-05 is EST (UTC-5): 09:00 ET = 14:00 UTC (pre-market), 09:30 ET = 14:30 UTC (RTH)
    candles = [
        {
            "datetime": int(datetime(2026, 1, 5, 14, 0, tzinfo=timezone.utc).timestamp() * 1000),
            "open": 99.0,
            "high": 99.5,
            "low": 98.5,
            "close": 99.2,
            "volume": 50,
        },
        {
            "datetime": int(datetime(2026, 1, 5, 14, 30, tzinfo=timezone.utc).timestamp() * 1000),
            "open": 100.0,
            "high": 101.0,
            "low": 99.8,
            "close": 100.5,
            "volume": 500,
        },
        {
            "datetime": int(datetime(2026, 1, 5, 14, 45, tzinfo=timezone.utc).timestamp() * 1000),
            "open": 100.5,
            "high": 101.5,
            "low": 100.2,
            "close": 101.2,
            "volume": 700,
        },
    ]
    client = MagicMock()
    client.price_history.return_value = _make_response(200, {"candles": candles})
    store = dl.MarketDataStore(data_dir=tmp_path, file_format="parquet")
    loader = dl.SchwabDataLoader(client=client, store=store, request_delay=0.0)

    df = loader.fetch_historical_ohlcv(
        symbol="SPY",
        timeframe="15m",
        start_dt=datetime(2026, 1, 5, 13, 0, tzinfo=timezone.utc),
        end_dt=datetime(2026, 1, 5, 16, 0, tzinfo=timezone.utc),
        extended_hours=False,
    )

    assert len(df) == 2
    assert df.index[0] == pd.Timestamp("2026-01-05T14:30:00Z")
    _, kwargs = client.price_history.call_args
    assert kwargs["frequencyType"] == "minute"
    assert kwargs["frequency"] == 15

    saved = store.save("SPY", "15m", df)
    assert saved.name == "SPY_15m.parquet"
    loaded = store.load("SPY", "15m")
    assert loaded is not None
    assert len(loaded) == 2


# ---------------------------------------------------------------------------
# Schedule & Closed-Bar Filtering Tests
# ---------------------------------------------------------------------------


def test_candle_close_schedules_et() -> None:
    sched_15m = ss.get_candle_close_schedule_et("15m")
    assert sched_15m[0] == time(9, 45)
    assert sched_15m[-1] == time(16, 0)
    assert len(sched_15m) == 26

    sched_1h = ss.get_candle_close_schedule_et("1h")
    assert sched_1h == [
        time(10, 30),
        time(11, 30),
        time(12, 30),
        time(13, 30),
        time(14, 30),
        time(15, 30),
        time(16, 0),
    ]


def test_filter_closed_bars_drops_in_progress_bar() -> None:
    # 09:30 ET (closes 10:30 ET), 10:30 ET (closes 11:30 ET), 15:30 ET (closes 16:00 ET)
    idx_et = pd.DatetimeIndex(
        [
            datetime(2026, 1, 5, 9, 30, tzinfo=dl.TIMEZONE_ET),
            datetime(2026, 1, 5, 10, 30, tzinfo=dl.TIMEZONE_ET),
            datetime(2026, 1, 5, 15, 30, tzinfo=dl.TIMEZONE_ET),
        ]
    ).tz_convert("UTC")
    df = pd.DataFrame(
        {"open": [100.0, 101.0, 102.0], "high": [101.0, 102.0, 103.0], "low": [99.0, 100.0, 101.0], "close": [100.5, 101.5, 102.5], "volume": [100, 100, 100]},
        index=idx_et,
    )

    # At 10:30:10 ET, only the 09:30-10:30 bar has closed.
    at_1030_utc = datetime(2026, 1, 5, 10, 30, 10, tzinfo=dl.TIMEZONE_ET).astimezone(timezone.utc)
    closed = ss.filter_closed_bars(df, "1h", now_utc=at_1030_utc)
    assert len(closed) == 1
    assert closed.index[0] == idx_et[0]

    # At 16:00:05 ET, the 15:30-16:00 bar is also closed.
    at_1600_utc = datetime(2026, 1, 5, 16, 0, 5, tzinfo=dl.TIMEZONE_ET).astimezone(timezone.utc)
    closed_eod = ss.filter_closed_bars(df, "1h", now_utc=at_1600_utc)
    assert len(closed_eod) == 3


def test_next_scheduled_event_heartbeat_and_weekend_skip() -> None:
    # Monday 09:10 ET -> Heartbeat at 09:25 ET
    mon_early = datetime(2026, 1, 5, 9, 10, tzinfo=dl.TIMEZONE_ET)
    ev, dt = ss.next_scheduled_event(mon_early, timeframe="1h", heartbeat_sent_date=None)
    assert ev == "heartbeat"
    assert dt == datetime(2026, 1, 5, 9, 25, tzinfo=dl.TIMEZONE_ET)

    # Monday 09:26 ET (heartbeat not sent yet) -> runs heartbeat immediately
    mon_0926 = datetime(2026, 1, 5, 9, 26, tzinfo=dl.TIMEZONE_ET)
    ev, dt = ss.next_scheduled_event(mon_0926, timeframe="1h", heartbeat_sent_date=None)
    assert ev == "heartbeat"
    assert dt == mon_0926

    # Monday 09:26 ET (heartbeat already sent today) -> next scan at 10:30:10 ET
    ev, dt = ss.next_scheduled_event(
        mon_0926,
        timeframe="1h",
        heartbeat_sent_date=mon_0926.date(),
        settle_delay_seconds=10,
    )
    assert ev == "scan"
    assert dt == datetime(2026, 1, 5, 10, 30, 10, tzinfo=dl.TIMEZONE_ET)

    # Friday 16:05 ET -> skips Sat/Sun, schedules Monday 09:25 ET heartbeat
    fri_after = datetime(2026, 1, 9, 16, 5, tzinfo=dl.TIMEZONE_ET)
    ev, dt = ss.next_scheduled_event(
        fri_after,
        timeframe="15m",
        heartbeat_sent_date=fri_after.date(),
    )
    assert ev == "heartbeat"
    assert dt == datetime(2026, 1, 12, 9, 25, tzinfo=dl.TIMEZONE_ET)


# ---------------------------------------------------------------------------
# Anti-Spam Cooldown Tests
# ---------------------------------------------------------------------------


def test_cooldown_manager_4h_suppression_and_persistence(tmp_path: Path) -> None:
    state_file = tmp_path / "cooldowns.json"
    mgr = ss.AlertCooldownManager(cooldown_hours=4.0, state_path=state_file)
    t0 = datetime(2026, 1, 5, 15, 30, tzinfo=timezone.utc)

    assert mgr.can_alert("NVDA", "BUY", now_utc=t0) is True
    mgr.record_alert("NVDA", "BUY", now_utc=t0)

    # Same symbol within 4h is blocked; different symbol is allowed.
    assert mgr.can_alert("NVDA", "BUY", now_utc=t0 + timedelta(hours=3, minutes=59)) is False
    assert mgr.can_alert("QQQ", "BUY", now_utc=t0 + timedelta(minutes=15)) is True

    # Reload from disk to verify restart safety.
    reloaded = ss.AlertCooldownManager(cooldown_hours=4.0, state_path=state_file)
    assert reloaded.can_alert("NVDA", "BUY", now_utc=t0 + timedelta(hours=2)) is False
    assert reloaded.can_alert("NVDA", "BUY", now_utc=t0 + timedelta(hours=4)) is True


# ---------------------------------------------------------------------------
# Discord Notifier & Embed Tests
# ---------------------------------------------------------------------------


def test_discord_notifier_embed_fields_and_429_retry(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(ss_notifier.time, "sleep", lambda _sec: None)

    rate_resp = _make_response(429, {"retry_after": 0.1})
    ok_resp = _make_response(204, None, "")
    session = MagicMock()
    session.post.side_effect = [rate_resp, ok_resp]

    notifier = ss.DiscordNotifier(
        webhook_url="https://discord.com/api/webhooks/123/abc",
        max_retries=3,
        session=session,
    )

    regime = ss.RegimeSnapshot(
        symbol="SPY",
        bar_timestamp=pd.Timestamp("2026-01-05T15:30:00Z"),
        regime=0,
        label="State 0: Tang truong em dem (Calm)",
        prob_calm=0.86,
        prob_noisy=0.12,
        prob_crash=0.02,
    )
    event = ss.SignalEvent(
        symbol="NVDA",
        signal_type="BUY",
        timeframe="1h",
        bar_timestamp=pd.Timestamp("2026-01-05T15:30:00Z"),
        current_price=135.50,
        bar_close_price=135.25,
        daily_change_pct=-2.15,
        kalman_trend=140.00,
        kalman_zscore=-1.92,
        trend_deviation_pct=-3.21,
        entry_threshold=-1.5,
        regime=regime,
    )

    assert notifier.send_signal_alert(event, cooldown_hours=4.0) is True
    assert session.post.call_count == 2

    sent_payload = session.post.call_args.kwargs["json"]
    embed = sent_payload["embeds"][0]
    assert "NVDA" in embed["title"]
    field_text = " ".join(f["value"] for f in embed["fields"])
    assert "$135.50" in field_text
    assert "86.0%" in field_text
    assert "-1.92" in field_text
    assert "-3.21%" in field_text


# ---------------------------------------------------------------------------
# End-to-End SignalScanner & Heartbeat Tests
# ---------------------------------------------------------------------------


def test_scanner_triggers_buy_and_respects_4h_cooldown(tmp_path: Path) -> None:
    spy_df, nvda_df = _make_regime_and_dip_bars(crash_tail=False)
    # Scan right after the last bar (14:30 ET bar closes at 15:30 ET -> 20:30 UTC in Jan).
    last_bar_close_utc = ss.get_bar_close_time_utc(spy_df.index[-1], "1h") + timedelta(seconds=10)

    loader = MagicMock()
    loader.update_watchlist_history.return_value = {
        "SPY": {"1h": spy_df},
        "NVDA": {"1h": nvda_df},
    }
    quotes_df = pd.DataFrame(
        {"last_price": [505.0, 93.25], "net_percent_change": [0.4, -3.5]},
        index=pd.Index(["SPY", "NVDA"], name="symbol"),
    )
    loader.get_realtime_quotes.return_value = quotes_df

    session = MagicMock()
    session.post.return_value = _make_response(204)
    notifier = ss.DiscordNotifier(
        webhook_url="https://discord.com/api/webhooks/123/abc",
        session=session,
    )
    cfg = ss.ScannerConfig(
        watchlist=("NVDA",),
        timeframe="1h",
        data_dir=tmp_path,
        cooldown_hours=4.0,
        cooldown_state_path=tmp_path / "cooldowns.json",
        hmm_vol_window=15,
        hmm_min_train_bars=120,
        hmm_retrain_interval=15,
    )
    scanner = ss.SignalScanner(config=cfg, loader=loader, notifier=notifier)

    # Cycle 1: Triggers BUY alert for NVDA
    summary1 = scanner.run_scan_cycle(now_utc=last_bar_close_utc)
    assert summary1.regime is not None
    assert summary1.regime.allows_long is True
    assert len(summary1.triggered_signals) == 1
    assert summary1.triggered_signals[0].symbol == "NVDA"
    assert summary1.triggered_signals[0].current_price == 93.25
    assert session.post.call_count == 1

    # Cycle 2 (1 hour later): Same signal suppressed by 4h cooldown
    summary2 = scanner.run_scan_cycle(now_utc=last_bar_close_utc + timedelta(hours=1))
    assert len(summary2.triggered_signals) == 0
    assert summary2.suppressed_cooldown == ("NVDA",)
    assert session.post.call_count == 1


def test_scanner_blocks_buy_in_hmm_crash_regime(tmp_path: Path) -> None:
    spy_df, nvda_df = _make_regime_and_dip_bars(crash_tail=True)
    last_bar_close_utc = ss.get_bar_close_time_utc(spy_df.index[-1], "1h") + timedelta(seconds=10)

    loader = MagicMock()
    loader.update_watchlist_history.return_value = {
        "SPY": {"1h": spy_df},
        "NVDA": {"1h": nvda_df},
    }
    loader.get_realtime_quotes.return_value = pd.DataFrame(
        {"last_price": [450.0, 93.0], "net_percent_change": [-2.8, -5.0]},
        index=pd.Index(["SPY", "NVDA"], name="symbol"),
    )

    session = MagicMock()
    session.post.return_value = _make_response(204)
    notifier = ss.DiscordNotifier(
        webhook_url="https://discord.com/api/webhooks/123/abc",
        session=session,
    )
    cfg = ss.ScannerConfig(
        watchlist=("NVDA",),
        timeframe="1h",
        data_dir=tmp_path,
        cooldown_state_path=tmp_path / "cooldowns.json",
        hmm_vol_window=15,
        hmm_min_train_bars=120,
        hmm_retrain_interval=15,
        crash_guard=rq.CrashGuardConfig(enabled=False),
        alert_on_crash_exit=False,
    )
    scanner = ss.SignalScanner(config=cfg, loader=loader, notifier=notifier)

    summary = scanner.run_scan_cycle(now_utc=last_bar_close_utc)
    assert summary.regime is not None
    assert summary.regime.regime == 2
    assert summary.regime.allows_long is False
    assert len(summary.triggered_signals) == 0
    assert session.post.call_count == 0


def test_heartbeat_healthy_and_auth_expired(tmp_path: Path) -> None:
    session = MagicMock()
    session.post.return_value = _make_response(204)
    notifier = ss.DiscordNotifier(
        webhook_url="https://discord.com/api/webhooks/123/abc",
        session=session,
    )
    cfg = ss.ScannerConfig(
        watchlist=("SPY", "NVDA"),
        timeframe="1h",
        data_dir=tmp_path,
        cooldown_state_path=tmp_path / "cooldowns.json",
    )

    # Healthy heartbeat
    loader_ok = MagicMock()
    loader_ok.get_realtime_quotes.return_value = pd.DataFrame(
        {"last_price": [598.40], "close_price": [598.10]},
        index=pd.Index(["SPY"], name="symbol"),
    )
    loader_ok.get_equity_market_hours.return_value = True

    scanner_ok = ss.SignalScanner(config=cfg, loader=loader_ok, notifier=notifier)
    report_ok = scanner_ok.run_heartbeat(
        now_utc=datetime(2026, 1, 5, 14, 25, tzinfo=timezone.utc)
    )
    assert report_ok.healthy is True
    assert report_ok.spy_price == 598.40
    assert report_ok.market_open_today is True
    assert "Healthy" in session.post.call_args.kwargs["json"]["embeds"][0]["title"]

    # Expired Schwab token heartbeat
    loader_bad = MagicMock()
    loader_bad.get_realtime_quotes.side_effect = dl.AuthenticationError("Refresh token expired")
    scanner_bad = ss.SignalScanner(config=cfg, loader=loader_bad, notifier=notifier)
    report_bad = scanner_bad.run_heartbeat(
        now_utc=datetime(2026, 1, 5, 14, 25, tzinfo=timezone.utc)
    )
    assert report_bad.healthy is False
    embed_bad = session.post.call_args.kwargs["json"]["embeds"][0]
    assert "ACTION REQUIRED" in embed_bad["title"]
    assert "Refresh token expired" in json.dumps(embed_bad)


def test_discord_notifier_redacts_webhook_url_and_closes_owned_session(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    import requests

    monkeypatch.setattr(ss_notifier.time, "sleep", lambda _sec: None)
    secret_url = "https://discord.com/api/webhooks/999888777/super_secret_token"
    session = MagicMock()
    session.post.side_effect = requests.ConnectionError(f"Failed to connect to {secret_url}")

    with caplog.at_level(logging.WARNING):
        notifier = ss.DiscordNotifier(webhook_url=secret_url, max_retries=2, session=session)
        assert notifier.send_embed({"title": "test"}) is False
        notifier.close()

    # Injected session should not be closed by notifier.close()
    assert session.close.call_count == 0
    assert "super_secret_token" not in caplog.text
    assert "<redacted-webhook-url>" in caplog.text

    # Owned session should be closed when exiting context manager
    with ss.DiscordNotifier(webhook_url=secret_url, dry_run=True) as owned_notifier:
        assert owned_notifier.send_embed({"title": "dry"}) is True


def test_scanner_defaults_respect_env_watchlist(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("DEFAULT_WATCHLIST", "spy, amd, nvda")
    cfg = ss.ScannerConfig()
    args = ss.parse_args([])
    override_args = ss.parse_args(["--symbols", "TSLA", "AMD"])

    assert cfg.watchlist == ("SPY", "AMD", "NVDA")
    assert args.symbols is None  # Default leaves overlay WatchlistStore active
    assert override_args.symbols == ["TSLA", "AMD"]


@pytest.mark.parametrize(
    ("raw_value", "expected"),
    [
        (None, None),
        (True, None),
        (False, None),
        (complex(1.0, 2.0), None),
        (float("nan"), None),
        (float("inf"), None),
        ("not-a-number", None),
        ("", None),
        ("123.45", 123.45),
        (100, 100.0),
        (np.float64(99.5), 99.5),
    ],
)
def test_coerce_optional_float_edge_cases(raw_value: object, expected: float | None) -> None:
    assert ss._coerce_optional_float(raw_value) == expected


def test_scanner_writes_jsonl_audit_and_auto_switches_verbosity(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    import radar.telemetry as sl

    spy_df, dip_df = _make_regime_and_dip_bars(crash_tail=False)
    flat_df = spy_df.copy()  # flat steady climb -> NO_SIGNAL
    last_bar_close_utc = ss.get_bar_close_time_utc(spy_df.index[-1], "1h") + timedelta(seconds=10)

    # Create 16 watchlist symbols (>15 threshold) so NO_SIGNAL auto-drops to DEBUG
    extra_syms = [f"SYM{i:02d}" for i in range(1, 15)]
    watchlist = ("NVDA", "MISSING", *extra_syms)
    history: dict[str, dict[str, pd.DataFrame]] = {
        "SPY": {"1h": spy_df},
        "NVDA": {"1h": dip_df},
    }
    for sym in extra_syms:
        history[sym] = {"1h": flat_df}

    loader = MagicMock()
    loader.update_watchlist_history.return_value = history
    loader.get_realtime_quotes.return_value = pd.DataFrame(
        {"last_price": [505.0, 93.25], "net_percent_change": [0.4, -3.5]},
        index=pd.Index(["SPY", "NVDA"], name="symbol"),
    )

    session = MagicMock()
    session.post.return_value = _make_response(204)
    notifier = ss.DiscordNotifier(
        webhook_url="https://discord.com/api/webhooks/123/abc",
        session=session,
    )
    audit_path = tmp_path / "scanner_evaluations.jsonl"
    cfg = ss.ScannerConfig(
        watchlist=watchlist,
        timeframe="1h",
        data_dir=tmp_path,
        cooldown_hours=4.0,
        cooldown_state_path=tmp_path / "cooldowns.json",
        hmm_vol_window=15,
        hmm_min_train_bars=120,
        hmm_retrain_interval=15,
        audit_log_path=audit_path,
        crash_guard=rq.CrashGuardConfig(enabled=False),
        alert_on_crash_exit=False,
    )
    scanner = ss.SignalScanner(config=cfg, loader=loader, notifier=notifier)

    with caplog.at_level(logging.INFO, logger=ss.__name__):
        summary = scanner.run_scan_cycle(now_utc=last_bar_close_utc)

    assert len(summary.evaluations) == len(watchlist)
    assert audit_path.exists()
    df = pd.read_json(audit_path, lines=True)
    assert len(df) == len(watchlist)
    decisions = dict(zip(df["symbol"], df["decision"]))
    assert decisions["NVDA"] == sl.DECISION_BUY_SENT
    assert decisions["MISSING"] == sl.DECISION_MISSING_DATA
    assert decisions["SYM01"] == sl.DECISION_NO_SIGNAL

    # Auto-verbosity (>15 symbols): NVDA (BUY_SENT) and Lowest Z-scores summary are INFO,
    # while SYM01 (NO_SIGNAL) was dropped to DEBUG and suppressed at INFO level.
    assert "decision=BUY_SENT" in caplog.text
    assert "Lowest Z-scores [1h]:" in caplog.text
    assert "[1h] SYM01 @" not in caplog.text

    # Heartbeat also writes a structured audit record
    loader.get_equity_market_hours.return_value = True
    scanner.run_heartbeat(now_utc=last_bar_close_utc)
    lines = audit_path.read_text(encoding="utf-8").splitlines()
    assert len(lines) == len(watchlist) + 1
    assert json.loads(lines[-1])["event_type"] == "heartbeat"


# ---------------------------------------------------------------------------
# Production Hardening & Paper Trading Integration Tests
# ---------------------------------------------------------------------------


def test_next_scheduled_event_skips_holiday_and_trims_half_day() -> None:
    from datetime import date as dt_date

    # Early close on 2026-07-02 at 13:00 ET and Holiday on 2026-07-03 -> skips to Mon 2026-07-06
    early_day = dt_date(2026, 7, 2)
    holiday = dt_date(2026, 7, 3)
    now_1250 = datetime(2026, 7, 2, 12, 50, tzinfo=dl.TIMEZONE_ET)

    ev, dt = ss.next_scheduled_event(
        now_1250,
        timeframe="1h",
        heartbeat_sent_date=early_day,
        skip_dates={holiday},
        session_close_override_et={early_day: time(13, 0)},
    )
    assert ev == "heartbeat"
    # 1h candles only close at 10:30, 11:30, 12:30 ET (13:30 > 13:00 cutoff -> skipped)
    # 2026-07-03 is a holiday and 07-04/07-05 are weekend -> jumps to Mon 2026-07-06 09:25 ET heartbeat
    assert dt == datetime(2026, 7, 6, 9, 25, tzinfo=dl.TIMEZONE_ET)


def test_stale_bar_guard_blocks_buy_and_paper_trade(tmp_path: Path) -> None:
    import radar.execution as pt
    import radar.telemetry as sl

    spy_df, nvda_df = _make_regime_and_dip_bars(crash_tail=False)
    stale_now = ss.get_bar_close_time_utc(spy_df.index[-1], "1h") + timedelta(minutes=30)

    loader = MagicMock()
    loader.update_watchlist_history.return_value = {"SPY": {"1h": spy_df}, "NVDA": {"1h": nvda_df}}
    loader.get_realtime_quotes.return_value = pd.DataFrame(
        {"last_price": [505.0, 93.25], "net_percent_change": [0.4, -3.5]},
        index=pd.Index(["SPY", "NVDA"], name="symbol"),
    )
    notifier = MagicMock()
    paper_trader = MagicMock(spec=pt.AlpacaPaperTrader)
    paper_trader.get_account_snapshot.return_value = pt.PaperAccountSnapshot(
        equity=100_000.0,
        cash=50_000.0,
        buying_power=50_000.0,
        last_equity=100_000.0,
        daily_pnl=0.0,
        daily_pnl_pct=0.0,
        positions={},
    )

    cfg = ss.ScannerConfig(
        watchlist=("NVDA",),
        timeframe="1h",
        data_dir=tmp_path,
        cooldown_state_path=tmp_path / "cooldowns.json",
        hmm_vol_window=15,
        hmm_min_train_bars=120,
        hmm_retrain_interval=15,
        max_bar_lag_seconds=900.0,
    )
    scanner = ss.SignalScanner(config=cfg, loader=loader, notifier=notifier, paper_trader=paper_trader)
    summary = scanner.run_scan_cycle(now_utc=stale_now)

    assert len(summary.triggered_signals) == 0
    assert summary.evaluations[0].decision == sl.DECISION_STALE_DATA
    assert paper_trader.execute_buy.call_count == 0
    assert notifier.send_signal_alert.call_count == 0


def test_scanner_paper_trade_buy_and_crash_take_profit(tmp_path: Path) -> None:
    import radar.execution as pt

    # 1. Calm regime + dip on NVDA -> executes $2000 Paper BUY and sends execution Discord embed
    spy_df, nvda_df = _make_regime_and_dip_bars(crash_tail=False)
    now_ok = ss.get_bar_close_time_utc(spy_df.index[-1], "1h") + timedelta(seconds=10)

    loader = MagicMock()
    loader.provider_name = "alpaca"
    loader.update_watchlist_history.return_value = {"SPY": {"1h": spy_df}, "NVDA": {"1h": nvda_df}}
    loader.get_realtime_quotes.return_value = pd.DataFrame(
        {"last_price": [505.0, 93.25], "net_percent_change": [0.4, -3.5]},
        index=pd.Index(["SPY", "NVDA"], name="symbol"),
    )

    discord_session = MagicMock()
    discord_session.post.return_value = _make_response(204)
    notifier = ss.DiscordNotifier(
        webhook_url="https://discord.com/api/webhooks/123/abc",
        session=discord_session,
    )

    alpaca_session = MagicMock()
    alpaca_session.request.side_effect = [
        _make_response(200, {"equity": "100000", "cash": "50000", "buying_power": "50000", "last_equity": "99500"}),
        _make_response(200, []),
        _make_response(200, []),
        _make_response(200, {"id": "buy-ord-1", "status": "accepted", "notional": "2000"}),
    ]
    trader = pt.AlpacaPaperTrader(
        alpaca_config=dl.AlpacaConfig(api_key="PK", api_secret="SK"),
        trading_config=pt.PaperTradingConfig(enabled=True, fixed_notional=2000.0, crash_exit_policy="profitable"),
        session=alpaca_session,
    )

    cfg = ss.ScannerConfig(
        watchlist=("NVDA",),
        timeframe="1h",
        provider="alpaca",
        data_dir=tmp_path,
        cooldown_state_path=tmp_path / "cooldowns.json",
        hmm_vol_window=15,
        hmm_min_train_bars=120,
        hmm_retrain_interval=15,
        max_bar_lag_seconds=900.0,
        crash_guard=rq.CrashGuardConfig(enabled=False),
        alert_on_crash_exit=False,
    )
    scanner = ss.SignalScanner(config=cfg, loader=loader, notifier=notifier, paper_trader=trader)
    summary = scanner.run_scan_cycle(now_utc=now_ok)

    assert len(summary.triggered_signals) == 1
    assert len(summary.trade_executions) == 1
    assert summary.trade_executions[0].action == "BUY_SUBMITTED"
    assert summary.evaluations[0].order_id == "buy-ord-1"
    embed_sent = discord_session.post.call_args.kwargs["json"]["embeds"][0]
    assert any(f["name"] == "Alpaca Paper Execution" and "BUY_SUBMITTED" in f["value"] for f in embed_sent["fields"])

    # 2. Crash regime -> closes winning position (AAPL) and keeps losing position (NVDA)
    spy_crash, nvda_crash = _make_regime_and_dip_bars(crash_tail=True)
    now_crash = ss.get_bar_close_time_utc(spy_crash.index[-1], "1h") + timedelta(seconds=10)
    loader.update_watchlist_history.return_value = {
        "SPY": {"1h": spy_crash},
        "NVDA": {"1h": nvda_crash},
        "AAPL": {"1h": nvda_crash},
    }
    alpaca_session.reset_mock()
    alpaca_session.request.side_effect = [
        _make_response(200, {"equity": "100200", "cash": "46000", "buying_power": "46000", "last_equity": "100000"}),
        _make_response(
            200,
            [
                {"symbol": "NVDA", "qty": "10", "market_value": "1900", "avg_entry_price": "200", "current_price": "190", "unrealized_pl": "-100", "unrealized_plpc": "-0.05"},
                {"symbol": "AAPL", "qty": "10", "market_value": "2200", "avg_entry_price": "200", "current_price": "220", "unrealized_pl": "200", "unrealized_plpc": "0.10"},
            ],
        ),
        _make_response(200, []),
        _make_response(200, {"id": "tp-ord-1", "status": "accepted", "qty": "10"}),
    ]
    cfg_crash = ss.ScannerConfig(
        watchlist=("NVDA", "AAPL"),
        timeframe="1h",
        provider="alpaca",
        data_dir=tmp_path,
        cooldown_state_path=tmp_path / "cooldowns2.json",
        hmm_vol_window=15,
        hmm_min_train_bars=120,
        hmm_retrain_interval=15,
        crash_guard=rq.CrashGuardConfig(enabled=False),
        alert_on_crash_exit=False,
    )
    scanner_crash = ss.SignalScanner(config=cfg_crash, loader=loader, notifier=notifier, paper_trader=trader)
    crash_summary = scanner_crash.run_scan_cycle(now_utc=now_crash)

    assert crash_summary.regime is not None and crash_summary.regime.regime == 2
    assert len(crash_summary.trade_executions) == 1
    assert crash_summary.trade_executions[0].symbol == "AAPL"
    assert crash_summary.trade_executions[0].action == "CRASH_TP_SUBMITTED"


def test_instance_lock_and_run_forever_exception_recovery(tmp_path: Path) -> None:
    lock_file = tmp_path / ".scanner.lock"
    with ss._acquire_instance_lock(lock_file):
        with pytest.raises(RuntimeError, match="already running"):
            with ss._acquire_instance_lock(lock_file):
                pass

    # run_forever survives an unexpected RuntimeError inside run_scan_cycle
    stopped = {"flag": False}
    t_start = datetime(2026, 1, 5, 10, 29, 55, tzinfo=dl.TIMEZONE_ET)
    t_exec = datetime(2026, 1, 5, 10, 30, 15, tzinfo=dl.TIMEZONE_ET)
    times = iter([t_start, t_exec, t_exec, t_exec])

    notifier = MagicMock()
    scanner = ss.SignalScanner(
        config=ss.ScannerConfig(watchlist=("NVDA",), data_dir=tmp_path, cooldown_state_path=tmp_path / "cd.json"),
        loader=MagicMock(),
        notifier=notifier,
    )

    def _boom_then_stop(**_kwargs):
        stopped["flag"] = True
        raise RuntimeError("boom")

    scanner.run_scan_cycle = MagicMock(side_effect=_boom_then_stop)  # type: ignore[method-assign]

    scanner.run_forever(
        stop_check=lambda: stopped["flag"],
        sleep_fn=lambda _s: None,
        now_fn=lambda: next(times, t_exec),
    )
    assert scanner.run_scan_cycle.call_count == 1
    assert notifier.send_embed.call_count == 1


def test_cli_parse_args_parity_and_paper_flags() -> None:
    args = ss.parse_args(
        [
            "--provider",
            "alpaca",
            "--window-type",
            "rolling",
            "--rolling-window",
            "504",
            "--enable-paper-trade",
            "--order-notional",
            "2000",
            "--exit-on-crash",
            "--max-bar-lag",
            "600",
            "--non-interactive",
        ]
    )
    assert args.provider == "alpaca"
    assert args.window_type == "rolling"
    assert args.rolling_window == 504
    assert args.enable_paper_trade is True
    assert args.order_notional == 2000.0
    assert args.exit_on_crash is True
    assert args.max_bar_lag == 600.0
    assert args.non_interactive is True


def test_two_buys_in_same_cycle_respect_max_open_positions_and_cooldown_on_discord_fail(
    tmp_path: Path,
) -> None:
    import radar.execution as pt

    spy_df, dip_df = _make_regime_and_dip_bars(crash_tail=False)
    now_ok = ss.get_bar_close_time_utc(spy_df.index[-1], "1h") + timedelta(seconds=10)

    loader = MagicMock()
    loader.provider_name = "alpaca"
    loader.update_watchlist_history.return_value = {
        "SPY": {"1h": spy_df},
        "NVDA": {"1h": dip_df},
        "AMD": {"1h": dip_df},
    }
    loader.get_realtime_quotes.return_value = pd.DataFrame(
        {"last_price": [505.0, 93.0, 110.0], "net_percent_change": [0.4, -3.5, -4.0]},
        index=pd.Index(["SPY", "NVDA", "AMD"], name="symbol"),
    )

    # Discord fails on send -> cooldown should STILL be recorded when Paper BUY executed
    notifier = MagicMock()
    notifier.send_signal_alert.return_value = False

    alpaca_session = MagicMock()
    alpaca_session.request.side_effect = [
        _make_response(200, {"equity": "100000", "cash": "50000", "buying_power": "50000", "last_equity": "100000"}),
        # 1 existing open position (AAPL), max_open_positions=2 -> only NVDA can buy, AMD must skip
        _make_response(
            200,
            [{"symbol": "AAPL", "qty": "5", "market_value": "1000", "avg_entry_price": "200", "current_price": "200", "unrealized_pl": "0", "unrealized_plpc": "0"}],
        ),
        _make_response(200, []),
        _make_response(200, {"id": "nvda-buy-1", "status": "accepted", "notional": "2000"}),
    ]
    trader = pt.AlpacaPaperTrader(
        alpaca_config=dl.AlpacaConfig(api_key="PK", api_secret="SK"),
        trading_config=pt.PaperTradingConfig(enabled=True, fixed_notional=2000.0, max_open_positions=2),
        session=alpaca_session,
    )

    cooldown_path = tmp_path / "cooldowns.json"
    cfg = ss.ScannerConfig(
        watchlist=("NVDA", "AMD"),
        timeframe="1h",
        provider="alpaca",
        data_dir=tmp_path,
        cooldown_state_path=cooldown_path,
        hmm_vol_window=15,
        hmm_min_train_bars=120,
        hmm_retrain_interval=15,
        max_bar_lag_seconds=900.0,
        crash_guard=rq.CrashGuardConfig(enabled=False),
        alert_on_crash_exit=False,
    )
    scanner = ss.SignalScanner(config=cfg, loader=loader, notifier=notifier, paper_trader=trader)
    summary = scanner.run_scan_cycle(now_utc=now_ok)

    actions = {res.symbol: res.action for res in summary.trade_executions}
    assert actions == {"NVDA": "BUY_SUBMITTED", "AMD": "SKIPPED"}
    # Cooldown persisted for NVDA despite Discord delivery failure because order executed
    reloaded_cd = ss.AlertCooldownManager(cooldown_hours=4.0, state_path=cooldown_path)
    assert reloaded_cd.can_alert("NVDA", "BUY", now_utc=now_ok + timedelta(minutes=30)) is False


def test_run_preflight_checks_pass_and_fail(tmp_path: Path) -> None:
    import radar.execution as pt

    loader = MagicMock()
    loader.get_realtime_quotes.return_value = pd.DataFrame(
        {"last_price": [590.0]},
        index=pd.Index(["SPY"], name="symbol"),
    )
    trader = MagicMock(spec=pt.AlpacaPaperTrader)
    trader.get_account_snapshot.return_value = pt.PaperAccountSnapshot(
        equity=100_000.0,
        cash=95_000.0,
        buying_power=95_000.0,
        last_equity=100_000.0,
        daily_pnl=0.0,
        daily_pnl_pct=0.0,
        positions={},
    )
    cfg = ss.ScannerConfig(
        watchlist=("SPY", "NVDA"),
        timeframe="1h",
        provider="alpaca",
        data_dir=tmp_path,
        discord_webhook_url="https://discord.com/api/webhooks/1/2",
        audit_log_path=tmp_path / "logs" / "scanner_evaluations.jsonl",
    )
    assert ss.run_preflight_checks(config=cfg, loader=loader, paper_trader=trader) is True

    cfg_missing_hook = ss.ScannerConfig(
        watchlist=("SPY",),
        timeframe="1h",
        provider="alpaca",
        data_dir=tmp_path,
        discord_webhook_url="",
        dry_run=False,
        audit_log_path=tmp_path / "logs" / "scanner_evaluations.jsonl",
    )
    assert ss.run_preflight_checks(config=cfg_missing_hook, loader=loader, paper_trader=trader) is False


def test_scanner_hot_reloads_watchlist_overlay_between_cycles(tmp_path: Path) -> None:
    wl_path = tmp_path / "watchlist.json"
    wl_store = dl.WatchlistStore(state_path=wl_path, base_watchlist=("SPY", "NVDA"))

    seen_symbol_batches: list[tuple[str, ...]] = []
    spy_df, nvda_df = _make_regime_and_dip_bars(crash_tail=False)
    tsla_df = nvda_df.copy()
    frames = {"SPY": spy_df, "NVDA": nvda_df, "TSLA": tsla_df}

    class FakeLoader:
        def update_watchlist_history(
            self,
            symbols: tuple[str, ...],
            timeframes: tuple[str, ...],
            extended_hours: bool = False,
        ) -> dict[str, dict[str, pd.DataFrame]]:
            seen_symbol_batches.append(tuple(symbols))
            return {sym: {timeframes[0]: frames[sym]} for sym in symbols if sym in frames}

        def get_realtime_quotes(self, symbols: tuple[str, ...]) -> pd.DataFrame:
            available = [s for s in symbols if s in frames]
            return pd.DataFrame(
                {
                    "last_price": [float(frames[s]["close"].iloc[-1]) for s in available],
                    "net_percent_change": [0.0 for _ in available],
                },
                index=pd.Index(available, name="symbol"),
            )

    cfg = ss.ScannerConfig(
        watchlist=("SPY", "NVDA"),
        watchlist_state_path=wl_path,
        regime_mode="fixed",
        timeframe="1h",
        data_dir=tmp_path,
        cooldown_state_path=tmp_path / "alert_cooldowns.json",
        dry_run=True,
    )
    notifier = ss.DiscordNotifier(webhook_url="", dry_run=True)
    scanner = ss.SignalScanner(config=cfg, loader=FakeLoader(), notifier=notifier)

    ref_utc = spy_df.index[-1].to_pydatetime() + timedelta(hours=2)
    summary1 = scanner.run_scan_cycle(now_utc=ref_utc)
    assert seen_symbol_batches[0] == ("SPY", "NVDA")
    assert summary1.evaluated_symbols == 2

    # Bot updates overlay JSON while scanner is running
    wl_store.add_symbols(["TSLA"], updated_by="discord:123")

    summary2 = scanner.run_scan_cycle(now_utc=ref_utc)
    assert seen_symbol_batches[1] == ("SPY", "NVDA", "TSLA")
    assert summary2.evaluated_symbols == 3


def test_scanner_hot_reloads_language_state_between_cycles(tmp_path: Path) -> None:
    from radar.i18n import LanguageStore

    lang_path = tmp_path / "language.json"
    lang_store = LanguageStore(state_path=lang_path, base_mode="auto")

    spy_df, nvda_df = _make_regime_and_dip_bars(crash_tail=False)
    frames = {"SPY": spy_df, "NVDA": nvda_df}

    class FakeLoader:
        def update_watchlist_history(
            self,
            symbols: tuple[str, ...],
            timeframes: tuple[str, ...],
            extended_hours: bool = False,
        ) -> dict[str, dict[str, pd.DataFrame]]:
            return {sym: {timeframes[0]: frames[sym]} for sym in symbols if sym in frames}

        def get_realtime_quotes(self, symbols: tuple[str, ...]) -> pd.DataFrame:
            available = [s for s in symbols if s in frames]
            return pd.DataFrame(
                {
                    "last_price": [float(frames[s]["close"].iloc[-1]) for s in available],
                    "net_percent_change": [0.0 for _ in available],
                },
                index=pd.Index(available, name="symbol"),
            )

    cfg = ss.ScannerConfig(
        watchlist=("SPY", "NVDA"),
        timeframe="1h",
        regime_mode="fixed",
        data_dir=tmp_path,
        cooldown_state_path=tmp_path / "alert_cooldowns.json",
        language_mode="auto",
        language_state_path=lang_path,
        dry_run=True,
    )
    notifier = ss.DiscordNotifier(webhook_url="", dry_run=True)
    scanner = ss.SignalScanner(config=cfg, loader=FakeLoader(), notifier=notifier)

    ref_utc = spy_df.index[-1].to_pydatetime() + timedelta(hours=2)
    scanner.run_scan_cycle(now_utc=ref_utc)
    assert notifier.language == "en"

    lang_store.set_mode("vi", updated_by="discord:99")
    scanner.run_scan_cycle(now_utc=ref_utc)
    assert notifier.language == "vi"

    lang_store.set_mode("en", updated_by="discord:99")
    scanner.run_scan_cycle(now_utc=ref_utc)
    assert notifier.language == "en"


def test_scanner_multi_regime_dedup_fallback_and_paper_crash_isolation(
    tmp_path: Path,
) -> None:
    import radar.execution as pt

    spy_df, dip_df = _make_regime_and_dip_bars(crash_tail=False)
    now_ok = ss.get_bar_close_time_utc(spy_df.index[-1], "1h") + timedelta(seconds=10)
    bar_ts = spy_df.index[-1]

    frames = {
        "SPY": spy_df,
        "XLK": spy_df,
        "XLF": spy_df,
        # Intentionally omit XLI so BA falls back to SPY.
        "AAPL": dip_df,
        "MSFT": dip_df,
        "FIS": dip_df,
        "BA": dip_df,
    }

    loader = MagicMock()
    loader.provider_name = "alpaca"
    loader.update_watchlist_history.side_effect = lambda symbols, timeframes, extended_hours=False: {
        s: {timeframes[0]: frames[s]} for s in symbols if s in frames
    }
    loader.get_realtime_quotes.side_effect = lambda symbols: pd.DataFrame(
        {"last_price": [95.0 for _ in symbols], "net_percent_change": [-2.0 for _ in symbols]},
        index=pd.Index(symbols, name="symbol"),
    )

    notifier = MagicMock()
    notifier.send_signal_alert.return_value = True

    alpaca_session = MagicMock()
    alpaca_session.request.side_effect = [
        _make_response(
            200,
            {"equity": "100000", "cash": "50000", "buying_power": "50000", "last_equity": "100000"},
        ),
        # Open positions in AAPL (XLK=Calm) and FIS (XLF=Crash).
        _make_response(
            200,
            [
                {"symbol": "AAPL", "qty": "5", "market_value": "1000", "avg_entry_price": "200", "current_price": "210", "unrealized_pl": "50", "unrealized_plpc": "0.05"},
                {"symbol": "FIS", "qty": "10", "market_value": "800", "avg_entry_price": "75", "current_price": "80", "unrealized_pl": "50", "unrealized_plpc": "0.067"},
            ],
        ),
        _make_response(200, []),
        # Only FIS should be liquidated by XLF crash regime!
        _make_response(200, {"id": "fis-exit-1", "status": "accepted"}),
    ]
    trader = pt.AlpacaPaperTrader(
        alpaca_config=dl.AlpacaConfig(api_key="PK", api_secret="SK"),
        trading_config=pt.PaperTradingConfig(
            enabled=True, fixed_notional=1000.0, max_open_positions=5, crash_exit_policy="profitable"
        ),
        session=alpaca_session,
    )

    cfg = ss.ScannerConfig(
        watchlist=("AAPL", "MSFT", "FIS", "BA"),
        timeframe="1h",
        regime_mode="auto",
        regime_symbol="SPY",
        data_dir=tmp_path,
        cooldown_state_path=tmp_path / "alert_cooldowns.json",
        max_bar_lag_seconds=900.0,
        dry_run=True,
        crash_guard=rq.CrashGuardConfig(enabled=False),
        alert_on_crash_exit=False,
    )
    scanner = ss.SignalScanner(config=cfg, loader=loader, notifier=notifier, paper_trader=trader)

    hmm_calls: list[str] = []

    def _fake_eval(rsym: str, _df: pd.DataFrame) -> ss.RegimeSnapshot:
        hmm_calls.append(rsym)
        is_crash = rsym == "XLF"
        return ss.RegimeSnapshot(
            symbol=rsym,
            bar_timestamp=bar_ts,
            regime=2 if is_crash else 0,
            label="State 2: High-Vol Crash" if is_crash else "State 0: Calm Growth",
            prob_calm=0.05 if is_crash else 0.90,
            prob_noisy=0.05 if is_crash else 0.08,
            prob_crash=0.90 if is_crash else 0.02,
        )

    scanner.evaluate_regime_for_symbol = MagicMock(side_effect=_fake_eval)  # type: ignore[method-assign]
    summary = scanner.run_scan_cycle(now_utc=now_ok)

    # Deduplicated: XLK evaluated once even though AAPL & MSFT both use it.
    assert hmm_calls.count("XLK") == 1
    assert hmm_calls.count("XLF") == 1
    assert hmm_calls.count("SPY") == 1
    assert "XLI" not in hmm_calls

    # Check per-symbol regime mapping and fallback (BA -> SPY).
    eval_by_sym = {rec.symbol: rec for rec in summary.evaluations}
    assert eval_by_sym["AAPL"].regime_symbol == "XLK"
    assert eval_by_sym["MSFT"].regime_symbol == "XLK"
    assert eval_by_sym["FIS"].regime_symbol == "XLF"
    assert eval_by_sym["BA"].regime_symbol == "SPY"

    # Crash exit isolated to XLF group (FIS), not AAPL!
    crash_syms = [res.symbol for res in summary.trade_executions if res.side == "SELL"]
    assert crash_syms == ["FIS"]
    assert eval_by_sym["FIS"].decision == "BLOCKED_HMM_CRASH"


def test_scanner_hot_reloads_symbol_params_and_badges_embed(tmp_path: Path) -> None:
    spy_df, dip_df = _make_regime_and_dip_bars(crash_tail=False)
    params_path = tmp_path / "symbol_params.json"
    params_store = dl.SymbolParamsStore(state_path=params_path)
    # Pin a very strict entry_zscore so NVDA does NOT trigger BUY with manual params
    params_store.set_manual(
        "NVDA",
        "1h",
        dl.KalmanParamSet(
            kalman_process_var=1e-4,
            kalman_measurement_var=1e-3,
            kalman_zscore_window=20,
            entry_zscore=-50.0,
            exit_zscore=1.0,
        ),
        updated_by="pytest",
    )

    cfg = ss.ScannerConfig(
        watchlist=("NVDA",),
        timeframe="1h",
        data_dir=tmp_path,
        cooldown_state_path=tmp_path / "alert_cooldowns.json",
        symbol_params_path=params_path,
        use_symbol_params=True,
        entry_zscore=-1.5,
        dry_run=True,
        crash_guard=rq.CrashGuardConfig(enabled=False),
        alert_on_crash_exit=False,
    )
    scanner = ss.SignalScanner(
        config=cfg,
        loader=MagicMock(),
        notifier=ss.DiscordNotifier(webhook_url="", dry_run=True),
    )
    regime = ss.RegimeSnapshot(
        symbol="SPY",
        bar_timestamp=dip_df.index[-1],
        regime=0,
        label="State 0: Calm Growth",
        prob_calm=0.95,
        prob_noisy=0.04,
        prob_crash=0.01,
    )
    strict_detail = scanner._evaluate_symbol_detail("NVDA", dip_df, regime)
    assert strict_detail.signal_event is None
    assert strict_detail.param_source == "manual"
    assert strict_detail.entry_zscore == pytest.approx(-50.0)

    # Hot-reload looser threshold -> BUY fires and embeds param_source badge
    params_store.set_manual(
        "NVDA",
        "1h",
        dl.KalmanParamSet(
            kalman_process_var=1e-4,
            kalman_measurement_var=1e-3,
            kalman_zscore_window=20,
            entry_zscore=-0.1,
            exit_zscore=1.0,
        ),
        updated_by="pytest",
    )
    buy_detail = scanner._evaluate_symbol_detail("NVDA", dip_df, regime)
    assert buy_detail.signal_event is not None
    assert buy_detail.signal_event.signal_type == "BUY"
    assert buy_detail.signal_event.param_source == "manual"
    assert buy_detail.signal_event.entry_threshold == pytest.approx(-0.1)
    assert buy_detail.signal_event.kalman_prior_trend is not None
    assert buy_detail.signal_event.kalman_trend_slope_pct is not None
    assert buy_detail.signal_event.kalman_zscore_window == 20

    embed = ss_notifier.build_signal_embed(buy_detail.signal_event, lang="en")
    tier2_val = embed["fields"][3]["value"]
    assert "Manual Override" in tier2_val
    assert "Close vs Kalman Prior" in tier2_val
    assert "Kalman Trend (post-bar)" in tier2_val
    _ = spy_df


def test_kalman_prior_and_slope_are_strictly_causal() -> None:
    from radar.quant import KalmanSignalGenerator

    idx = pd.date_range("2026-01-02 14:30", periods=60, freq="1h", tz="UTC")
    close = pd.Series(100.0 + np.sin(np.arange(60) * 0.35) * 4.0 + np.arange(60) * 0.1, index=idx)
    gen = KalmanSignalGenerator(process_var=1e-4, measurement_var=1e-3, zscore_window=20)
    full = gen.transform_causal(close)
    cut = 40
    partial = gen.transform_causal(close.iloc[:cut])
    pd.testing.assert_series_equal(full["kalman_prior_trend"].iloc[:cut], partial["kalman_prior_trend"])
    pd.testing.assert_series_equal(
        full["kalman_trend_slope_pct"].iloc[:cut], partial["kalman_trend_slope_pct"]
    )
    assert full["kalman_prior_trend"].iloc[1] == pytest.approx(full["kalman_trend"].iloc[0])


def test_scanner_cli_explicit_kalman_override_disables_symbol_params(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import radar.scanner.cli as scanner_cli

    captured_cfgs: list[ss.ScannerConfig] = []

    class _FakeScanner:
        def __init__(self, config: ss.ScannerConfig, **_kwargs: object) -> None:
            captured_cfgs.append(config)

        def run_scan_cycle(self) -> ss.ScanSummary:
            return ss.ScanSummary(
                scanned_at_utc=datetime.now(timezone.utc),
                regime=None,
                evaluated_symbols=0,
                triggered_signals=(),
                suppressed_cooldown=(),
                errors=(),
            )

    monkeypatch.setattr(scanner_cli, "SignalScanner", _FakeScanner)
    monkeypatch.setattr(scanner_cli, "create_data_loader", lambda **_kw: MagicMock())
    monkeypatch.setattr(scanner_cli, "load_discord_webhook_url", lambda **_kw: "")

    base = ["--run-once", "--dry-run", "--no-file-log", "--data-dir", str(tmp_path)]
    # 1. No Kalman flags -> loads data/symbol_params.json
    scanner_cli.main(base)
    # 2. Explicit --entry-z -> disables symbol_params.json so CLI override wins
    scanner_cli.main([*base, "--entry-z", "-2.3"])
    # 3. Forwarded defaults with --symbol-params (used by /scan-now) -> keeps loading JSON
    scanner_cli.main([*base, "--entry-z", "-2.3", "--symbol-params"])

    assert captured_cfgs[0].use_symbol_params is True
    assert captured_cfgs[1].use_symbol_params is False
    assert captured_cfgs[1].entry_zscore == pytest.approx(-2.3)
    assert captured_cfgs[2].use_symbol_params is True
    assert captured_cfgs[2].entry_zscore == pytest.approx(-2.3)


def test_scanner_crash_guard_blocks_falling_knife_and_emits_shock_exit(tmp_path: Path) -> None:
    import radar.telemetry as sl

    spy_df, dip_df = _make_regime_and_dip_bars(crash_tail=False)
    cfg = ss.ScannerConfig(
        watchlist=("NVDA",),
        timeframe="1h",
        data_dir=tmp_path,
        cooldown_state_path=tmp_path / "cd.json",
        alert_on_crash_exit=False,
        crash_guard=rq.CrashGuardConfig(enabled=True, shock_cooldown_bars=3),
    )
    scanner = ss.SignalScanner(
        config=cfg,
        loader=MagicMock(),
        notifier=ss.DiscordNotifier(webhook_url="", dry_run=True),
    )
    calm_regime = ss.RegimeSnapshot(
        symbol="SPY",
        bar_timestamp=dip_df.index[-1],
        regime=0,
        label="State 0: Calm Growth",
        prob_calm=0.95,
        prob_noisy=0.04,
        prob_crash=0.01,
    )
    detail_blocked = scanner._evaluate_symbol_detail(
        "NVDA", dip_df, calm_regime, regime_df=spy_df
    )
    assert detail_blocked.signal_event is None
    assert detail_blocked.decision == sl.DECISION_BLOCKED_SHOCK_GUARD
    assert detail_blocked.guard_reason is not None
    assert "shock_cooldown" in detail_blocked.guard_reason

    # When holding a position (or alert_on_crash_exit=True), emits shock_exit
    detail_exit = scanner._evaluate_symbol_detail(
        "NVDA", dip_df, calm_regime, has_open_paper_position=True, regime_df=spy_df
    )
    assert detail_exit.signal_event is not None
    assert detail_exit.signal_event.signal_type == "EXIT"
    assert detail_exit.signal_event.exit_reason == "shock_exit"


def test_scanner_earnings_blackout_and_bad_news_shields(tmp_path: Path) -> None:
    import radar.telemetry as sl

    # Gentle dip bar (no OHLCV shock) so event guards are the deciding gate.
    rng = np.random.default_rng(123)
    closes = 100.0 * np.exp(np.cumsum(rng.normal(0.0005, 0.002, size=80)))
    closes[-1] = closes[-2] * 0.992
    gentle_df = _make_intraday_ohlcv(closes)
    regime = ss.RegimeSnapshot(
        symbol="SPY",
        bar_timestamp=gentle_df.index[-1],
        regime=0,
        label="State 0: Calm Growth",
        prob_calm=0.95,
        prob_noisy=0.04,
        prob_crash=0.01,
    )
    cfg = ss.ScannerConfig(
        watchlist=("NVDA", "AAPL"),
        timeframe="1h",
        data_dir=tmp_path,
        cooldown_state_path=tmp_path / "cd.json",
        entry_zscore=-0.5,
        alert_on_crash_exit=True,
    )
    scanner = ss.SignalScanner(
        config=cfg,
        loader=MagicMock(),
        notifier=ss.DiscordNotifier(webhook_url="", dry_run=True),
    )

    nvda_blackout = dl.EarningsBlackoutStatus(
        symbol="NVDA",
        is_blocked=True,
        earnings_date=gentle_df.index[-1].date() + timedelta(days=1),
        days_delta=1,
        source="yahoo",
        reason="earnings_in_1d",
    )
    aapl_clear = dl.EarningsBlackoutStatus(
        symbol="AAPL",
        is_blocked=False,
        source="yahoo",
    )
    nvda_res = scanner._evaluate_symbol_detail(
        "NVDA", gentle_df, regime, earnings_status=nvda_blackout
    )
    aapl_res = scanner._evaluate_symbol_detail(
        "AAPL", gentle_df, regime, earnings_status=aapl_clear
    )
    assert nvda_res.decision == sl.DECISION_BLOCKED_EARNINGS_BLACKOUT
    assert nvda_res.signal_event is None
    assert aapl_res.decision == sl.DECISION_BUY_SENT
    assert aapl_res.signal_event is not None

    # Critical bad news: blocks BUY immediately, and emits bad_news_exit when price drops >= 2%
    crit_news = dl.NewsRiskAssessment(
        symbol="NVDA",
        is_high_risk=True,
        is_critical=True,
        score=8,
        matched_keywords=("sec investigation", "fraud"),
        top_headline="SEC investigation launched over accounting fraud",
        top_url="https://example.com/sec",
        source="alpaca_news",
        published_at_utc=datetime.now(timezone.utc),
        article_count=1,
    )
    blocked_news = scanner._evaluate_symbol_detail(
        "NVDA", gentle_df, regime, daily_change_pct=-0.5, news_assessment=crit_news
    )
    assert blocked_news.decision == sl.DECISION_BLOCKED_BAD_NEWS
    assert blocked_news.signal_event is None

    exit_news = scanner._evaluate_symbol_detail(
        "NVDA", gentle_df, regime, daily_change_pct=-3.5, news_assessment=crit_news
    )
    assert exit_news.signal_event is not None
    assert exit_news.signal_event.signal_type == "EXIT"
    assert exit_news.signal_event.exit_reason == "bad_news_exit"
    embed = ss_notifier.build_bad_news_embed(crit_news, triggered_exit=True, lang="vi")
    assert "TIN XẤU NGHIÊM TRỌNG" in embed["title"]

    # Unheld symbol with alert_on_exit=False must NOT emit EXIT solely due to market_shock
    shock_regime_df = gentle_df.copy()
    shock_closes = shock_regime_df["close"].to_numpy(dtype=float).copy()
    shock_closes[-1] = shock_closes[-2] * 0.96
    shock_regime_df["close"] = shock_closes
    unheld_mkt_shock = scanner._evaluate_symbol_detail(
        "AAPL", gentle_df, regime, regime_df=shock_regime_df, has_open_paper_position=False
    )
    assert unheld_mkt_shock.signal_event is None

    # Held position STILL emits market-shock emergency EXIT
    held_mkt_shock = scanner._evaluate_symbol_detail(
        "AAPL", gentle_df, regime, regime_df=shock_regime_df, has_open_paper_position=True
    )
    assert held_mkt_shock.signal_event is not None
    assert held_mkt_shock.signal_event.signal_type == "EXIT"
    assert held_mkt_shock.signal_event.exit_reason == "shock_exit"


def test_scanner_emits_macro_regime_etf_bad_news_alert(tmp_path: Path) -> None:
    """Macro/sector ETF bad news sends a Discord alert even when ETF is not in watchlist."""
    spy_df, _ = _make_regime_and_dip_bars(crash_tail=False)
    # Build calm NVDA bars matching spy_df index
    n = len(spy_df)
    nvda_closes = np.linspace(100.0, 105.0, n)
    nvda_df = pd.DataFrame(
        {
            "open": nvda_closes,
            "high": nvda_closes * 1.002,
            "low": nvda_closes * 0.998,
            "close": nvda_closes,
            "volume": np.full(n, 1_000_000.0),
        },
        index=spy_df.index,
    )
    now_ok = ss.get_bar_close_time_utc(spy_df.index[-1], "1h") + timedelta(seconds=10)

    loader = MagicMock()
    loader.update_watchlist_history.return_value = {
        "SPY": {"1h": spy_df},
        "NVDA": {"1h": nvda_df},
    }
    loader.get_realtime_quotes.return_value = pd.DataFrame(
        {"last_price": [105.0], "net_percent_change": [0.1]},
        index=pd.Index(["NVDA"], name="symbol"),
    )
    notifier = MagicMock()
    notifier.send_bad_news_alert.return_value = True

    macro_news = dl.NewsRiskAssessment(
        symbol="SPY",
        is_high_risk=True,
        is_critical=True,
        score=6,
        matched_keywords=("tariffs", "recession"),
        top_headline="Sudden tariff shock triggers broad recession warning",
        top_url="https://example.com/macro",
        source="alpaca_news",
        published_at_utc=now_ok,
        article_count=1,
    )
    fake_news_monitor = MagicMock(spec=dl.NewsRiskMonitor)
    fake_news_monitor.assess_symbols.return_value = {"SPY": macro_news}

    cfg = ss.ScannerConfig(
        watchlist=("NVDA",),
        regime_symbol="SPY",
        regime_mode="fixed",
        timeframe="1h",
        data_dir=tmp_path,
        cooldown_state_path=tmp_path / "cd.json",
        hmm_vol_window=15,
        hmm_min_train_bars=120,
        hmm_retrain_interval=15,
        news_guard_enabled=True,
    )
    scanner = ss.SignalScanner(
        config=cfg,
        loader=loader,
        notifier=notifier,
        news_monitor=fake_news_monitor,
    )
    scanner.run_scan_cycle(now_utc=now_ok)
    notifier.send_bad_news_alert.assert_called_once()
    called_assessment = notifier.send_bad_news_alert.call_args.args[0]
    assert called_assessment.symbol == "SPY"


def test_scanner_bull_dynamic_exit_holds_owned_winner_and_vetoes_on_news(
    tmp_path: Path,
) -> None:
    """Owned positions ride Z=+1.3 in clean Bull market, exit on bad news or climax Z>=1.75."""
    import radar.telemetry as sl

    rng = np.random.default_rng(77)
    base_closes = 100.0 * np.exp(np.cumsum(rng.normal(0.0006, 0.0018, size=80)))
    # Create a moderate bullish pop so Z lands between +1.05 and +1.65 (below boosted +1.75)
    moderate_closes = base_closes.copy()
    moderate_closes[-1] = moderate_closes[-2] * 1.0042
    mod_df = _make_intraday_ohlcv(moderate_closes)

    spy_closes = np.linspace(500.0, 520.0, len(mod_df))
    spy_df = _make_intraday_ohlcv(spy_closes)

    bull_regime = ss.RegimeSnapshot(
        symbol="SPY",
        bar_timestamp=mod_df.index[-1],
        regime=0,
        label="State 0: Calm Growth",
        prob_calm=0.92,
        prob_noisy=0.06,
        prob_crash=0.02,
    )

    holdings_path = tmp_path / "holdings.json"
    h_store = dl.HoldingsStore(state_path=holdings_path)
    h_store.add_symbols(["NVDA"], avg_entry_price=98.0, updated_by="pytest")

    cfg = ss.ScannerConfig(
        watchlist=("NVDA",),
        timeframe="1h",
        data_dir=tmp_path,
        cooldown_state_path=tmp_path / "cd.json",
        holdings_state_path=holdings_path,
        exit_zscore=1.0,
    )
    scanner = ss.SignalScanner(
        config=cfg,
        loader=MagicMock(),
        notifier=ss.DiscordNotifier(webhook_url="", dry_run=True),
    )

    # 1. Clean news + Bull Regime -> holds through base exit_zscore (+1.0) with HOLD_BULL_RIDE
    hold_detail = scanner._evaluate_symbol_detail(
        "NVDA",
        mod_df,
        bull_regime,
        is_manual_holding=True,
        position_entry_price=98.0,
        regime_df=spy_df,
    )
    assert hold_detail.kalman_zscore is not None
    assert 1.0 <= hold_detail.kalman_zscore < 1.75
    assert hold_detail.signal_event is None
    assert hold_detail.decision == sl.DECISION_HOLD_BULL_RIDE
    assert hold_detail.exit_zscore == pytest.approx(1.75)
    assert hold_detail.bull_exit_active is True

    # 2. Mild bad news (score=2 > bull_max_news_score=1) vetoes Bull boost -> immediate EXIT
    mild_bad_news = dl.NewsRiskAssessment(
        symbol="NVDA",
        is_high_risk=False,
        is_critical=False,
        score=2,
        matched_keywords=("downgrade",),
        top_headline="Analyst downgrade cites valuation",
        top_url="https://example.com/downgrade",
        source="yahoo_rss",
        published_at_utc=datetime.now(timezone.utc),
        article_count=1,
    )
    veto_detail = scanner._evaluate_symbol_detail(
        "NVDA",
        mod_df,
        bull_regime,
        is_manual_holding=True,
        position_entry_price=98.0,
        regime_df=spy_df,
        news_assessment=mild_bad_news,
    )
    assert veto_detail.signal_event is not None
    assert veto_detail.signal_event.signal_type == "EXIT"
    assert veto_detail.exit_zscore == pytest.approx(1.0)
    assert veto_detail.bull_exit_active is False

    # 3. Strong climax spike (Z >= 1.75) -> bull_climax_exit with localized embed
    climax_closes = base_closes.copy()
    climax_closes[-1] = climax_closes[-2] * 1.012
    climax_df = _make_intraday_ohlcv(climax_closes)
    climax_detail = scanner._evaluate_symbol_detail(
        "NVDA",
        climax_df,
        bull_regime,
        is_manual_holding=True,
        position_entry_price=98.0,
        regime_df=spy_df,
    )
    assert climax_detail.signal_event is not None
    assert climax_detail.signal_event.signal_type == "EXIT"
    assert climax_detail.signal_event.exit_reason == "bull_climax_exit"
    embed_vi = ss.build_signal_embed(climax_detail.signal_event, lang="vi")
    embed_en = ss.build_signal_embed(climax_detail.signal_event, lang="en")
    assert "TÍN HIỆU THOÁT" in embed_vi["title"]
    assert any("cao trào Bull" in str(f["value"]) for f in embed_vi["fields"])
    assert any("Bull Climax" in str(f["value"]) for f in embed_en["fields"])


def test_scanner_profit_ride_state_pruning_and_dry_run_isolation(
    tmp_path: Path,
) -> None:
    """Dry-run never mutates _profit_ride_armed_symbols; live scan prunes removed holdings."""
    rng = np.random.default_rng(77)
    base_closes = 100.0 * np.exp(np.cumsum(rng.normal(0.0006, 0.0018, size=80)))
    moderate_closes = base_closes.copy()
    moderate_closes[-1] = moderate_closes[-2] * 1.0042
    mod_df = _make_intraday_ohlcv(moderate_closes)
    spy_df = _make_intraday_ohlcv(np.linspace(500.0, 520.0, len(mod_df)))
    bull_regime = ss.RegimeSnapshot(
        symbol="SPY",
        bar_timestamp=mod_df.index[-1],
        regime=0,
        label="State 0: Calm Growth",
        prob_calm=0.92,
        prob_noisy=0.06,
        prob_crash=0.02,
    )

    holdings_path = tmp_path / "holdings.json"
    cfg_dry = ss.ScannerConfig(
        watchlist=("NVDA",),
        timeframe="1h",
        data_dir=tmp_path,
        cooldown_state_path=tmp_path / "cd.json",
        holdings_state_path=holdings_path,
        exit_zscore=1.0,
        dry_run=True,
    )
    scanner_dry = ss.SignalScanner(
        config=cfg_dry,
        loader=MagicMock(),
        notifier=ss.DiscordNotifier(webhook_url="", dry_run=True),
    )
    scanner_dry._evaluate_symbol_detail(
        "NVDA",
        mod_df,
        bull_regime,
        is_manual_holding=True,
        position_entry_price=98.0,
        regime_df=spy_df,
    )
    assert "NVDA" not in scanner_dry._profit_ride_armed_symbols

    # Live scan prunes symbols removed from manual holdings outside the scanner
    long_spy_df, _ = _make_regime_and_dip_bars(crash_tail=False)
    n = len(long_spy_df)
    nvda_closes = np.linspace(100.0, 105.0, n)
    nvda_df = pd.DataFrame(
        {
            "open": nvda_closes,
            "high": nvda_closes * 1.002,
            "low": nvda_closes * 0.998,
            "close": nvda_closes,
            "volume": np.full(n, 1_000_000.0),
        },
        index=long_spy_df.index,
    )
    now_ok = ss.get_bar_close_time_utc(long_spy_df.index[-1], "1h") + timedelta(seconds=10)
    loader = MagicMock()
    loader.update_watchlist_history.return_value = {
        "SPY": {"1h": long_spy_df},
        "NVDA": {"1h": nvda_df},
    }
    loader.get_realtime_quotes.return_value = pd.DataFrame(
        {"last_price": [105.0], "net_percent_change": [0.1]},
        index=pd.Index(["NVDA"], name="symbol"),
    )
    cfg_live = ss.ScannerConfig(
        watchlist=("NVDA",),
        regime_symbol="SPY",
        regime_mode="fixed",
        timeframe="1h",
        data_dir=tmp_path,
        cooldown_state_path=tmp_path / "cd.json",
        holdings_state_path=holdings_path,
        hmm_vol_window=15,
        hmm_min_train_bars=120,
        hmm_retrain_interval=15,
        dry_run=False,
    )
    scanner_live = ss.SignalScanner(
        config=cfg_live,
        loader=loader,
        notifier=ss.DiscordNotifier(webhook_url="", dry_run=True),
    )
    scanner_live._profit_ride_armed_symbols.update({"NVDA", "REMOVED_SYM"})
    scanner_live.run_scan_cycle(now_utc=now_ok)
    assert scanner_live._profit_ride_armed_symbols == set()






