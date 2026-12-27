"""Unit tests for discord_bot.py and cooldown management helpers."""

from __future__ import annotations

import asyncio
import json
import subprocess
from collections.abc import AsyncIterator, Sequence
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, cast

import discord
from discord import app_commands
import numpy as np
import pandas as pd
import pytest

import radar.data as dl
import radar.bot as db
import radar.execution as pt
import radar.scanner as ss


def _make_daily_ohlcv(closes: np.ndarray, start: str = "2024-01-02") -> pd.DataFrame:
    idx = pd.date_range(start=start, periods=len(closes), freq="B", tz="UTC")
    idx.name = "timestamp"
    return pd.DataFrame(
        {
            "open": closes * 0.998,
            "high": closes * 1.005,
            "low": closes * 0.995,
            "close": closes,
            "volume": np.full(len(closes), 1_000_000.0),
        },
        index=idx,
    )


def _seed_synthetic_cache(data_dir: Path, timeframe: str = "1d") -> None:
    rng = np.random.default_rng(7)
    n = 320
    spy_rets = np.concatenate(
        [
            rng.normal(0.0007, 0.004, size=140),
            rng.normal(0.0000, 0.011, size=90),
            rng.normal(0.0006, 0.005, size=90),
        ]
    )
    spy_close = 450.0 * np.exp(np.cumsum(spy_rets))

    nvda_rets = rng.normal(0.0010, 0.012, size=n)
    nvda_rets[-1] = -0.045  # Sharp dip -> low Z-score
    nvda_close = 100.0 * np.exp(np.cumsum(nvda_rets))

    aapl_rets = rng.normal(0.0005, 0.009, size=n)
    aapl_rets[-1] = 0.035  # Sharp spike -> higher Z-score
    aapl_close = 180.0 * np.exp(np.cumsum(aapl_rets))

    store = dl.MarketDataStore(data_dir=data_dir, file_format="parquet")
    store.save("SPY", timeframe, _make_daily_ohlcv(spy_close))
    store.save("NVDA", timeframe, _make_daily_ohlcv(nvda_close))
    store.save("AAPL", timeframe, _make_daily_ohlcv(aapl_close))


# ---------------------------------------------------------------------------
# Configuration & Authorization
# ---------------------------------------------------------------------------


def test_load_bot_config_fail_closed(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    for key in (
        "DISCORD_BOT_TOKEN",
        "DISCORD_ALLOWED_USER_IDS",
        "DISCORD_GUILD_ID",
        "DISCORD_ALLOWED_CHANNEL_IDS",
        "DISCORD_BOT_EPHEMERAL",
    ):
        monkeypatch.delenv(key, raising=False)

    env_missing_token = tmp_path / "missing_token.env"
    env_missing_token.write_text("DISCORD_ALLOWED_USER_IDS=111222333\n", encoding="utf-8")
    with pytest.raises(dl.ConfigurationError, match="DISCORD_BOT_TOKEN"):
        db.load_bot_config_from_env(env_path=env_missing_token)

    env_missing_users = tmp_path / "missing_users.env"
    env_missing_users.write_text("DISCORD_BOT_TOKEN=secret-token-value\n", encoding="utf-8")
    with pytest.raises(dl.ConfigurationError, match="DISCORD_ALLOWED_USER_IDS"):
        db.load_bot_config_from_env(env_path=env_missing_users)

    env_ok = tmp_path / "ok.env"
    env_ok.write_text(
        "\n".join(
            [
                "DISCORD_BOT_TOKEN=real-bot-token",
                "DISCORD_ALLOWED_USER_IDS=111, 222",
                "DISCORD_GUILD_ID=999",
                "DISCORD_ALLOWED_CHANNEL_IDS=555",
                "DISCORD_BOT_EPHEMERAL=auto",
            ]
        ),
        encoding="utf-8",
    )
    cfg = db.load_bot_config_from_env(env_path=env_ok, service_name="my-radar", systemd_mode="user")
    assert cfg.bot_token == "real-bot-token"
    assert cfg.allowed_user_ids == frozenset({111, 222})
    assert cfg.guild_id == 999
    assert cfg.allowed_channel_ids == frozenset({555})
    assert cfg.resolve_ephemeral(is_ops=True) is True
    assert cfg.resolve_ephemeral(is_ops=False) is False


def test_authorization_guard() -> None:
    guard = db.AuthorizationGuard(
        allowed_user_ids=frozenset({1001}),
        allowed_channel_ids=frozenset({2002}),
    )
    assert guard.is_authorized(1001, 2002) is True
    assert guard.is_authorized(9999, 2002) is False
    assert guard.is_authorized(1001, 9999) is False
    assert guard.is_authorized(None, 2002) is False


# ---------------------------------------------------------------------------
# Systemd & Log Inspection
# ---------------------------------------------------------------------------


def test_systemd_inspector_status_and_restart() -> None:
    now_utc = datetime(2026, 12, 17, 18, 0, 0, tzinfo=timezone.utc)
    show_stdout = "\n".join(
        [
            "ActiveState=active",
            "SubState=running",
            "MainPID=4242",
            "MemoryCurrent=104857600",
            "ActiveEnterTimestamp=2026-12-17 15:30:00 UTC",
            "ExecMainStatus=0",
            "NRestarts=1",
        ]
    )

    calls: list[list[str]] = []

    def fake_runner(cmd: list[str], **kwargs: object) -> subprocess.CompletedProcess[str]:
        calls.append(cmd)
        if "show" in cmd:
            return subprocess.CompletedProcess(cmd, 0, stdout=show_stdout, stderr="")
        return subprocess.CompletedProcess(cmd, 1, stdout="", stderr="Interactive authentication required")

    user_inspector = db.SystemdServiceInspector(
        service_name="schwab-radar",
        systemd_mode="user",
        runner=fake_runner,
    )
    snap = user_inspector.get_status(now_utc=now_utc)
    assert snap.is_active is True
    assert snap.main_pid == 4242
    assert snap.memory_bytes == 104857600
    assert snap.uptime_str == "2h 30m"
    assert snap.n_restarts == 1
    assert calls[0][:2] == ["systemctl", "--user"]

    sys_inspector = db.SystemdServiceInspector(
        service_name="schwab-radar",
        systemd_mode="system",
        runner=fake_runner,
    )
    ok, msg = sys_inspector.restart_service()
    assert ok is False
    assert "polkit/sudoers" in msg


def test_log_inspector_redaction_filtering_and_audit_summary(tmp_path: Path) -> None:
    secret_token = "super-secret-bot-token-xyz"
    webhook = "https://discord.com/api/webhooks/123456/abcdefg"
    journal_stdout = "\n".join(
        [
            f"2026-12-17T10:00:00-05:00 host python: [INFO] Starting with token={secret_token}",
            f"2026-12-17T10:01:00-05:00 host python: [WARNING] Webhook failed {webhook}",
            "2026-12-17T10:02:00-05:00 host python: [INFO] NVDA BUY ALERT z-score=-1.75",
        ]
    )

    def fake_runner(cmd: list[str], **kwargs: object) -> subprocess.CompletedProcess[str]:
        return subprocess.CompletedProcess(cmd, 0, stdout=journal_stdout, stderr="")

    inspector = db.LogInspector(
        service_name="schwab-radar",
        systemd_mode="user",
        log_dir=tmp_path,
        secrets=(secret_token,),
        runner=fake_runner,
    )

    err_logs = inspector.read_journal_logs(lines=20, log_filter="error")
    assert len(err_logs.lines) == 1
    assert webhook not in err_logs.text
    assert "<redacted-webhook-url>" in err_logs.text

    sig_logs = inspector.read_journal_logs(lines=20, log_filter="signal")
    assert len(sig_logs.lines) == 1
    assert "NVDA BUY ALERT" in sig_logs.text

    all_logs = inspector.read_journal_logs(lines=20, log_filter="all")
    assert secret_token not in all_logs.text
    assert "<redacted-secret>" in all_logs.text

    # Long payload triggers .txt attachment and stays within Discord's 2000-char limit
    long_result = db.LogReadResult(source="journal", log_filter="all", lines=("x" * 2100,))
    msg, file_bytes, filename = inspector.format_discord_payload(long_result)
    assert file_bytes is not None and filename == "schwab-radar-logs-all.txt"
    assert "attached" in msg
    msg_vi, _, _ = inspector.format_discord_payload(long_result, lang="vi")
    assert "đính kèm file" in msg_vi
    header = "📄 **Logs `schwab-radar`** (`source=journal`, `filter=all`, `lines=100`)\n"
    assert len(header + msg) <= 2000

    # Inline payload near threshold also stays within Discord's 2000-char limit
    inline_result = db.LogReadResult(
        source="journal",
        log_filter="all",
        lines=("y" * db.MAX_DISCORD_INLINE_CHARS,),
    )
    inline_msg, inline_bytes, inline_name = inspector.format_discord_payload(inline_result)
    assert inline_bytes is None and inline_name is None
    assert len(header + inline_msg) <= 2000

    # JSONL audit summary
    audit_path = tmp_path / "scanner_evaluations_2026-12.jsonl"
    rows = [
        {
            "event_type": "symbol_evaluation",
            "cycle_id": "c1",
            "scanned_at_utc": "2026-12-17T15:30:05+00:00",
            "regime_label": "State 0: Calm",
            "prob_crash": 0.02,
            "decision": "BUY_SENT",
        },
        {
            "event_type": "symbol_evaluation",
            "cycle_id": "c1",
            "scanned_at_utc": "2026-12-17T15:30:06+00:00",
            "regime_label": "State 0: Calm",
            "prob_crash": 0.02,
            "decision": "NO_SIGNAL",
        },
    ]
    audit_path.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    summary = inspector.read_last_audit_summary()
    assert summary is not None
    assert summary.evaluated_symbols == 2
    assert summary.actionable_signals == 1
    assert summary.error_count == 0


# ---------------------------------------------------------------------------
# Quant Radar, Chart & Backtest
# ---------------------------------------------------------------------------


def test_quant_radar_chart_and_backtest(tmp_path: Path) -> None:
    _seed_synthetic_cache(tmp_path, timeframe="1d")
    cfg = db.BotConfig(
        bot_token="tok",
        allowed_user_ids=frozenset({1}),
        timeframe="1d",
        regime_mode="fixed",
        watchlist=("SPY", "NVDA", "AAPL", "MISS"),
        data_dir=tmp_path,
        log_dir=tmp_path,
        cooldown_path=tmp_path / "alert_cooldowns.json",
        auto_fetch_missing_cache=False,
        radar_live_quotes=False,
    )
    svc = db.QuantRadarService(cfg)

    radar = svc.build_radar_snapshot(timeframe="1d")
    ok_rows = [r for r in radar.rows if r.status == "OK"]
    missing_rows = [r for r in radar.rows if r.status == "MISSING"]
    assert len(ok_rows) == 3
    assert [r.symbol for r in missing_rows] == ["MISS"]
    # NVDA ended with sharp dip, AAPL with spike -> NVDA sorted first (lowest Z-score)
    assert ok_rows[0].symbol == "NVDA"
    assert ok_rows[0].kalman_zscore is not None
    assert ok_rows[-1].kalman_zscore is not None
    assert ok_rows[0].kalman_zscore < ok_rows[-1].kalman_zscore
    radar_embed = db.build_radar_embed(radar)
    assert "Quant Radar" in (radar_embed.title or "")

    chart = svc.render_symbol_chart("nvda", timeframe="1d")
    assert chart.symbol == "NVDA"
    assert chart.png_bytes.startswith(b"\x89PNG")

    bt = svc.run_cached_backtest("NVDA", timeframe="1d", exit_on_crash=False)
    assert bt.png_bytes.startswith(b"\x89PNG")
    bt_embed = db.build_backtest_embed(bt)
    assert "NVDA (1d)" in (bt_embed.title or "")


def test_quant_radar_1h_closed_bars_and_corrupt_symbol_resilience(tmp_path: Path) -> None:
    rng = np.random.default_rng(11)
    dates = pd.bdate_range("2026-11-18", periods=20, tz=dl.TIMEZONE_ET)
    stamps: list[pd.Timestamp] = []
    for d in dates:
        for hr, mn in ((9, 30), (10, 30), (11, 30), (12, 30), (13, 30), (14, 30), (15, 30)):
            stamps.append(d.replace(hour=hr, minute=mn))
    idx_utc = pd.DatetimeIndex(stamps).tz_convert("UTC")
    idx_utc.name = "timestamp"

    n = len(idx_utc)
    spy_close = 500.0 * np.exp(np.cumsum(rng.normal(0.0002, 0.003, size=n)))
    nvda_close = 120.0 * np.exp(np.cumsum(rng.normal(0.0003, 0.008, size=n)))
    bad_close = np.full(n, 50.0)
    bad_close[-3] = -1.0  # Non-positive price on a closed bar should not crash /radar

    def _df(c: np.ndarray) -> pd.DataFrame:
        return pd.DataFrame(
            {"open": c, "high": c * 1.002, "low": c * 0.998, "close": c, "volume": np.full(n, 1e5)},
            index=idx_utc,
        )

    store = dl.MarketDataStore(data_dir=tmp_path, file_format="parquet")
    store.save("SPY", "1h", _df(spy_close))
    store.save("NVDA", "1h", _df(nvda_close))
    store.save("BAD", "1h", _df(bad_close))

    cfg = db.BotConfig(
        bot_token="tok",
        allowed_user_ids=frozenset({1}),
        timeframe="1h",
        regime_mode="fixed",
        watchlist=("SPY", "NVDA", "BAD"),
        data_dir=tmp_path,
        log_dir=tmp_path,
        cooldown_path=tmp_path / "alert_cooldowns.json",
    )
    svc = db.QuantRadarService(cfg)

    # At 15:00 ET, bars 14:30->15:30 (idx[-2]) and 15:30->16:00 (idx[-1]) are still open;
    # the latest closed bar is 13:30->14:30 ET (idx[-3]).
    last_day = dates[-1].date()
    now_et = datetime(last_day.year, last_day.month, last_day.day, 15, 0, tzinfo=dl.TIMEZONE_ET)
    snap = svc.build_radar_snapshot(timeframe="1h", now_utc=now_et.astimezone(timezone.utc))

    assert snap.regime.bar_timestamp == idx_utc[-3]
    status_by_sym = {row.symbol: row.status for row in snap.rows}
    assert status_by_sym["NVDA"] == "OK"
    assert status_by_sym["BAD"] == "NON_FINITE"

    # render_symbol_chart should also ignore isolated non-positive bars cleanly
    chart_bad = svc.render_symbol_chart("BAD", timeframe="1h", now_utc=now_et.astimezone(timezone.utc))
    assert chart_bad.symbol == "BAD"
    assert chart_bad.png_bytes.startswith(b"\x89PNG")


def _build_synthetic_frames() -> dict[str, pd.DataFrame]:
    rng = np.random.default_rng(19)
    n = 320
    spy_rets = np.concatenate(
        [
            rng.normal(0.0007, 0.004, size=140),
            rng.normal(0.0000, 0.011, size=90),
            rng.normal(0.0006, 0.005, size=90),
        ]
    )
    nvda_rets = rng.normal(0.0010, 0.012, size=n)
    nvda_rets[-1] = -0.045
    aapl_rets = rng.normal(0.0005, 0.009, size=n)
    aapl_rets[-1] = 0.035
    return {
        "SPY": _make_daily_ohlcv(450.0 * np.exp(np.cumsum(spy_rets))),
        "NVDA": _make_daily_ohlcv(100.0 * np.exp(np.cumsum(nvda_rets))),
        "AAPL": _make_daily_ohlcv(180.0 * np.exp(np.cumsum(aapl_rets))),
    }


def test_quant_backtest_and_chart_auto_fetch_missing_cache(tmp_path: Path) -> None:
    synthetic = _build_synthetic_frames()
    calls: list[tuple[str, str]] = []
    factory_calls = 0
    closed_count = 0

    class FakeLoader:
        def __init__(self, store: dl.MarketDataStore) -> None:
            self.store = store

        def update_symbol_history(
            self,
            symbol: str,
            timeframe: str = "1d",
            extended_hours: bool = False,
            force_full: bool = False,
        ) -> pd.DataFrame:
            calls.append((symbol, timeframe))
            df = synthetic[symbol]
            self.store.save(symbol, timeframe, df)
            return df

        def close(self) -> None:
            nonlocal closed_count
            closed_count += 1

    def factory(store: dl.MarketDataStore) -> FakeLoader:
        nonlocal factory_calls
        factory_calls += 1
        return FakeLoader(store)

    cfg = db.BotConfig(
        bot_token="tok",
        allowed_user_ids=frozenset({1}),
        timeframe="1d",
        regime_mode="fixed",
        watchlist=("SPY", "NVDA", "AAPL"),
        data_dir=tmp_path,
        log_dir=tmp_path,
        cooldown_path=tmp_path / "alert_cooldowns.json",
    )
    svc = db.QuantRadarService(cfg, loader_factory=factory)

    # First call: SPY and NVDA are missing -> both fetched once
    bt = svc.run_cached_backtest("NVDA", timeframe="1d", exit_on_crash=False)
    assert bt.png_bytes.startswith(b"\x89PNG")
    assert calls == [("SPY", "1d"), ("NVDA", "1d")]
    assert factory_calls == 1
    assert closed_count == 1

    # Second call for AAPL: SPY is already cached -> only AAPL fetched
    chart = svc.render_symbol_chart("AAPL", timeframe="1d")
    assert chart.png_bytes.startswith(b"\x89PNG")
    assert calls == [("SPY", "1d"), ("NVDA", "1d"), ("AAPL", "1d")]
    assert factory_calls == 2
    assert closed_count == 2

    # Third call on already-cached NVDA: no loader instantiated at all
    chart_nvda = svc.render_symbol_chart("NVDA", timeframe="1d")
    assert chart_nvda.png_bytes.startswith(b"\x89PNG")
    assert factory_calls == 2


def test_quant_radar_auto_fetch_and_partial_failure(tmp_path: Path) -> None:
    synthetic = _build_synthetic_frames()
    calls: list[str] = []
    factory_calls = 0

    class PartialFailLoader:
        def __init__(self, store: dl.MarketDataStore) -> None:
            self.store = store

        def update_symbol_history(
            self,
            symbol: str,
            timeframe: str = "1d",
            extended_hours: bool = False,
            force_full: bool = False,
        ) -> pd.DataFrame:
            calls.append(symbol)
            if symbol == "MISS":
                raise dl.APIResponseError("Symbol MISS not found")
            df = synthetic[symbol]
            self.store.save(symbol, timeframe, df)
            return df

        def close(self) -> None:
            pass

    def factory(store: dl.MarketDataStore) -> PartialFailLoader:
        nonlocal factory_calls
        factory_calls += 1
        return PartialFailLoader(store)

    cfg = db.BotConfig(
        bot_token="tok",
        allowed_user_ids=frozenset({1}),
        timeframe="1d",
        regime_mode="fixed",
        watchlist=("SPY", "NVDA", "MISS"),
        data_dir=tmp_path,
        log_dir=tmp_path,
        cooldown_path=tmp_path / "alert_cooldowns.json",
    )
    svc = db.QuantRadarService(cfg, loader_factory=factory)

    snap = svc.build_radar_snapshot(timeframe="1d")
    assert factory_calls == 1
    assert calls == ["SPY", "NVDA", "MISS"]
    status_by_sym = {row.symbol: row.status for row in snap.rows}
    assert status_by_sym["NVDA"] == "OK"
    assert status_by_sym["MISS"] == "MISSING"


def test_quant_backtest_auto_fetch_error_surfaces_reason(tmp_path: Path) -> None:
    closed = False
    calls: list[str] = []

    class AuthFailLoader:
        def update_symbol_history(
            self,
            symbol: str,
            timeframe: str = "1d",
            extended_hours: bool = False,
            force_full: bool = False,
        ) -> pd.DataFrame:
            calls.append(symbol)
            raise dl.AuthenticationError("Expired token")

        def close(self) -> None:
            nonlocal closed
            closed = True

    cfg = db.BotConfig(
        bot_token="tok",
        allowed_user_ids=frozenset({1}),
        timeframe="1d",
        regime_mode="fixed",
        watchlist=("SPY", "NVDA"),
        data_dir=tmp_path,
        log_dir=tmp_path,
        cooldown_path=tmp_path / "alert_cooldowns.json",
    )
    svc = db.QuantRadarService(cfg, loader_factory=lambda _s: AuthFailLoader())

    with pytest.raises(FileNotFoundError, match="Expired token"):
        svc.run_cached_backtest("NVDA", timeframe="1d")
    assert calls == ["SPY"]  # Fail-fast: stops before requesting NVDA
    assert closed is True


def test_log_inspector_file_tail_streaming(tmp_path: Path) -> None:
    log_file = tmp_path / "signal_scanner.log"
    lines = [f"2026-12-17 10:00:{i:02d} [INFO] scanner - line {i}" for i in range(40)]
    lines[35] = "2026-12-17 10:00:35 [ERROR] scanner - failed token=my-secret-val"
    lines[38] = "2026-12-17 10:00:38 [INFO] scanner - NVDA BUY ALERT Z=-1.65"
    log_file.write_text("\n".join(lines) + "\n", encoding="utf-8")

    inspector = db.LogInspector(log_dir=tmp_path, secrets=("my-secret-val",))
    res_all = inspector.read_file_logs(lines=3, log_filter="all")
    assert len(res_all.lines) == 3
    assert "NVDA BUY ALERT" in res_all.lines[1]

    res_err = inspector.read_file_logs(lines=5, log_filter="error")
    assert len(res_err.lines) == 1
    assert "my-secret-val" not in res_err.text
    assert "<redacted-secret>" in res_err.text


# ---------------------------------------------------------------------------
# Cooldowns, Portfolio & Dry-Run Scan
# ---------------------------------------------------------------------------


def test_cooldown_list_and_clear(tmp_path: Path) -> None:
    state_path = tmp_path / "alert_cooldowns.json"
    now = datetime(2026, 12, 17, 16, 0, 0, tzinfo=timezone.utc)
    mgr = ss.AlertCooldownManager(cooldown_hours=4.0, state_path=state_path)
    mgr.record_alert("NVDA", "BUY", now_utc=now - timedelta(hours=1))
    mgr.record_alert("AAPL", "EXIT", now_utc=now - timedelta(hours=2))

    active = mgr.list_active(now_utc=now)
    assert [(s, sig) for s, sig, _ in active] == [("AAPL", "EXIT"), ("NVDA", "BUY")]

    removed = mgr.clear_cooldown(symbol="nvda", now_utc=now)
    assert removed == 1
    reloaded = ss.AlertCooldownManager(cooldown_hours=4.0, state_path=state_path)
    assert [(s, sig) for s, sig, _ in reloaded.list_active(now_utc=now)] == [("AAPL", "EXIT")]

    removed_all = reloaded.clear_cooldown(now_utc=now)
    assert removed_all == 1
    assert reloaded.list_active(now_utc=now) == []

    # Cross-process sync: clearing from another manager updates an already-running instance
    scanner_mgr = ss.AlertCooldownManager(cooldown_hours=4.0, state_path=state_path)
    bot_mgr = ss.AlertCooldownManager(cooldown_hours=4.0, state_path=state_path)
    scanner_mgr.record_alert("NVDA", "BUY", now_utc=now - timedelta(minutes=30))
    assert scanner_mgr.can_alert("NVDA", "BUY", now_utc=now) is False
    assert bot_mgr.clear_cooldown(symbol="NVDA", now_utc=now) == 1
    assert scanner_mgr.can_alert("NVDA", "BUY", now_utc=now) is True
    assert scanner_mgr.list_active(now_utc=now) == []


def test_portfolio_embed_and_dry_scan(monkeypatch: pytest.MonkeyPatch) -> None:
    snap = pt.PaperAccountSnapshot(
        equity=102500.0,
        cash=50000.0,
        buying_power=150000.0,
        last_equity=101000.0,
        daily_pnl=1500.0,
        daily_pnl_pct=1.485,
        positions={
            "NVDA": pt.PaperPosition(
                symbol="NVDA",
                qty=15.0,
                market_value=2100.0,
                avg_entry_price=130.0,
                current_price=140.0,
                unrealized_pl=150.0,
                unrealized_plpc=0.0769,
            )
        },
        open_order_symbols=frozenset({"AAPL"}),
    )
    embed = db.build_portfolio_embed(snap)
    assert "$102,500.00" in (embed.fields[0].value or "")
    assert "NVDA" in (embed.fields[1].value or "")
    assert "AAPL" in (embed.fields[2].value or "")

    captured_cmd: list[str] = []

    class FakeProc:
        returncode = 0

        async def communicate(self) -> tuple[bytes, bytes]:
            return b"Scan complete | token=secret-abc", b""

        def kill(self) -> None:
            pass

    async def fake_exec(*cmd: str, **kwargs: object) -> FakeProc:
        captured_cmd.extend(cmd)
        return FakeProc()

    monkeypatch.setattr(asyncio, "create_subprocess_exec", fake_exec)
    scanner_svc = db.DryRunScanService(secrets=("secret-abc",))
    code, out = asyncio.run(scanner_svc.run_dry_scan(timeframe="1h"))
    assert code == 0
    assert "scan" in captured_cmd
    assert "--run-once" in captured_cmd
    assert "--dry-run" in captured_cmd
    assert "secret-abc" not in out
    assert "<redacted-secret>" in out


# ---------------------------------------------------------------------------
# Bot Command Tree Registration
# ---------------------------------------------------------------------------


def test_bot_registers_all_slash_commands(tmp_path: Path) -> None:
    cfg = db.BotConfig(
        bot_token="tok",
        allowed_user_ids=frozenset({12345}),
        data_dir=tmp_path,
        log_dir=tmp_path,
        cooldown_path=tmp_path / "alert_cooldowns.json",
        watchlist_path=tmp_path / "watchlist.json",
    )

    async def _build_and_inspect() -> tuple[dict[str, str], dict[str, str], dict[str, str]]:
        bot = db.SchwabRadarBot(config=cfg)
        try:
            top_cmds: dict[str, str] = {}
            wl_subcmds: dict[str, str] = {}
            ad_subcmds: dict[str, str] = {}
            for cmd in bot.tree.get_commands():
                if isinstance(cmd, app_commands.Command):
                    top_cmds[cmd.name] = cmd.description
                elif isinstance(cmd, app_commands.Group) and cmd.name == "watchlist":
                    for sub in cmd.commands:
                        if isinstance(sub, app_commands.Command):
                            wl_subcmds[sub.name] = sub.description
                elif isinstance(cmd, app_commands.Group) and cmd.name == "autodelete":
                    for sub in cmd.commands:
                        if isinstance(sub, app_commands.Command):
                            ad_subcmds[sub.name] = sub.description
            return top_cmds, wl_subcmds, ad_subcmds
        finally:
            await bot.close()

    commands, wl_subcmds, ad_subcmds = asyncio.run(_build_and_inspect())
    expected = {
        "status",
        "logs",
        "radar",
        "chart",
        "backtest",
        "portfolio",
        "cooldowns",
        "scan-now",
        "restart",
        "language",
    }
    assert set(commands.keys()) == expected
    for name, desc in commands.items():
        assert desc.strip(), f"Command /{name} must have a non-empty description"
    assert set(wl_subcmds.keys()) == {"list", "add", "remove", "reset", "regime"}
    for name, desc in wl_subcmds.items():
        assert desc.strip(), f"Subcommand /watchlist {name} must have a non-empty description"
    assert set(ad_subcmds.keys()) == {"set", "off", "status", "run"}
    for name, desc in ad_subcmds.items():
        assert desc.strip(), f"Subcommand /autodelete {name} must have a non-empty description"


def test_watchlist_service_validation_auth_failfast_and_radar_reload(tmp_path: Path) -> None:
    _seed_synthetic_cache(tmp_path, timeframe="1d")
    wl_path = tmp_path / "watchlist.json"
    cfg = db.BotConfig(
        bot_token="tok",
        allowed_user_ids=frozenset({12345}),
        timeframe="1d",
        regime_mode="fixed",
        watchlist=("SPY", "NVDA"),
        data_dir=tmp_path,
        log_dir=tmp_path,
        cooldown_path=tmp_path / "alert_cooldowns.json",
        watchlist_path=wl_path,
        auto_fetch_missing_cache=False,
        radar_live_quotes=False,
    )

    fetched: list[str] = []

    class FakeLoader:
        def __init__(self, store: dl.MarketDataStore) -> None:
            self.store = store

        def update_symbol_history(
            self,
            symbol: str,
            timeframe: str = "1d",
            extended_hours: bool = False,
            force_full: bool = False,
        ) -> pd.DataFrame:
            fetched.append(symbol)
            if symbol == "BADTICK":
                raise dl.APIResponseError("Symbol not found (token=super-secret-xyz)")
            if symbol == "AUTHFAIL":
                raise dl.AuthenticationError("401 unauthorized (token=super-secret-xyz)")
            df = _make_daily_ohlcv(np.linspace(100.0, 120.0, 320))
            self.store.save(symbol, timeframe, df)
            return df

        def close(self) -> None:
            pass

    svc = db.WatchlistService(
        config=cfg, loader_factory=FakeLoader, secrets=("super-secret-xyz",)
    )
    radar_svc = db.QuantRadarService(config=cfg, loader_factory=FakeLoader)

    # Add mix of valid, already-present, invalid syntax, and API-failing symbols
    res = svc.add_symbols(
        "TSLA, NVDA, ../BAD, BADTICK",
        validate=True,
        updated_by="discord:12345",
    )
    assert res.changed == ("TSLA",)
    assert res.skipped == ("NVDA",)
    assert res.invalid == ("../BAD",)
    assert len(res.failed_validation) == 1
    assert res.failed_validation[0][0] == "BADTICK"
    assert "super-secret-xyz" not in res.failed_validation[0][1]
    assert "<redacted-secret>" in res.failed_validation[0][1]
    assert res.watchlist == ("SPY", "NVDA", "TSLA")
    assert fetched == ["TSLA", "BADTICK"]

    mut_embed = db.build_watchlist_mutation_embed(res)
    assert "TSLA" in (mut_embed.fields[0].value or "")

    # QuantRadarService immediately sees TSLA via hot-reload
    radar_snap = radar_svc.build_radar_snapshot(timeframe="1d")
    assert {r.symbol for r in radar_snap.rows} == {"SPY", "NVDA", "TSLA"}

    # Status embed reflects overlay delta and cache readiness
    status = svc.get_status(timeframe="1d")
    assert status.is_customized is True
    assert status.added_overlay == ("TSLA",)
    assert status.missing_cache_symbols == ()
    status_embed = db.build_watchlist_status_embed(status)
    assert "+TSLA" in (status_embed.fields[1].value or "")

    # AuthenticationError fails fast without continuing to remaining symbols
    fetched.clear()
    auth_res = svc.add_symbols("AUTHFAIL, AMD", validate=True)
    assert auth_res.changed == ()
    assert [sym for sym, _ in auth_res.failed_validation] == ["AUTHFAIL", "AMD"]
    assert all("super-secret-xyz" not in err for _, err in auth_res.failed_validation)
    assert fetched == ["AUTHFAIL"]

    # Remove & reset
    rm_res = svc.remove_symbols("TSLA")
    assert rm_res.changed == ("TSLA",)
    assert rm_res.watchlist == ("SPY", "NVDA")

    reset_res = svc.reset()
    assert reset_res.watchlist == ("SPY", "NVDA")
    assert not wl_path.exists()


# ---------------------------------------------------------------------------
# Auto-Delete Store, Sweeper & Embeds
# ---------------------------------------------------------------------------


def test_parse_duration_seconds() -> None:
    assert db.parse_duration_seconds("1m") == 60
    assert db.parse_duration_seconds("30m") == 1800
    assert db.parse_duration_seconds("24h") == 86400
    assert db.parse_duration_seconds("7d") == 7 * 86400
    assert db.parse_duration_seconds("2w") == 14 * 86400
    assert db.parse_duration_seconds("1d 12h") == 36 * 3600
    assert db.parse_duration_seconds("1H30M") == 5400

    for bad in ("", "   ", "abc", "0h", "30s", "400d", "1h2h", "-5h", "10x"):
        with pytest.raises(ValueError):
            db.parse_duration_seconds(bad)


def test_autodelete_store_persistence(tmp_path: Path) -> None:
    state_path = tmp_path / "autodelete.json"
    store_a = db.AutoDeleteStore(state_path=state_path)
    store_b = db.AutoDeleteStore(state_path=state_path)

    assert store_a.list_rules() == []
    assert store_a.get_rule(123) is None

    created = store_a.set_rule(123, 3600, updated_by="discord:99")
    assert created.channel_id == 123
    assert created.max_age_seconds == 3600
    assert created.enabled is True
    assert state_path.exists()

    # Cross-instance reload
    reloaded = store_b.get_rule(123)
    assert reloaded is not None
    assert reloaded.max_age_seconds == 3600
    assert reloaded.updated_by == "discord:99"

    now = datetime(2026, 12, 18, 12, 0, tzinfo=timezone.utc)
    swept = store_a.record_sweep(123, deleted_count=7, swept_at_utc=now, error="temp err")
    assert swept is not None
    assert swept.last_deleted_count == 7
    assert swept.total_deleted_count == 7
    assert swept.last_error == "temp err"

    # Updating duration preserves total_deleted_count and clears last_error
    updated = store_a.set_rule(123, 7200, updated_by="discord:99")
    assert updated.total_deleted_count == 7
    assert updated.last_error is None

    removed = store_a.remove_rule(123)
    assert removed is not None
    assert store_b.list_rules() == []

    # Corrupted JSON degrades safely
    state_path.write_text("{not valid json", encoding="utf-8")
    corrupt_store = db.AutoDeleteStore(state_path=state_path)
    assert corrupt_store.list_rules() == []


def test_autodelete_manager_sweep_hybrid_and_pinned(tmp_path: Path) -> None:
    now = datetime(2026, 12, 18, 12, 0, tzinfo=timezone.utc)
    state_path = tmp_path / "autodelete.json"
    store = db.AutoDeleteStore(state_path=state_path)
    rule = store.set_rule(555, 3600, updated_by="discord:1")

    class _FakePerms:
        def __init__(
            self,
            *,
            view_channel: bool = True,
            read_message_history: bool = True,
            manage_messages: bool = True,
        ) -> None:
            self.view_channel = view_channel
            self.read_message_history = read_message_history
            self.manage_messages = manage_messages

    class _FakeGuild:
        me = object()

    class _FakeMsg:
        def __init__(
            self,
            msg_id: int,
            created_at: datetime,
            *,
            pinned: bool = False,
        ) -> None:
            self.id = msg_id
            self.created_at = created_at
            self.pinned = pinned
            self.deleted = False

        async def delete(self) -> None:
            self.deleted = True

    class _FakeHTTPResp:
        status = 400
        reason = "Bad Request"

    class _FakeChannel:
        def __init__(
            self,
            messages: list[_FakeMsg],
            *,
            perms: _FakePerms | None = None,
            fail_bulk: bool = False,
        ) -> None:
            self.id = 555
            self.guild = _FakeGuild()
            self._perms = perms or _FakePerms()
            self._messages = messages
            self.fail_bulk = fail_bulk
            self.bulk_deleted_ids: list[int] = []

        def permissions_for(self, member: object) -> _FakePerms:
            return self._perms

        async def history(
            self,
            *,
            limit: int = 100,
            before: datetime | None = None,
            oldest_first: bool = False,
        ) -> AsyncIterator[_FakeMsg]:
            items = [
                m
                for m in self._messages
                if before is None or m.created_at < before
            ]
            for msg in items[:limit]:
                yield msg

        async def delete_messages(
            self,
            msgs: list[_FakeMsg],
            *,
            reason: str | None = None,
        ) -> None:
            if self.fail_bulk:
                raise discord.HTTPException(cast(Any, _FakeHTTPResp()), "bulk failed")
            for m in msgs:
                m.deleted = True
                self.bulk_deleted_ids.append(m.id)

    msgs = [
        _FakeMsg(1, now - timedelta(minutes=10)),  # too new -> ignored
        _FakeMsg(2, now - timedelta(hours=3), pinned=True),  # pinned -> kept
        _FakeMsg(3, now - timedelta(hours=5)),  # <14d -> bulk
        _FakeMsg(4, now - timedelta(days=2)),  # <14d -> bulk
        _FakeMsg(5, now - timedelta(days=20)),  # >=14d -> single
        _FakeMsg(6, now - timedelta(days=25)),  # >=14d -> single
        _FakeMsg(7, now - timedelta(days=30)),  # >=14d -> capped (has_more)
    ]
    channel = _FakeChannel(msgs)
    mgr = db.AutoDeleteManager(
        store,
        max_single_deletes_per_sweep=2,
        single_delete_sleep_seconds=0.0,
    )

    # 1) Dry-run leaves messages untouched and does not update store telemetry
    dry = asyncio.run(mgr.sweep_channel(channel, rule, dry_run=True, now_utc=now))
    assert dry.dry_run is True
    assert dry.scanned_count == 6
    assert dry.skipped_pinned_count == 1
    assert dry.eligible_count == 5
    assert dry.deleted_count == 0
    assert dry.has_more is True
    assert all(not m.deleted for m in msgs)
    reloaded_after_dry = store.get_rule(555)
    assert reloaded_after_dry is not None and reloaded_after_dry.total_deleted_count == 0

    # 2) Live sweep deletes <14d via bulk, >=14d via single up to cap, skips pinned
    live = asyncio.run(mgr.sweep_channel(channel, rule, dry_run=False, now_utc=now))
    assert live.error is None
    assert live.bulk_deleted_count == 2
    assert live.single_deleted_count == 2
    assert live.deleted_count == 4
    assert live.skipped_pinned_count == 1
    assert live.has_more is True
    assert channel.bulk_deleted_ids == [3, 4]
    assert msgs[0].deleted is False
    assert msgs[1].deleted is False
    assert msgs[4].deleted is True
    assert msgs[5].deleted is True
    assert msgs[6].deleted is False
    reloaded = store.get_rule(555)
    assert reloaded is not None and reloaded.total_deleted_count == 4

    # 3) Bulk delete HTTPException falls back cleanly to single deletes
    fb_msgs = [
        _FakeMsg(10, now - timedelta(hours=2)),
        _FakeMsg(11, now - timedelta(hours=4)),
    ]
    fb_channel = _FakeChannel(fb_msgs, fail_bulk=True)
    fb_res = asyncio.run(mgr.sweep_channel(fb_channel, rule, dry_run=False, now_utc=now))
    assert fb_res.error is None
    assert fb_res.bulk_deleted_count == 0
    assert fb_res.single_deleted_count == 2
    assert all(m.deleted for m in fb_msgs)

    # 4) Missing manage_messages permission returns error safely
    no_perm_channel = _FakeChannel(
        [_FakeMsg(20, now - timedelta(hours=2))],
        perms=_FakePerms(manage_messages=False),
    )
    perm_res = asyncio.run(
        mgr.sweep_channel(no_perm_channel, rule, dry_run=False, now_utc=now)
    )
    assert perm_res.error is not None
    assert "manage_messages" in perm_res.error
    assert perm_res.deleted_count == 0


def test_autodelete_embeds_en_and_vi() -> None:
    rule = db.AutoDeleteRule(
        channel_id=555,
        max_age_seconds=86400,
        enabled=True,
        last_sweep_at_utc="2026-12-18T15:00:00+00:00",
        last_deleted_count=3,
        total_deleted_count=12,
    )
    set_en = db.build_autodelete_rule_embed(
        channel_id=555,
        action="set",
        rule=rule,
        missing_permissions=("manage_messages",),
        lang="en",
    )
    set_vi = db.build_autodelete_rule_embed(
        channel_id=555,
        action="set",
        rule=rule,
        lang="vi",
    )
    assert "Auto-Delete Enabled" in (set_en.title or "")
    assert "manage_messages" in (set_en.fields[2].value or "")
    assert "Đã bật Tự Động Xóa" in (set_vi.title or "")

    status_en = db.build_autodelete_status_embed([rule], lang="en")
    status_vi = db.build_autodelete_status_embed([], lang="vi")
    assert "Auto-Delete Rules (1)" in (status_en.title or "")
    assert "12" in (status_en.fields[0].value or "")
    assert "Quy tắc Tự Động Xóa (0)" in (status_vi.title or "")

    sweep = db.AutoDeleteSweepResult(
        channel_id=555,
        max_age_seconds=86400,
        scanned_count=10,
        eligible_count=6,
        deleted_count=4,
        bulk_deleted_count=2,
        single_deleted_count=2,
        skipped_pinned_count=1,
        has_more=True,
    )
    run_en = db.build_autodelete_sweep_embed(sweep, lang="en")
    run_vi = db.build_autodelete_sweep_embed(sweep, lang="vi")
    assert "Auto-Delete Sweep (LIVE)" in (run_en.title or "")
    assert "Bulk (<14d): `2`" in (run_en.fields[1].value or "")
    assert "Quét Tự Động Xóa (LIVE)" in (run_vi.title or "")

    # Backticks inside last_error are neutralized so inline markdown stays valid.
    err_rule = db.AutoDeleteRule(
        channel_id=777,
        max_age_seconds=3600,
        enabled=True,
        last_error="bad `token` value",
    )
    err_status = db.build_autodelete_status_embed([err_rule], lang="en")
    err_field = err_status.fields[0].value or ""
    assert "`bad 'token' value`" in err_field


def test_parse_duration_seconds_localized_error_keys() -> None:
    from radar.i18n import t

    cases = [
        ("", "bot.err.autodelete_duration.empty"),
        ("abc", "bot.err.autodelete_duration.invalid"),
        ("1h2h", "bot.err.autodelete_duration.duplicate_unit"),
        ("0h", "bot.err.autodelete_duration.non_positive"),
        ("30s", "bot.err.autodelete_duration.too_short"),
        ("400d", "bot.err.autodelete_duration.too_long"),
    ]
    for raw, expected_key in cases:
        with pytest.raises(db.DurationParseError) as exc_info:
            db.parse_duration_seconds(raw)
        err = exc_info.value
        assert err.key == expected_key
        assert t(err.key, lang="en", **err.params).strip()
        assert t(err.key, lang="vi", **err.params).strip()


def test_autodelete_manager_sweep_all_stale_rule_and_lifecycle(tmp_path: Path) -> None:
    state_path = tmp_path / "autodelete.json"
    store = db.AutoDeleteStore(state_path=state_path)
    now = datetime(2026, 12, 18, 12, 0, tzinfo=timezone.utc)

    rule_ok = store.set_rule(101, 3600)
    store.set_rule(102, 3600, enabled=False)
    store.set_rule(103, 3600)  # missing history attribute
    store.set_rule(104, 3600)  # removed mid-sweep before delete

    class _FakeMsg:
        def __init__(self, msg_id: int, created_at: datetime) -> None:
            self.id = msg_id
            self.created_at = created_at
            self.pinned = False
            self.deleted = False

        async def delete(self) -> None:
            self.deleted = True

    class _FakeChannel:
        def __init__(self, msgs: list[_FakeMsg], on_history: Any = None) -> None:
            self._msgs = msgs
            self._on_history = on_history

        async def history(
            self,
            *,
            limit: int,
            before: datetime,
            oldest_first: bool = False,
        ) -> AsyncIterator[_FakeMsg]:
            _ = oldest_first
            if self._on_history is not None:
                self._on_history()
            count = 0
            for m in self._msgs:
                if m.created_at < before:
                    yield m
                    count += 1
                    if count >= limit:
                        break

    class _NoHistoryChannel:
        pass

    msg_101 = _FakeMsg(1, now - timedelta(hours=2))
    msg_104 = _FakeMsg(4, now - timedelta(hours=2))
    channels: dict[int, Any] = {
        101: _FakeChannel([msg_101], on_history=lambda: store.remove_rule(104)),
        103: _NoHistoryChannel(),
        104: _FakeChannel([msg_104]),
    }

    class _FakeClient:
        def get_channel(self, channel_id: int) -> Any:
            return channels.get(channel_id)

        async def fetch_channel(self, channel_id: int) -> Any:
            return channels.get(channel_id)

        async def wait_until_ready(self) -> None:
            return None

    mgr = db.AutoDeleteManager(store, sweep_interval_seconds=60, single_delete_sleep_seconds=0.0)
    results = asyncio.run(mgr.sweep_all(_FakeClient(), now_utc=now))
    by_id = {r.channel_id: r for r in results}

    assert 102 not in by_id  # disabled rule skipped
    assert by_id[101].deleted_count == 1
    assert msg_101.deleted is True
    assert by_id[103].error is not None
    assert "history" in by_id[103].error
    # Channel 104 was removed while sweeping 101 -> skipped without deleting msg_104
    assert 104 not in by_id
    assert msg_104.deleted is False

    # Direct sweep_channel with a removed rule also aborts without touching messages
    orphan_msg = _FakeMsg(9, now - timedelta(hours=2))
    orphan_ch = _FakeChannel([orphan_msg])
    store.remove_rule(rule_ok.channel_id)
    aborted = asyncio.run(mgr.sweep_channel(orphan_ch, rule_ok, now_utc=now))
    assert aborted.deleted_count == 0
    assert aborted.error is None
    assert orphan_msg.deleted is False

    # start() / stop() lifecycle is idempotent and cancels cleanly
    async def _exercise_lifecycle() -> None:
        client = _FakeClient()
        mgr.start(client)
        first_task = mgr._task
        assert first_task is not None
        mgr.start(client)
        assert mgr._task is first_task
        await asyncio.sleep(0)
        await mgr.stop()
        assert mgr._task is None
        assert first_task.done()

    asyncio.run(_exercise_lifecycle())


def test_autodelete_target_channel_allowlist_guard(tmp_path: Path) -> None:
    cfg = db.BotConfig(
        bot_token="secret-bot-token",
        allowed_user_ids=frozenset({42}),
        allowed_channel_ids=frozenset({100}),
        data_dir=tmp_path,
        log_dir=tmp_path / "logs",
        cooldown_path=tmp_path / "alert_cooldowns.json",
        watchlist_path=tmp_path / "watchlist.json",
        autodelete_path=tmp_path / "autodelete.json",
    )

    class _FakeResp:
        def __init__(self) -> None:
            self.sent: list[tuple[str, bool]] = []

        async def send_message(self, content: str, *, ephemeral: bool = False) -> None:
            self.sent.append((content, ephemeral))

    class _FakeInteraction:
        def __init__(self, user_id: int, channel_id: int) -> None:
            self.user = type("U", (), {"id": user_id})()
            self.channel_id = channel_id
            self.channel = None
            self.locale = "en-US"
            self.response = _FakeResp()

    async def _run() -> None:
        bot = db.SchwabRadarBot(config=cfg)
        try:
            ad_group = cast(app_commands.Group, bot.tree.get_command("autodelete"))
            set_cmd = cast(app_commands.Command[Any, Any, Any], ad_group.get_command("set"))
            class _FakeTC(discord.TextChannel):
                def __init__(self, channel_id: int) -> None:
                    self.id = channel_id

            disallowed_target = _FakeTC(999)
            interaction = _FakeInteraction(user_id=42, channel_id=100)
            callback = cast(Any, set_cmd.callback)
            await callback(interaction, "24h", disallowed_target)
            assert len(interaction.response.sent) == 1
            msg, ephemeral = interaction.response.sent[0]
            assert ephemeral is True
            assert "⛔" in msg
            assert bot.autodelete_store.get_rule(999) is None
        finally:
            await bot.close()

    asyncio.run(_run())


# ---------------------------------------------------------------------------
# CLI Parameter Parity for Bot Slash Commands
# ---------------------------------------------------------------------------


def test_quant_overrides_validation() -> None:
    cfg = db.BotConfig(
        bot_token="tok",
        allowed_user_ids=frozenset({123}),
    )
    resolved = db.ResolvedQuantParams.from_config(
        cfg,
        db.QuantOverrides(
            regime_symbol="qqq",
            window_type="ROLLING",
            rolling_window=400,
            min_train_bars=200,
            retrain_interval=10,
            kalman_process_var=5e-5,
            kalman_measurement_var=2e-3,
            kalman_zscore_window=15,
            entry_zscore=-2.0,
            exit_zscore=1.5,
        ),
    )
    assert resolved.regime_symbol == "QQQ"
    assert resolved.window_type == "rolling"
    assert resolved.rolling_window == 400
    assert resolved.min_train_bars == 200
    assert resolved.retrain_interval == 10
    assert resolved.kalman_process_var == pytest.approx(5e-5)
    assert resolved.kalman_measurement_var == pytest.approx(2e-3)
    assert resolved.kalman_zscore_window == 15
    assert resolved.entry_zscore == pytest.approx(-2.0)
    assert resolved.exit_zscore == pytest.approx(1.5)

    assert db.QuantOverrides().is_empty() is True
    assert db.QuantOverrides(entry_zscore=-2.0).is_empty() is False

    invalid_cases = [
        db.QuantOverrides(regime_symbol=""),
        db.QuantOverrides(regime_symbol="--bad"),
        db.QuantOverrides(window_type="invalid"),
        db.QuantOverrides(rolling_window=10),
        db.QuantOverrides(min_train_bars=10),
        db.QuantOverrides(retrain_interval=0),
        db.QuantOverrides(kalman_process_var=0.0),
        db.QuantOverrides(kalman_measurement_var=-1.0),
        db.QuantOverrides(kalman_zscore_window=2),
        db.QuantOverrides(entry_zscore=1.5, exit_zscore=1.0),
        db.QuantOverrides(entry_zscore=float("nan")),
    ]
    for bad in invalid_cases:
        with pytest.raises(ValueError):
            db.ResolvedQuantParams.from_config(cfg, bad)


def test_quant_services_accept_cli_parity_overrides(tmp_path: Path) -> None:
    _seed_synthetic_cache(tmp_path, timeframe="1d")
    rng = np.random.default_rng(19)
    qqq_rets = rng.normal(0.0008, 0.008, size=320)
    qqq_close = 380.0 * np.exp(np.cumsum(qqq_rets))
    store = dl.MarketDataStore(data_dir=tmp_path, file_format="parquet")
    store.save("QQQ", "1d", _make_daily_ohlcv(qqq_close))

    cfg = db.BotConfig(
        bot_token="tok",
        allowed_user_ids=frozenset({1}),
        timeframe="1d",
        watchlist=("NVDA", "AAPL"),
        data_dir=tmp_path,
        log_dir=tmp_path,
        cooldown_path=tmp_path / "alert_cooldowns.json",
        watchlist_path=tmp_path / "watchlist.json",
        auto_fetch_missing_cache=False,
        radar_live_quotes=False,
    )
    svc = db.QuantRadarService(config=cfg)
    overrides = db.QuantOverrides(
        regime_symbol="qqq",
        window_type="rolling",
        rolling_window=200,
        min_train_bars=120,
        retrain_interval=15,
        kalman_process_var=2e-4,
        kalman_measurement_var=1.5e-3,
        kalman_zscore_window=15,
        entry_zscore=-2.0,
        exit_zscore=1.5,
    )

    radar_snap = svc.build_radar_snapshot(
        "1d", symbols="AAPL, NVDA", overrides=overrides, lang="en"
    )
    assert radar_snap.regime.symbol == "QQQ"
    assert radar_snap.entry_zscore == pytest.approx(-2.0)
    assert radar_snap.exit_zscore == pytest.approx(1.5)
    assert {r.symbol for r in radar_snap.rows} == {"AAPL", "NVDA"}

    chart_res = svc.render_symbol_chart("NVDA", "1d", overrides=overrides, lang="en")
    assert chart_res.regime.symbol == "QQQ"
    assert chart_res.png_bytes.startswith(b"\x89PNG")

    bt_res = svc.run_cached_backtest(
        "NVDA",
        "1d",
        exit_on_crash=True,
        slippage_bps=12.5,
        overrides=overrides,
        lang="en",
    )
    bt_cfg = bt_res.ab_result.config
    assert bt_cfg.regime_symbol == "QQQ"
    assert bt_cfg.hmm_window_type == "rolling"
    assert bt_cfg.hmm_rolling_window == 200
    assert bt_cfg.hmm_min_train_bars == 120
    assert bt_cfg.hmm_retrain_interval == 15
    assert bt_cfg.kalman_process_var == pytest.approx(2e-4)
    assert bt_cfg.kalman_measurement_var == pytest.approx(1.5e-3)
    assert bt_cfg.kalman_zscore_window == 15
    assert bt_cfg.entry_zscore == pytest.approx(-2.0)
    assert bt_cfg.exit_zscore == pytest.approx(1.5)
    assert bt_cfg.slippage_rate == pytest.approx(12.5 / 10_000.0)
    assert bt_cfg.exit_on_crash_regime is True

    embed_en = db.build_backtest_embed(bt_res, lang="en")
    desc_en = embed_en.description or ""
    assert "QQQ" in desc_en
    assert "-2.00" in desc_en
    assert "+1.50" in desc_en
    assert "rolling/200" in desc_en
    assert "ON" in desc_en

    embed_vi = db.build_backtest_embed(bt_res, lang="vi")
    assert "QQQ" in (embed_vi.description or "")
    assert "Thoát khi sập: `ON`" in (embed_vi.description or "")

    with pytest.raises(ValueError, match="slippage_bps"):
        svc.run_cached_backtest("NVDA", "1d", slippage_bps=-1.0)
    with pytest.raises(ValueError):
        svc.build_radar_snapshot("1d", symbols="--bad-flag")
    with pytest.raises(ValueError):
        svc.render_symbol_chart("../SPY", "1d")
    with pytest.raises(ValueError):
        svc.run_cached_backtest("../SPY", "1d")


def test_dry_run_scan_passes_cli_parity_flags_and_rejects_bad_inputs(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captured_cmds: list[tuple[str, ...]] = []

    class _FakeProc:
        returncode = 0

        async def communicate(self) -> tuple[bytes, bytes]:
            return b"Scan complete", b""

        def kill(self) -> None:
            pass

    async def _fake_exec(*cmd: str, **_kwargs: Any) -> _FakeProc:
        captured_cmds.append(cmd)
        return _FakeProc()

    monkeypatch.setattr(asyncio, "create_subprocess_exec", _fake_exec)
    service = db.DryRunScanService(scanner_script=Path("main.py"))

    code, out = asyncio.run(
        service.run_dry_scan(
            timeframe="15m",
            symbols="spy, qqq",
            provider="alpaca",
            overrides=db.QuantOverrides(
                regime_symbol="qqq",
                window_type="rolling",
                rolling_window=400,
                min_train_bars=200,
                retrain_interval=10,
                kalman_process_var=5e-5,
                kalman_measurement_var=2e-3,
                kalman_zscore_window=15,
                entry_zscore=-2.0,
                exit_zscore=1.5,
            ),
            alert_on_exit=True,
            max_bar_lag=120.0,
        )
    )
    assert code == 0
    assert out == "Scan complete"
    cmd = list(captured_cmds[0])
    for expected_flag in (
        "--timeframe",
        "15m",
        "--provider",
        "alpaca",
        "--symbols",
        "SPY",
        "QQQ",
        "--regime-symbol",
        "QQQ",
        "--window-type",
        "rolling",
        "--rolling-window",
        "400",
        "--min-train-bars",
        "200",
        "--retrain-interval",
        "10",
        "--kalman-q",
        "5e-05",
        "--kalman-r",
        "0.002",
        "--kalman-window",
        "15",
        "--entry-z",
        "-2.0",
        "--exit-z",
        "1.5",
        "--alert-on-exit",
        "--max-bar-lag",
        "120.0",
    ):
        assert expected_flag in cmd
    # Safety invariant: never expose live/paper order flags on Discord /scan-now
    assert "--enable-paper-trade" not in cmd
    assert "--order-notional" not in cmd

    with pytest.raises(ValueError):
        asyncio.run(service.run_dry_scan(symbols="--enable-paper-trade"))
    with pytest.raises(ValueError):
        asyncio.run(
            service.run_dry_scan(
                overrides=db.QuantOverrides(regime_symbol="--bad")
            )
        )
    with pytest.raises(ValueError):
        asyncio.run(service.run_dry_scan(provider="unknown"))
    with pytest.raises(ValueError):
        asyncio.run(service.run_dry_scan(max_bar_lag=-10.0))

    # Inherits BotConfig defaults (--data-dir, --format, --regime-symbol, --entry-z)
    # and catches single-sided exit_z conflict against configured entry_z.
    cfg = db.BotConfig(
        bot_token="tok",
        allowed_user_ids=frozenset({1}),
        data_dir=Path("/tmp/custom-data"),
        file_format="csv",
        regime_symbol="QQQ",
        entry_zscore=-2.2,
        exit_zscore=1.4,
    )
    cfg_service = db.DryRunScanService(scanner_script=Path("main.py"), config=cfg)
    captured_cmds.clear()
    code2, _ = asyncio.run(cfg_service.run_dry_scan(timeframe="1h"))
    assert code2 == 0
    cmd2 = list(captured_cmds[0])
    assert "--data-dir" in cmd2 and "/tmp/custom-data" in cmd2
    assert "--format" in cmd2 and "csv" in cmd2
    assert "--regime-symbol" in cmd2 and "QQQ" in cmd2
    assert "--entry-z" in cmd2 and "-2.2" in cmd2
    assert "--exit-z" in cmd2 and "1.4" in cmd2
    assert "--symbol-params" in cmd2
    assert "--no-symbol-params" not in cmd2

    captured_cmds.clear()
    code3, _ = asyncio.run(
        cfg_service.run_dry_scan(
            timeframe="1h",
            overrides=db.QuantOverrides(entry_zscore=-2.5),
        )
    )
    assert code3 == 0
    cmd3 = list(captured_cmds[0])
    assert "--entry-z" in cmd3 and "-2.5" in cmd3
    assert "--no-symbol-params" in cmd3

    with pytest.raises(ValueError, match="entry_z"):
        asyncio.run(
            cfg_service.run_dry_scan(
                timeframe="1h",
                overrides=db.QuantOverrides(exit_zscore=-2.5),
            )
        )


def test_bot_slash_commands_expose_cli_parity_parameters_within_discord_limits(
    tmp_path: Path,
) -> None:
    cfg = db.BotConfig(
        bot_token="tok",
        allowed_user_ids=frozenset({12345}),
        data_dir=tmp_path,
        log_dir=tmp_path,
        cooldown_path=tmp_path / "alert_cooldowns.json",
        watchlist_path=tmp_path / "watchlist.json",
    )

    async def _inspect() -> dict[str, set[str]]:
        bot = db.SchwabRadarBot(config=cfg)
        try:
            params_by_cmd: dict[str, set[str]] = {}
            for cmd in bot.tree.get_commands():
                if isinstance(cmd, app_commands.Command):
                    params_by_cmd[cmd.name] = {p.name for p in cmd.parameters}
            return params_by_cmd
        finally:
            await bot.close()

    params = asyncio.run(_inspect())
    quant_shared = {
        "regime_symbol",
        "entry_z",
        "exit_z",
        "window_type",
        "rolling_window",
        "min_train_bars",
        "retrain_interval",
        "kalman_q",
        "kalman_r",
        "kalman_window",
    }
    assert {"symbol", "timeframe", "exit_on_crash", "slippage_bps", *quant_shared}.issubset(
        params["backtest"]
    )
    assert {"timeframe", "symbols", *quant_shared}.issubset(params["radar"])
    assert {"symbol", "timeframe", *quant_shared}.issubset(params["chart"])
    assert {
        "timeframe",
        "symbols",
        "provider",
        "alert_on_exit",
        "max_bar_lag",
        *quant_shared,
    }.issubset(params["scan-now"])
    assert "enable_paper_trade" not in params["scan-now"]
    for name, pset in params.items():
        assert len(pset) <= 25, f"Command /{name} exceeds Discord 25-option limit"


def test_quant_auto_regime_radar_chart_backtest_and_watchlist_override(
    tmp_path: Path,
) -> None:
    frames = _build_synthetic_frames()
    store = dl.MarketDataStore(data_dir=tmp_path, file_format="parquet")
    store.save("SPY", "1d", frames["SPY"])
    store.save("XLK", "1d", frames["SPY"])
    store.save("XLF", "1d", frames["SPY"])
    store.save("NVDA", "1d", frames["NVDA"])
    store.save("FIS", "1d", frames["AAPL"])

    cfg = db.BotConfig(
        bot_token="tok",
        allowed_user_ids=frozenset({1}),
        timeframe="1d",
        regime_mode="auto",
        regime_symbol="SPY",
        watchlist=("NVDA", "FIS"),
        data_dir=tmp_path,
        log_dir=tmp_path,
        cooldown_path=tmp_path / "alert_cooldowns.json",
        watchlist_path=tmp_path / "watchlist.json",
        regime_map_path=tmp_path / "regime_map.json",
        auto_fetch_missing_cache=False,
        radar_live_quotes=False,
    )
    quant_svc = db.QuantRadarService(cfg)
    wl_svc = db.WatchlistService(cfg)

    snap = quant_svc.build_radar_snapshot(timeframe="1d")
    assert snap.regime_mode == "auto"
    assert {r.symbol for r in snap.regimes} == {"SPY", "XLK", "XLF"}
    by_sym = {r.symbol: r for r in snap.rows}
    assert by_sym["NVDA"].regime_symbol == "XLK"
    assert by_sym["FIS"].regime_symbol == "XLF"

    embed = db.build_radar_embed(snap)
    assert any("ETF" in (f.value or "") for f in embed.fields)

    chart_fis = quant_svc.render_symbol_chart("FIS", timeframe="1d")
    assert chart_fis.regime.symbol == "XLF"

    bt_nvda = quant_svc.run_cached_backtest("NVDA", timeframe="1d")
    assert bt_nvda.ab_result.config.regime_symbol == "XLK"

    bt_override = quant_svc.run_cached_backtest(
        "NVDA",
        timeframe="1d",
        overrides=db.QuantOverrides(regime_symbol="SPY"),
    )
    assert bt_override.ab_result.config.regime_symbol == "SPY"

    # /watchlist regime override & clear
    set_res = wl_svc.set_symbol_regime("NVDA", "SPY", validate=False, updated_by="discord:1")
    assert set_res.action == "set"
    assert set_res.mapping.regime_symbol == "SPY"
    assert set_res.mapping.source == "override"
    reg_embed = db.build_watchlist_regime_embed(set_res)
    assert "NVDA" in (reg_embed.title or "")

    assert quant_svc.render_symbol_chart("NVDA", timeframe="1d").regime.symbol == "SPY"

    clear_res = wl_svc.clear_symbol_regime("NVDA", updated_by="discord:1")
    assert clear_res.cleared_override is True
    assert clear_res.mapping.regime_symbol == "XLK"
    assert clear_res.mapping.source == "builtin"
    assert quant_svc.render_symbol_chart("NVDA", timeframe="1d").regime.symbol == "XLK"


def test_quant_multi_backtest_and_embed(tmp_path: Path) -> None:
    frames = _build_synthetic_frames()
    store = dl.MarketDataStore(data_dir=tmp_path, file_format="parquet")
    store.save("SPY", "1d", frames["SPY"])
    store.save("XLK", "1d", frames["SPY"])
    store.save("XLF", "1d", frames["SPY"])
    store.save("NVDA", "1d", frames["NVDA"])
    store.save("FIS", "1d", frames["AAPL"])

    cfg = db.BotConfig(
        bot_token="tok",
        allowed_user_ids=frozenset({1}),
        timeframe="1d",
        regime_mode="auto",
        regime_symbol="SPY",
        watchlist=("NVDA", "FIS"),
        data_dir=tmp_path,
        log_dir=tmp_path,
        cooldown_path=tmp_path / "alert_cooldowns.json",
        watchlist_path=tmp_path / "watchlist.json",
        regime_map_path=tmp_path / "regime_map.json",
        auto_fetch_missing_cache=False,
    )
    quant_svc = db.QuantRadarService(cfg)

    # Comma-separated symbols with one missing cache entry (fixed SPY to stay offline).
    multi = quant_svc.run_cached_multi_backtest(
        "NVDA, FIS, MISS",
        timeframe="1d",
        exit_on_crash=True,
        overrides=db.QuantOverrides(regime_symbol="SPY"),
    )
    assert [r.config.target_symbol for r in multi.results] == ["NVDA", "FIS"]
    assert all(r.config.regime_symbol == "SPY" for r in multi.results)
    assert [sym for sym, _ in multi.failed_symbols] == ["MISS"]

    embed = db.build_multi_backtest_embed(multi)
    assert "2 symbols" in (embed.title or "")
    table_val = embed.fields[0].value or ""
    assert "NVDA" in table_val
    assert "FIS" in table_val
    assert "AVG" in table_val
    assert any("MISS" in (f.value or "") for f in embed.fields)

    # Omitting symbols runs active watchlist with auto sector regime mapping.
    wl_multi = quant_svc.run_cached_multi_backtest(None, timeframe="1d")
    assert wl_multi.regime_label == "auto"
    regime_by_sym = {r.config.target_symbol: r.config.regime_symbol for r in wl_multi.results}
    assert regime_by_sym == {"NVDA": "XLK", "FIS": "XLF"}

    # All-failed batch shows red alert embed and empty message.
    empty_res = db.MultiBacktestCommandResult(
        results=(),
        failed_symbols=(("MISS", "missing cache"),),
        timeframe="1d",
        requested_symbols=("MISS",),
        regime_label="SPY",
        window_type="expanding",
        rolling_window=504,
        entry_zscore=-1.5,
        exit_zscore=1.0,
        slippage_bps=5.0,
        exit_on_crash=False,
    )
    from radar.scanner import DISCORD_COLOR_ALERT_RED

    empty_embed = db.build_multi_backtest_embed(empty_res)
    assert empty_embed.color is not None and empty_embed.color.value == DISCORD_COLOR_ALERT_RED
    assert "No symbols succeeded" in (empty_embed.fields[0].value or "")

    # Large 22-symbol batch truncates cleanly on row boundaries and preserves AVG row.
    import radar.backtest as be

    many_results: list[be.ABComparisonResult] = []
    base_res = multi.results[0]
    for i in range(22):
        sym_cfg = be.BacktestConfig(
            target_symbol=f"S{i:02d}", regime_symbol="SPY", timeframe="1d"
        )
        many_results.append(
            be.ABComparisonResult(
                config=sym_cfg,
                aligned_df=base_res.aligned_df,
                eval_start_idx=base_res.eval_start_idx,
                scenario_a=base_res.scenario_a,
                scenario_b=base_res.scenario_b,
                buy_and_hold=base_res.buy_and_hold,
            )
        )
    large_res = db.MultiBacktestCommandResult(
        results=tuple(many_results),
        failed_symbols=(),
        timeframe="1d",
        requested_symbols=tuple(r.config.target_symbol for r in many_results),
        regime_label="SPY",
        window_type="expanding",
        rolling_window=504,
        entry_zscore=-1.5,
        exit_zscore=1.0,
        slippage_bps=5.0,
        exit_on_crash=False,
    )
    large_embed = db.build_multi_backtest_embed(large_res)
    large_table = large_embed.fields[0].value or ""
    assert len(large_table) <= 1024
    assert "more)" in large_table
    assert "AVG" in large_table


def test_params_service_and_slash_commands(tmp_path: Path) -> None:
    _seed_synthetic_cache(tmp_path, timeframe="1d")
    cfg = db.BotConfig(
        bot_token="fake-token",
        allowed_user_ids=frozenset({123}),
        data_dir=tmp_path,
        timeframe="1d",
        watchlist=("NVDA", "AAPL"),
        watchlist_path=tmp_path / "watchlist.json",
        regime_map_path=tmp_path / "regime_map.json",
        symbol_params_path=tmp_path / "symbol_params.json",
        use_symbol_params=True,
        auto_fetch_missing_cache=False,
    )
    svc = db.ParamsService(config=cfg)

    # Initial view returns defaults for active watchlist
    all_view = svc.view_params(timeframe="1d")
    assert len(all_view.resolved_list) == 2
    assert all(r.source == "default" for r in all_view.resolved_list)
    all_embed = db.build_params_view_embed(all_view, lang="en")
    assert "NVDA" in (all_embed.fields[0].value or "")

    # Empty /params set must raise ValueError instead of saving a dummy manual profile
    with pytest.raises(ValueError, match="at least one parameter"):
        svc.set_manual_params("NVDA", timeframe="1d")

    # Manual set persists and shows up in view + QuantRadarService parity
    saved = svc.set_manual_params(
        "NVDA",
        timeframe="1d",
        entry_z=-2.2,
        exit_z=1.4,
        kalman_window=15,
        updated_by="discord:123",
    )
    assert saved.source == "manual"
    set_embed = db.build_params_set_embed(saved, lang="en")
    assert "NVDA" in (set_embed.title or "")

    single_view = svc.view_params("NVDA", timeframe="1d")
    assert single_view.resolved_list[0].source == "manual"
    assert single_view.resolved_list[0].params.entry_zscore == pytest.approx(-2.2)
    single_embed = db.build_params_view_embed(single_view, lang="en")
    assert "-2.20" in (single_embed.fields[2].value or "")

    # QuantRadarService picks up saved manual profile automatically in /radar
    qsvc = db.QuantRadarService(config=cfg)
    snap = qsvc.build_radar_snapshot(timeframe="1d", symbols="NVDA,AAPL")
    row_by_sym = {r.symbol: r for r in snap.rows}
    assert row_by_sym["NVDA"].param_source == "manual"
    assert row_by_sym["NVDA"].entry_zscore == pytest.approx(-2.2)
    assert row_by_sym["AAPL"].param_source == "default"

    # Reset deletes only NVDA[1d]
    sym, tf, removed = svc.reset_params("NVDA", timeframe="1d")
    assert (sym, tf, removed) == ("NVDA", "1d", 1)
    reset_embed = db.build_params_reset_embed(sym, tf, removed, lang="en")
    assert "1" in (reset_embed.description or "")

    # Verify /params group and subcommands are registered on SchwabRadarBot
    bot = db.SchwabRadarBot(config=cfg)
    top_names = {cmd.name for cmd in bot.tree.get_commands()}
    assert "params" in top_names
    params_group = next(
        cmd
        for cmd in bot.tree.get_commands()
        if isinstance(cmd, app_commands.Group) and cmd.name == "params"
    )
    sub_names = {sub.name for sub in params_group.commands}
    assert sub_names == {"view", "tune", "set", "reset"}

    # Row-boundary truncation on large /params view watchlist embed
    many_resolved = tuple(
        dl.ResolvedSymbolParams(
            symbol=f"S{i:02d}",
            timeframe="1d",
            params=dl.KalmanParamSet(),
            source="default",
        )
        for i in range(35)
    )
    many_view = db.SymbolParamsViewResult(
        timeframe="1d",
        symbol=None,
        resolved_list=many_resolved,
        default_params=dl.KalmanParamSet(),
    )
    many_embed = db.build_params_view_embed(many_view, lang="en")
    many_table = many_embed.fields[0].value or ""
    assert len(many_table) <= 1024
    assert "more)" in many_table
    assert "\nS" in many_table


# ---------------------------------------------------------------------------
# Auto-Tune Scheduler (/schedule)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("02:00", (2, 0)),
        ("2:05", (2, 5)),
        ("00:00", (0, 0)),
        ("23:59", (23, 59)),
        (" 18:30 ", (18, 30)),
    ],
)
def test_schedule_parse_time_et_valid(raw: str, expected: tuple[int, int]) -> None:
    assert db.parse_time_et(raw) == expected


@pytest.mark.parametrize(
    ("raw", "expected_key"),
    [
        ("", "bot.err.schedule.time_empty"),
        ("abc", "bot.err.schedule.time_invalid"),
        ("24:00", "bot.err.schedule.time_range"),
        ("12:60", "bot.err.schedule.time_range"),
    ],
)
def test_schedule_parse_time_et_invalid(raw: str, expected_key: str) -> None:
    with pytest.raises(db.ScheduleParseError) as exc_info:
        db.parse_time_et(raw)
    assert exc_info.value.key == expected_key


def test_schedule_compute_next_run_all_frequencies_and_dst() -> None:
    # Daily: before 02:00 ET -> same day; after 02:00 ET -> next day.
    # 2026-01-05 is Monday, EST (UTC-5): 02:00 ET == 07:00 UTC.
    before_utc = datetime(2026, 1, 5, 6, 30, tzinfo=timezone.utc)
    nxt = db.compute_next_run_utc("daily", time_et="02:00", after_utc=before_utc)
    assert nxt == datetime(2026, 1, 5, 7, 0, tzinfo=timezone.utc)

    after_utc = datetime(2026, 1, 5, 7, 0, tzinfo=timezone.utc)
    nxt2 = db.compute_next_run_utc("daily", time_et="02:00", after_utc=after_utc)
    assert nxt2 == datetime(2026, 1, 6, 7, 0, tzinfo=timezone.utc)

    # Weekly: Sunday 02:00 ET from Monday 2026-01-05 -> Sunday 2026-01-11 07:00 UTC.
    nxt_w = db.compute_next_run_utc(
        "weekly", day_of_week="sun", time_et="02:00", after_utc=after_utc
    )
    assert nxt_w == datetime(2026, 1, 11, 7, 0, tzinfo=timezone.utc)

    # Biweekly: initial creation picks nearest Sunday; anchor advances +14 days.
    nxt_bw_init = db.compute_next_run_utc(
        "biweekly", day_of_week="sun", time_et="02:00", after_utc=after_utc
    )
    assert nxt_bw_init == datetime(2026, 1, 11, 7, 0, tzinfo=timezone.utc)
    nxt_bw_next = db.compute_next_run_utc(
        "biweekly",
        day_of_week="sun",
        time_et="02:00",
        after_utc=nxt_bw_init,
        anchor_utc=nxt_bw_init,
    )
    assert nxt_bw_next == datetime(2026, 1, 25, 7, 0, tzinfo=timezone.utc)

    # Monthly clamping: day=31 across Feb 2026 (non-leap -> 28) and Feb 2028 (leap -> 29).
    jan_31 = datetime(2026, 1, 31, 8, 0, tzinfo=timezone.utc)
    feb_2026 = db.compute_next_run_utc(
        "monthly", day_of_month=31, time_et="02:00", after_utc=jan_31
    )
    assert feb_2026 == datetime(2026, 2, 28, 7, 0, tzinfo=timezone.utc)
    jan_31_leap = datetime(2028, 1, 31, 8, 0, tzinfo=timezone.utc)
    feb_2028 = db.compute_next_run_utc(
        "monthly", day_of_month=31, time_et="02:00", after_utc=jan_31_leap
    )
    assert feb_2028 == datetime(2028, 2, 29, 7, 0, tzinfo=timezone.utc)

    # Quarterly: anchor +3 months with clamping.
    q1 = datetime(2026, 1, 31, 7, 0, tzinfo=timezone.utc)
    q2 = db.compute_next_run_utc(
        "quarterly", day_of_month=31, time_et="02:00", after_utc=q1, anchor_utc=q1
    )
    # April has 30 days, EDT (UTC-4) -> 02:00 EDT == 06:00 UTC.
    assert q2 == datetime(2026, 4, 30, 6, 0, tzinfo=timezone.utc)

    # Custom interval: every 10 days.
    c_init = db.compute_next_run_utc(
        "custom", interval_days=10, time_et="02:00", after_utc=after_utc
    )
    assert c_init == datetime(2026, 1, 15, 7, 0, tzinfo=timezone.utc)
    c_next = db.compute_next_run_utc(
        "custom",
        interval_days=10,
        time_et="02:00",
        after_utc=c_init + timedelta(days=12),
        anchor_utc=c_init,
    )
    assert c_next == datetime(2026, 2, 4, 7, 0, tzinfo=timezone.utc)

    # DST Spring Forward (2026-03-08 02:00 EST -> EDT): 03:00 ET is 07:00 UTC.
    pre_dst = datetime(2026, 3, 7, 8, 0, tzinfo=timezone.utc)
    dst_run = db.compute_next_run_utc("daily", time_et="03:00", after_utc=pre_dst)
    assert dst_run == datetime(2026, 3, 8, 7, 0, tzinfo=timezone.utc)

    # DST Fall Back (2026-11-01 02:00 EDT -> EST): 02:00 EST is 07:00 UTC.
    pre_fall = datetime(2026, 10, 31, 8, 0, tzinfo=timezone.utc)
    fall_run = db.compute_next_run_utc("daily", time_et="02:00", after_utc=pre_fall)
    assert fall_run == datetime(2026, 11, 1, 7, 0, tzinfo=timezone.utc)

    # Custom requires interval_days.
    with pytest.raises(db.ScheduleParseError) as exc_info:
        db.compute_next_run_utc("custom", after_utc=after_utc)
    assert exc_info.value.key == "bot.err.schedule.interval_required"


def test_autotune_schedule_store_persistence_and_hot_reload(tmp_path: Path) -> None:
    state_path = tmp_path / "autotune_schedules.json"
    now = datetime(2026, 1, 5, 12, 0, tzinfo=timezone.utc)
    store = db.AutoTuneScheduleStore(state_path=state_path)

    sched = store.upsert_schedule(
        timeframe="1h",
        frequency="weekly",
        day_of_week="sun",
        time_et="02:00",
        objective="sharpe_dd",
        symbols=("NVDA", "aapl"),
        channel_id=123456,
        apply=True,
        refresh_data=True,
        updated_by="discord:99",
        now_utc=now,
    )
    assert sched.timeframe == "1h"
    assert sched.symbols == ("NVDA", "AAPL")
    assert sched.enabled is True
    assert sched.run_count == 0

    # Reload from a second store instance (hot-reload parity).
    store2 = db.AutoTuneScheduleStore(state_path=state_path)
    loaded = store2.get_schedule("1h")
    assert loaded is not None
    assert loaded.channel_id == 123456

    # Pause preserves config; resume recomputes next_run_at_utc if in the past.
    paused = store.set_enabled("1h", False, now_utc=now)
    assert paused is not None and not paused.enabled
    assert store2.get_schedule("1h") is not None
    assert not cast(db.AutoTuneSchedule, store2.get_schedule("1h")).enabled

    resumed = store.set_enabled("1h", True, now_utc=now + timedelta(days=20))
    assert resumed is not None and resumed.enabled
    next_dt = db.parse_iso_datetime(resumed.next_run_at_utc)
    assert next_dt is not None and next_dt > now + timedelta(days=20)

    assert store.remove_schedule("1h") is not None
    assert store.list_schedules() == []

    store.upsert_schedule(timeframe="1h", frequency="daily", now_utc=now)
    store.upsert_schedule(timeframe="1d", frequency="monthly", now_utc=now)
    assert store.clear_all() == 2
    assert store.list_schedules() == []


def test_autotune_scheduler_manager_due_misfire_error_and_dry_run(
    tmp_path: Path,
) -> None:
    store = db.AutoTuneScheduleStore(state_path=tmp_path / "autotune_schedules.json")
    t0 = datetime(2026, 1, 5, 12, 0, tzinfo=timezone.utc)
    store.upsert_schedule(
        timeframe="1h",
        frequency="weekly",
        day_of_week="sun",
        time_et="02:00",
        channel_id=777,
        now_utc=t0,
    )

    calls: list[dict[str, object]] = []
    should_fail = False

    class _FakeParamsService:
        def tune_params(
            self,
            symbol: str | None = None,
            timeframe: str | None = None,
            *,
            objective: str = "sharpe_dd",
            apply: bool = True,
            updated_by: str | None = None,
            lang: str = "en",
            refresh_cache: bool = False,
            preserve_manual: bool | None = None,
            exclude_open_bars: bool = True,
        ) -> db.ParamsTuneCommandResult:
            calls.append(
                {
                    "symbol": symbol,
                    "timeframe": timeframe,
                    "objective": objective,
                    "apply": apply,
                    "updated_by": updated_by,
                    "refresh_cache": refresh_cache,
                    "preserve_manual": preserve_manual,
                    "exclude_open_bars": exclude_open_bars,
                }
            )
            if should_fail:
                raise RuntimeError("boom secret-tok")
            return db.ParamsTuneCommandResult(
                timeframe=timeframe or "1h",
                objective=objective,
                applied=apply,
                results=(),
                failed_symbols=(),
            )

    sent_embeds: list[discord.Embed] = []

    class _FakeChannel:
        async def send(self, *, embed: discord.Embed) -> None:
            sent_embeds.append(embed)

    class _FakeClient:
        def get_channel(self, channel_id: int) -> Any:
            return _FakeChannel() if channel_id == 777 else None

        async def fetch_channel(self, channel_id: int) -> Any:
            return _FakeChannel()

        async def wait_until_ready(self) -> None:
            return None

    mgr = db.AutoTuneSchedulerManager(
        store=store,
        params_service=_FakeParamsService(),
        check_interval_seconds=5,
        secrets=("secret-tok",),
    )

    async def _run() -> None:
        nonlocal should_fail
        client = _FakeClient()

        # Not due yet -> no calls.
        assert await mgr.run_due_schedules(client, now_utc=t0 + timedelta(days=1)) == []
        assert calls == []

        # Misfire catch-up: 30 days late -> runs exactly ONCE, advances next_run > now.
        late = t0 + timedelta(days=30)
        execs = await mgr.run_due_schedules(client, now_utc=late)
        assert len(execs) == 1
        assert len(calls) == 1
        assert calls[0]["refresh_cache"] is True
        assert calls[0]["preserve_manual"] is True
        assert calls[0]["exclude_open_bars"] is True
        assert len(sent_embeds) == 1
        after = store.get_schedule("1h")
        assert after is not None
        assert after.run_count == 1
        assert after.last_run_status == "ok"
        next_after = db.parse_iso_datetime(after.next_run_at_utc)
        assert next_after is not None and next_after > late

        # Dry-run manual execution preserves run_count and next_run_at_utc.
        dry = await mgr.execute_schedule(
            client, after, dry_run=True, is_manual=True, notify=False, now_utc=late
        )
        assert dry.dry_run is True
        assert calls[-1]["apply"] is False
        after_dry = store.get_schedule("1h")
        assert after_dry is not None
        assert after_dry.run_count == 1
        assert after_dry.next_run_at_utc == after.next_run_at_utc

        # Error resilience: records redacted error, sends error embed, advances next_run.
        should_fail = True
        assert next_after is not None
        err_execs = await mgr.run_due_schedules(client, now_utc=next_after + timedelta(minutes=1))
        assert len(err_execs) == 1
        assert err_execs[0].error is not None
        assert "secret-tok" not in err_execs[0].error
        after_err = store.get_schedule("1h")
        assert after_err is not None
        assert after_err.last_run_status == "error"
        assert after_err.run_count == 2
        next_err = db.parse_iso_datetime(after_err.next_run_at_utc)
        assert next_err is not None and next_err > next_after + timedelta(minutes=1)
        assert len(sent_embeds) == 2

        # Lifecycle start/stop is clean and idempotent.
        mgr.start(client)
        mgr.start(client)
        await mgr.stop()

    asyncio.run(_run())


def test_params_service_refresh_cache_and_fallback(tmp_path: Path) -> None:
    _seed_synthetic_cache(tmp_path, timeframe="1d")
    cfg = db.BotConfig(
        bot_token="tok",
        allowed_user_ids=frozenset({1}),
        data_dir=tmp_path,
        timeframe="1d",
        regime_mode="fixed",
        watchlist=("NVDA",),
        watchlist_path=tmp_path / "watchlist.json",
        regime_map_path=tmp_path / "regime_map.json",
        symbol_params_path=tmp_path / "symbol_params.json",
        auto_fetch_missing_cache=False,
    )
    refreshed: list[tuple[str, str]] = []

    class _FakeLoader:
        def update_symbol_history(
            self,
            symbol: str,
            timeframe: str = "1d",
            extended_hours: bool = False,
            force_full: bool = False,
        ) -> pd.DataFrame:
            refreshed.append((symbol, timeframe))
            raise dl.NetworkConnectionError("offline")

        def close(self) -> None:
            return None

    svc = db.ParamsService(config=cfg, loader_factory=lambda _store: _FakeLoader())
    errs = svc._refresh_cached(["SPY", "NVDA"], "1d")
    assert refreshed == [("SPY", "1d"), ("NVDA", "1d")]
    assert set(errs.keys()) == {"SPY", "NVDA"}


def test_schedule_commands_registration_auth_guard_and_embeds(tmp_path: Path) -> None:
    cfg = db.BotConfig(
        bot_token="tok",
        allowed_user_ids=frozenset({1}),
        allowed_channel_ids=frozenset({100}),
        data_dir=tmp_path,
        timeframe="1h",
        autotune_schedule_path=tmp_path / "autotune_schedules.json",
    )

    class _FakeResp:
        def __init__(self) -> None:
            self.sent: list[dict[str, object]] = []
            self.deferred: list[dict[str, object]] = []

        async def send_message(
            self,
            content: str | None = None,
            *,
            embed: discord.Embed | None = None,
            ephemeral: bool = False,
        ) -> None:
            self.sent.append({"content": content, "embed": embed, "ephemeral": ephemeral})

        async def defer(self, *, ephemeral: bool = False, thinking: bool = False) -> None:
            self.deferred.append({"ephemeral": ephemeral, "thinking": thinking})

    class _FakeFollowup:
        def __init__(self) -> None:
            self.sent: list[dict[str, object]] = []

        async def send(
            self,
            content: str | None = None,
            *,
            embed: discord.Embed | None = None,
            ephemeral: bool = False,
        ) -> None:
            self.sent.append({"content": content, "embed": embed, "ephemeral": ephemeral})

    class _FakeUser:
        id = 1

    class _FakeInteraction:
        def __init__(self, channel_id: int) -> None:
            self.user = _FakeUser()
            self.channel_id = channel_id
            self.channel = None
            self.locale = discord.Locale.american_english
            self.response = _FakeResp()
            self.followup = _FakeFollowup()

    async def _run() -> None:
        bot = db.SchwabRadarBot(config=cfg)
        try:
            sched_group = bot.tree.get_command("schedule")
            assert isinstance(sched_group, app_commands.Group)
            sub_names = {sub.name for sub in sched_group.commands}
            assert sub_names == {"set", "status", "pause", "resume", "off", "run"}

            set_cmd = sched_group.get_command("set")
            status_cmd = sched_group.get_command("status")
            pause_cmd = sched_group.get_command("pause")
            resume_cmd = sched_group.get_command("resume")
            off_cmd = sched_group.get_command("off")
            assert isinstance(set_cmd, app_commands.Command)
            assert isinstance(status_cmd, app_commands.Command)
            assert isinstance(pause_cmd, app_commands.Command)
            assert isinstance(resume_cmd, app_commands.Command)
            assert isinstance(off_cmd, app_commands.Command)

            # Reject channel outside allowlist.
            class _FakeTC(discord.TextChannel):
                def __init__(self, channel_id: int) -> None:
                    self.id = channel_id

            ix_denied = _FakeInteraction(channel_id=100)
            await cast(Any, set_cmd.callback)(
                ix_denied, frequency="weekly", notify=True, channel=_FakeTC(999)
            )
            assert ix_denied.response.sent
            assert ix_denied.response.sent[0]["ephemeral"] is True
            assert "⛔" in str(ix_denied.response.sent[0]["content"])
            assert bot.autotune_schedule_store.get_schedule("1h") is None

            # Reject missing channel when notify=True and interaction.channel is None.
            ix_no_chan = _FakeInteraction(channel_id=100)
            await cast(Any, set_cmd.callback)(
                ix_no_chan, frequency="weekly", notify=True, channel=None
            )
            assert ix_no_chan.response.sent
            assert ix_no_chan.response.sent[0]["ephemeral"] is True
            assert bot.autotune_schedule_store.get_schedule("1h") is None

            # Invalid time_et returns immediate ephemeral error without deferring.
            ix_bad_time = _FakeInteraction(channel_id=100)
            await cast(Any, set_cmd.callback)(
                ix_bad_time, frequency="weekly", time_et="25:99", notify=False
            )
            assert ix_bad_time.response.sent and not ix_bad_time.response.deferred
            assert ix_bad_time.response.sent[0]["ephemeral"] is True

            # Pause on missing timeframe returns "Not Found" title (not "Removed").
            ix_pause_missing = _FakeInteraction(channel_id=100)
            await cast(Any, pause_cmd.callback)(ix_pause_missing, timeframe="1h")
            assert ix_pause_missing.response.deferred
            missing_embed = cast(discord.Embed, ix_pause_missing.followup.sent[0]["embed"])
            assert "Not Found" in (missing_embed.title or "")

            # Silent schedule (notify=False) defers, succeeds, and persists.
            ix_ok = _FakeInteraction(channel_id=100)
            await cast(Any, set_cmd.callback)(
                ix_ok, frequency="biweekly", day_of_week="sun", time_et="02:00", notify=False
            )
            assert ix_ok.response.deferred
            assert ix_ok.followup.sent
            saved = bot.autotune_schedule_store.get_schedule("1h")
            assert saved is not None
            assert saved.frequency == "biweekly"
            assert saved.channel_id is None

            # status -> pause -> resume -> off flow.
            ix_status = _FakeInteraction(channel_id=100)
            await cast(Any, status_cmd.callback)(ix_status)
            assert ix_status.response.deferred
            status_embed = cast(discord.Embed, ix_status.followup.sent[0]["embed"])
            assert "1h" in (status_embed.fields[0].name or "")

            ix_pause = _FakeInteraction(channel_id=100)
            await cast(Any, pause_cmd.callback)(ix_pause, timeframe="1h")
            assert ix_pause.response.deferred
            paused = bot.autotune_schedule_store.get_schedule("1h")
            assert paused is not None and not paused.enabled

            ix_resume = _FakeInteraction(channel_id=100)
            await cast(Any, resume_cmd.callback)(ix_resume, timeframe="1h")
            assert ix_resume.response.deferred
            resumed = bot.autotune_schedule_store.get_schedule("1h")
            assert resumed is not None and resumed.enabled

            ix_off = _FakeInteraction(channel_id=100)
            await cast(Any, off_cmd.callback)(ix_off, timeframe="1h")
            assert ix_off.response.deferred
            assert bot.autotune_schedule_store.get_schedule("1h") is None

            # Localized embeds render cleanly for EN & VI.
            for lang in ("en", "vi"):
                e_mut = db.build_schedule_mutation_embed(
                    action="set", timeframe="1h", schedule=saved, lang=lang
                )
                e_nf = db.build_schedule_mutation_embed(
                    action="pause", timeframe="1h", schedule=None, lang=lang
                )
                e_status = db.build_schedule_status_embed([saved], lang=lang)
                e_empty = db.build_schedule_status_embed([], lang=lang)
                e_rep = db.build_scheduled_tune_report_embed(
                    db.ScheduledTuneExecution(schedule=saved, error="err"), lang=lang
                )
                assert e_mut.title and e_nf.title and e_status.title and e_empty.description and e_rep.title
        finally:
            await bot.close()

    asyncio.run(_run())


def test_autotune_scheduler_skips_if_paused_before_lock(tmp_path: Path) -> None:
    store = db.AutoTuneScheduleStore(state_path=tmp_path / "autotune_schedules.json")
    t0 = datetime(2026, 1, 5, 12, 0, tzinfo=timezone.utc)
    sched = store.upsert_schedule(
        timeframe="1h",
        frequency="daily",
        time_et="02:00",
        now_utc=t0,
    )
    called = False

    class _FakeParamsService:
        def tune_params(
            self,
            symbol: str | None = None,
            timeframe: str | None = None,
            *,
            objective: str = "sharpe_dd",
            apply: bool = True,
            updated_by: str | None = None,
            lang: str = "en",
            refresh_cache: bool = False,
            preserve_manual: bool | None = None,
            exclude_open_bars: bool = True,
        ) -> db.ParamsTuneCommandResult:
            nonlocal called
            called = True
            return db.ParamsTuneCommandResult(
                timeframe=timeframe or "1h",
                objective=objective,
                applied=apply,
                results=(),
                failed_symbols=(),
            )

    mgr = db.AutoTuneSchedulerManager(
        store=store,
        params_service=_FakeParamsService(),
        check_interval_seconds=5,
    )

    async def _run() -> None:
        store.set_enabled("1h", False, now_utc=t0)
        exec_res = await mgr.execute_schedule(
            client=object(),
            schedule=sched,
            dry_run=False,
            is_manual=False,
            notify=False,
            now_utc=t0 + timedelta(days=2),
        )
        assert not called
        assert exec_res.tune_result is None
        assert not exec_res.schedule.enabled

    asyncio.run(_run())


def test_tune_watchlist_exclude_open_bars_drops_in_progress_1h_bar(
    tmp_path: Path,
) -> None:
    from radar.backtest import AutoTuneConfig, tune_watchlist_params

    # Build 260 synthetic RTH 1h bars aligned to America/New_York opens (09:30..15:30 ET).
    et_dates = pd.bdate_range("2026-01-05", periods=40)
    timestamps: list[pd.Timestamp] = []
    for d in et_dates:
        for h in (9, 10, 11, 12, 13, 14, 15):
            ts_et = pd.Timestamp(
                year=d.year, month=d.month, day=d.day, hour=h, minute=30, tz="America/New_York"
            )
            timestamps.append(ts_et.tz_convert("UTC"))
    idx = pd.DatetimeIndex(timestamps, name="timestamp")
    n = len(idx)
    rng = np.random.default_rng(11)
    spy_close = 500.0 * np.exp(np.cumsum(rng.normal(0.0002, 0.003, size=n)))
    nvda_close = 120.0 * np.exp(np.cumsum(rng.normal(0.0003, 0.008, size=n)))

    data_store = dl.MarketDataStore(data_dir=tmp_path, file_format="parquet")
    for sym, closes in (("SPY", spy_close), ("NVDA", nvda_close)):
        df = pd.DataFrame(
            {
                "open": closes * 0.999,
                "high": closes * 1.002,
                "low": closes * 0.998,
                "close": closes,
                "volume": np.full(n, 500_000.0),
            },
            index=idx,
        )
        data_store.save(sym, "1h", df)

    # Last bar opens at 15:30 ET (closes at 16:00 ET). Check at 15:45 ET -> excluded.
    last_open_et = idx[-1].tz_convert("America/New_York")
    mid_bar_utc = (last_open_et + timedelta(minutes=15)).tz_convert("UTC").to_pydatetime()

    cfg = AutoTuneConfig(
        timeframe="1h",
        data_dir=tmp_path,
        file_format="parquet",
        hmm_min_train_bars=60,
        min_train_bars=60,
        min_val_bars=30,
        kalman_process_vars=(1e-4,),
        kalman_zscore_windows=(20,),
        entry_zscores=(-1.5,),
        exit_zscores=(1.0,),
    )
    res_all, fail_all = tune_watchlist_params(
        ["NVDA"],
        config=cfg,
        default_regime="SPY",
        regime_override="SPY",
        apply=False,
        exclude_open_bars=False,
        now_utc=mid_bar_utc,
    )
    res_closed, fail_closed = tune_watchlist_params(
        ["NVDA"],
        config=cfg,
        default_regime="SPY",
        regime_override="SPY",
        apply=False,
        exclude_open_bars=True,
        now_utc=mid_bar_utc,
    )
    assert not fail_all and not fail_closed
    assert res_all[0].total_bars == n
    assert res_closed[0].total_bars == n - 1


def test_radar_live_quotes_guard_parity_and_embed_formatting(tmp_path: Path) -> None:
    _seed_synthetic_cache(tmp_path, timeframe="1d")
    store = dl.MarketDataStore(data_dir=tmp_path, file_format="parquet")
    frames = _build_synthetic_frames()
    store.save("XLK", "1d", frames["SPY"])

    class _FakeQuoteLoader:
        def __init__(self) -> None:
            self.refreshed: list[str] = []
            self.raise_on_quotes = False

        def update_symbol_history(
            self,
            symbol: str,
            timeframe: str = "1d",
            extended_hours: bool = False,
            force_full: bool = False,
        ) -> pd.DataFrame:
            self.refreshed.append(symbol)
            return frames.get(symbol, frames["SPY"])

        def get_realtime_quotes(self, symbols: list[str] | tuple[str, ...]) -> pd.DataFrame:
            if self.raise_on_quotes:
                raise dl.NetworkConnectionError("simulated timeout")
            return pd.DataFrame(
                [
                    {
                        "symbol": "NVDA",
                        "last_price": 137.53,
                        "net_percent_change": -3.41,
                        "quote_time": pd.Timestamp("2026-12-21T16:30:00Z"),
                    },
                    {
                        "symbol": "AAPL",
                        "last_price": 215.10,
                        "net_percent_change": -0.001,
                        "quote_time": pd.Timestamp("2026-12-21T16:30:00Z"),
                    },
                ]
            )

    fake_loader = _FakeQuoteLoader()
    cfg = db.BotConfig(
        bot_token="tok",
        allowed_user_ids=frozenset({1}),
        timeframe="1d",
        regime_mode="auto",
        regime_symbol="SPY",
        watchlist=("NVDA", "AAPL"),
        data_dir=tmp_path,
        log_dir=tmp_path,
        cooldown_path=tmp_path / "alert_cooldowns.json",
        regime_map_path=tmp_path / "regime_map.json",
        auto_fetch_missing_cache=False,
        radar_live_quotes=True,
        earnings_blackout_enabled=False,
        news_guard_enabled=False,
    )
    svc = db.QuantRadarService(cfg, loader_factory=lambda _store: fake_loader)

    # Test real CrashGuard parity: synthetic NVDA ends with sharp dip -> shock_cooldown
    snap_shock = svc.build_radar_snapshot(timeframe="1d", lang="vi")
    assert snap_shock.live_quotes_used is True
    by_sym_shock = {r.symbol: r for r in snap_shock.rows}
    assert by_sym_shock["NVDA"].gate_status == "BLOCKED_SHOCK"
    assert (by_sym_shock["NVDA"].gate_reason or "").startswith("shock_cooldown")

    # Isolate live_gap_down (-3.41% <= -3.0%): set final bar's open=prev_close so OHLCV gap_down is false
    nvda_gap_df = frames["NVDA"].copy()
    prev_c = float(nvda_gap_df["close"].iloc[-2])
    open_vals = nvda_gap_df["open"].to_numpy(copy=True)
    open_vals[-1] = prev_c
    nvda_gap_df["open"] = open_vals
    store.save("NVDA", "1d", nvda_gap_df)

    from radar.quant import CrashGuardConfig

    cfg_gap = db.BotConfig(
        bot_token="tok",
        allowed_user_ids=frozenset({1}),
        timeframe="1d",
        regime_mode="auto",
        regime_symbol="SPY",
        watchlist=("NVDA", "AAPL"),
        data_dir=tmp_path,
        log_dir=tmp_path,
        cooldown_path=tmp_path / "alert_cooldowns.json",
        regime_map_path=tmp_path / "regime_map.json",
        auto_fetch_missing_cache=False,
        radar_live_quotes=True,
        crash_guard=CrashGuardConfig(
            shock_atr_mult=99.0,
            shock_volume_mult=99.0,
            market_shock_1bar_pct=0.99,
            market_shock_3bar_pct=0.99,
            shock_cooldown_bars=0,
            shock_gap_down_pct=0.03,
        ),
        earnings_blackout_enabled=False,
        news_guard_enabled=False,
    )
    svc_gap = db.QuantRadarService(cfg_gap, loader_factory=lambda _store: fake_loader)

    snap = svc_gap.build_radar_snapshot(timeframe="1d", lang="vi")
    assert snap.live_quotes_used is True
    by_sym = {r.symbol: r for r in snap.rows}
    nvda = by_sym["NVDA"]
    assert nvda.live_price == 137.53
    assert nvda.daily_change_pct == -3.41
    # NVDA ended with sharp dip -> Z <= -1.5, blocked by live_gap_down (-3.41% <= -3.0%)
    assert nvda.gate_status == "BLOCKED_SHOCK"
    assert nvda.gate_reason == "live_gap_down"

    embed_vi = db.build_radar_embed(snap, lang="vi")
    field_values = [f.value or "" for f in embed_vi.fields]
    table_field = next(v for v in field_values if v.startswith("```text"))
    code_body = table_field.removeprefix("```text\n").removesuffix("\n```")
    for line in code_body.splitlines():
        assert len(line) <= 58, f"Table line too wide ({len(line)} chars): {line!r}"
    assert "BLK:GAP" in code_body
    assert "-0.00%" not in code_body
    assert any("Shock Guard" in v and "-3.41%" in v for v in field_values)
    assert "Live" in (embed_vi.footer.text or "")

    # English parity check
    embed_en = db.build_radar_embed(snap, lang="en")
    en_values = [f.value or "" for f in embed_en.fields]
    assert any("Shock Guard" in v and "-3.41%" in v for v in en_values)

    # Refresh=True triggers incremental update for watchlist + regime ETFs
    snap_refresh = svc.build_radar_snapshot(timeframe="1d", refresh=True)
    assert snap_refresh.bars_refreshed is True
    assert set(["SPY", "XLK", "NVDA", "AAPL"]).issubset(set(fake_loader.refreshed))

    # Graceful fallback on live quote error
    fake_loader.raise_on_quotes = True
    snap_offline = svc.build_radar_snapshot(timeframe="1d")
    assert snap_offline.live_quotes_used is False
    offline_embed = db.build_radar_embed(snap_offline, lang="vi")
    assert "Cache" in (offline_embed.footer.text or "")


def test_radar_gate_earnings_news_cooldown_and_buy_ready(tmp_path: Path) -> None:
    _seed_synthetic_cache(tmp_path, timeframe="1d")
    frames = _build_synthetic_frames()

    class _NoQuoteLoader:
        def update_symbol_history(
            self,
            symbol: str,
            timeframe: str = "1d",
            extended_hours: bool = False,
            force_full: bool = False,
        ) -> pd.DataFrame:
            return frames["SPY"]

        def get_realtime_quotes(self, symbols: list[str] | tuple[str, ...]) -> pd.DataFrame:
            return pd.DataFrame(
                [
                    {"symbol": "NVDA", "last_price": 140.0, "net_percent_change": -0.5},
                ]
            )

    cfg = db.BotConfig(
        bot_token="tok",
        allowed_user_ids=frozenset({1}),
        timeframe="1d",
        regime_mode="fixed",
        regime_symbol="SPY",
        watchlist=("NVDA",),
        data_dir=tmp_path,
        log_dir=tmp_path,
        cooldown_path=tmp_path / "alert_cooldowns.json",
        auto_fetch_missing_cache=False,
        radar_live_quotes=True,
        earnings_blackout_enabled=False,
        news_guard_enabled=False,
    )
    cooldown = ss.AlertCooldownManager(
        cooldown_hours=4.0,
        state_path=tmp_path / "alert_cooldowns.json",
    )
    ref_utc = datetime(2026, 12, 21, 16, 30, tzinfo=timezone.utc)
    cooldown.record_alert("NVDA", "BUY", now_utc=ref_utc - timedelta(minutes=30))

    svc = db.QuantRadarService(
        cfg,
        loader_factory=lambda _store: _NoQuoteLoader(),
        cooldown_manager=cooldown,
    )
    snap_cd = svc.build_radar_snapshot(timeframe="1d", now_utc=ref_utc)
    nvda_cd = snap_cd.rows[0]
    assert nvda_cd.gate_status in {"COOLDOWN", "BLOCKED_HMM", "BLOCKED_SHOCK"}

    # Directly verify embed reason rendering for every gate status
    sample_rows = (
        db.RadarSymbolRow(
            symbol="AAA",
            status="OK",
            close_price=100.0,
            kalman_trend=102.0,
            kalman_zscore=-1.70,
            regime_symbol="XLK",
            regime=1,
            gate_status="BUY",
        ),
        db.RadarSymbolRow(
            symbol="BBB",
            status="OK",
            close_price=100.0,
            kalman_trend=102.0,
            kalman_zscore=-1.80,
            regime_symbol="SPY",
            regime=2,
            gate_status="BLOCKED_HMM",
            gate_reason="hmm_crash",
        ),
        db.RadarSymbolRow(
            symbol="CCC",
            status="OK",
            close_price=100.0,
            kalman_trend=102.0,
            kalman_zscore=-1.90,
            regime_symbol="XLK",
            regime=1,
            gate_status="BLOCKED_EARNINGS",
            gate_reason="earnings_blackout",
            gate_detail="earnings_in_1d (2026-12-22)",
        ),
        db.RadarSymbolRow(
            symbol="DDD",
            status="OK",
            close_price=100.0,
            kalman_trend=102.0,
            kalman_zscore=-1.60,
            regime_symbol="XLK",
            regime=1,
            gate_status="BLOCKED_NEWS",
            gate_reason="bad_news:DDD",
            gate_detail="SEC investigation opened",
        ),
        db.RadarSymbolRow(
            symbol="EEE",
            status="OK",
            close_price=100.0,
            kalman_trend=102.0,
            kalman_zscore=-1.55,
            regime_symbol="XLK",
            regime=1,
            gate_status="COOLDOWN",
            gate_reason="cooldown",
            gate_detail="3600",
        ),
    )
    fake_regime = ss.RegimeSnapshot(
        symbol="SPY",
        bar_timestamp=pd.Timestamp("2026-12-21T15:30:00Z"),
        regime=2,
        label="State 2",
        prob_calm=0.0,
        prob_noisy=0.0,
        prob_crash=1.0,
    )
    custom_snap = db.RadarSnapshot(
        timeframe="1h",
        generated_at_utc=ref_utc,
        regime=fake_regime,
        rows=sample_rows,
        entry_zscore=-1.5,
        exit_zscore=1.0,
        regimes=(fake_regime,),
        regime_mode="auto",
        live_quotes_used=True,
    )
    embed = db.build_radar_embed(custom_snap, lang="vi")
    joined = "\n".join(f.value or "" for f in embed.fields)
    for token in ("BUY", "BLK:HMM", "BLK:ERN", "BLK:NWS", "COOLDWN"):
        assert token in joined
    assert "SEC investigation opened" in joined
    assert "earnings_in_1d" in joined
    assert "1h" in joined

    # Verify macro bad news parity (SPY headline blocks individual BUY candidate)
    macro_news = {
        "SPY": dl.NewsRiskAssessment(
            symbol="SPY",
            score=5,
            is_high_risk=True,
            is_critical=True,
            top_headline="Emergency Fed rate hike shock",
            matched_keywords=("fed", "shock"),
            article_count=1,
            published_at_utc=ref_utc,
            source="mock",
        )
    }
    macro_gate = svc._evaluate_radar_row_gate(
        symbol="NVDA",
        regime=ss.RegimeSnapshot(
            symbol="XLK",
            bar_timestamp=pd.Timestamp("2026-12-21T15:30:00Z"),
            regime=1,
            label="State 1",
            prob_calm=0.0,
            prob_noisy=0.99,
            prob_crash=0.01,
        ),
        zscore=-1.75,
        entry_zscore=-1.5,
        exit_zscore=1.0,
        shock_cooldown_active=False,
        shock_reason="",
        daily_change_pct=-0.5,
        ref_utc=ref_utc,
        allow_network=False,
        news_assessments=macro_news,
        default_regime_symbol="SPY",
    )
    assert macro_gate == ("BLOCKED_NEWS", "bad_news:SPY", "Emergency Fed rate hike shock")


def test_holdings_service_commands_and_radar_bull_ride_embed(tmp_path: Path) -> None:
    """Verify /holdings list|add|remove|clear and /radar BULL_RIDE rendering."""
    cfg = db.BotConfig(
        bot_token="tok",
        allowed_user_ids=frozenset({42}),
        data_dir=tmp_path,
        timeframe="1h",
        holdings_path=tmp_path / "holdings.json",
    )
    svc = db.HoldingsService(config=cfg)

    # Add single symbol with entry_price and note (validate=False for offline speed)
    res_add = svc.add_symbols(
        "nvda",
        entry_price=125.5,
        note="core long",
        validate=False,
        updated_by="discord:42",
        lang="vi",
    )
    assert res_add.changed == ("NVDA",)
    assert len(res_add.holdings) == 1
    assert res_add.holdings[0].avg_entry_price == pytest.approx(125.5)

    # Multi-symbol with entry_price raises localized error
    with pytest.raises(ValueError):
        svc.add_symbols("AAPL, MSFT", entry_price=200.0, validate=False, lang="en")

    # Status snapshot & embed
    snap = svc.get_status()
    assert len(snap.holdings) == 1
    status_embed = db.build_holdings_status_embed(snap, lang="vi")
    assert "NVDA" in "\n".join(f.value or "" for f in status_embed.fields)

    # Remove & Clear
    res_rem = svc.remove_symbols("NVDA, UNKNOWN")
    assert res_rem.changed == ("NVDA",)
    assert res_rem.skipped == ("UNKNOWN",)
    svc.add_symbols("AAPL, AMD", validate=False)
    res_clr = svc.clear()
    assert res_clr.cleared_count == 2
    assert not (tmp_path / "holdings.json").exists()

    # Verify /holdings command group registration on SchwabRadarBot
    async def _check_tree() -> None:
        bot = db.SchwabRadarBot(config=cfg)
        try:
            grp = bot.tree.get_command("holdings")
            assert isinstance(grp, app_commands.Group)
            assert {c.name for c in grp.commands} == {"list", "add", "remove", "clear"}
        finally:
            await bot.close()

    asyncio.run(_check_tree())

    # Verify /radar embed renders RIDE note and localized Bull Profit-Ride explanation
    fake_regime = ss.RegimeSnapshot(
        symbol="SPY",
        bar_timestamp=pd.Timestamp("2026-12-21T15:30:00Z"),
        regime=0,
        label="State 0",
        prob_calm=0.92,
        prob_noisy=0.06,
        prob_crash=0.02,
    )
    ride_row = db.RadarSymbolRow(
        symbol="NVDA",
        status="OK",
        close_price=140.0,
        kalman_trend=136.0,
        kalman_zscore=1.35,
        deviation_pct=2.94,
        bar_timestamp=pd.Timestamp("2026-12-21T15:30:00Z"),
        regime_symbol="XLK",
        regime=0,
        regime_allows_long=True,
        entry_zscore=-1.5,
        exit_zscore=1.75,
        base_exit_zscore=1.0,
        bull_exit_active=True,
        is_owned=True,
        gate_status="BULL_RIDE",
    )
    radar_snap = db.RadarSnapshot(
        timeframe="1h",
        generated_at_utc=datetime(2026, 12, 21, 15, 31, tzinfo=timezone.utc),
        regime=fake_regime,
        rows=(ride_row,),
        entry_zscore=-1.5,
        exit_zscore=1.0,
        regimes=(fake_regime,),
        regime_mode="auto",
    )
    ride_embed_vi = db.build_radar_embed(radar_snap, lang="vi")
    joined_vi = "\n".join(f.value or "" for f in ride_embed_vi.fields)
    assert "RIDE" in joined_vi
    assert "+1.75" in joined_vi
    assert "gồng lời" in joined_vi


def test_dry_scan_bull_exit_cli_flags_and_radar_sector_news_parity(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """DryRunScanService forwards bull-exit CLI flags; /radar queries sector ETF news."""
    captured_cmds: list[tuple[str, ...]] = []

    class _FakeProc:
        returncode = 0

        async def communicate(self) -> tuple[bytes, bytes]:
            return (b"ok", b"")

        def kill(self) -> None:
            pass

    async def _fake_exec(*cmd: str, **kwargs: object) -> _FakeProc:
        captured_cmds.append(cmd)
        return _FakeProc()

    monkeypatch.setattr(asyncio, "create_subprocess_exec", _fake_exec)
    dry_svc = db.DryRunScanService(secrets=())
    code, out = asyncio.run(
        dry_svc.run_dry_scan(
            timeframe="1h",
            bull_exit=False,
            bull_exit_boost=1.25,
        )
    )
    assert code == 0 and out == "ok"
    assert "--no-bull-exit" in captured_cmds[0]
    boost_idx = captured_cmds[0].index("--bull-exit-boost")
    assert captured_cmds[0][boost_idx + 1] == "1.25"

    # /radar queries sector ETF (XLK) alongside SPY when an owned symbol is in exit/ride zone
    rng = np.random.default_rng(77)
    base_closes = 100.0 * np.exp(np.cumsum(rng.normal(0.0006, 0.0018, size=100)))
    base_closes[-1] = base_closes[-2] * 1.005
    idx = pd.date_range("2026-01-02 14:30", periods=100, freq="h", tz="UTC")

    def _ohlcv(closes: np.ndarray) -> pd.DataFrame:
        return pd.DataFrame(
            {
                "open": closes,
                "high": closes * 1.002,
                "low": closes * 0.998,
                "close": closes,
                "volume": np.full(len(closes), 1_000_000.0),
            },
            index=idx,
        )

    store = dl.MarketDataStore(data_dir=tmp_path, file_format="parquet")
    spy_df = _ohlcv(np.linspace(500.0, 520.0, 100))
    store.save("SPY", "1h", spy_df)
    store.save("XLK", "1h", spy_df)
    store.save("NVDA", "1h", _ohlcv(base_closes))

    queried_news_syms: list[list[str]] = []

    class _FakeNewsMonitor(dl.NewsRiskMonitor):
        def assess_symbols(
            self,
            symbols: Sequence[str],
            *,
            now_utc: datetime | None = None,
            lookback_hours: float = 12.0,
            severity_threshold: int = 3,
        ) -> dict[str, dl.NewsRiskAssessment]:
            queried_news_syms.append(list(symbols))
            return {}

    class _FakeQuoteLoader:
        def get_realtime_quotes(self, symbols: Sequence[str]) -> pd.DataFrame:
            return pd.DataFrame(
                {"last_price": [float(base_closes[-1])], "net_percent_change": [0.5]},
                index=pd.Index(["NVDA"], name="symbol"),
            )

        def update_symbol_history(
            self,
            symbol: str,
            timeframe: str = "1d",
            extended_hours: bool = False,
            force_full: bool = False,
        ) -> pd.DataFrame:
            return spy_df

        def close(self) -> None:
            pass

    holdings_path = tmp_path / "holdings.json"
    dl.HoldingsStore(state_path=holdings_path).add_symbols(["NVDA"], avg_entry_price=98.0)

    cfg = db.BotConfig(
        bot_token="tok",
        allowed_user_ids=frozenset({1}),
        data_dir=tmp_path,
        timeframe="1h",
        regime_mode="auto",
        hmm_vol_window=15,
        hmm_min_train_bars=50,
        hmm_retrain_interval=10,
        holdings_path=holdings_path,
        radar_live_quotes=True,
    )
    q_svc = db.QuantRadarService(
        config=cfg,
        loader_factory=lambda _s: _FakeQuoteLoader(),
        news_monitor=_FakeNewsMonitor(cache_path=tmp_path / "news.json"),
    )
    ref_utc = ss.get_bar_close_time_utc(idx[-1], "1h") + timedelta(seconds=10)
    snap = q_svc.build_radar_snapshot(timeframe="1h", now_utc=ref_utc, symbols="NVDA")
    assert queried_news_syms
    assert "NVDA" in queried_news_syms[0]
    assert "XLK" in queried_news_syms[0]
    assert "SPY" in queried_news_syms[0]
    assert snap.rows[0].symbol == "NVDA"








