"""Unit tests for discord_bot.py and cooldown management helpers."""

from __future__ import annotations

import asyncio
import json
import subprocess
from collections.abc import AsyncIterator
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




