"""Unit tests for discord_bot.py and cooldown management helpers."""

from __future__ import annotations

import asyncio
import json
import subprocess
from datetime import datetime, timedelta, timezone
from pathlib import Path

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

    async def _build_and_inspect() -> tuple[dict[str, str], dict[str, str]]:
        bot = db.SchwabRadarBot(config=cfg)
        try:
            top_cmds: dict[str, str] = {}
            wl_subcmds: dict[str, str] = {}
            for cmd in bot.tree.get_commands():
                if isinstance(cmd, app_commands.Command):
                    top_cmds[cmd.name] = cmd.description
                elif isinstance(cmd, app_commands.Group) and cmd.name == "watchlist":
                    for sub in cmd.commands:
                        if isinstance(sub, app_commands.Command):
                            wl_subcmds[sub.name] = sub.description
            return top_cmds, wl_subcmds
        finally:
            await bot.close()

    commands, wl_subcmds = asyncio.run(_build_and_inspect())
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
    assert set(wl_subcmds.keys()) == {"list", "add", "remove", "reset"}
    for name, desc in wl_subcmds.items():
        assert desc.strip(), f"Subcommand /watchlist {name} must have a non-empty description"


def test_watchlist_service_validation_auth_failfast_and_radar_reload(tmp_path: Path) -> None:
    _seed_synthetic_cache(tmp_path, timeframe="1d")
    wl_path = tmp_path / "watchlist.json"
    cfg = db.BotConfig(
        bot_token="tok",
        allowed_user_ids=frozenset({12345}),
        timeframe="1d",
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
