"""Unit tests for the unified root CLI router (main.py / radar.cli)."""

from __future__ import annotations

from pathlib import Path
import subprocess
import sys

import pytest

import radar.backtest.cli as backtest_cli
import radar.backtest.tune_cli as tune_cli
import radar.bot.cli as bot_cli
import radar.cli as root_cli
import radar.data.cli as data_cli
import radar.scanner.cli as scanner_cli
import radar.telemetry.cli as telemetry_cli


def test_root_cli_prints_help_when_empty(capsys: pytest.CaptureFixture[str]) -> None:
    rc = root_cli.main([])
    assert rc == 0
    out = capsys.readouterr().out
    for subcmd in ("scan", "bot", "backtest", "tune", "data", "logs"):
        assert subcmd in out


def test_root_cli_dispatches_all_subcommands(monkeypatch: pytest.MonkeyPatch) -> None:
    dispatched: list[tuple[str, object]] = []

    def _rec(name: str):
        def _run(args: object) -> int:
            dispatched.append((name, args))
            return 0

        return _run

    monkeypatch.setattr(scanner_cli, "run_from_args", _rec("scan"))
    monkeypatch.setattr(bot_cli, "run_from_args", _rec("bot"))
    monkeypatch.setattr(backtest_cli, "run_from_args", _rec("backtest"))
    monkeypatch.setattr(tune_cli, "run_from_args", _rec("tune"))
    monkeypatch.setattr(data_cli, "run_from_args", _rec("data"))
    monkeypatch.setattr(telemetry_cli, "run_from_args", _rec("logs"))

    assert root_cli.main(["scan", "--run-once", "--dry-run", "--timeframe", "15m"]) == 0
    assert root_cli.main(["bot", "--preflight", "--timeframe", "1h"]) == 0
    assert root_cli.main(["backtest", "--symbol", "NVDA", "--timeframe", "1d"]) == 0
    assert root_cli.main(["tune", "--symbol", "NVDA", "--timeframe", "1h", "--dry-run"]) == 0
    assert root_cli.main(["data", "--provider", "alpaca", "--skip-quotes"]) == 0
    assert root_cli.main(["logs", "--with-outcomes", "--top", "10"]) == 0

    assert [name for name, _ in dispatched] == ["scan", "bot", "backtest", "tune", "data", "logs"]
    scan_args = dispatched[0][1]
    assert getattr(scan_args, "run_once") is True
    assert getattr(scan_args, "dry_run") is True
    assert getattr(scan_args, "timeframe") == "15m"

    bt_args = dispatched[2][1]
    assert getattr(bt_args, "symbol") == "NVDA"
    assert getattr(bt_args, "timeframe") == "1d"

    tune_args = dispatched[3][1]
    assert getattr(tune_args, "symbol") == "NVDA"
    assert getattr(tune_args, "timeframe") == "1h"
    assert getattr(tune_args, "dry_run") is True

    data_args = dispatched[4][1]
    assert getattr(data_args, "provider") == "alpaca"
    assert getattr(data_args, "skip_quotes") is True

    logs_args = dispatched[5][1]
    assert getattr(logs_args, "with_outcomes") is True
    assert getattr(logs_args, "top") == 10


def test_main_py_help_smoke() -> None:
    repo_root = Path(__file__).resolve().parent.parent
    proc = subprocess.run(
        [sys.executable, str(repo_root / "main.py"), "--help"],
        capture_output=True,
        text=True,
        timeout=15,
        check=False,
    )
    assert proc.returncode == 0
    assert "available commands" in proc.stdout
    assert "Matplotlib" not in proc.stderr
    for subcmd in ("scan", "bot", "backtest", "tune", "data", "logs"):
        assert subcmd in proc.stdout


def test_data_cli_parses_comma_separated_symbols(monkeypatch: pytest.MonkeyPatch) -> None:
    captured: dict[str, object] = {}

    class FakeLoader:
        provider_name = "alpaca"

        def update_watchlist_history(
            self, *, symbols: object, timeframes: object, force_full: bool
        ) -> dict[str, dict[str, object]]:
            captured["symbols"] = symbols
            captured["timeframes"] = timeframes
            captured["force_full"] = force_full
            return {}

        def close(self) -> None:
            pass

    monkeypatch.setattr(data_cli, "create_data_loader", lambda **_kw: FakeLoader())
    assert root_cli.main(["data", "--symbols", "spy,qqq", "--skip-quotes"]) == 0
    assert captured["symbols"] == ("SPY", "QQQ")


def test_bot_cli_parses_quant_parity_flags(monkeypatch: pytest.MonkeyPatch) -> None:
    captured: dict[str, object] = {}

    def _capture_run(args: object) -> int:
        captured["args"] = args
        return 0

    monkeypatch.setattr(bot_cli, "run_from_args", _capture_run)
    rc = root_cli.main(
        [
            "bot",
            "--preflight",
            "--timeframe",
            "1d",
            "--regime-symbol",
            "QQQ",
            "--format",
            "csv",
            "--window-type",
            "rolling",
            "--rolling-window",
            "400",
            "--min-train-bars",
            "200",
            "--retrain-interval",
            "14",
            "--kalman-q",
            "0.0002",
            "--kalman-r",
            "0.002",
            "--kalman-window",
            "15",
            "--entry-z",
            "-2.0",
            "--exit-z",
            "1.5",
            "--cooldown-hours",
            "6.0",
        ]
    )
    assert rc == 0
    args = captured["args"]
    assert getattr(args, "regime_symbol") == "QQQ"
    assert getattr(args, "format") == "csv"
    assert getattr(args, "window_type") == "rolling"
    assert getattr(args, "rolling_window") == 400
    assert getattr(args, "min_train_bars") == 200
    assert getattr(args, "retrain_interval") == 14
    assert getattr(args, "kalman_q") == pytest.approx(0.0002)
    assert getattr(args, "kalman_r") == pytest.approx(0.002)
    assert getattr(args, "kalman_window") == 15
    assert getattr(args, "entry_z") == pytest.approx(-2.0)
    assert getattr(args, "exit_z") == pytest.approx(1.5)
    assert getattr(args, "cooldown_hours") == pytest.approx(6.0)

