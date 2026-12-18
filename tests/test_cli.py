"""Unit tests for the unified root CLI router (main.py / radar.cli)."""

from __future__ import annotations

from pathlib import Path
import subprocess
import sys

import pytest

import radar.backtest.cli as backtest_cli
import radar.bot.cli as bot_cli
import radar.cli as root_cli
import radar.data.cli as data_cli
import radar.scanner.cli as scanner_cli
import radar.telemetry.cli as telemetry_cli


def test_root_cli_prints_help_when_empty(capsys: pytest.CaptureFixture[str]) -> None:
    rc = root_cli.main([])
    assert rc == 0
    out = capsys.readouterr().out
    for subcmd in ("scan", "bot", "backtest", "data", "logs"):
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
    monkeypatch.setattr(data_cli, "run_from_args", _rec("data"))
    monkeypatch.setattr(telemetry_cli, "run_from_args", _rec("logs"))

    assert root_cli.main(["scan", "--run-once", "--dry-run", "--timeframe", "15m"]) == 0
    assert root_cli.main(["bot", "--preflight", "--timeframe", "1h"]) == 0
    assert root_cli.main(["backtest", "--symbol", "NVDA", "--timeframe", "1d"]) == 0
    assert root_cli.main(["data", "--provider", "alpaca", "--skip-quotes"]) == 0
    assert root_cli.main(["logs", "--with-outcomes", "--top", "10"]) == 0

    assert [name for name, _ in dispatched] == ["scan", "bot", "backtest", "data", "logs"]
    scan_args = dispatched[0][1]
    assert getattr(scan_args, "run_once") is True
    assert getattr(scan_args, "dry_run") is True
    assert getattr(scan_args, "timeframe") == "15m"

    bt_args = dispatched[2][1]
    assert getattr(bt_args, "symbol") == "NVDA"
    assert getattr(bt_args, "timeframe") == "1d"

    data_args = dispatched[3][1]
    assert getattr(data_args, "provider") == "alpaca"
    assert getattr(data_args, "skip_quotes") is True

    logs_args = dispatched[4][1]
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
    for subcmd in ("scan", "bot", "backtest", "data", "logs"):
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

