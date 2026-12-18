#!/usr/bin/env python3
"""Unified entrypoint for schwab-radar.

Usage:
    .venv/bin/python main.py <command> [options]

Commands:
    scan      Run live US RTH signal scanner & optional Alpaca Paper auto-trader
    bot       Run 2-way Discord Gateway Bot
    backtest  Run causal 2-tier A/B backtest & export PNG charts
    data      Sync OHLCV cache and fetch real-time quotes
    logs      Analyze scanner JSONL audit logs & forward returns
"""

from __future__ import annotations

import sys
from pathlib import Path

_SRC_DIR = Path(__file__).resolve().parent / "src"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from radar.cli import main  # noqa: E402

if __name__ == "__main__":
    raise SystemExit(main())
