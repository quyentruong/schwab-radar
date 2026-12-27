"""Terminal table formatting for A/B backtest reports."""

from __future__ import annotations

from typing import Sequence

from radar.backtest.models import ABComparisonResult


def _count_blocked_buys(result: ABComparisonResult) -> int:
    """Count Scenario B buy signals blocked by Tier 1 HMM or Crash Guard."""
    signals = result.scenario_b.signals
    return int((signals["action"] == "BLOCKED_BUY").sum()) if not signals.empty else 0


def _format_exit_breakdown(result: ABComparisonResult) -> str:
    counts: dict[str, int] = {}
    for trade in result.scenario_b.trades:
        counts[trade.exit_reason] = counts.get(trade.exit_reason, 0) + 1
    if not counts:
        return "none"
    return ", ".join(f"{k}={v}" for k, v in sorted(counts.items()))


def format_ab_report(result: ABComparisonResult) -> str:
    """Format A/B testing metrics comparison table for terminal output."""
    cfg = result.config
    eval_df = result.aligned_df.iloc[result.eval_start_idx :]
    start_str = eval_df.index.min().strftime("%Y-%m-%d")
    end_str = eval_df.index.max().strftime("%Y-%m-%d")

    regime_counts = (
        result.aligned_df["regime"]
        .iloc[max(0, result.eval_start_idx - 1) : -1]
        .value_counts()
        .to_dict()
    )

    rows = [result.scenario_a, result.scenario_b, result.buy_and_hold]
    header = (
        f"\n{'=' * 94}\n"
        f"A/B BACKTEST REPORT | Target: {cfg.target_symbol} | Regime: {cfg.regime_symbol} "
        f"| Timeframe: {cfg.timeframe}\n"
        f"Out-of-Sample Period: {start_str} -> {end_str} ({len(eval_df)} bars) "
        f"| Slippage: {cfg.slippage_rate * 100:.2f}%/side\n"
        f"HMM ({cfg.hmm_window_type}) States Observed [t-1]: "
        f"0(Calm)={regime_counts.get(0, 0)}, "
        f"1(Noisy)={regime_counts.get(1, 0)}, "
        f"2(High-Vol)={regime_counts.get(2, 0)}\n"
        f"{'-' * 94}\n"
        f"{'Scenario':<28} {'Total Ret':>11} {'Sharpe':>9} {'Max DD':>10} "
        f"{'Win Rate':>10} {'Trades':>8} {'Exposure':>10}\n"
        f"{'-' * 94}"
    )

    lines = [header]
    for res in rows:
        m = res.metrics
        lines.append(
            f"{res.scenario_name:<28} "
            f"{m['total_return_pct']:>10.2f}% "
            f"{m['sharpe_ratio']:>9.2f} "
            f"{m['max_drawdown_pct']:>9.2f}% "
            f"{m['win_rate_pct']:>9.2f}% "
            f"{int(m['num_trades']):>8d} "
            f"{m['exposure_pct']:>9.1f}%"
        )

    blocked_count = _count_blocked_buys(result)
    guard_label = "ON" if cfg.crash_guard.enabled else "OFF"
    bull_label = (
        f"ON(+{cfg.bull_exit.exit_z_boost:.2f})"
        if cfg.bull_exit.enabled
        else "OFF"
    )
    lines.append("-" * 94)
    lines.append(
        f"Initial Capital: ${cfg.initial_capital:,.2f} | "
        f"Final A: ${result.scenario_a.metrics['final_equity']:,.2f} | "
        f"Final B: ${result.scenario_b.metrics['final_equity']:,.2f} | "
        f"Blocked Buys: {blocked_count} (CrashGuard={guard_label}, BullExit={bull_label})"
    )
    if cfg.crash_guard.enabled or result.scenario_b.trades:
        lines.append(f"Scenario B Exits: {_format_exit_breakdown(result)}")
    lines.append("=" * 94)
    return "\n".join(lines)


def format_watchlist_summary(results: Sequence[ABComparisonResult]) -> str:
    """Format a compact cross-symbol summary table for multi-symbol backtests."""
    if not results:
        return ""

    tf = results[0].config.timeframe
    header = (
        f"\n{'=' * 102}\n"
        f"WATCHLIST SUMMARY ({len(results)} symbols | Timeframe: {tf})\n"
        f"{'-' * 102}\n"
        f"{'Symbol':<8} {'Regime':<7} {'A Ret':>10} {'B Ret':>10} {'B&H Ret':>10} "
        f"{'A Sharpe':>9} {'B Sharpe':>9} {'B MaxDD':>10} {'Blocked':>9}\n"
        f"{'-' * 102}"
    )
    lines = [header]
    for res in results:
        ma = res.scenario_a.metrics
        mb = res.scenario_b.metrics
        mh = res.buy_and_hold.metrics
        blocked_count = _count_blocked_buys(res)
        lines.append(
            f"{res.config.target_symbol:<8} "
            f"{res.config.regime_symbol:<7} "
            f"{ma['total_return_pct']:>9.2f}% "
            f"{mb['total_return_pct']:>9.2f}% "
            f"{mh['total_return_pct']:>9.2f}% "
            f"{ma['sharpe_ratio']:>9.2f} "
            f"{mb['sharpe_ratio']:>9.2f} "
            f"{mb['max_drawdown_pct']:>9.2f}% "
            f"{blocked_count:>9d}"
        )
    lines.append("=" * 102)
    return "\n".join(lines)
