"""Matplotlib Agg visualization for 2-tier causal A/B backtest results."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd

from radar.backtest.models import ABComparisonResult
from radar.i18n import DEFAULT_LANGUAGE, get_regime_label, normalize_language, t
from radar.quant import REGIME_COLORS

if TYPE_CHECKING:
    from matplotlib.axes import Axes


def _shade_hmm_regimes(
    ax: Axes, timestamps: pd.DatetimeIndex, regimes: np.ndarray
) -> None:
    """Draw contiguous colored background regions representing HMM regimes."""
    import matplotlib.dates as mdates

    if len(timestamps) == 0:
        return

    run_start = 0
    current_state = int(regimes[0])

    for i in range(1, len(regimes) + 1):
        state = int(regimes[i]) if i < len(regimes) else None
        if state != current_state:
            if current_state in REGIME_COLORS:
                x0 = mdates.date2num(timestamps[run_start].to_pydatetime())
                end_idx = min(i, len(timestamps) - 1)
                x1 = mdates.date2num(timestamps[end_idx].to_pydatetime())
                if x1 == x0:
                    x1 = x0 + 1.0
                ax.axvspan(
                    x0,
                    x1,
                    color=REGIME_COLORS[current_state],
                    alpha=0.14,
                    linewidth=0,
                    zorder=0,
                )
            if state is not None:
                run_start = i
                current_state = state


def plot_backtest_results(
    result: ABComparisonResult,
    output_path: str | Path | None = None,
    show: bool = False,
    *,
    lang: str = DEFAULT_LANGUAGE,
) -> Path:
    """Plot price, HMM regime background bands, Kalman trend/z-score, signals, and equity."""
    clean_lang = normalize_language(lang)
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.dates as mdates
    import matplotlib.patches as mpatches
    import matplotlib.pyplot as plt

    cfg = result.config
    if output_path is None:
        out_dir = Path(cfg.output_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        resolved_path = out_dir / f"backtest_{cfg.target_symbol}_{cfg.timeframe}.png"
    else:
        resolved_path = Path(output_path)
        resolved_path.parent.mkdir(parents=True, exist_ok=True)

    eval_df = result.aligned_df.iloc[result.eval_start_idx :]
    ts = (
        eval_df.index
        if isinstance(eval_df.index, pd.DatetimeIndex)
        else pd.DatetimeIndex(eval_df.index)
    )
    decision_regimes = (
        result.aligned_df["regime"]
        .shift(1)
        .iloc[result.eval_start_idx :]
        .fillna(-1)
        .to_numpy(dtype=int)
    )

    plt.style.use("seaborn-v0_8-whitegrid")
    fig, (ax_price, ax_z, ax_eq) = plt.subplots(
        3,
        1,
        figsize=(16, 11),
        sharex=True,
        gridspec_kw={"height_ratios": [2.4, 1.0, 1.3]},
    )

    _shade_hmm_regimes(ax_price, ts, decision_regimes)
    ax_price.plot(
        ts,
        eval_df["close"],
        color="#1f2d3d",
        linewidth=1.5,
        label=t("chart.label_close", lang=clean_lang, symbol=cfg.target_symbol),
        zorder=3,
    )
    ax_price.plot(
        ts,
        eval_df["kalman_trend"],
        color="#2980b9",
        linewidth=1.4,
        linestyle="--",
        label=t("chart.bt.kalman_smoothed", lang=clean_lang),
        zorder=4,
    )

    sig_b = result.scenario_b.signals
    if not sig_b.empty:
        buys = sig_b[sig_b["action"] == "BUY"]
        sells = sig_b[sig_b["action"] == "SELL"]
        blocked = sig_b[sig_b["action"] == "BLOCKED_BUY"]

        if not buys.empty:
            ax_price.scatter(
                buys.index,
                buys["close_price"],
                marker="^",
                s=95,
                color="#00897b",
                edgecolor="black",
                linewidth=0.6,
                zorder=6,
                label=t("chart.bt.buy_marker", lang=clean_lang),
            )
        if not sells.empty:
            ax_price.scatter(
                sells.index,
                sells["close_price"],
                marker="v",
                s=95,
                color="#c0392b",
                edgecolor="black",
                linewidth=0.6,
                zorder=6,
                label=t("chart.bt.sell_marker", lang=clean_lang),
            )
        if not blocked.empty:
            ax_price.scatter(
                blocked.index,
                blocked["close_price"],
                marker="x",
                s=75,
                color="#8e44ad",
                linewidth=1.8,
                zorder=6,
                label=t("chart.bt.blocked_marker", lang=clean_lang),
            )

    regime_patches = [
        mpatches.Patch(
            color=REGIME_COLORS[k],
            alpha=0.25,
            label=get_regime_label(k, lang=clean_lang),
        )
        for k in (0, 1, 2)
    ]
    handles, _ = ax_price.get_legend_handles_labels()
    ax_price.legend(
        handles=[*handles, *regime_patches],
        loc="upper left",
        fontsize=8.5,
        ncol=2,
        framealpha=0.92,
    )
    ax_price.set_ylabel(t("chart.ylabel_price", lang=clean_lang), fontsize=10)
    ax_price.set_title(
        t(
            "chart.bt.title",
            lang=clean_lang,
            symbol=cfg.target_symbol,
            timeframe=cfg.timeframe,
            regime_symbol=cfg.regime_symbol,
            slippage=f"{cfg.slippage_rate * 100:.2f}",
        ),
        fontsize=12.5,
        fontweight="bold",
    )

    z_decision = result.aligned_df["kalman_zscore"].shift(1).iloc[result.eval_start_idx :]
    ax_z.plot(
        ts,
        z_decision,
        color="#34495e",
        linewidth=1.1,
        label=t("chart.bt.z_label", lang=clean_lang),
    )
    ax_z.axhline(
        cfg.entry_zscore,
        color="#00897b",
        linestyle="--",
        linewidth=1.0,
        label=t(
            "chart.bt.entry_threshold",
            lang=clean_lang,
            threshold=f"{cfg.entry_zscore:+.1f}",
        ),
    )
    ax_z.axhline(
        cfg.exit_zscore,
        color="#c0392b",
        linestyle="--",
        linewidth=1.0,
        label=t(
            "chart.bt.exit_threshold",
            lang=clean_lang,
            threshold=f"{cfg.exit_zscore:+.1f}",
        ),
    )
    ax_z.axhline(0.0, color="#7f8c8d", linestyle=":", linewidth=0.9)
    ax_z.set_ylabel(t("chart.ylabel_zscore", lang=clean_lang), fontsize=10)
    ax_z.legend(loc="upper left", fontsize=8.5, ncol=3, framealpha=0.9)

    eq_a = result.scenario_a.equity_curve
    eq_b = result.scenario_b.equity_curve
    eq_bh = result.buy_and_hold.equity_curve
    ma = result.scenario_a.metrics
    mb = result.scenario_b.metrics
    mbh = result.buy_and_hold.metrics

    ax_eq.plot(
        eq_a.index,
        eq_a.values,
        color="#e67e22",
        linewidth=1.6,
        label=t(
            "chart.bt.legend_a",
            lang=clean_lang,
            ret=f"{ma['total_return_pct']:+.1f}",
            sharpe=f"{ma['sharpe_ratio']:.2f}",
            maxdd=f"{ma['max_drawdown_pct']:.1f}",
            wr=f"{ma['win_rate_pct']:.1f}",
        ),
    )
    ax_eq.plot(
        eq_b.index,
        eq_b.values,
        color="#1b7f5c",
        linewidth=2.0,
        label=t(
            "chart.bt.legend_b",
            lang=clean_lang,
            ret=f"{mb['total_return_pct']:+.1f}",
            sharpe=f"{mb['sharpe_ratio']:.2f}",
            maxdd=f"{mb['max_drawdown_pct']:.1f}",
            wr=f"{mb['win_rate_pct']:.1f}",
        ),
    )
    ax_eq.plot(
        eq_bh.index,
        eq_bh.values,
        color="#7f8c8d",
        linewidth=1.2,
        linestyle=":",
        label=t(
            "chart.bt.legend_bh",
            lang=clean_lang,
            ret=f"{mbh['total_return_pct']:+.1f}",
            sharpe=f"{mbh['sharpe_ratio']:.2f}",
            maxdd=f"{mbh['max_drawdown_pct']:.1f}",
        ),
    )
    ax_eq.set_ylabel(t("chart.ylabel_equity", lang=clean_lang), fontsize=10)
    ax_eq.set_xlabel(t("chart.xlabel_date_utc", lang=clean_lang), fontsize=10)
    ax_eq.legend(loc="upper left", fontsize=8.5, framealpha=0.92)
    ax_eq.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))

    try:
        fig.tight_layout()
        fig.savefig(resolved_path, dpi=160, bbox_inches="tight")
        if show:
            plt.show()
    finally:
        plt.close(fig)
    return resolved_path
