"""Live signal scanner evaluation engine and US RTH scheduler loop."""

from __future__ import annotations

import logging
import math
import os
import signal
import time
from datetime import date, datetime, time as dt_time, timedelta, timezone
from pathlib import Path
from typing import Any, Callable, Sequence

import pandas as pd

from radar.data import (
    DEFAULT_MACRO_NEWS_SYMBOLS,
    SUPPORTED_PROVIDERS,
    TIMEZONE_ET,
    AuthenticationError,
    DataLoaderError,
    DataPaths,
    EarningsBlackoutStatus,
    EarningsCalendarStore,
    HoldingRecord,
    HoldingsStore,
    KalmanParamSet,
    MacroShieldStatus,
    MacroShieldStore,
    MarketSession,
    MarketStressMonitor,
    MarketStressSnapshot,
    NetworkConnectionError,
    NewsRiskAssessment,
    NewsRiskMonitor,
    RegimeMapStore,
    ResolvedSymbolParams,
    SymbolParamsStore,
    WatchlistStore,
    get_refresh_token_remaining,
    normalize_symbols,
    select_macro_news_for_symbol,
)
from radar.execution import AlpacaPaperTrader, PaperAccountSnapshot, TradeExecutionResult
from radar.i18n import (
    LanguageStore,
    resolve_effective_language,
    t,
)
from radar.quant import (
    REGIME_LABELS,
    BullExitEvaluator,
    CrashGuardEvaluator,
    HMMRegimeFilter,
    KalmanSignalGenerator,
    evaluate_bull_exit,
    evaluate_crash_exit,
    evaluate_entry_guard,
    infer_causal_position_context,
    resolve_hmm_min_train_bars,
)
from radar.scanner.cooldown import AlertCooldownManager
from radar.scanner.models import (
    DISCORD_COLOR_ALERT_RED,
    MARKET_CLOSE_ET,
    MARKET_OPEN_ET,
    SUPPORTED_SCANNER_TIMEFRAMES,
    HeartbeatReport,
    RegimeSnapshot,
    ScannerConfig,
    ScanSummary,
    SignalEvent,
    _coerce_optional_float,
    _SymbolEvalDetail,
)
from radar.scanner.notifier import DiscordNotifier
from radar.scanner.schedule import (
    filter_closed_bars,
    get_bar_close_time_utc,
    is_us_trading_weekday,
    next_scheduled_event,
)
from radar.telemetry import (
    AUTO_INFO_WATCHLIST_THRESHOLD,
    DECISION_BLOCKED_BAD_NEWS,
    DECISION_BLOCKED_EARNINGS_BLACKOUT,
    DECISION_BLOCKED_HMM_CRASH,
    DECISION_BLOCKED_MACRO_SHIELD,
    DECISION_BLOCKED_MARKET_STRESS,
    DECISION_BLOCKED_SHOCK_GUARD,
    DECISION_BUY_DRY_RUN,
    DECISION_BUY_SENT,
    DECISION_DELIVERY_FAILED,
    DECISION_EVAL_ERROR,
    DECISION_EXIT_DRY_RUN,
    DECISION_EXIT_SENT,
    DECISION_HOLD_BULL_RIDE,
    DECISION_INSUFFICIENT_BARS,
    DECISION_MISSING_DATA,
    DECISION_NO_CLOSED_BARS,
    DECISION_NO_SIGNAL,
    DECISION_NON_FINITE,
    DECISION_STALE_DATA,
    DECISION_SUPPRESSED_COOLDOWN,
    HeartbeatAuditRecord,
    JsonlAuditWriter,
    SymbolEvaluationRecord,
    redact_secrets,
    resolve_symbol_log_level,
)

logger = logging.getLogger(__name__)


def evaluate_causal_regime(
    spy_df: pd.DataFrame,
    *,
    regime_symbol: str = "SPY",
    n_states: int = 3,
    vol_window: int = 20,
    min_train_bars: int = 252,
    retrain_interval: int = 21,
    window_type: str = "expanding",
    rolling_window: int = 504,
    random_state: int = 42,
) -> tuple[RegimeSnapshot, pd.DataFrame]:
    """Run Tier 1 causal HMM on closed regime bars and return ``(snapshot, hmm_out)``."""
    if spy_df is None or spy_df.empty:
        raise ValueError(f"Empty OHLCV history for regime symbol '{regime_symbol}'.")

    resolved_min_train = resolve_hmm_min_train_bars(
        requested_min_train=min_train_bars,
        total_bars=len(spy_df),
        vol_window=vol_window,
        min_eval_bars=1,
    )
    hmm_filter = HMMRegimeFilter(
        n_states=n_states,
        vol_window=vol_window,
        min_train_bars=resolved_min_train,
        retrain_interval=retrain_interval,
        window_type=window_type,
        rolling_window=rolling_window,
        random_state=random_state,
    )
    hmm_out = hmm_filter.transform_causal(spy_df["close"])

    valid_out = hmm_out[hmm_out["regime"] >= 0]
    if valid_out.empty:
        raise ValueError("HMM produced no valid regime states after warm-up.")

    last_row = valid_out.iloc[-1]
    last_ts = valid_out.index[-1]
    regime = int(last_row["regime"])
    label = REGIME_LABELS.get(regime, f"State {regime}")

    snapshot = RegimeSnapshot(
        symbol=regime_symbol,
        bar_timestamp=last_ts,
        regime=regime,
        label=label,
        prob_calm=float(last_row["prob_calm"]),
        prob_noisy=float(last_row["prob_noisy"]),
        prob_crash=float(last_row["prob_crash"]),
    )
    return snapshot, hmm_out


class SignalScanner:
    """Coordinates live market data updates, 2-tier signal evaluation, Discord alerts, and optional paper trading."""

    def __init__(
        self,
        config: ScannerConfig,
        loader: Any,
        notifier: DiscordNotifier,
        cooldown_manager: AlertCooldownManager | None = None,
        paper_trader: AlpacaPaperTrader | None = None,
        earnings_store: EarningsCalendarStore | None = None,
        news_monitor: NewsRiskMonitor | None = None,
        macro_shield_store: MacroShieldStore | None = None,
        market_stress_monitor: MarketStressMonitor | None = None,
    ) -> None:
        if config.timeframe not in SUPPORTED_SCANNER_TIMEFRAMES:
            raise ValueError(
                f"Unsupported timeframe '{config.timeframe}'. "
                f"Expected one of {SUPPORTED_SCANNER_TIMEFRAMES}."
            )
        self.config = config
        self.loader = loader
        self.notifier = notifier
        self.paper_trader = paper_trader
        self.crash_guard_evaluator = CrashGuardEvaluator(config.crash_guard)
        self.bull_exit_evaluator = BullExitEvaluator(config.bull_exit)
        self._profit_ride_armed_symbols: set[str] = set()
        self.holdings_store: HoldingsStore | None = (
            HoldingsStore(state_path=config.holdings_state_path)
            if config.holdings_state_path is not None
            else None
        )
        self._last_holdings: tuple[str, ...] = tuple(
            sorted(self._resolve_holdings(log_changes=False))
        )
        self.earnings_store: EarningsCalendarStore | None = (
            earnings_store
            if earnings_store is not None
            else (
                EarningsCalendarStore(state_path=config.earnings_cache_path)
                if config.earnings_blackout_enabled
                and config.earnings_cache_path is not None
                else None
            )
        )
        if news_monitor is not None:
            self.news_monitor: NewsRiskMonitor | None = news_monitor
        elif config.news_guard_enabled and config.news_cache_path is not None:
            alpaca_key = (os.getenv("ALPACA_API_KEY") or "").strip() or None
            alpaca_sec = (os.getenv("ALPACA_API_SECRET") or "").strip() or None
            if alpaca_key == "your_alpaca_api_key_here":
                alpaca_key = None
            if alpaca_sec == "your_alpaca_api_secret_here":
                alpaca_sec = None
            self.news_monitor = NewsRiskMonitor(
                alpaca_api_key=alpaca_key,
                alpaca_api_secret=alpaca_sec,
                cache_path=config.news_cache_path,
            )
        else:
            self.news_monitor = None
        if macro_shield_store is not None:
            self.macro_shield_store: MacroShieldStore | None = macro_shield_store
        elif config.macro_shield_enabled and config.macro_shield_state_path is not None:
            self.macro_shield_store = MacroShieldStore(
                state_path=config.macro_shield_state_path
            )
        else:
            self.macro_shield_store = None
        if market_stress_monitor is not None:
            self.market_stress_monitor: MarketStressMonitor | None = (
                market_stress_monitor
            )
        elif config.market_stress.enabled and config.market_stress_cache_path is not None:
            self.market_stress_monitor = MarketStressMonitor(
                config=config.market_stress,
                cache_path=config.market_stress_cache_path,
            )
        else:
            self.market_stress_monitor = None
        self.cooldown_manager = cooldown_manager or AlertCooldownManager(
            cooldown_hours=config.cooldown_hours,
            state_path=config.cooldown_state_path,
        )
        self.watchlist_store: WatchlistStore | None = (
            WatchlistStore(
                state_path=config.watchlist_state_path,
                base_watchlist=config.watchlist,
            )
            if config.watchlist_state_path is not None
            else None
        )
        self._last_watchlist: tuple[str, ...] = (
            self.watchlist_store.load()
            if self.watchlist_store is not None
            else normalize_symbols(config.watchlist)
        )
        self.regime_map_store: RegimeMapStore | None = (
            RegimeMapStore(
                state_path=(
                    config.regime_map_path
                    if config.regime_map_path is not None
                    else DataPaths.from_root(config.data_dir).regime_map
                )
            )
            if config.regime_mode == "auto"
            else None
        )
        self.language_store: LanguageStore | None = (
            LanguageStore(
                state_path=config.language_state_path,
                base_mode=config.language_mode,
            )
            if config.language_state_path is not None
            else None
        )
        self.symbol_params_store: SymbolParamsStore | None = (
            SymbolParamsStore(state_path=config.symbol_params_path)
            if config.use_symbol_params and config.symbol_params_path is not None
            else None
        )
        self._last_language: str = self._resolve_language(log_changes=False)
        self.notifier.language = self._last_language
        self.audit_writer = (
            JsonlAuditWriter(
                config.audit_log_path,
                monthly_rotation=config.audit_monthly_rotation,
                retention_months=config.audit_retention_months,
            )
            if config.audit_log_path is not None
            else None
        )

    def _resolve_watchlist(self, *, log_changes: bool = False) -> tuple[str, ...]:
        """Return effective watchlist, hot-reloading overlay JSON when configured."""
        if self.watchlist_store is None:
            return normalize_symbols(self.config.watchlist)
        current = self.watchlist_store.load()
        if log_changes and current != self._last_watchlist:
            logger.info(
                "Watchlist reloaded from '%s': %s -> %s",
                self.watchlist_store.state_path,
                ",".join(self._last_watchlist),
                ",".join(current),
            )
            self._last_watchlist = current
        return current

    def _resolve_holdings(self, *, log_changes: bool = False) -> dict[str, HoldingRecord]:
        """Return manually tracked owned positions, hot-reloading ``data/state/holdings.json``."""
        merged: dict[str, HoldingRecord] = {}
        if self.holdings_store is not None:
            merged.update(self.holdings_store.list_holdings())
        for raw_sym in self.config.held_symbols:
            clean = raw_sym.strip().upper()
            if clean and clean not in merged:
                try:
                    merged[clean] = HoldingRecord(symbol=clean)
                except ValueError:
                    continue
        current_syms = tuple(sorted(merged))
        if log_changes and current_syms != self._last_holdings:
            source = (
                str(self.holdings_store.state_path)
                if self.holdings_store is not None
                else "config"
            )
            logger.info(
                "Manual holdings reloaded from '%s': %s -> %s",
                source,
                ",".join(self._last_holdings) or "(empty)",
                ",".join(current_syms) or "(empty)",
            )
            self._last_holdings = current_syms
        return merged

    def _resolve_language(self, *, log_changes: bool = False) -> str:
        """Resolve effective Discord webhook language, hot-reloading ``data/state/language.json``."""
        mode = (
            self.language_store.get_mode()
            if self.language_store is not None
            else self.config.language_mode
        )
        effective = resolve_effective_language(mode)
        self.notifier.language = effective
        if log_changes and effective != self._last_language:
            source = (
                str(self.language_store.state_path)
                if self.language_store is not None
                else "config"
            )
            logger.info(
                "Discord language reloaded from '%s': %s -> %s (mode=%s)",
                source,
                self._last_language,
                effective,
                mode,
            )
            self._last_language = effective
        return effective

    def evaluate_regime_for_symbol(
        self, regime_symbol: str, regime_df: pd.DataFrame
    ) -> RegimeSnapshot:
        """Run Tier 1 causal HMM on closed bars for ``regime_symbol``."""
        snapshot, _ = evaluate_causal_regime(
            regime_df,
            regime_symbol=regime_symbol,
            n_states=self.config.hmm_n_states,
            vol_window=self.config.hmm_vol_window,
            min_train_bars=self.config.hmm_min_train_bars,
            retrain_interval=self.config.hmm_retrain_interval,
            window_type=self.config.hmm_window_type,
            rolling_window=self.config.hmm_rolling_window,
            random_state=self.config.hmm_random_state,
        )
        return snapshot

    def evaluate_spy_regime(self, spy_df: pd.DataFrame) -> RegimeSnapshot:
        """Run Tier 1 causal HMM on closed ``SPY`` (or configured default) bars."""
        return self.evaluate_regime_for_symbol(self.config.regime_symbol, spy_df)

    def _resolve_symbol_regime_map(
        self, watchlist: Sequence[str], default_regime_symbol: str
    ) -> dict[str, str]:
        """Resolve each watchlist symbol to its effective Tier 1 HMM regime benchmark."""
        if self.config.regime_mode != "auto" or self.regime_map_store is None:
            return {sym: default_regime_symbol for sym in watchlist}
        mappings = self.regime_map_store.resolve_many(
            watchlist,
            default_regime=default_regime_symbol,
            regime_mode="auto",
            auto_discover=True,
        )
        return {
            sym: (
                mappings[sym].regime_symbol
                if sym in mappings
                else default_regime_symbol
            )
            for sym in watchlist
        }

    def _default_kalman_params(self) -> KalmanParamSet:
        return KalmanParamSet(
            kalman_process_var=self.config.kalman_process_var,
            kalman_measurement_var=self.config.kalman_measurement_var,
            kalman_zscore_window=self.config.kalman_zscore_window,
            entry_zscore=self.config.entry_zscore,
            exit_zscore=self.config.exit_zscore,
        )

    def _resolve_symbol_kalman_params(self, symbol: str) -> ResolvedSymbolParams:
        """Resolve effective Tier 2 Kalman params for ``symbol`` (hot-reloading JSON)."""
        defaults = self._default_kalman_params()
        if self.symbol_params_store is None or not self.config.use_symbol_params:
            return ResolvedSymbolParams(
                symbol=symbol.strip().upper(),
                timeframe=self.config.timeframe,
                params=defaults,
                source="default",
            )
        return self.symbol_params_store.resolve(
            symbol,
            self.config.timeframe,
            defaults,
            use_stored=True,
        )

    def _evaluate_owned_bull_exit(
        self,
        *,
        symbol: str,
        symbol_df: pd.DataFrame,
        kalman_out: pd.DataFrame,
        atr_series: pd.Series | None,
        regime: RegimeSnapshot,
        regime_df: pd.DataFrame | None,
        kp: KalmanParamSet,
        param_source: str,
        bar_ts: pd.Timestamp,
        bar_close: float,
        bar_close_utc: datetime,
        bar_lag_seconds: float | None,
        live_price: float | None,
        resolved_price: float,
        daily_change_pct: float | None,
        trend: float,
        zscore: float,
        deviation_pct: float,
        shock_cooldown_active: bool,
        position_entry_price: float | None,
        earnings_status: EarningsBlackoutStatus | None,
        earnings_date_str: str | None,
        news_assessment: NewsRiskAssessment | None,
        macro_news_assessment: NewsRiskAssessment | None,
        bad_news_headline: str | None,
        macro_status: MacroShieldStatus | None = None,
        market_stress: MarketStressSnapshot | None = None,
        macro_event_label: str | None = None,
        prior_trend: float | None = None,
        trend_slope_pct: float | None = None,
    ) -> _SymbolEvalDetail:
        """Evaluate Bull-Regime Dynamic Exit & Profit-Ride lock for an owned position."""
        bull_df = self.bull_exit_evaluator.transform_causal(
            target_df=symbol_df,
            kalman_trend=kalman_out["kalman_trend"],
            regime_df=regime_df,
        )
        last_bull = bull_df.iloc[-1]
        reg_above_sma = bool(last_bull["regime_above_sma"])
        trend_rising = bool(last_bull["kalman_trend_rising"])

        earnings_blocked = bool(
            earnings_status is not None and earnings_status.is_blocked
        )
        sym_news_bad = bool(
            news_assessment is not None
            and (
                news_assessment.is_high_risk
                or news_assessment.score > self.config.bull_max_news_score
            )
        )
        macro_news_bad = bool(
            macro_news_assessment is not None and macro_news_assessment.is_high_risk
        )
        macro_shield_blocked = bool(
            macro_status is not None and macro_status.is_blocked
        )
        market_stress_active = bool(
            market_stress is not None and market_stress.is_stressed
        )
        news_clean = not (
            sym_news_bad
            or macro_news_bad
            or macro_shield_blocked
            or market_stress_active
        )
        news_veto_reason: str | None = None
        if sym_news_bad and news_assessment is not None:
            news_veto_reason = (
                f"bad_news:{news_assessment.symbol}(score={news_assessment.score})"
            )
        elif macro_news_bad and macro_news_assessment is not None:
            news_veto_reason = (
                f"macro_news:{macro_news_assessment.symbol}(score={macro_news_assessment.score})"
            )
        elif macro_shield_blocked and macro_status is not None:
            news_veto_reason = macro_status.reason or "macro_shield"
        elif market_stress_active and market_stress is not None:
            news_veto_reason = (
                f"market_stress:{','.join(market_stress.trigger_reasons)}"
            )

        unrealized_gain_pct: float | None = None
        if (
            position_entry_price is not None
            and math.isfinite(position_entry_price)
            and position_entry_price > 0.0
        ):
            unrealized_gain_pct = (resolved_price / position_entry_price - 1.0) * 100.0

        peak_close, entry_atr, wave_crossed = infer_causal_position_context(
            symbol_df=symbol_df,
            kalman_out=kalman_out,
            atr_series=atr_series,
            entry_zscore=kp.entry_zscore,
            base_exit_zscore=kp.exit_zscore,
            position_entry_price=position_entry_price,
            resolved_price=resolved_price,
        )
        prior_armed = (symbol in self._profit_ride_armed_symbols) or wave_crossed

        bull_dec = evaluate_bull_exit(
            config=self.config.bull_exit,
            base_exit_zscore=kp.exit_zscore,
            zscore=zscore,
            regime=regime.regime,
            prob_calm=regime.prob_calm,
            prob_crash=regime.prob_crash,
            shock_cooldown_active=shock_cooldown_active,
            regime_above_sma=reg_above_sma,
            kalman_trend_rising=trend_rising,
            current_close=bar_close,
            kalman_trend=trend,
            peak_close=peak_close,
            entry_atr=entry_atr,
            profit_ride_armed=prior_armed,
            unrealized_gain_pct=unrealized_gain_pct,
            news_clean=news_clean,
            news_veto_reason=news_veto_reason,
            earnings_blocked=earnings_blocked,
        )

        def _detail(
            decision: str,
            *,
            signal_event: SignalEvent | None = None,
            guard_reason: str | None = None,
            bull_active: bool = False,
        ) -> _SymbolEvalDetail:
            return _SymbolEvalDetail(
                decision=decision,
                signal_event=signal_event,
                bar_timestamp_utc=bar_ts,
                bar_close_utc=bar_close_utc,
                bar_lag_seconds=bar_lag_seconds,
                bar_close=bar_close,
                live_price=live_price,
                kalman_trend=trend,
                kalman_zscore=zscore,
                trend_deviation_pct=deviation_pct,
                entry_zscore=kp.entry_zscore,
                exit_zscore=bull_dec.effective_exit_zscore,
                base_exit_zscore=kp.exit_zscore,
                bull_exit_active=bull_active,
                is_owned_position=True,
                param_source=param_source,
                guard_reason=guard_reason,
                bad_news_headline=bad_news_headline,
                earnings_date=earnings_date_str,
                macro_event=macro_event_label,
            )

        if bull_dec.should_exit:
            if not self.config.dry_run:
                self._profit_ride_armed_symbols.discard(symbol)
            resolved_reason = bull_dec.exit_reason or "kalman_exit"
            event = SignalEvent(
                symbol=symbol,
                signal_type="EXIT",
                timeframe=self.config.timeframe,
                bar_timestamp=bar_ts,
                current_price=resolved_price,
                bar_close_price=bar_close,
                daily_change_pct=daily_change_pct,
                kalman_trend=trend,
                kalman_zscore=zscore,
                trend_deviation_pct=deviation_pct,
                entry_threshold=bull_dec.effective_exit_zscore,
                regime=regime,
                param_source=param_source,
                exit_reason=resolved_reason,
                base_exit_threshold=kp.exit_zscore,
                bull_exit_active=bull_dec.bull_active,
                kalman_prior_trend=prior_trend,
                kalman_trend_slope_pct=trend_slope_pct,
                kalman_zscore_window=kp.kalman_zscore_window,
            )
            return _detail(
                DECISION_EXIT_SENT,
                signal_event=event,
                guard_reason=resolved_reason,
                bull_active=bull_dec.bull_active,
            )

        if not self.config.dry_run:
            if bull_dec.profit_ride_armed:
                self._profit_ride_armed_symbols.add(symbol)
            else:
                self._profit_ride_armed_symbols.discard(symbol)

        if bull_dec.holding_ride_active and zscore >= kp.exit_zscore:
            logger.info(
                "Bull Profit-Ride active on %s: holding position (Z=%+.2f >= base %+.2f, dynamic exit >= %+.2f, Regime=%d, prob_calm=%.1f%%).",
                symbol,
                zscore,
                kp.exit_zscore,
                bull_dec.effective_exit_zscore,
                regime.regime,
                regime.prob_calm * 100.0,
            )
            return _detail(
                DECISION_HOLD_BULL_RIDE,
                guard_reason="bull_profit_ride",
                bull_active=True,
            )

        return _detail(
            DECISION_NO_SIGNAL,
            guard_reason=(
                "bull_profit_ride_armed"
                if bull_dec.holding_ride_active
                else bull_dec.inactive_reason
            ),
            bull_active=bull_dec.bull_active,
        )

    def _evaluate_symbol_detail(
        self,
        symbol: str,
        symbol_df: pd.DataFrame,
        regime: RegimeSnapshot,
        live_price: float | None = None,
        daily_change_pct: float | None = None,
        ref_utc: datetime | None = None,
        has_open_paper_position: bool = False,
        is_manual_holding: bool = False,
        position_entry_price: float | None = None,
        regime_stale: bool = False,
        regime_df: pd.DataFrame | None = None,
        earnings_status: EarningsBlackoutStatus | None = None,
        news_assessment: NewsRiskAssessment | None = None,
        macro_news_assessment: NewsRiskAssessment | None = None,
        macro_status: MacroShieldStatus | None = None,
        market_stress: MarketStressSnapshot | None = None,
    ) -> _SymbolEvalDetail:
        """Compute Tier 2 Kalman metrics, bar freshness, and decision for ``symbol``."""
        is_owned_position = bool(has_open_paper_position or is_manual_holding)
        resolved_k = self._resolve_symbol_kalman_params(symbol)
        kp = resolved_k.params
        if symbol_df is None or len(symbol_df) < max(10, kp.kalman_zscore_window):
            count = 0 if symbol_df is None else len(symbol_df)
            logger.warning("Skipping %s: insufficient closed bars (%d).", symbol, count)
            return _SymbolEvalDetail(
                decision=DECISION_INSUFFICIENT_BARS,
                signal_event=None,
                live_price=live_price,
                error_message=f"Insufficient closed bars ({count}).",
                entry_zscore=kp.entry_zscore,
                exit_zscore=kp.exit_zscore,
                base_exit_zscore=kp.exit_zscore,
                is_owned_position=is_owned_position,
                param_source=resolved_k.source,
            )

        kalman_gen = KalmanSignalGenerator(
            process_var=kp.kalman_process_var,
            measurement_var=kp.kalman_measurement_var,
            zscore_window=kp.kalman_zscore_window,
        )
        kalman_out = kalman_gen.transform_causal(symbol_df["close"])

        last_row = kalman_out.iloc[-1]
        zscore = float(last_row["kalman_zscore"])
        trend = float(last_row["kalman_trend"])
        prior_trend_raw = (
            float(last_row["kalman_prior_trend"])
            if "kalman_prior_trend" in kalman_out.columns
            else None
        )
        prior_trend = (
            prior_trend_raw
            if prior_trend_raw is not None
            and math.isfinite(prior_trend_raw)
            and prior_trend_raw > 0
            else None
        )
        slope_raw = (
            float(last_row["kalman_trend_slope_pct"])
            if "kalman_trend_slope_pct" in kalman_out.columns
            else None
        )
        trend_slope_pct = (
            slope_raw if slope_raw is not None and math.isfinite(slope_raw) else None
        )
        bar_close = float(symbol_df["close"].iloc[-1])
        bar_ts = symbol_df.index[-1]
        bar_close_utc = get_bar_close_time_utc(bar_ts, self.config.timeframe)
        bar_lag_seconds = (
            max(0.0, (ref_utc - bar_close_utc).total_seconds())
            if ref_utc is not None
            else None
        )

        resolved_price = (
            float(live_price)
            if live_price is not None and math.isfinite(live_price) and live_price > 0
            else bar_close
        )

        if not (math.isfinite(zscore) and math.isfinite(trend) and trend > 0):
            return _SymbolEvalDetail(
                decision=DECISION_NON_FINITE,
                signal_event=None,
                bar_timestamp_utc=bar_ts,
                bar_close_utc=bar_close_utc,
                bar_lag_seconds=bar_lag_seconds,
                bar_close=bar_close,
                live_price=live_price,
                error_message="Non-finite Kalman output or non-positive trend.",
                entry_zscore=kp.entry_zscore,
                exit_zscore=kp.exit_zscore,
                base_exit_zscore=kp.exit_zscore,
                is_owned_position=is_owned_position,
                param_source=resolved_k.source,
            )

        deviation_pct = (resolved_price / trend - 1.0) * 100.0

        max_lag = self.config.max_bar_lag_seconds
        symbol_stale = (
            max_lag is not None
            and max_lag > 0
            and bar_lag_seconds is not None
            and bar_lag_seconds > max_lag
        )
        if regime_stale or symbol_stale:
            stale_reason = (
                f"Stale closed bar (lag={bar_lag_seconds:.0f}s > {max_lag:.0f}s)"
                if symbol_stale and bar_lag_seconds is not None and max_lag is not None
                else f"Stale regime bar on {regime.symbol}"
            )
            logger.warning("Blocked signal/trade on %s: %s.", symbol, stale_reason)
            return _SymbolEvalDetail(
                decision=DECISION_STALE_DATA,
                signal_event=None,
                bar_timestamp_utc=bar_ts,
                bar_close_utc=bar_close_utc,
                bar_lag_seconds=bar_lag_seconds,
                bar_close=bar_close,
                live_price=live_price,
                kalman_trend=trend,
                kalman_zscore=zscore,
                trend_deviation_pct=deviation_pct,
                error_message=stale_reason,
                entry_zscore=kp.entry_zscore,
                exit_zscore=kp.exit_zscore,
                base_exit_zscore=kp.exit_zscore,
                is_owned_position=is_owned_position,
                param_source=resolved_k.source,
            )

        stock_shock = False
        market_shock = False
        shock_cooldown_active = False
        shock_reason = ""
        atr_series: pd.Series | None = None
        if self.config.crash_guard.enabled or is_owned_position:
            guard_df = self.crash_guard_evaluator.transform_causal(
                target_df=symbol_df,
                regime_df=regime_df,
            )
            if not guard_df.empty:
                atr_series = guard_df["atr"]
                if self.config.crash_guard.enabled:
                    last_g = guard_df.iloc[-1]
                    stock_shock = bool(last_g["stock_shock"])
                    market_shock = bool(last_g["market_shock"])
                    shock_cooldown_active = bool(last_g["shock_cooldown_active"])
                    shock_reason = str(last_g["shock_reason"] or "")

        earnings_date_str = (
            earnings_status.earnings_date.isoformat()
            if earnings_status is not None and earnings_status.earnings_date is not None
            else None
        )
        macro_event_label: str | None = None
        if macro_status is not None and macro_status.is_blocked:
            macro_event_label = macro_status.reason
        elif market_stress is not None and market_stress.is_stressed:
            macro_event_label = ", ".join(market_stress.trigger_reasons)
        bad_news_headline = (
            news_assessment.top_headline
            if news_assessment is not None and news_assessment.is_high_risk
            else (
                macro_news_assessment.top_headline
                if macro_news_assessment is not None
                and macro_news_assessment.is_high_risk
                else None
            )
        )

        def _make_detail(
            decision: str,
            *,
            signal_event: SignalEvent | None = None,
            guard_reason: str | None = None,
            headline: str | None = None,
            exit_zscore_used: float | None = None,
            bull_active: bool = False,
        ) -> _SymbolEvalDetail:
            return _SymbolEvalDetail(
                decision=decision,
                signal_event=signal_event,
                bar_timestamp_utc=bar_ts,
                bar_close_utc=bar_close_utc,
                bar_lag_seconds=bar_lag_seconds,
                bar_close=bar_close,
                live_price=live_price,
                kalman_trend=trend,
                kalman_zscore=zscore,
                trend_deviation_pct=deviation_pct,
                entry_zscore=kp.entry_zscore,
                exit_zscore=(
                    exit_zscore_used if exit_zscore_used is not None else kp.exit_zscore
                ),
                base_exit_zscore=kp.exit_zscore,
                bull_exit_active=bull_active,
                is_owned_position=is_owned_position,
                param_source=resolved_k.source,
                guard_reason=guard_reason,
                bad_news_headline=headline,
                earnings_date=earnings_date_str,
                macro_event=macro_event_label,
            )

        # Emergency exit checks:
        # - Owned positions (Alpaca Paper or HoldingsStore) or alert_on_exit=True check all
        #   emergency exits (HMM crash, stock/market shock, critical bad news).
        # - Alert-only / unheld symbols emit symbol-specific stock_shock/bad_news_exit when
        #   alert_on_crash_exit=True, avoiding watchlist-wide spam during market-wide shocks.
        if self.config.alert_on_crash_exit or is_owned_position:
            check_hmm_exit = self.config.alert_on_exit
            effective_market_shock = market_shock and (
                is_owned_position or self.config.alert_on_exit
            )
            should_crash_exit, crash_exit_reason = evaluate_crash_exit(
                config=self.config.crash_guard,
                exit_on_crash_regime=check_hmm_exit,
                regime=regime.regime,
                prob_crash=regime.prob_crash,
                stock_shock=stock_shock,
                market_shock=effective_market_shock,
            )
            if (
                not should_crash_exit
                and news_assessment is not None
                and news_assessment.is_critical
            ):
                price_drop_confirmed = (
                    daily_change_pct is not None
                    and math.isfinite(daily_change_pct)
                    and daily_change_pct <= -self.config.news_exit_price_drop_pct
                ) or stock_shock
                if price_drop_confirmed:
                    should_crash_exit = True
                    crash_exit_reason = "bad_news_exit"

            if should_crash_exit:
                if not self.config.dry_run:
                    self._profit_ride_armed_symbols.discard(symbol)
                event = SignalEvent(
                    symbol=symbol,
                    signal_type="EXIT",
                    timeframe=self.config.timeframe,
                    bar_timestamp=bar_ts,
                    current_price=resolved_price,
                    bar_close_price=bar_close,
                    daily_change_pct=daily_change_pct,
                    kalman_trend=trend,
                    kalman_zscore=zscore,
                    trend_deviation_pct=deviation_pct,
                    entry_threshold=kp.exit_zscore,
                    regime=regime,
                    param_source=resolved_k.source,
                    exit_reason=crash_exit_reason or "hmm_crash_exit",
                    base_exit_threshold=kp.exit_zscore,
                    bull_exit_active=False,
                    kalman_prior_trend=prior_trend,
                    kalman_trend_slope_pct=trend_slope_pct,
                    kalman_zscore_window=kp.kalman_zscore_window,
                )
                return _make_detail(
                    DECISION_EXIT_SENT,
                    signal_event=event,
                    guard_reason=crash_exit_reason,
                    headline=bad_news_headline,
                )

        if zscore <= kp.entry_zscore:
            guard_allowed, guard_reason = evaluate_entry_guard(
                config=self.config.crash_guard,
                regime=regime.regime,
                prob_crash=regime.prob_crash,
                zscore=zscore,
                shock_cooldown_active=shock_cooldown_active,
                shock_reason=shock_reason,
                live_daily_change_pct=daily_change_pct,
            )
            if not guard_allowed:
                is_hmm_block = guard_reason in {"hmm_crash", "hmm_prob_crash"}
                block_decision = (
                    DECISION_BLOCKED_HMM_CRASH
                    if is_hmm_block
                    else DECISION_BLOCKED_SHOCK_GUARD
                )
                logger.info(
                    "Blocked BUY on %s (Z=%.2f <= %.2f): %s (Regime=%d, prob_crash=%.1f%%).",
                    symbol,
                    zscore,
                    kp.entry_zscore,
                    guard_reason,
                    regime.regime,
                    regime.prob_crash * 100.0,
                )
                return _make_detail(
                    block_decision,
                    guard_reason=guard_reason,
                    headline=bad_news_headline,
                )

            if earnings_status is not None and earnings_status.is_blocked:
                logger.info(
                    "Blocked BUY on %s (Z=%.2f <= %.2f): earnings blackout (%s).",
                    symbol,
                    zscore,
                    kp.entry_zscore,
                    earnings_status.reason,
                )
                return _make_detail(
                    DECISION_BLOCKED_EARNINGS_BLACKOUT,
                    guard_reason=earnings_status.reason,
                    headline=bad_news_headline,
                )

            active_bad_news = (
                news_assessment
                if news_assessment is not None and news_assessment.is_high_risk
                else (
                    macro_news_assessment
                    if macro_news_assessment is not None
                    and macro_news_assessment.is_high_risk
                    else None
                )
            )
            if active_bad_news is not None:
                news_reason = (
                    f"bad_news:{active_bad_news.symbol} (score={active_bad_news.score})"
                )
                logger.info(
                    "Blocked BUY on %s (Z=%.2f <= %.2f): %s — %s",
                    symbol,
                    zscore,
                    kp.entry_zscore,
                    news_reason,
                    active_bad_news.top_headline,
                )
                return _make_detail(
                    DECISION_BLOCKED_BAD_NEWS,
                    guard_reason=news_reason,
                    headline=active_bad_news.top_headline,
                )

            if macro_status is not None and macro_status.is_blocked:
                macro_reason = macro_status.reason or "macro_shield"
                logger.info(
                    "Blocked BUY on %s (Z=%.2f <= %.2f): %s.",
                    symbol,
                    zscore,
                    kp.entry_zscore,
                    macro_reason,
                )
                return _make_detail(
                    DECISION_BLOCKED_MACRO_SHIELD,
                    guard_reason=macro_reason,
                    headline=bad_news_headline,
                )

            if market_stress is not None and market_stress.is_stressed:
                stress_reason = (
                    "market_stress:" + ",".join(market_stress.trigger_reasons)
                )
                logger.info(
                    "Blocked BUY on %s (Z=%.2f <= %.2f): %s.",
                    symbol,
                    zscore,
                    kp.entry_zscore,
                    stress_reason,
                )
                return _make_detail(
                    DECISION_BLOCKED_MARKET_STRESS,
                    guard_reason=stress_reason,
                    headline=bad_news_headline,
                )

            event = SignalEvent(
                symbol=symbol,
                signal_type="BUY",
                timeframe=self.config.timeframe,
                bar_timestamp=bar_ts,
                current_price=resolved_price,
                bar_close_price=bar_close,
                daily_change_pct=daily_change_pct,
                kalman_trend=trend,
                kalman_zscore=zscore,
                trend_deviation_pct=deviation_pct,
                entry_threshold=kp.entry_zscore,
                regime=regime,
                param_source=resolved_k.source,
                kalman_prior_trend=prior_trend,
                kalman_trend_slope_pct=trend_slope_pct,
                kalman_zscore_window=kp.kalman_zscore_window,
            )
            return _make_detail(DECISION_BUY_SENT, signal_event=event)

        if is_owned_position:
            return self._evaluate_owned_bull_exit(
                symbol=symbol,
                symbol_df=symbol_df,
                kalman_out=kalman_out,
                atr_series=atr_series,
                regime=regime,
                regime_df=regime_df,
                kp=kp,
                param_source=resolved_k.source,
                bar_ts=bar_ts,
                bar_close=bar_close,
                bar_close_utc=bar_close_utc,
                bar_lag_seconds=bar_lag_seconds,
                live_price=live_price,
                resolved_price=resolved_price,
                daily_change_pct=daily_change_pct,
                trend=trend,
                zscore=zscore,
                deviation_pct=deviation_pct,
                shock_cooldown_active=shock_cooldown_active,
                position_entry_price=position_entry_price,
                earnings_status=earnings_status,
                earnings_date_str=earnings_date_str,
                news_assessment=news_assessment,
                macro_news_assessment=macro_news_assessment,
                bad_news_headline=bad_news_headline,
                macro_status=macro_status,
                market_stress=market_stress,
                macro_event_label=macro_event_label,
                prior_trend=prior_trend,
                trend_slope_pct=trend_slope_pct,
            )

        if not self.config.dry_run:
            self._profit_ride_armed_symbols.discard(symbol)

        if self.config.alert_on_exit and (zscore >= kp.exit_zscore):
            event = SignalEvent(
                symbol=symbol,
                signal_type="EXIT",
                timeframe=self.config.timeframe,
                bar_timestamp=bar_ts,
                current_price=resolved_price,
                bar_close_price=bar_close,
                daily_change_pct=daily_change_pct,
                kalman_trend=trend,
                kalman_zscore=zscore,
                trend_deviation_pct=deviation_pct,
                entry_threshold=kp.exit_zscore,
                regime=regime,
                param_source=resolved_k.source,
                exit_reason="kalman_exit",
                base_exit_threshold=kp.exit_zscore,
                bull_exit_active=False,
                kalman_prior_trend=prior_trend,
                kalman_trend_slope_pct=trend_slope_pct,
                kalman_zscore_window=kp.kalman_zscore_window,
            )
            return _make_detail(
                DECISION_EXIT_SENT,
                signal_event=event,
                guard_reason="kalman_exit",
            )

        return _make_detail(DECISION_NO_SIGNAL, headline=bad_news_headline)

    def evaluate_symbol_signal(
        self,
        symbol: str,
        symbol_df: pd.DataFrame,
        regime: RegimeSnapshot,
        live_price: float | None = None,
        daily_change_pct: float | None = None,
    ) -> SignalEvent | None:
        """Run Tier 2 causal Kalman Filter on ``symbol_df`` and check Tier 1 + Tier 2 triggers."""
        return self._evaluate_symbol_detail(
            symbol=symbol,
            symbol_df=symbol_df,
            regime=regime,
            live_price=live_price,
            daily_change_pct=daily_change_pct,
        ).signal_event

    def _fetch_live_quotes_map(
        self, symbols: Sequence[str]
    ) -> dict[str, tuple[float | None, float | None]]:
        """Fetch latest quote price and daily % change per symbol without failing the scan."""
        quote_map: dict[str, tuple[float | None, float | None]] = {}
        try:
            quotes_df = self.loader.get_realtime_quotes(symbols)
        except AuthenticationError:
            raise
        except DataLoaderError as exc:
            logger.warning(
                "Failed fetching live quotes (falling back to bar close): %s", exc
            )
            return quote_map

        if quotes_df is None or quotes_df.empty:
            return quote_map

        for sym, row in quotes_df.iterrows():
            resolved_p = _coerce_optional_float(row.get("last_price"))
            resolved_pct = _coerce_optional_float(row.get("net_percent_change"))
            quote_map[str(sym).upper()] = (resolved_p, resolved_pct)
        return quote_map

    def _notify_auth_failure(self, exc: Exception, now_utc: datetime) -> None:
        report = HeartbeatReport(
            checked_at_utc=now_utc,
            healthy=False,
            token_status="Authentication Failed / Expired",
            spy_price=None,
            api_latency_ms=None,
            market_open_today=None,
            error_message=str(exc),
            provider=self.config.provider,
        )
        self.notifier.send_heartbeat(
            report=report,
            watchlist=self._resolve_watchlist(),
            timeframe=self.config.timeframe,
            entry_zscore=self.config.entry_zscore,
        )

    def _emit_audit_record(
        self, record: SymbolEvaluationRecord | HeartbeatAuditRecord
    ) -> None:
        """Persist structured audit record when ``audit_log_path`` is configured."""
        if self.audit_writer is not None:
            self.audit_writer.write_record(record)

    def _build_symbol_record(
        self,
        *,
        cycle_id: str,
        ref_utc: datetime,
        symbol: str,
        closed_bars: int,
        regime: RegimeSnapshot,
        detail: _SymbolEvalDetail | None = None,
        decision: str | None = None,
        signal_type: str | None = None,
        daily_change_pct: float | None = None,
        cooldown_remaining_seconds: float | None = None,
        error_message: str | None = None,
        trade_result: TradeExecutionResult | None = None,
    ) -> SymbolEvaluationRecord:
        """Assemble an immutable ``SymbolEvaluationRecord`` for audit logging."""
        resolved_decision = decision or (
            detail.decision if detail else DECISION_EVAL_ERROR
        )
        resolved_error = (
            error_message
            if error_message is not None
            else (detail.error_message if detail else None)
        )
        return SymbolEvaluationRecord(
            cycle_id=cycle_id,
            scanned_at_utc=ref_utc,
            timeframe=self.config.timeframe,
            symbol=symbol,
            dry_run=self.config.dry_run,
            closed_bars=closed_bars,
            bar_timestamp_utc=detail.bar_timestamp_utc if detail else None,
            bar_close_utc=detail.bar_close_utc if detail else None,
            bar_lag_seconds=detail.bar_lag_seconds if detail else None,
            bar_close=detail.bar_close if detail else None,
            live_price=detail.live_price if detail else None,
            daily_change_pct=daily_change_pct,
            regime_symbol=regime.symbol,
            regime_bar_timestamp_utc=regime.bar_timestamp,
            regime=regime.regime,
            regime_label=regime.label,
            prob_calm=regime.prob_calm,
            prob_noisy=regime.prob_noisy,
            prob_crash=regime.prob_crash,
            regime_allows_long=regime.allows_long,
            kalman_trend=detail.kalman_trend if detail else None,
            kalman_zscore=detail.kalman_zscore if detail else None,
            trend_deviation_pct=detail.trend_deviation_pct if detail else None,
            entry_zscore=(
                detail.entry_zscore
                if detail is not None and detail.entry_zscore is not None
                else self.config.entry_zscore
            ),
            exit_zscore=(
                detail.exit_zscore
                if detail is not None and detail.exit_zscore is not None
                else self.config.exit_zscore
            ),
            alert_on_exit=self.config.alert_on_exit,
            decision=resolved_decision,
            signal_type=signal_type,
            cooldown_hours=self.config.cooldown_hours,
            cooldown_remaining_seconds=cooldown_remaining_seconds,
            error_message=resolved_error,
            trade_action=trade_result.action if trade_result else None,
            order_id=trade_result.order_id if trade_result else None,
            order_status=trade_result.status if trade_result else None,
            order_notional=trade_result.notional if trade_result else None,
            order_qty=trade_result.qty if trade_result else None,
            param_source=detail.param_source if detail is not None else "default",
            guard_reason=detail.guard_reason if detail is not None else None,
            bad_news_headline=detail.bad_news_headline if detail is not None else None,
            earnings_date=detail.earnings_date if detail is not None else None,
            macro_event=detail.macro_event if detail is not None else None,
            base_exit_zscore=(
                detail.base_exit_zscore if detail is not None else self.config.exit_zscore
            ),
            bull_exit_active=(
                detail.bull_exit_active if detail is not None else False
            ),
            is_owned_position=(
                detail.is_owned_position if detail is not None else False
            ),
        )

    def _log_symbol_evaluation(
        self, record: SymbolEvaluationRecord, watchlist_size: int
    ) -> None:
        """Log a concise per-symbol evaluation line using watchlist-aware verbosity."""
        level = resolve_symbol_log_level(record.decision, watchlist_size)
        if not logger.isEnabledFor(level):
            return

        if record.kalman_zscore is not None and record.bar_timestamp_utc is not None:
            bar_et = record.bar_timestamp_utc.tz_convert(TIMEZONE_ET).strftime(
                "%Y-%m-%d %H:%M %Z"
            )
            live_str = (
                f"{record.live_price:.2f}" if record.live_price is not None else "n/a"
            )
            close_str = (
                f"{record.bar_close:.2f}" if record.bar_close is not None else "n/a"
            )
            trend_str = (
                f"{record.kalman_trend:.2f}"
                if record.kalman_trend is not None
                else "n/a"
            )
            dev_str = (
                f"{record.trend_deviation_pct:+.2f}%"
                if record.trend_deviation_pct is not None
                else "n/a"
            )
            lag_str = (
                f"{record.bar_lag_seconds:.0f}s"
                if record.bar_lag_seconds is not None
                else "n/a"
            )
            extra = ""
            if record.cooldown_remaining_seconds is not None:
                extra = f" cd_rem={record.cooldown_remaining_seconds:.0f}s"
            logger.log(
                level,
                "[%s] %s @ %s | close=%s live=%s trend=%s dev=%s Z=%.2f (<= %.2f) | bars=%d lag=%s | decision=%s%s",
                record.timeframe,
                record.symbol,
                bar_et,
                close_str,
                live_str,
                trend_str,
                dev_str,
                record.kalman_zscore,
                record.entry_zscore,
                record.closed_bars,
                lag_str,
                record.decision,
                extra,
            )
            return

        logger.log(
            level,
            "[%s] %s | bars=%d | decision=%s | detail=%s",
            record.timeframe,
            record.symbol,
            record.closed_bars,
            record.decision,
            record.error_message or "n/a",
        )

    def _record_evaluation(
        self,
        rec: SymbolEvaluationRecord,
        evaluations: list[SymbolEvaluationRecord],
        watchlist_size: int,
    ) -> None:
        """Append, audit-write, and text-log a single symbol evaluation record."""
        evaluations.append(rec)
        self._emit_audit_record(rec)
        self._log_symbol_evaluation(rec, watchlist_size)

    @staticmethod
    def _apply_trade_to_snapshot(
        snapshot: PaperAccountSnapshot | None,
        trade_result: TradeExecutionResult | None,
    ) -> PaperAccountSnapshot | None:
        """Keep in-memory paper portfolio snapshot consistent within a multi-symbol scan cycle."""
        if snapshot is None or trade_result is None or not trade_result.executed:
            return snapshot
        sym = trade_result.symbol
        updated_positions = dict(snapshot.positions)
        updated_orders = set(snapshot.open_order_symbols)
        new_cash = snapshot.cash

        if trade_result.side == "BUY":
            if (
                trade_result.filled_qty is not None
                and trade_result.filled_qty > 0
                and trade_result.filled_avg_price is not None
                and trade_result.filled_avg_price > 0
            ):
                spent = trade_result.filled_qty * trade_result.filled_avg_price
            else:
                spent = trade_result.notional or 0.0
            new_cash = max(0.0, snapshot.cash - spent)
            updated_orders.add(sym)
        elif trade_result.side == "SELL":
            pos = updated_positions.pop(sym, None)
            if (
                trade_result.filled_qty is not None
                and trade_result.filled_qty > 0
                and trade_result.filled_avg_price is not None
                and trade_result.filled_avg_price > 0
            ):
                new_cash = (
                    snapshot.cash
                    + trade_result.filled_qty * trade_result.filled_avg_price
                )
            elif pos is not None:
                new_cash = snapshot.cash + pos.market_value
            updated_orders.add(sym)

        return PaperAccountSnapshot(
            equity=snapshot.equity,
            cash=new_cash,
            buying_power=max(0.0, snapshot.buying_power),
            last_equity=snapshot.last_equity,
            daily_pnl=snapshot.daily_pnl,
            daily_pnl_pct=snapshot.daily_pnl_pct,
            positions=updated_positions,
            open_order_symbols=frozenset(updated_orders),
        )

    def _scan_single_symbol(
        self,
        *,
        sym: str,
        raw_df: pd.DataFrame | None,
        quotes_map: dict[str, tuple[float | None, float | None]],
        regime_snapshot: RegimeSnapshot,
        regime_stale: bool,
        cycle_id: str,
        ref_utc: datetime,
        watchlist_size: int,
        errors: list[str],
        triggered: list[SignalEvent],
        suppressed: list[str],
        evaluations: list[SymbolEvaluationRecord],
        paper_snapshot: PaperAccountSnapshot | None = None,
        trade_executions: list[TradeExecutionResult] | None = None,
        crash_exit_by_symbol: dict[str, TradeExecutionResult] | None = None,
        regime_df: pd.DataFrame | None = None,
        earnings_status: EarningsBlackoutStatus | None = None,
        news_assessment: NewsRiskAssessment | None = None,
        macro_news_assessment: NewsRiskAssessment | None = None,
        macro_status: MacroShieldStatus | None = None,
        market_stress: MarketStressSnapshot | None = None,
        manual_holding: HoldingRecord | None = None,
    ) -> tuple[bool, PaperAccountSnapshot | None]:
        """Evaluate one symbol in a scan cycle."""
        if raw_df is None or raw_df.empty:
            msg = f"Missing {self.config.timeframe} data for {sym}."
            errors.append(msg)
            rec = self._build_symbol_record(
                cycle_id=cycle_id,
                ref_utc=ref_utc,
                symbol=sym,
                closed_bars=0,
                regime=regime_snapshot,
                decision=DECISION_MISSING_DATA,
                error_message=msg,
            )
            self._record_evaluation(rec, evaluations, watchlist_size)
            return False, paper_snapshot

        closed_df = filter_closed_bars(raw_df, self.config.timeframe, now_utc=ref_utc)
        if closed_df.empty:
            msg = f"No closed {self.config.timeframe} bars for {sym}."
            errors.append(msg)
            rec = self._build_symbol_record(
                cycle_id=cycle_id,
                ref_utc=ref_utc,
                symbol=sym,
                closed_bars=0,
                regime=regime_snapshot,
                decision=DECISION_NO_CLOSED_BARS,
                error_message=msg,
            )
            self._record_evaluation(rec, evaluations, watchlist_size)
            return False, paper_snapshot

        live_price, daily_pct = quotes_map.get(sym, (None, None))
        closed_count = len(closed_df)
        paper_pos = paper_snapshot.positions.get(sym) if paper_snapshot else None
        has_open_pos = paper_pos is not None
        is_manual_holding = manual_holding is not None
        pos_entry_price = (
            paper_pos.avg_entry_price
            if paper_pos is not None
            else (manual_holding.avg_entry_price if manual_holding is not None else None)
        )

        try:
            detail = self._evaluate_symbol_detail(
                symbol=sym,
                symbol_df=closed_df,
                regime=regime_snapshot,
                live_price=live_price,
                daily_change_pct=daily_pct,
                ref_utc=ref_utc,
                has_open_paper_position=has_open_pos,
                is_manual_holding=is_manual_holding,
                position_entry_price=pos_entry_price,
                regime_stale=regime_stale,
                regime_df=regime_df,
                earnings_status=earnings_status,
                news_assessment=news_assessment,
                macro_news_assessment=macro_news_assessment,
                macro_status=macro_status,
                market_stress=market_stress,
            )
        except Exception as exc:
            err = f"Error evaluating {sym}: {exc}"
            logger.exception(err)
            errors.append(err)
            rec = self._build_symbol_record(
                cycle_id=cycle_id,
                ref_utc=ref_utc,
                symbol=sym,
                closed_bars=closed_count,
                regime=regime_snapshot,
                decision=DECISION_EVAL_ERROR,
                daily_change_pct=daily_pct,
                error_message=err,
            )
            self._record_evaluation(rec, evaluations, watchlist_size)
            return True, paper_snapshot

        crash_trade = (crash_exit_by_symbol or {}).get(sym)
        signal_event = detail.signal_event
        if signal_event is None:
            rec = self._build_symbol_record(
                cycle_id=cycle_id,
                ref_utc=ref_utc,
                symbol=sym,
                closed_bars=closed_count,
                regime=regime_snapshot,
                detail=detail,
                daily_change_pct=daily_pct,
                trade_result=crash_trade,
            )
            self._record_evaluation(rec, evaluations, watchlist_size)
            return True, paper_snapshot

        if not self.cooldown_manager.can_alert(
            sym, signal_event.signal_type, now_utc=ref_utc
        ):
            rem = self.cooldown_manager.remaining_cooldown(
                sym, signal_event.signal_type, now_utc=ref_utc
            )
            logger.info(
                "Suppressed duplicate %s alert for %s (cooldown remaining: %s).",
                signal_event.signal_type,
                sym,
                str(rem).split(".")[0],
            )
            suppressed.append(sym)
            rec = self._build_symbol_record(
                cycle_id=cycle_id,
                ref_utc=ref_utc,
                symbol=sym,
                closed_bars=closed_count,
                regime=regime_snapshot,
                detail=detail,
                decision=DECISION_SUPPRESSED_COOLDOWN,
                signal_type=signal_event.signal_type,
                daily_change_pct=daily_pct,
                cooldown_remaining_seconds=rem.total_seconds(),
                trade_result=crash_trade,
            )
            self._record_evaluation(rec, evaluations, watchlist_size)
            return True, paper_snapshot

        trade_result: TradeExecutionResult | None = None
        if self.paper_trader is not None:
            bar_ts_arg = signal_event.bar_timestamp
            if signal_event.signal_type == "BUY":
                trade_result = self.paper_trader.execute_buy(
                    symbol=sym,
                    bar_timestamp=bar_ts_arg,
                    reference_price=signal_event.current_price,
                    snapshot=paper_snapshot,
                )
            elif (
                signal_event.signal_type == "EXIT"
                and has_open_pos
                and (signal_event.exit_reason or "kalman_exit") != "hmm_crash_exit"
            ):
                eff_exit_z = (
                    detail.exit_zscore
                    if detail.exit_zscore is not None
                    else self.config.exit_zscore
                )
                reason_code = signal_event.exit_reason or "kalman_exit"
                if reason_code == "kalman_exit":
                    exit_reason_desc = (
                        f"Kalman Z={signal_event.kalman_zscore:+.2f} >= {eff_exit_z:+.2f}"
                    )
                elif reason_code == "bull_climax_exit":
                    exit_reason_desc = (
                        f"Bull Climax Z={signal_event.kalman_zscore:+.2f} >= {eff_exit_z:+.2f}"
                    )
                elif reason_code in {
                    "bull_trend_lock_exit",
                    "bull_atr_lock_exit",
                    "bull_event_lock_exit",
                }:
                    exit_reason_desc = (
                        f"Bull Profit-Ride lock ({reason_code}, Z={signal_event.kalman_zscore:+.2f})"
                    )
                else:
                    exit_reason_desc = f"Emergency exit: {reason_code}"
                trade_result = self.paper_trader.execute_exit(
                    symbol=sym,
                    bar_timestamp=bar_ts_arg,
                    reason=exit_reason_desc,
                    snapshot=paper_snapshot,
                )
            if trade_result is not None:
                if trade_executions is not None:
                    trade_executions.append(trade_result)
                paper_snapshot = self._apply_trade_to_snapshot(
                    paper_snapshot, trade_result
                )
                if trade_result.action == "FAILED" and trade_result.reason:
                    errors.append(
                        f"Paper {signal_event.signal_type} failed for {sym}: {trade_result.reason}"
                    )

        sent = self.notifier.send_signal_alert(
            signal_event,
            cooldown_hours=self.config.cooldown_hours,
            trade_result=trade_result,
        )
        if not self.config.dry_run and (
            sent or (trade_result is not None and trade_result.executed)
        ):
            self.cooldown_manager.record_alert(
                sym, signal_event.signal_type, now_utc=ref_utc
            )

        if sent:
            triggered.append(signal_event)
            if signal_event.signal_type == "BUY":
                final_decision = (
                    DECISION_BUY_DRY_RUN if self.config.dry_run else DECISION_BUY_SENT
                )
            else:
                final_decision = (
                    DECISION_EXIT_DRY_RUN if self.config.dry_run else DECISION_EXIT_SENT
                )
            logger.info(
                "Sent %s alert for %s @ $%.2f (Z=%.2f, Regime=%d%s).",
                signal_event.signal_type,
                sym,
                signal_event.current_price,
                signal_event.kalman_zscore,
                regime_snapshot.regime,
                f", Paper={trade_result.action}" if trade_result else "",
            )
            rec = self._build_symbol_record(
                cycle_id=cycle_id,
                ref_utc=ref_utc,
                symbol=sym,
                closed_bars=closed_count,
                regime=regime_snapshot,
                detail=detail,
                decision=final_decision,
                signal_type=signal_event.signal_type,
                daily_change_pct=daily_pct,
                trade_result=trade_result,
            )
        else:
            delivery_err = (
                f"Discord delivery failed for {sym} {signal_event.signal_type}."
            )
            errors.append(delivery_err)
            rec = self._build_symbol_record(
                cycle_id=cycle_id,
                ref_utc=ref_utc,
                symbol=sym,
                closed_bars=closed_count,
                regime=regime_snapshot,
                detail=detail,
                decision=DECISION_DELIVERY_FAILED,
                signal_type=signal_event.signal_type,
                daily_change_pct=daily_pct,
                error_message=delivery_err,
                trade_result=trade_result,
            )

        self._record_evaluation(rec, evaluations, watchlist_size)
        return True, paper_snapshot

    def _evaluate_regime_snapshots(
        self,
        *,
        unique_regime_symbols: Sequence[str],
        default_regime_sym: str,
        history: dict[str, dict[str, pd.DataFrame]],
        ref_utc: datetime,
        errors: list[str],
    ) -> tuple[dict[str, RegimeSnapshot], dict[str, bool], str | None]:
        """Evaluate causal HMM once per unique regime symbol and return staleness flags."""
        max_lag = self.config.max_bar_lag_seconds
        snapshots: dict[str, RegimeSnapshot] = {}
        stale_map: dict[str, bool] = {}

        for rsym in unique_regime_symbols:
            raw_df = (history.get(rsym) or {}).get(self.config.timeframe)
            closed_df = (
                filter_closed_bars(raw_df, self.config.timeframe, now_utc=ref_utc)
                if raw_df is not None
                else None
            )
            if closed_df is None or closed_df.empty:
                msg = f"No closed {self.config.timeframe} bars available for {rsym}."
                if rsym == default_regime_sym:
                    logger.error(msg)
                    return {}, {}, msg
                logger.warning("%s Falling back to %s.", msg, default_regime_sym)
                errors.append(msg)
                continue

            try:
                snap = (
                    self.evaluate_spy_regime(closed_df)
                    if rsym == default_regime_sym
                    else self.evaluate_regime_for_symbol(rsym, closed_df)
                )
            except Exception as exc:
                msg = f"Failed evaluating HMM regime on {rsym}: {exc}"
                if rsym == default_regime_sym:
                    logger.exception(msg)
                    return {}, {}, msg
                logger.warning("%s Falling back to %s.", msg, default_regime_sym)
                errors.append(msg)
                continue

            bar_ts = snap.bar_timestamp
            regime_close_utc = get_bar_close_time_utc(bar_ts, self.config.timeframe)
            regime_lag_seconds = max(0.0, (ref_utc - regime_close_utc).total_seconds())
            bar_et_label = bar_ts.tz_convert(TIMEZONE_ET).strftime("%Y-%m-%d %H:%M %Z")
            is_stale = bool(
                max_lag is not None and max_lag > 0 and regime_lag_seconds > max_lag
            )
            if is_stale:
                logger.warning(
                    "Regime symbol %s closed bar is stale (lag=%.0fs > %.0fs); signals & trades blocked.",
                    rsym,
                    regime_lag_seconds,
                    max_lag,
                )
            logger.info(
                "Tier 1 [%s @ %s]: %s (Calm=%.1f%%, Noisy=%.1f%%, HighVol=%.1f%%)",
                snap.symbol,
                bar_et_label,
                snap.label,
                snap.prob_calm * 100.0,
                snap.prob_noisy * 100.0,
                snap.prob_crash * 100.0,
            )
            snapshots[rsym] = snap
            stale_map[rsym] = is_stale

        return snapshots, stale_map, None

    def run_scan_cycle(self, now_utc: datetime | None = None) -> ScanSummary:
        """Fetch latest closed candles, update HMM + Kalman signals, execute paper trades & alerts."""
        ref_utc = (now_utc or datetime.now(timezone.utc)).astimezone(timezone.utc)
        cycle_id = ref_utc.strftime("%Y-%m-%dT%H:%M:%SZ")
        default_regime_sym = self.config.regime_symbol.strip().upper()
        self._resolve_language(log_changes=True)
        base_watchlist = self._resolve_watchlist(log_changes=True)
        manual_holdings = self._resolve_holdings(log_changes=True)
        watchlist = (
            normalize_symbols((*base_watchlist, *manual_holdings.keys()))
            if manual_holdings
            else base_watchlist
        )
        symbol_regime_map = self._resolve_symbol_regime_map(
            watchlist, default_regime_sym
        )
        unique_regime_symbols = normalize_symbols(
            (default_regime_sym, *symbol_regime_map.values())
        )
        all_symbols = normalize_symbols((*unique_regime_symbols, *watchlist))

        errors: list[str] = []
        triggered: list[SignalEvent] = []
        suppressed: list[str] = []
        evaluations: list[SymbolEvaluationRecord] = []
        trade_executions: list[TradeExecutionResult] = []

        try:
            history = self.loader.update_watchlist_history(
                symbols=all_symbols,
                timeframes=(self.config.timeframe,),
                extended_hours=self.config.extended_hours,
            )
            quote_targets = (
                normalize_symbols((*watchlist, "SPY", "TLT"))
                if self.config.market_stress.enabled
                and self.market_stress_monitor is not None
                else watchlist
            )
            quotes_map = self._fetch_live_quotes_map(quote_targets)
        except AuthenticationError as exc:
            logger.error("Market data authentication error during scan: %s", exc)
            self._notify_auth_failure(exc, ref_utc)
            return ScanSummary(
                scanned_at_utc=ref_utc,
                regime=None,
                evaluated_symbols=0,
                triggered_signals=(),
                suppressed_cooldown=(),
                errors=(str(exc),),
            )

        regime_snapshots, regime_stale_map, fatal_regime_err = (
            self._evaluate_regime_snapshots(
                unique_regime_symbols=unique_regime_symbols,
                default_regime_sym=default_regime_sym,
                history=history,
                ref_utc=ref_utc,
                errors=errors,
            )
        )
        if fatal_regime_err is not None or default_regime_sym not in regime_snapshots:
            return ScanSummary(
                scanned_at_utc=ref_utc,
                regime=None,
                evaluated_symbols=0,
                triggered_signals=(),
                suppressed_cooldown=(),
                errors=(fatal_regime_err or f"Missing regime for {default_regime_sym}.",),
            )

        default_regime_snapshot = regime_snapshots[default_regime_sym]
        effective_symbol_regime: dict[str, str] = {
            sym: (
                symbol_regime_map[sym]
                if symbol_regime_map.get(sym) in regime_snapshots
                else default_regime_sym
            )
            for sym in watchlist
        }

        paper_snapshot: PaperAccountSnapshot | None = None
        crash_exit_by_symbol: dict[str, TradeExecutionResult] = {}
        if self.paper_trader is not None:
            try:
                paper_snapshot = self.paper_trader.get_account_snapshot(
                    include_open_orders=True
                )
            except Exception as exc:
                err = f"Failed reading Alpaca Paper account snapshot: {exc}"
                logger.warning(err)
                errors.append(err)

            if paper_snapshot is not None:
                grouped_by_regime: dict[str, list[str]] = {}
                for sym in watchlist:
                    eff_rsym = effective_symbol_regime[sym]
                    grouped_by_regime.setdefault(eff_rsym, []).append(sym)
                for eff_rsym, group_syms in grouped_by_regime.items():
                    grp_snapshot = regime_snapshots[eff_rsym]
                    grp_stale = regime_stale_map.get(eff_rsym, False)
                    if not grp_snapshot.allows_long and not grp_stale:
                        crash_results = self.paper_trader.handle_crash_regime(
                            watchlist=group_syms,
                            bar_timestamp=grp_snapshot.bar_timestamp,
                            snapshot=paper_snapshot,
                        )
                        for res in crash_results:
                            trade_executions.append(res)
                            crash_exit_by_symbol[res.symbol] = res
                            paper_snapshot = self._apply_trade_to_snapshot(
                                paper_snapshot, res
                            )
                            self.notifier.send_trade_execution(res, grp_snapshot)
                            if res.action == "FAILED" and res.reason:
                                errors.append(
                                    f"Paper crash exit failed for {res.symbol}: {res.reason}"
                                )

        # Prune in-memory Profit-Ride state for positions closed outside the scanner
        # (skip when paper_trader is enabled but snapshot fetch transiently failed).
        if not self.config.dry_run and (
            self.paper_trader is None or paper_snapshot is not None
        ):
            owned_now: set[str] = set(manual_holdings.keys())
            if paper_snapshot is not None:
                owned_now.update(paper_snapshot.positions.keys())
            self._profit_ride_armed_symbols.intersection_update(owned_now)

        earnings_map: dict[str, EarningsBlackoutStatus] = {}
        if self.config.earnings_blackout_enabled and self.earnings_store is not None:
            ref_date_et = ref_utc.astimezone(TIMEZONE_ET).date()
            try:
                earnings_map = self.earnings_store.check_many(
                    watchlist,
                    ref_date_et,
                    days_before=self.config.earnings_blackout_days_before,
                    days_after=self.config.earnings_blackout_days_after,
                )
            except Exception as exc:
                logger.warning("Earnings blackout check failed (fail-open): %s", exc)

        news_map: dict[str, NewsRiskAssessment] = {}
        macro_news_symbols = normalize_symbols(
            (*all_symbols, *DEFAULT_MACRO_NEWS_SYMBOLS)
        )
        if self.config.news_guard_enabled and self.news_monitor is not None:
            try:
                news_map = self.news_monitor.assess_symbols(
                    macro_news_symbols,
                    now_utc=ref_utc,
                    lookback_hours=self.config.news_lookback_hours,
                    severity_threshold=self.config.news_severity_threshold,
                )
            except Exception as exc:
                logger.warning("News risk check failed (fail-open): %s", exc)

        macro_status: MacroShieldStatus | None = None
        if self.config.macro_shield_enabled and self.macro_shield_store is not None:
            try:
                macro_status = self.macro_shield_store.evaluate(
                    ref_utc, lookahead_days=1
                )
                if macro_status.is_blocked:
                    logger.info(
                        "Macro Shield ACTIVE during scan: %s", macro_status.reason
                    )
            except Exception as exc:
                logger.warning("Macro shield check failed (fail-open): %s", exc)

        market_stress: MarketStressSnapshot | None = None
        if self.config.market_stress.enabled and self.market_stress_monitor is not None:
            spy_chg = quotes_map.get("SPY", (None, None))[1]
            tlt_chg = quotes_map.get("TLT", (None, None))[1]
            try:
                market_stress = self.market_stress_monitor.evaluate(
                    ref_utc,
                    spy_change_pct=spy_chg,
                    tlt_change_pct=tlt_chg,
                )
                if market_stress.is_stressed:
                    logger.warning(
                        "Market Stress ACTIVE during scan: %s",
                        ", ".join(market_stress.trigger_reasons),
                    )
                    if self.cooldown_manager.can_alert(
                        "MACRO", "MARKET_STRESS", now_utc=ref_utc
                    ):
                        if self.notifier.send_market_stress_alert(
                            market_stress,
                            cooldown_hours=self.config.cooldown_hours,
                        ):
                            if not self.config.dry_run:
                                self.cooldown_manager.record_alert(
                                    "MACRO", "MARKET_STRESS", now_utc=ref_utc
                                )
            except Exception as exc:
                logger.warning("Market stress check failed (fail-open): %s", exc)

        regime_closed_dfs: dict[str, pd.DataFrame] = {}
        for rsym in regime_snapshots:
            raw_r = (history.get(rsym) or {}).get(self.config.timeframe)
            if raw_r is not None:
                c_r = filter_closed_bars(raw_r, self.config.timeframe, now_utc=ref_utc)
                if not c_r.empty:
                    regime_closed_dfs[rsym] = c_r

        # Emit bad-news alerts for macro/sector regime ETFs not already in the watchlist
        # so operators know why downstream BUYs were blocked by macro_news.
        watchlist_set = set(watchlist)
        alerted_macro_syms = normalize_symbols(
            (*unique_regime_symbols, *DEFAULT_MACRO_NEWS_SYMBOLS)
        )
        for rsym in alerted_macro_syms:
            if rsym in watchlist_set:
                continue
            rsym_news = news_map.get(rsym)
            if (
                rsym_news is not None
                and rsym_news.is_high_risk
                and self.cooldown_manager.can_alert(rsym, "BAD_NEWS", now_utc=ref_utc)
            ):
                if self.notifier.send_bad_news_alert(
                    rsym_news,
                    triggered_exit=False,
                    cooldown_hours=self.config.cooldown_hours,
                ):
                    if not self.config.dry_run:
                        self.cooldown_manager.record_alert(
                            rsym, "BAD_NEWS", now_utc=ref_utc
                        )

        evaluated_count = 0
        watchlist_size = len(watchlist)
        for sym in watchlist:
            eff_rsym = effective_symbol_regime[sym]
            sym_regime_snapshot = regime_snapshots[eff_rsym]
            sym_regime_stale = regime_stale_map.get(eff_rsym, False)
            raw_df = (history.get(sym) or {}).get(self.config.timeframe)
            sym_news = news_map.get(sym)
            macro_news = select_macro_news_for_symbol(
                news_map,
                symbol=sym,
                regime_symbol=eff_rsym,
                default_regime_symbol=default_regime_sym,
            )
            if (
                sym_news is not None
                and sym_news.is_high_risk
                and self.cooldown_manager.can_alert(sym, "BAD_NEWS", now_utc=ref_utc)
            ):
                live_pct = quotes_map.get(sym, (None, None))[1]
                news_triggers_exit = bool(
                    sym_news.is_critical
                    and live_pct is not None
                    and math.isfinite(live_pct)
                    and live_pct <= -self.config.news_exit_price_drop_pct
                )
                if self.notifier.send_bad_news_alert(
                    sym_news,
                    triggered_exit=news_triggers_exit,
                    cooldown_hours=self.config.cooldown_hours,
                ):
                    if not self.config.dry_run:
                        self.cooldown_manager.record_alert(
                            sym, "BAD_NEWS", now_utc=ref_utc
                        )
            ok, paper_snapshot = self._scan_single_symbol(
                sym=sym,
                raw_df=raw_df,
                quotes_map=quotes_map,
                regime_snapshot=sym_regime_snapshot,
                regime_stale=sym_regime_stale,
                cycle_id=cycle_id,
                ref_utc=ref_utc,
                watchlist_size=watchlist_size,
                errors=errors,
                triggered=triggered,
                suppressed=suppressed,
                evaluations=evaluations,
                paper_snapshot=paper_snapshot,
                trade_executions=trade_executions,
                crash_exit_by_symbol=crash_exit_by_symbol,
                regime_df=regime_closed_dfs.get(eff_rsym),
                earnings_status=earnings_map.get(sym),
                news_assessment=sym_news,
                macro_news_assessment=(
                    macro_news
                    if macro_news is not None and macro_news.symbol != sym
                    else None
                ),
                macro_status=macro_status,
                market_stress=market_stress,
                manual_holding=manual_holdings.get(sym),
            )
            if ok:
                evaluated_count += 1

        if watchlist_size > AUTO_INFO_WATCHLIST_THRESHOLD:
            ranked = sorted(
                (r for r in evaluations if r.kalman_zscore is not None),
                key=lambda r: r.kalman_zscore
                if r.kalman_zscore is not None
                else float("inf"),
            )[:3]
            if ranked:
                lowest_summary = ", ".join(
                    f"{r.symbol}={r.kalman_zscore:.2f}" for r in ranked
                )
                logger.info(
                    "Lowest Z-scores [%s]: %s", self.config.timeframe, lowest_summary
                )

        return ScanSummary(
            scanned_at_utc=ref_utc,
            regime=default_regime_snapshot,
            evaluated_symbols=evaluated_count,
            triggered_signals=tuple(triggered),
            suppressed_cooldown=tuple(suppressed),
            errors=tuple(errors),
            evaluations=tuple(evaluations),
            trade_executions=tuple(trade_executions),
            regimes=dict(regime_snapshots),
        )

    def _check_equity_market_session(self, date_et: date) -> MarketSession | None:
        """Query market calendar/hours read-only endpoint for holidays and early closes."""
        session_fn = getattr(self.loader, "get_equity_market_session", None)
        if callable(session_fn):
            session_obj = session_fn(date_et)
            if isinstance(session_obj, MarketSession):
                return session_obj
        hours_fn = getattr(self.loader, "get_equity_market_hours", None)
        if callable(hours_fn):
            is_open = hours_fn(date_et)
            if isinstance(is_open, bool):
                return MarketSession(is_open=is_open, open_et=None, close_et=None)
        return None

    def _check_equity_market_open(self, date_et: date) -> bool | None:
        """Return whether US equities trade on ``date_et``."""
        session = self._check_equity_market_session(date_et)
        return session.is_open if session is not None else None

    def run_heartbeat(self, now_utc: datetime | None = None) -> HeartbeatReport:
        """Verify provider auth, market calendar, optional paper portfolio, and notify Discord."""
        ref_utc = (now_utc or datetime.now(timezone.utc)).astimezone(timezone.utc)
        self._resolve_language(log_changes=True)
        today_et = ref_utc.astimezone(TIMEZONE_ET).date()
        started = time.perf_counter()
        provider = (
            getattr(self.loader, "provider_name", None) or self.config.provider
        ).strip().lower()
        if provider not in SUPPORTED_PROVIDERS:
            provider = self.config.provider

        token_remaining_hours: float | None = None
        token_expiring_soon = False
        session_close_et: dt_time | None = None
        paper_snapshot: PaperAccountSnapshot | None = None

        try:
            quotes_df = self.loader.get_realtime_quotes([self.config.regime_symbol])
            latency_ms = (time.perf_counter() - started) * 1000.0

            if quotes_df.empty or self.config.regime_symbol not in quotes_df.index:
                raise DataLoaderError(
                    f"Empty quote response for {self.config.regime_symbol} during heartbeat."
                )

            spy_price = _coerce_optional_float(
                quotes_df.loc[self.config.regime_symbol, "last_price"]
            )
            if spy_price is None:
                spy_price = _coerce_optional_float(
                    quotes_df.loc[self.config.regime_symbol, "close_price"]
                )

            session_info = self._check_equity_market_session(today_et)
            market_open = session_info.is_open if session_info is not None else None
            if session_info is not None and session_info.close_et is not None:
                session_close_et = session_info.close_et.time()

            token_status = (
                "Static API Key (No Expiry)"
                if provider == "alpaca"
                else "Valid (Refresh & Access OK)"
            )
            if provider == "schwab":
                client_obj = getattr(self.loader, "client", None)
                remaining_td = get_refresh_token_remaining(client_obj)
                if remaining_td is not None:
                    token_remaining_hours = max(
                        0.0, remaining_td.total_seconds() / 3600.0
                    )
                    if token_remaining_hours < self.config.token_warn_hours:
                        token_expiring_soon = True
                        token_status = (
                            f"EXPIRING SOON ({token_remaining_hours:.1f}h left — re-auth soon)"
                        )
                    else:
                        token_status = (
                            f"Valid ({token_remaining_hours / 24.0:.1f}d refresh left)"
                        )

            if self.paper_trader is not None:
                try:
                    paper_snapshot = self.paper_trader.get_account_snapshot(
                        include_open_orders=False
                    )
                except Exception as exc:
                    logger.warning(
                        "Heartbeat could not read Alpaca Paper account: %s", exc
                    )

            hb_macro: MacroShieldStatus | None = None
            if self.config.macro_shield_enabled and self.macro_shield_store is not None:
                try:
                    hb_macro = self.macro_shield_store.evaluate(
                        ref_utc, lookahead_days=1
                    )
                except Exception as exc:
                    logger.warning("Heartbeat macro shield check failed: %s", exc)

            hb_stress: MarketStressSnapshot | None = None
            if self.config.market_stress.enabled and self.market_stress_monitor is not None:
                try:
                    hb_stress = self.market_stress_monitor.evaluate(ref_utc)
                except Exception as exc:
                    logger.warning("Heartbeat market stress check failed: %s", exc)

            report = HeartbeatReport(
                checked_at_utc=ref_utc,
                healthy=True,
                token_status=token_status,
                spy_price=spy_price,
                api_latency_ms=latency_ms,
                market_open_today=market_open,
                provider=provider,
                refresh_token_remaining_hours=token_remaining_hours,
                token_expiring_soon=token_expiring_soon,
                session_close_et=session_close_et,
                paper_snapshot=paper_snapshot,
                macro_status=hb_macro,
                market_stress=hb_stress,
            )
        except (AuthenticationError, NetworkConnectionError, DataLoaderError) as exc:
            logger.error("Heartbeat check FAILED: %s", exc)
            report = HeartbeatReport(
                checked_at_utc=ref_utc,
                healthy=False,
                token_status="Expired or Unreachable",
                spy_price=None,
                api_latency_ms=None,
                market_open_today=None,
                error_message=str(exc),
                provider=provider,
            )
        except Exception as exc:
            logger.exception("Unexpected error during heartbeat check: %s", exc)
            report = HeartbeatReport(
                checked_at_utc=ref_utc,
                healthy=False,
                token_status="Unexpected Error",
                spy_price=None,
                api_latency_ms=None,
                market_open_today=None,
                error_message=str(exc),
                provider=provider,
            )

        self.notifier.send_heartbeat(
            report=report,
            watchlist=self._resolve_watchlist(),
            timeframe=self.config.timeframe,
            entry_zscore=self.config.entry_zscore,
        )
        self._emit_audit_record(
            HeartbeatAuditRecord(
                checked_at_utc=report.checked_at_utc,
                healthy=report.healthy,
                token_status=report.token_status,
                spy_price=report.spy_price,
                api_latency_ms=report.api_latency_ms,
                market_open_today=report.market_open_today,
                timeframe=self.config.timeframe,
                dry_run=self.config.dry_run,
                error_message=report.error_message,
                provider=report.provider,
                refresh_token_remaining_hours=report.refresh_token_remaining_hours,
                paper_equity=(
                    report.paper_snapshot.equity if report.paper_snapshot else None
                ),
                paper_open_positions=(
                    len(report.paper_snapshot.positions)
                    if report.paper_snapshot
                    else None
                ),
            )
        )
        return report

    def _send_system_error_alert(
        self,
        *,
        title_key: str,
        exc: Exception,
        now_utc: datetime,
    ) -> None:
        lang = self._resolve_language(log_changes=False)
        embed = {
            "title": t(title_key, lang=lang),
            "description": t("scanner.loop.error_description", lang=lang),
            "color": DISCORD_COLOR_ALERT_RED,
            "fields": [
                {
                    "name": t("scanner.hb.field_error", lang=lang),
                    "value": f"```{redact_secrets(str(exc))[:900]}```",
                    "inline": False,
                }
            ],
            "footer": {"text": t("scanner.loop.error_footer", lang=lang)},
            "timestamp": now_utc.isoformat(),
        }
        try:
            self.notifier.send_embed(embed)
        except Exception:
            pass

    def run_forever(
        self,
        stop_check: Callable[[], bool] | None = None,
        sleep_fn: Callable[[float], None] = time.sleep,
        now_fn: Callable[[], datetime] | None = None,
    ) -> None:
        """Run continuous US market-hours scheduler for 09:25 ET heartbeat and candle scans."""
        get_now = now_fn or (lambda: datetime.now(TIMEZONE_ET))
        heartbeat_sent_date: date | None = None
        skip_dates: set[date] = set()
        session_close_override_et: dict[date, dt_time] = {}
        calendar_checked_dates: set[date] = set()
        last_system_alert_utc: datetime | None = None

        stop_requested = False

        def _handle_sig(_signum: int, _frame: Any) -> None:
            nonlocal stop_requested
            stop_requested = True

        prev_sigint = signal.getsignal(signal.SIGINT)
        prev_sigterm = signal.getsignal(signal.SIGTERM)
        try:
            signal.signal(signal.SIGINT, _handle_sig)
            signal.signal(signal.SIGTERM, _handle_sig)
        except ValueError:
            pass

        def should_stop() -> bool:
            return stop_requested or (stop_check() if stop_check else False)

        mode_desc = "PAPER AUTO-TRADE" if self.paper_trader is not None else "ALERT-ONLY"
        logger.info(
            "Starting Schwab Radar live scanner (%s | provider=%s) | Timeframe=%s | Watchlist=%s | Cooldown=%.1fh",
            mode_desc,
            self.config.provider,
            self.config.timeframe,
            ",".join(self._resolve_watchlist()),
            self.config.cooldown_hours,
        )

        try:
            while not should_stop():
                now_et = get_now()
                if now_et.tzinfo is None:
                    now_et = now_et.replace(tzinfo=TIMEZONE_ET)
                else:
                    now_et = now_et.astimezone(TIMEZONE_ET)

                today_et = now_et.date()
                if (
                    is_us_trading_weekday(now_et)
                    and today_et not in calendar_checked_dates
                    and now_et.time() >= MARKET_OPEN_ET
                ):
                    calendar_checked_dates.add(today_et)
                    try:
                        session_info = self._check_equity_market_session(today_et)
                    except Exception as exc:
                        logger.debug("Mid-day market calendar check failed: %s", exc)
                        session_info = None
                    if session_info is not None:
                        if session_info.is_open is False:
                            logger.info(
                                "US Equity Market closed on %s (holiday). Skipping today's scans.",
                                today_et,
                            )
                            skip_dates.add(today_et)
                        elif (
                            session_info.close_et is not None
                            and session_info.close_et.time() < MARKET_CLOSE_ET
                        ):
                            close_t = session_info.close_et.time()
                            logger.info(
                                "Early close detected on %s at %s ET.",
                                today_et,
                                close_t.strftime("%H:%M"),
                            )
                            session_close_override_et[today_et] = close_t

                event_type, target_et = next_scheduled_event(
                    now_et=now_et,
                    timeframe=self.config.timeframe,
                    heartbeat_sent_date=heartbeat_sent_date,
                    heartbeat_time=self.config.heartbeat_time_et,
                    settle_delay_seconds=self.config.settle_delay_seconds,
                    skip_dates=skip_dates,
                    session_close_override_et=session_close_override_et,
                )

                wait_seconds = (target_et - now_et).total_seconds()
                if wait_seconds > 0:
                    logger.info(
                        "Next scheduled %s at %s (sleeping %.0fs).",
                        event_type,
                        target_et.strftime("%Y-%m-%d %H:%M:%S %Z"),
                        wait_seconds,
                    )
                    while not should_stop():
                        now_check = get_now()
                        now_check = (
                            now_check.replace(tzinfo=TIMEZONE_ET)
                            if now_check.tzinfo is None
                            else now_check.astimezone(TIMEZONE_ET)
                        )
                        remaining = (target_et - now_check).total_seconds()
                        if remaining <= 0:
                            break
                        sleep_fn(min(remaining, 30.0))

                if should_stop():
                    break

                exec_et = get_now()
                exec_et = (
                    exec_et.replace(tzinfo=TIMEZONE_ET)
                    if exec_et.tzinfo is None
                    else exec_et.astimezone(TIMEZONE_ET)
                )
                exec_utc = exec_et.astimezone(timezone.utc)
                exec_date = exec_et.date()

                if event_type == "heartbeat":
                    heartbeat_sent_date = exec_date
                    calendar_checked_dates.add(exec_date)
                    try:
                        report = self.run_heartbeat(now_utc=exec_utc)
                        if report.market_open_today is False:
                            logger.info(
                                "US Equity Market closed on %s (holiday). Skipping today's scans.",
                                exec_date,
                            )
                            skip_dates.add(exec_date)
                        elif (
                            report.session_close_et is not None
                            and report.session_close_et < MARKET_CLOSE_ET
                        ):
                            logger.info(
                                "Early close detected on %s at %s ET.",
                                exec_date,
                                report.session_close_et.strftime("%H:%M"),
                            )
                            session_close_override_et[exec_date] = report.session_close_et
                        logger.info(
                            "Heartbeat completed (healthy=%s, market_open=%s).",
                            report.healthy,
                            report.market_open_today,
                        )
                    except Exception as exc:
                        logger.exception("Unhandled error in heartbeat cycle: %s", exc)
                        if last_system_alert_utc is None or (
                            exec_utc - last_system_alert_utc
                        ) >= timedelta(hours=1):
                            self._send_system_error_alert(
                                title_key="scanner.loop.heartbeat_error_title",
                                exc=exc,
                                now_utc=exec_utc,
                            )
                            last_system_alert_utc = exec_utc
                else:
                    try:
                        summary = self.run_scan_cycle(now_utc=exec_utc)
                        logger.info(
                            "Scan cycle complete: evaluated=%d, alerts=%d, trades=%d, cooldown_suppressed=%d, errors=%d",
                            summary.evaluated_symbols,
                            len(summary.triggered_signals),
                            len(summary.trade_executions),
                            len(summary.suppressed_cooldown),
                            len(summary.errors),
                        )
                    except Exception as exc:
                        logger.exception("Unhandled error in scan cycle: %s", exc)
                        if last_system_alert_utc is None or (
                            exec_utc - last_system_alert_utc
                        ) >= timedelta(hours=1):
                            self._send_system_error_alert(
                                title_key="scanner.loop.scan_error_title",
                                exc=exc,
                                now_utc=exec_utc,
                            )
                            last_system_alert_utc = exec_utc
        finally:
            try:
                signal.signal(signal.SIGINT, prev_sigint)
                signal.signal(signal.SIGTERM, prev_sigterm)
            except ValueError:
                pass
            logger.info("Schwab Radar scanner stopped cleanly.")
