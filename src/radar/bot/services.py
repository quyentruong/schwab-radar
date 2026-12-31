"""Quant inference, charting, backtesting, portfolio, and dry-scan services."""

from __future__ import annotations

import asyncio
import io
import logging
import math
import os
import sys
import tempfile
import threading
from dataclasses import dataclass, field
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Any, Callable, Protocol, Sequence

import pandas as pd

from radar.backtest import (
    ABComparisonResult,
    AutoTuneConfig,
    BacktestConfig,
    SymbolTuneResult,
    _count_blocked_buys,
    _shade_hmm_regimes,
    plot_backtest_results,
    run_ab_comparison,
    tune_watchlist_params,
)
from radar.bot.config import (
    MAX_CHART_BARS,
    BotConfig,
    QuantOverrides,
    ResolvedQuantParams,
    _validate_single_symbol,
)
from radar.data import (
    DEFAULT_MACRO_NEWS_SYMBOLS,
    SUPPORTED_PROVIDERS,
    SUPPORTED_TIMEFRAMES,
    TIMEZONE_ET,
    AuthenticationError,
    DataLoaderError,
    DataPaths,
    EarningsCalendarStore,
    HoldingRecord,
    HoldingsStore,
    KalmanParamSet,
    MacroEvent,
    MacroShieldStatus,
    MacroShieldStore,
    ManualShieldState,
    MarketDataStore,
    MarketStressMonitor,
    MarketStressSnapshot,
    NewsRiskMonitor,
    RegimeMapping,
    RegimeMapStore,
    ResolvedSymbolParams,
    SymbolParamProfile,
    SymbolParamsStore,
    WatchlistStore,
    create_data_loader,
    load_alpaca_config_from_env,
    normalize_symbols,
    parse_symbol_tokens,
    select_macro_news_for_symbol,
)
from radar.execution import AlpacaPaperTrader, PaperAccountSnapshot, PaperTradingConfig
from radar.i18n import DEFAULT_LANGUAGE, get_regime_label, normalize_language, t
from radar.quant import (
    REGIME_COLORS,
    BullExitConfig,
    BullExitEvaluator,
    CrashGuardEvaluator,
    KalmanSignalGenerator,
    evaluate_bull_exit,
    evaluate_entry_guard,
    infer_causal_position_context,
)
from radar.scanner import (
    SUPPORTED_SCANNER_TIMEFRAMES,
    AlertCooldownManager,
    RegimeSnapshot,
    evaluate_causal_regime,
    filter_closed_bars,
)
from radar.telemetry import redact_secrets

_MATPLOTLIB_LOCK = threading.Lock()
_PROJECT_ROOT = Path(__file__).resolve().parents[3]
logger = logging.getLogger(__name__)


class _HistoryDataLoader(Protocol):
    """Minimal data loader interface required for on-demand cache hydration."""

    def update_symbol_history(
        self,
        symbol: str,
        timeframe: str = "1d",
        extended_hours: bool = False,
        force_full: bool = False,
    ) -> pd.DataFrame: ...


def _default_loader_factory(store: MarketDataStore) -> _HistoryDataLoader:
    return create_data_loader(store=store, non_interactive=True)


def _is_symbol_cached(store: MarketDataStore, symbol: str, timeframe: str) -> bool:
    """Return True when ``store`` has a non-empty cached OHLCV frame for ``(symbol, timeframe)``."""
    df = store.load(symbol, timeframe)
    return df is not None and not df.empty


def _coerce_finite_float(value: object) -> float | None:
    """Return ``float(value)`` when finite and non-boolean, else ``None``."""
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, (int, float, str)):
        try:
            num = float(value)
        except (TypeError, ValueError):
            return None
        return num if math.isfinite(num) else None
    return None


@dataclass(frozen=True)
class _RadarCandidate:
    """Typed intermediate candidate row computed before batch news-risk evaluation."""

    symbol: str
    close_px: float
    trend: float
    zscore: float
    bar_timestamp: pd.Timestamp
    regime: RegimeSnapshot
    kp: KalmanParamSet
    source: str
    live_price: float | None
    daily_change_pct: float | None
    quote_time_utc: pd.Timestamp | None
    shock_active: bool
    shock_reason: str
    is_owned: bool = False
    holding_entry_price: float | None = None
    reg_above_sma: bool = True
    trend_rising: bool = True
    wave_crossed_base: bool = False
    peak_close: float | None = None
    entry_atr: float | None = None


@dataclass(frozen=True)
class RadarSymbolRow:
    """Single symbol row in the causal ``/radar`` ranking."""

    symbol: str
    status: str  # "OK" | "MISSING" | "INSUFFICIENT" | "NON_FINITE"
    close_price: float | None = None
    kalman_trend: float | None = None
    kalman_zscore: float | None = None
    deviation_pct: float | None = None
    bar_timestamp: pd.Timestamp | None = None
    regime_symbol: str | None = None
    regime: int | None = None
    regime_allows_long: bool | None = None
    entry_zscore: float | None = None
    exit_zscore: float | None = None
    base_exit_zscore: float | None = None
    bull_exit_active: bool = False
    is_owned: bool = False
    param_source: str = "default"
    live_price: float | None = None
    daily_change_pct: float | None = None
    quote_time_utc: pd.Timestamp | None = None
    gate_status: str = "NONE"
    gate_reason: str | None = None
    gate_detail: str | None = None


@dataclass(frozen=True)
class RadarSnapshot:
    """Causal Tier 1 regime + ranked Tier 2 watchlist snapshot."""

    timeframe: str
    generated_at_utc: datetime
    regime: RegimeSnapshot
    rows: tuple[RadarSymbolRow, ...]
    entry_zscore: float
    exit_zscore: float
    regimes: tuple[RegimeSnapshot, ...] = ()
    regime_mode: str = "fixed"
    live_quotes_used: bool = False
    live_quotes_at_utc: datetime | None = None
    bars_refreshed: bool = False
    shock_gap_down_pct: float = 0.07
    hmm_crash_prob_threshold: float = 0.40
    macro_status: MacroShieldStatus | None = None
    market_stress: MarketStressSnapshot | None = None


@dataclass(frozen=True)
class MacroOverviewSnapshot:
    """Combined snapshot powering ``/macro status``."""

    status: MacroShieldStatus
    events: tuple[MacroEvent, ...]
    stress: MarketStressSnapshot | None
    macro_news: tuple[Any, ...] = ()
    days: int = 14
    generated_at_utc: datetime = field(
        default_factory=lambda: datetime.now(timezone.utc)
    )


@dataclass(frozen=True)
class ChartRenderResult:
    """In-memory PNG chart and latest indicator metrics for ``/chart``."""

    symbol: str
    timeframe: str
    png_bytes: bytes
    last_bar_utc: pd.Timestamp
    close_price: float
    kalman_trend: float
    kalman_zscore: float
    regime: RegimeSnapshot


@dataclass(frozen=True)
class BacktestCommandResult:
    """Summary metrics and equity/signal PNG bytes for ``/backtest``."""

    ab_result: ABComparisonResult
    png_bytes: bytes
    blocked_buys: int


@dataclass(frozen=True)
class MultiBacktestCommandResult:
    """Aggregated summary results for multi-symbol ``/backtest`` runs."""

    results: tuple[ABComparisonResult, ...]
    failed_symbols: tuple[tuple[str, str], ...]
    timeframe: str
    requested_symbols: tuple[str, ...]
    regime_label: str
    window_type: str
    rolling_window: int
    entry_zscore: float
    exit_zscore: float
    slippage_bps: float
    exit_on_crash: bool
    blocked_by_symbol: dict[str, int] = field(default_factory=dict)


@dataclass(frozen=True)
class WatchlistStatusSnapshot:
    """Effective watchlist, overlay delta vs ``.env``, and cache readiness snapshot."""

    symbols: tuple[str, ...]
    base_symbols: tuple[str, ...]
    added_overlay: tuple[str, ...]
    removed_overlay: tuple[str, ...]
    is_customized: bool
    timeframe: str
    cached_symbols: tuple[str, ...]
    missing_cache_symbols: tuple[str, ...]
    max_size: int
    regime_map: dict[str, RegimeMapping] = field(default_factory=dict)
    regime_mode: str = "auto"


@dataclass(frozen=True)
class WatchlistRegimeResult:
    """Outcome of a ``/watchlist regime`` view, set, or clear operation."""

    action: str  # "view" | "set" | "clear"
    mapping: RegimeMapping
    cleared_override: bool = False
    prefetched_timeframe: str | None = None
    failed_validation: tuple[tuple[str, str], ...] = ()


@dataclass(frozen=True)
class WatchlistMutationResult:
    """Outcome of a ``/watchlist add|remove|reset`` operation."""

    action: str  # "add" | "remove" | "reset"
    changed: tuple[str, ...]
    skipped: tuple[str, ...]
    invalid: tuple[str, ...]
    failed_validation: tuple[tuple[str, str], ...]
    watchlist: tuple[str, ...]
    prefetched_timeframe: str | None = None


@dataclass(frozen=True)
class HoldingsStatusSnapshot:
    """Snapshot of manually tracked owned positions and cache readiness."""

    holdings: tuple[HoldingRecord, ...]
    timeframe: str
    cached_symbols: tuple[str, ...]
    missing_cache_symbols: tuple[str, ...]
    max_size: int
    bull_exit_enabled: bool
    bull_exit_boost: float


@dataclass(frozen=True)
class HoldingsMutationResult:
    """Outcome of a ``/holdings add|remove|clear`` operation."""

    action: str  # "add" | "remove" | "clear"
    changed: tuple[str, ...]
    skipped: tuple[str, ...]
    invalid: tuple[str, ...]
    failed_validation: tuple[tuple[str, str], ...]
    holdings: tuple[HoldingRecord, ...]
    prefetched_timeframe: str | None = None
    cleared_count: int = 0


@dataclass(frozen=True)
class SymbolParamsViewResult:
    """Snapshot for ``/params view`` (single symbol detail or watchlist overview)."""

    timeframe: str
    symbol: str | None
    resolved_list: tuple[ResolvedSymbolParams, ...]
    default_params: KalmanParamSet
    regime_map: dict[str, RegimeMapping] = field(default_factory=dict)


@dataclass(frozen=True)
class ParamsTuneCommandResult:
    """Outcome of ``/params tune`` across one or more symbols."""

    timeframe: str
    objective: str
    applied: bool
    results: tuple[SymbolTuneResult, ...]
    failed_symbols: tuple[tuple[str, str], ...] = ()


class WatchlistService:
    """Manages persistent overlay watchlist mutations and optional cache pre-warming."""

    def __init__(
        self,
        config: BotConfig,
        *,
        loader_factory: Callable[[MarketDataStore], _HistoryDataLoader] | None = None,
        secrets: Sequence[str] = (),
    ) -> None:
        self.config = config
        self.store = MarketDataStore(
            data_dir=config.data_dir, file_format=config.file_format
        )
        data_paths = DataPaths.from_root(config.data_dir)
        watchlist_path = config.watchlist_path or data_paths.watchlist
        self.watchlist_store = WatchlistStore(
            state_path=watchlist_path,
            base_watchlist=config.watchlist,
        )
        regime_map_path = config.regime_map_path or data_paths.regime_map
        self.regime_map_store = RegimeMapStore(state_path=regime_map_path)
        self._loader_factory = loader_factory or _default_loader_factory
        self.secrets = tuple(dict.fromkeys([config.bot_token, *secrets]))
        self._fetch_lock = threading.Lock()

    def _validate_and_prefetch(
        self,
        symbols: Sequence[str],
        timeframe: str,
        *,
        lang: str = DEFAULT_LANGUAGE,
    ) -> tuple[tuple[str, ...], tuple[tuple[str, str], ...]]:
        """Validate new symbols against the active provider and pre-warm OHLCV cache."""
        if not symbols:
            return (), ()

        valid_symbols: list[str] = []
        failed: list[tuple[str, str]] = []
        loader: _HistoryDataLoader | None = None
        with self._fetch_lock:
            try:
                loader = self._loader_factory(self.store)
                for idx, sym in enumerate(symbols):
                    try:
                        df = loader.update_symbol_history(sym, timeframe=timeframe)
                        if df is None or df.empty:
                            failed.append(
                                (
                                    sym,
                                    t(
                                        "bot.err.no_data_returned",
                                        lang=lang,
                                        timeframe=timeframe,
                                    ),
                                )
                            )
                            continue
                        valid_symbols.append(sym)
                    except AuthenticationError as exc:
                        safe_err = redact_secrets(str(exc), self.secrets)
                        logger.warning(
                            "Watchlist validation aborted on auth error (%s): %s",
                            sym,
                            safe_err,
                        )
                        for remaining in symbols[idx:]:
                            failed.append((remaining, safe_err))
                        break
                    except (DataLoaderError, ValueError, OSError) as exc:
                        safe_err = redact_secrets(str(exc), self.secrets)
                        logger.warning(
                            "Watchlist validation failed for %s [%s]: %s",
                            sym,
                            timeframe,
                            safe_err,
                        )
                        failed.append((sym, safe_err))
            except (DataLoaderError, ValueError, OSError) as exc:
                safe_err = redact_secrets(str(exc), self.secrets)
                logger.warning(
                    "Unable to initialize data loader for watchlist validation: %s",
                    safe_err,
                )
                for sym in symbols:
                    failed.append((sym, safe_err))
            finally:
                close_fn = getattr(loader, "close", None)
                if callable(close_fn):
                    close_fn()

        return tuple(valid_symbols), tuple(failed)

    def get_status(self, timeframe: str | None = None) -> WatchlistStatusSnapshot:
        """Return the effective watchlist, overlay diff, and cache status per symbol."""
        tf = (timeframe or self.config.timeframe).strip().lower()
        if tf not in SUPPORTED_TIMEFRAMES:
            raise ValueError(
                f"Unsupported timeframe '{tf}'. Expected {SUPPORTED_TIMEFRAMES}."
            )

        state = self.watchlist_store.get_state()
        effective = state.effective_symbols
        cached: list[str] = []
        missing: list[str] = []
        for sym in effective:
            if _is_symbol_cached(self.store, sym, tf):
                cached.append(sym)
            else:
                missing.append(sym)

        regime_map = self.regime_map_store.resolve_many(
            effective,
            default_regime=self.config.regime_symbol,
            regime_mode=self.config.regime_mode,
            auto_discover=False,
        )
        return WatchlistStatusSnapshot(
            symbols=effective,
            base_symbols=state.base_symbols,
            added_overlay=state.added,
            removed_overlay=state.removed,
            is_customized=state.is_customized,
            timeframe=tf,
            cached_symbols=tuple(cached),
            missing_cache_symbols=tuple(missing),
            max_size=self.watchlist_store.max_size,
            regime_map=regime_map,
            regime_mode=self.config.regime_mode,
        )

    def add_symbols(
        self,
        raw_symbols: str,
        *,
        validate: bool = True,
        timeframe: str | None = None,
        updated_by: str | None = None,
        lang: str = DEFAULT_LANGUAGE,
    ) -> WatchlistMutationResult:
        """Validate, optionally pre-warm cache, and add symbols to the overlay watchlist."""
        tf = (timeframe or self.config.timeframe).strip().lower()
        if tf not in SUPPORTED_TIMEFRAMES:
            raise ValueError(
                f"Unsupported timeframe '{tf}'. Expected {SUPPORTED_TIMEFRAMES}."
            )

        valid_tokens, invalid_tokens = parse_symbol_tokens(raw_symbols)
        current = self.watchlist_store.load()
        current_set = set(current)
        already_present = tuple(sym for sym in valid_tokens if sym in current_set)
        candidates = tuple(sym for sym in valid_tokens if sym not in current_set)

        if not candidates:
            return WatchlistMutationResult(
                action="add",
                changed=(),
                skipped=already_present,
                invalid=invalid_tokens,
                failed_validation=(),
                watchlist=current,
                prefetched_timeframe=tf if validate else None,
            )

        projected = len(current) + len(candidates)
        if projected > self.watchlist_store.max_size:
            raise ValueError(
                t(
                    "bot.err.watchlist_limit",
                    lang=lang,
                    max_size=self.watchlist_store.max_size,
                    current=len(current),
                    adding=len(candidates),
                    projected=projected,
                )
            )

        failed_validation: tuple[tuple[str, str], ...] = ()
        to_persist = candidates
        if validate:
            to_persist, failed_validation = self._validate_and_prefetch(
                candidates, tf, lang=lang
            )

        if not to_persist:
            return WatchlistMutationResult(
                action="add",
                changed=(),
                skipped=already_present,
                invalid=invalid_tokens,
                failed_validation=failed_validation,
                watchlist=current,
                prefetched_timeframe=tf if validate else None,
            )

        added_now, skipped_on_write, updated_watchlist = self.watchlist_store.add_symbols(
            to_persist, updated_by=updated_by
        )
        if validate and added_now and self.config.regime_mode == "auto":
            resolved_map = self.regime_map_store.resolve_many(
                added_now,
                default_regime=self.config.regime_symbol,
                regime_mode="auto",
                auto_discover=True,
            )
            missing_etfs = [
                etf
                for etf in normalize_symbols(
                    [m.regime_symbol for m in resolved_map.values()]
                )
                if not _is_symbol_cached(self.store, etf, tf)
            ]
            if missing_etfs:
                self._validate_and_prefetch(missing_etfs, tf, lang=lang)
        skipped_all = tuple(dict.fromkeys([*already_present, *skipped_on_write]))
        return WatchlistMutationResult(
            action="add",
            changed=added_now,
            skipped=skipped_all,
            invalid=invalid_tokens,
            failed_validation=failed_validation,
            watchlist=updated_watchlist,
            prefetched_timeframe=tf if validate else None,
        )

    def remove_symbols(
        self,
        raw_symbols: str,
        *,
        updated_by: str | None = None,
    ) -> WatchlistMutationResult:
        """Remove one or more ticker symbols from the effective watchlist."""
        valid_tokens, invalid_tokens = parse_symbol_tokens(raw_symbols)
        if not valid_tokens:
            return WatchlistMutationResult(
                action="remove",
                changed=(),
                skipped=(),
                invalid=invalid_tokens,
                failed_validation=(),
                watchlist=self.watchlist_store.load(),
            )

        removed_now, not_found, updated_watchlist = self.watchlist_store.remove_symbols(
            valid_tokens, updated_by=updated_by
        )
        return WatchlistMutationResult(
            action="remove",
            changed=removed_now,
            skipped=not_found,
            invalid=invalid_tokens,
            failed_validation=(),
            watchlist=updated_watchlist,
        )

    def reset(self) -> WatchlistMutationResult:
        """Clear overlay delta and restore base ``DEFAULT_WATCHLIST`` from ``.env``."""
        restored = self.watchlist_store.reset()
        return WatchlistMutationResult(
            action="reset",
            changed=(),
            skipped=(),
            invalid=(),
            failed_validation=(),
            watchlist=restored,
        )

    def inspect_symbol_regime(
        self,
        symbol: str,
        *,
        lang: str = DEFAULT_LANGUAGE,
    ) -> WatchlistRegimeResult:
        """Return the active regime benchmark mapping for ``symbol``."""
        clean_lang = normalize_language(lang)
        try:
            clean_sym = _validate_single_symbol(symbol, "symbol")
        except ValueError as exc:
            raise ValueError(t("bot.err.invalid_symbol", lang=clean_lang)) from exc
        mapping = self.regime_map_store.resolve(
            clean_sym,
            default_regime=self.config.regime_symbol,
            regime_mode=self.config.regime_mode,
            auto_discover=False,
        )
        return WatchlistRegimeResult(action="view", mapping=mapping)

    def set_symbol_regime(
        self,
        symbol: str,
        regime_symbol: str,
        *,
        validate: bool = True,
        timeframe: str | None = None,
        updated_by: str | None = None,
        lang: str = DEFAULT_LANGUAGE,
    ) -> WatchlistRegimeResult:
        """Persist a custom ``symbol -> regime_symbol`` override (optionally prefetching cache)."""
        clean_lang = normalize_language(lang)
        try:
            clean_sym = _validate_single_symbol(symbol, "symbol")
            clean_regime = _validate_single_symbol(regime_symbol, "regime_symbol")
        except ValueError as exc:
            raise ValueError(t("bot.err.invalid_symbol", lang=clean_lang)) from exc

        tf = (timeframe or self.config.timeframe).strip().lower()
        if tf not in SUPPORTED_TIMEFRAMES:
            raise ValueError(
                f"Unsupported timeframe '{tf}'. Expected {SUPPORTED_TIMEFRAMES}."
            )

        failed_validation: tuple[tuple[str, str], ...] = ()
        did_prefetch = False
        if validate and not _is_symbol_cached(self.store, clean_regime, tf):
            did_prefetch = True
            valid_etfs, failed_validation = self._validate_and_prefetch(
                (clean_regime,), tf, lang=clean_lang
            )
            if not valid_etfs:
                current = self.regime_map_store.resolve(
                    clean_sym,
                    default_regime=self.config.regime_symbol,
                    regime_mode=self.config.regime_mode,
                    auto_discover=False,
                )
                return WatchlistRegimeResult(
                    action="set",
                    mapping=current,
                    prefetched_timeframe=tf,
                    failed_validation=failed_validation,
                )

        mapping = self.regime_map_store.set_override(
            clean_sym, clean_regime, updated_by=updated_by
        )
        return WatchlistRegimeResult(
            action="set",
            mapping=mapping,
            prefetched_timeframe=tf if did_prefetch else None,
            failed_validation=failed_validation,
        )

    def clear_symbol_regime(
        self,
        symbol: str,
        *,
        updated_by: str | None = None,
        lang: str = DEFAULT_LANGUAGE,
    ) -> WatchlistRegimeResult:
        """Remove a custom override for ``symbol`` and revert to automatic sector mapping."""
        clean_lang = normalize_language(lang)
        try:
            clean_sym = _validate_single_symbol(symbol, "symbol")
        except ValueError as exc:
            raise ValueError(t("bot.err.invalid_symbol", lang=clean_lang)) from exc

        cleared = self.regime_map_store.clear_override(clean_sym, updated_by=updated_by)
        mapping = self.regime_map_store.resolve(
            clean_sym,
            default_regime=self.config.regime_symbol,
            regime_mode=self.config.regime_mode,
            auto_discover=False,
        )
        return WatchlistRegimeResult(
            action="clear",
            mapping=mapping,
            cleared_override=cleared,
        )


class HoldingsService:
    """Manages persistent manually owned holdings (`data/state/holdings.json`) and cache pre-warming."""

    def __init__(
        self,
        config: BotConfig,
        *,
        loader_factory: Callable[[MarketDataStore], _HistoryDataLoader] | None = None,
        secrets: Sequence[str] = (),
    ) -> None:
        self.config = config
        self.store = MarketDataStore(
            data_dir=config.data_dir, file_format=config.file_format
        )
        holdings_path = config.holdings_path or DataPaths.from_root(config.data_dir).holdings
        self.holdings_store = HoldingsStore(state_path=holdings_path)
        self._loader_factory = loader_factory or _default_loader_factory
        self.secrets = tuple(dict.fromkeys([config.bot_token, *secrets]))
        self._fetch_lock = threading.Lock()

    def _validate_and_prefetch(
        self,
        symbols: Sequence[str],
        timeframe: str,
        *,
        lang: str = DEFAULT_LANGUAGE,
    ) -> tuple[tuple[str, ...], tuple[tuple[str, str], ...]]:
        if not symbols:
            return (), ()
        valid_symbols: list[str] = []
        failed: list[tuple[str, str]] = []
        loader: _HistoryDataLoader | None = None
        with self._fetch_lock:
            try:
                loader = self._loader_factory(self.store)
                for idx, sym in enumerate(symbols):
                    try:
                        df = loader.update_symbol_history(sym, timeframe=timeframe)
                        if df is None or df.empty:
                            failed.append(
                                (
                                    sym,
                                    t(
                                        "bot.err.no_data_returned",
                                        lang=lang,
                                        timeframe=timeframe,
                                    ),
                                )
                            )
                            continue
                        valid_symbols.append(sym)
                    except AuthenticationError as exc:
                        safe_err = redact_secrets(str(exc), self.secrets)
                        for remaining in symbols[idx:]:
                            failed.append((remaining, safe_err))
                        break
                    except (DataLoaderError, ValueError, OSError) as exc:
                        failed.append((sym, redact_secrets(str(exc), self.secrets)))
            except (DataLoaderError, ValueError, OSError) as exc:
                safe_err = redact_secrets(str(exc), self.secrets)
                for sym in symbols:
                    failed.append((sym, safe_err))
            finally:
                close_fn = getattr(loader, "close", None)
                if callable(close_fn):
                    close_fn()
        return tuple(valid_symbols), tuple(failed)

    def get_status(self, timeframe: str | None = None) -> HoldingsStatusSnapshot:
        tf = (timeframe or self.config.timeframe).strip().lower()
        if tf not in SUPPORTED_TIMEFRAMES:
            raise ValueError(
                f"Unsupported timeframe '{tf}'. Expected {SUPPORTED_TIMEFRAMES}."
            )
        records = tuple(self.holdings_store.list_holdings().values())
        cached: list[str] = []
        missing: list[str] = []
        for rec in records:
            if _is_symbol_cached(self.store, rec.symbol, tf):
                cached.append(rec.symbol)
            else:
                missing.append(rec.symbol)
        return HoldingsStatusSnapshot(
            holdings=records,
            timeframe=tf,
            cached_symbols=tuple(cached),
            missing_cache_symbols=tuple(missing),
            max_size=self.holdings_store.max_size,
            bull_exit_enabled=self.config.bull_exit.enabled,
            bull_exit_boost=self.config.bull_exit.exit_z_boost,
        )

    def add_symbols(
        self,
        raw_symbols: str,
        *,
        entry_price: float | None = None,
        note: str | None = None,
        validate: bool = True,
        timeframe: str | None = None,
        updated_by: str | None = None,
        lang: str = DEFAULT_LANGUAGE,
    ) -> HoldingsMutationResult:
        clean_lang = normalize_language(lang)
        tf = (timeframe or self.config.timeframe).strip().lower()
        if tf not in SUPPORTED_TIMEFRAMES:
            raise ValueError(
                f"Unsupported timeframe '{tf}'. Expected {SUPPORTED_TIMEFRAMES}."
            )
        valid_tokens, invalid_tokens = parse_symbol_tokens(raw_symbols)
        if entry_price is not None and len(valid_tokens) > 1:
            raise ValueError(t("bot.err.holdings_entry_price_multi", lang=clean_lang))

        current_map = self.holdings_store.list_holdings()
        if not valid_tokens:
            return HoldingsMutationResult(
                action="add",
                changed=(),
                skipped=(),
                invalid=invalid_tokens,
                failed_validation=(),
                holdings=tuple(current_map.values()),
            )

        new_syms = [s for s in valid_tokens if s not in current_map]
        projected = len(current_map) + len(new_syms)
        if projected > self.holdings_store.max_size:
            raise ValueError(
                t(
                    "bot.err.holdings_limit",
                    lang=clean_lang,
                    max_size=self.holdings_store.max_size,
                    projected=projected,
                )
            )

        failed_validation: tuple[tuple[str, str], ...] = ()
        did_prefetch = False
        to_save: Sequence[str] = valid_tokens
        if validate:
            uncached = tuple(
                s for s in new_syms if not _is_symbol_cached(self.store, s, tf)
            )
            if uncached:
                did_prefetch = True
                _, failed_validation = self._validate_and_prefetch(
                    uncached, tf, lang=clean_lang
                )
                failed_set = {sym for sym, _ in failed_validation}
                to_save = tuple(s for s in valid_tokens if s not in failed_set)

        if to_save:
            changed_now, already_present, _ = self.holdings_store.add_symbols(
                to_save,
                avg_entry_price=entry_price,
                updated_by=updated_by,
                note=note,
            )
        else:
            changed_now, already_present = (), ()

        return HoldingsMutationResult(
            action="add",
            changed=changed_now,
            skipped=already_present,
            invalid=invalid_tokens,
            failed_validation=failed_validation,
            holdings=tuple(self.holdings_store.list_holdings().values()),
            prefetched_timeframe=tf if did_prefetch else None,
        )

    def remove_symbols(
        self,
        raw_symbols: str,
    ) -> HoldingsMutationResult:
        valid_tokens, invalid_tokens = parse_symbol_tokens(raw_symbols)
        if not valid_tokens:
            return HoldingsMutationResult(
                action="remove",
                changed=(),
                skipped=(),
                invalid=invalid_tokens,
                failed_validation=(),
                holdings=tuple(self.holdings_store.list_holdings().values()),
            )
        removed_now, not_found, _ = self.holdings_store.remove_symbols(valid_tokens)
        return HoldingsMutationResult(
            action="remove",
            changed=removed_now,
            skipped=not_found,
            invalid=invalid_tokens,
            failed_validation=(),
            holdings=tuple(self.holdings_store.list_holdings().values()),
        )

    def clear(self) -> HoldingsMutationResult:
        cleared = self.holdings_store.clear()
        return HoldingsMutationResult(
            action="clear",
            changed=(),
            skipped=(),
            invalid=(),
            failed_validation=(),
            holdings=(),
            cleared_count=cleared,
        )


class QuantRadarService:
    """Causal quant inference and visualization over OHLCV cache (auto-hydrates on miss)."""

    def __init__(
        self,
        config: BotConfig,
        *,
        loader_factory: Callable[[MarketDataStore], _HistoryDataLoader] | None = None,
        earnings_store: EarningsCalendarStore | None = None,
        news_monitor: NewsRiskMonitor | None = None,
        macro_shield_store: MacroShieldStore | None = None,
        market_stress_monitor: MarketStressMonitor | None = None,
        cooldown_manager: AlertCooldownManager | None = None,
    ) -> None:
        self.config = config
        self.store = MarketDataStore(
            data_dir=config.data_dir, file_format=config.file_format
        )
        data_paths = DataPaths.from_root(config.data_dir)
        watchlist_path = config.watchlist_path or data_paths.watchlist
        self.watchlist_store = WatchlistStore(
            state_path=watchlist_path,
            base_watchlist=config.watchlist,
        )
        regime_map_path = config.regime_map_path or data_paths.regime_map
        self.regime_map_store = RegimeMapStore(state_path=regime_map_path)
        symbol_params_path = config.symbol_params_path or DataPaths.from_root(config.data_dir).symbol_params
        self.symbol_params_store = SymbolParamsStore(state_path=symbol_params_path)
        holdings_path = config.holdings_path or DataPaths.from_root(config.data_dir).holdings
        self.holdings_store = HoldingsStore(state_path=holdings_path)
        self.crash_guard_evaluator = CrashGuardEvaluator(config.crash_guard)
        self.bull_exit_evaluator = BullExitEvaluator(config.bull_exit)
        self.cooldown_manager = cooldown_manager or AlertCooldownManager(
            cooldown_hours=config.cooldown_hours,
            state_path=config.cooldown_path,
        )
        if earnings_store is not None:
            self.earnings_store: EarningsCalendarStore | None = earnings_store
        elif config.earnings_blackout_enabled:
            earnings_path = config.earnings_cache_path or (
                DataPaths.from_root(config.data_dir).earnings_calendar
            )
            self.earnings_store = EarningsCalendarStore(state_path=earnings_path)
        else:
            self.earnings_store = None

        if news_monitor is not None:
            self.news_monitor: NewsRiskMonitor | None = news_monitor
        elif config.news_guard_enabled:
            news_path = config.news_cache_path or DataPaths.from_root(config.data_dir).news_cache
            alpaca_key = (os.getenv("ALPACA_API_KEY") or "").strip() or None
            alpaca_sec = (os.getenv("ALPACA_API_SECRET") or "").strip() or None
            if alpaca_key == "your_alpaca_api_key_here":
                alpaca_key = None
            if alpaca_sec == "your_alpaca_api_secret_here":
                alpaca_sec = None
            self.news_monitor = NewsRiskMonitor(
                alpaca_api_key=alpaca_key,
                alpaca_api_secret=alpaca_sec,
                cache_path=news_path,
            )
        else:
            self.news_monitor = None

        if macro_shield_store is not None:
            self.macro_shield_store: MacroShieldStore | None = macro_shield_store
        elif config.macro_shield_enabled:
            macro_path = config.macro_shield_path or data_paths.macro_shield
            self.macro_shield_store = MacroShieldStore(state_path=macro_path)
        else:
            self.macro_shield_store = None

        if market_stress_monitor is not None:
            self.market_stress_monitor: MarketStressMonitor | None = (
                market_stress_monitor
            )
        elif config.market_stress.enabled:
            stress_path = (
                config.market_stress_cache_path or data_paths.market_stress_cache
            )
            self.market_stress_monitor = MarketStressMonitor(
                config=config.market_stress,
                cache_path=stress_path,
            )
        else:
            self.market_stress_monitor = None

        self._loader_factory = loader_factory or _default_loader_factory
        self._fetch_lock = threading.Lock()

    def _resolve_effective_symbol_kalman(
        self,
        symbol: str,
        timeframe: str,
        params: ResolvedQuantParams,
        overrides: QuantOverrides | None = None,
    ) -> ResolvedSymbolParams:
        """Resolve Tier 2 Kalman params: command overrides > saved profile > config default."""
        base_default = KalmanParamSet(
            kalman_process_var=self.config.kalman_process_var,
            kalman_measurement_var=self.config.kalman_measurement_var,
            kalman_zscore_window=self.config.kalman_zscore_window,
            entry_zscore=self.config.entry_zscore,
            exit_zscore=self.config.exit_zscore,
        )
        cmd_overrides = (
            {
                "kalman_process_var": overrides.kalman_process_var,
                "kalman_measurement_var": overrides.kalman_measurement_var,
                "kalman_zscore_window": overrides.kalman_zscore_window,
                "entry_zscore": overrides.entry_zscore,
                "exit_zscore": overrides.exit_zscore,
            }
            if overrides is not None
            else None
        )
        return self.symbol_params_store.resolve(
            symbol,
            timeframe,
            base_default,
            overrides=cmd_overrides,
            use_stored=self.config.use_symbol_params,
        )

    def _get_active_watchlist(self) -> tuple[str, ...]:
        """Return latest effective watchlist (hot-reloaded from overlay JSON)."""
        return self.watchlist_store.load()

    def _ensure_cached_symbols(
        self, symbols: Sequence[str], timeframe: str
    ) -> dict[str, str]:
        """Auto-fetch missing/empty OHLCV cache files on demand without affecting scanner alerts."""
        if not self.config.auto_fetch_missing_cache:
            return {}

        unique_symbols = tuple(dict.fromkeys(sym.strip().upper() for sym in symbols if sym.strip()))
        missing = [
            sym for sym in unique_symbols if not _is_symbol_cached(self.store, sym, timeframe)
        ]
        if not missing:
            return {}

        fetch_errors: dict[str, str] = {}
        with self._fetch_lock:
            still_missing = [
                sym
                for sym in unique_symbols
                if not _is_symbol_cached(self.store, sym, timeframe)
            ]
            if not still_missing:
                return {}

            loader: _HistoryDataLoader | None = None
            try:
                loader = self._loader_factory(self.store)
                for idx, sym in enumerate(still_missing):
                    try:
                        logger.info(
                            "Auto-fetching missing %s [%s] cache into %s...",
                            sym,
                            timeframe,
                            self.config.data_dir,
                        )
                        loader.update_symbol_history(sym, timeframe=timeframe)
                    except AuthenticationError as exc:
                        logger.warning(
                            "Auto-fetch aborted due to authentication error on %s [%s]: %s",
                            sym,
                            timeframe,
                            exc,
                        )
                        for remaining in still_missing[idx:]:
                            fetch_errors[remaining] = str(exc)
                        break
                    except (DataLoaderError, ValueError, OSError) as exc:
                        logger.warning(
                            "Auto-fetch failed for %s [%s]: %s", sym, timeframe, exc
                        )
                        fetch_errors[sym] = str(exc)
            except (DataLoaderError, ValueError, OSError) as exc:
                logger.warning(
                    "Unable to initialize data loader for auto-fetch [%s]: %s",
                    timeframe,
                    exc,
                )
                for sym in still_missing:
                    fetch_errors.setdefault(sym, str(exc))
            finally:
                close_fn = getattr(loader, "close", None)
                if callable(close_fn):
                    close_fn()

        return fetch_errors

    def _missing_cache_error(
        self,
        symbol: str,
        timeframe: str,
        fetch_errors: dict[str, str],
        *,
        lang: str = DEFAULT_LANGUAGE,
    ) -> FileNotFoundError:
        reason = fetch_errors.get(symbol)
        suffix = (
            t("bot.err.missing_cache_suffix", lang=lang, reason=reason)
            if reason
            else ""
        )
        return FileNotFoundError(
            t(
                "bot.err.missing_cache",
                lang=lang,
                symbol=symbol,
                timeframe=timeframe,
                data_dir=self.config.data_dir,
                suffix=suffix,
            )
        )

    def _load_closed_series(
        self, symbol: str, timeframe: str, now_utc: datetime
    ) -> pd.DataFrame | None:
        df = self.store.load(symbol, timeframe)
        if df is None or df.empty:
            return None
        if timeframe in SUPPORTED_SCANNER_TIMEFRAMES:
            return filter_closed_bars(df, timeframe, now_utc=now_utc)
        return df

    def _resolve_symbol_regime(
        self, symbol: str, overrides: QuantOverrides | None = None
    ) -> str:
        """Resolve effective Tier 1 HMM regime symbol for a single target symbol."""
        if overrides is not None and overrides.regime_symbol is not None:
            return _validate_single_symbol(overrides.regime_symbol, "regime_symbol")
        if self.config.regime_mode != "auto":
            return _validate_single_symbol(self.config.regime_symbol, "regime_symbol")
        return self.regime_map_store.resolve(
            symbol,
            default_regime=self.config.regime_symbol,
            regime_mode="auto",
            auto_discover=True,
        ).regime_symbol

    def _evaluate_regime_with_series(
        self,
        spy_df: pd.DataFrame,
        params: ResolvedQuantParams | None = None,
        *,
        regime_symbol: str | None = None,
    ) -> tuple[RegimeSnapshot, pd.DataFrame]:
        p = params or ResolvedQuantParams.from_config(self.config)
        eff_regime_symbol = regime_symbol or p.regime_symbol
        return evaluate_causal_regime(
            spy_df,
            regime_symbol=eff_regime_symbol,
            n_states=self.config.hmm_n_states,
            vol_window=self.config.hmm_vol_window,
            min_train_bars=p.min_train_bars,
            retrain_interval=p.retrain_interval,
            window_type=p.window_type,
            rolling_window=p.rolling_window,
            random_state=self.config.hmm_random_state,
        )

    def _fetch_live_quotes(
        self,
        symbols: Sequence[str],
        *,
        loader: _HistoryDataLoader | None = None,
    ) -> dict[str, tuple[float | None, float | None, pd.Timestamp | None]]:
        """Fetch latest batch quotes cleanly; returns ``{}`` on error or unsupported loader."""
        unique_symbols = tuple(
            dict.fromkeys(sym.strip().upper() for sym in symbols if sym.strip())
        )
        if not unique_symbols:
            return {}
        owned_loader: _HistoryDataLoader | None = None
        active_loader = loader
        try:
            if active_loader is None:
                owned_loader = self._loader_factory(self.store)
                active_loader = owned_loader
            quote_fn = getattr(active_loader, "get_realtime_quotes", None)
            if not callable(quote_fn):
                return {}
            quotes_df = quote_fn(unique_symbols)
            if not isinstance(quotes_df, pd.DataFrame) or quotes_df.empty:
                return {}
            parsed: dict[str, tuple[float | None, float | None, pd.Timestamp | None]] = {}
            has_symbol_col = "symbol" in quotes_df.columns
            for idx_key, row in quotes_df.iterrows():
                raw_sym: object = row["symbol"] if has_symbol_col else idx_key
                if not isinstance(raw_sym, str):
                    continue
                sym = raw_sym.strip().upper()
                if not sym:
                    continue
                last_px = _coerce_finite_float(row.get("last_price"))
                if last_px is None:
                    last_px = _coerce_finite_float(row.get("mark"))
                chg_pct = _coerce_finite_float(row.get("net_percent_change"))
                raw_ts = row.get("quote_time")
                q_ts: pd.Timestamp | None = None
                if raw_ts is not None and not bool(pd.isna(raw_ts)):
                    parsed_ts = pd.Timestamp(raw_ts)
                    q_ts = (
                        parsed_ts.tz_localize("UTC")
                        if parsed_ts.tzinfo is None
                        else parsed_ts.tz_convert("UTC")
                    )
                parsed[sym] = (last_px, chg_pct, q_ts)
            return parsed
        except Exception as exc:
            logger.warning("Live quote fetch failed; falling back gracefully: %s", exc)
            return {}
        finally:
            if owned_loader is not None:
                close_fn = getattr(owned_loader, "close", None)
                if callable(close_fn):
                    close_fn()

    def _compute_crash_guard_context(
        self,
        sym_df: pd.DataFrame,
        regime_df: pd.DataFrame | None,
    ) -> tuple[bool, str, pd.Series | None]:
        """Compute causal OHLCV shock cooldown status and ATR series matching SignalScanner."""
        try:
            cg_out = self.crash_guard_evaluator.transform_causal(sym_df, regime_df)
            if cg_out.empty:
                return False, "", None
            last = cg_out.iloc[-1]
            active = bool(last["shock_cooldown_active"])
            reason = str(last["shock_reason"] or "")
            return active, reason, cg_out["atr"]
        except Exception as exc:
            logger.warning("CrashGuard evaluation failed in /radar: %s", exc)
            return False, "", None

    def _compute_shock_flags(
        self,
        sym_df: pd.DataFrame,
        regime_df: pd.DataFrame | None,
    ) -> tuple[bool, str]:
        """Compute latest causal OHLCV shock cooldown status matching SignalScanner."""
        active, reason, _ = self._compute_crash_guard_context(sym_df, regime_df)
        return active, reason

    def _evaluate_radar_row_gate(
        self,
        *,
        symbol: str,
        regime: RegimeSnapshot,
        zscore: float,
        entry_zscore: float,
        exit_zscore: float,
        shock_cooldown_active: bool,
        shock_reason: str,
        daily_change_pct: float | None,
        ref_utc: datetime,
        allow_network: bool,
        news_assessments: dict[str, Any],
        default_regime_symbol: str,
        macro_status: MacroShieldStatus | None = None,
        market_stress: MarketStressSnapshot | None = None,
    ) -> tuple[str, str | None, str | None]:
        """Mirror SignalScanner's entry/exit guard chain for a single /radar row."""
        if zscore <= entry_zscore:
            allowed, block_reason = evaluate_entry_guard(
                config=self.config.crash_guard,
                regime=regime.regime,
                prob_crash=regime.prob_crash,
                zscore=zscore,
                shock_cooldown_active=shock_cooldown_active,
                shock_reason=shock_reason,
                live_daily_change_pct=daily_change_pct,
            )
            if not allowed:
                is_hmm = block_reason in {"hmm_crash", "hmm_prob_crash"}
                return (
                    "BLOCKED_HMM" if is_hmm else "BLOCKED_SHOCK",
                    block_reason,
                    None,
                )

            if self.earnings_store is not None:
                try:
                    ref_date = ref_utc.astimezone(TIMEZONE_ET).date()
                    e_status = self.earnings_store.check_blackout(
                        symbol,
                        ref_date,
                        days_before=self.config.earnings_blackout_days_before,
                        days_after=self.config.earnings_blackout_days_after,
                        allow_network=allow_network,
                    )
                    if e_status.is_blocked:
                        return ("BLOCKED_EARNINGS", "earnings_blackout", e_status.reason)
                except Exception as exc:
                    logger.warning("Earnings check failed for %s in /radar: %s", symbol, exc)

            sym_news = news_assessments.get(symbol)
            macro_news = select_macro_news_for_symbol(
                news_assessments,
                symbol=symbol,
                regime_symbol=regime.symbol,
                default_regime_symbol=default_regime_symbol,
            )
            active_bad_news = (
                sym_news
                if sym_news is not None and sym_news.is_high_risk
                else (
                    macro_news
                    if macro_news is not None and macro_news.is_high_risk
                    else None
                )
            )
            if active_bad_news is not None:
                return (
                    "BLOCKED_NEWS",
                    f"bad_news:{active_bad_news.symbol}",
                    str(active_bad_news.top_headline or ""),
                )

            if macro_status is not None and macro_status.is_blocked:
                return (
                    "BLOCKED_MACRO",
                    macro_status.reason or "macro_shield",
                    macro_status.reason,
                )

            if market_stress is not None and market_stress.is_stressed:
                detail = ", ".join(market_stress.trigger_reasons)
                return ("BLOCKED_STRESS", "market_stress", detail)

            remaining = self.cooldown_manager.remaining_cooldown(
                symbol, "BUY", now_utc=ref_utc
            )
            if remaining.total_seconds() > 0:
                return ("COOLDOWN", "cooldown", str(int(remaining.total_seconds())))

            return ("BUY", None, None)

        if zscore >= exit_zscore:
            return ("EXIT", None, None)

        return ("NONE", None, None)

    def build_radar_snapshot(
        self,
        timeframe: str | None = None,
        now_utc: datetime | None = None,
        *,
        symbols: str | None = None,
        overrides: QuantOverrides | None = None,
        lang: str = DEFAULT_LANGUAGE,
        refresh: bool = False,
        include_live_quotes: bool | None = None,
    ) -> RadarSnapshot:
        """Compute causal Tier 1 regime, live quotes, and full scanner guard parity for ``/radar``."""
        clean_lang = normalize_language(lang)
        tf = (timeframe or self.config.timeframe).strip().lower()
        if tf not in SUPPORTED_TIMEFRAMES:
            raise ValueError(
                f"Unsupported timeframe '{tf}'. Expected {SUPPORTED_TIMEFRAMES}."
            )

        params = ResolvedQuantParams.from_config(self.config, overrides)
        manual_holdings = self.holdings_store.list_holdings()
        if symbols is not None and symbols.strip():
            valid_syms, invalid_syms = parse_symbol_tokens(symbols)
            if invalid_syms:
                raise ValueError(
                    t("bot.err.invalid_symbol", lang=clean_lang)
                    + f" ({', '.join(invalid_syms)})"
                )
            if not valid_syms:
                raise ValueError(t("bot.err.invalid_symbol", lang=clean_lang))
            active_watchlist = valid_syms
        else:
            base_wl = self._get_active_watchlist()
            active_watchlist = (
                normalize_symbols((*base_wl, *manual_holdings.keys()))
                if manual_holdings
                else base_wl
            )

        has_explicit_regime = (
            overrides is not None and overrides.regime_symbol is not None
        )
        effective_mode = (
            "fixed" if has_explicit_regime else self.config.regime_mode
        )
        if effective_mode == "auto":
            mappings = self.regime_map_store.resolve_many(
                active_watchlist,
                default_regime=params.regime_symbol,
                regime_mode="auto",
                auto_discover=True,
            )
            symbol_regime_map = {
                sym: (
                    mappings[sym].regime_symbol
                    if sym in mappings
                    else params.regime_symbol
                )
                for sym in active_watchlist
            }
        else:
            symbol_regime_map = {
                sym: params.regime_symbol for sym in active_watchlist
            }

        unique_regime_symbols = normalize_symbols(
            (params.regime_symbol, *symbol_regime_map.values())
        )
        ref_utc = (now_utc or datetime.now(timezone.utc)).astimezone(timezone.utc)
        all_needed_symbols = [*unique_regime_symbols, *active_watchlist]
        use_live_quotes = (
            self.config.radar_live_quotes
            if include_live_quotes is None
            else include_live_quotes
        )
        fetch_errors: dict[str, str] = {}
        live_quotes: dict[str, tuple[float | None, float | None, pd.Timestamp | None]] = {}

        needs_history_fetch = refresh or (
            self.config.auto_fetch_missing_cache
            and any(
                not _is_symbol_cached(self.store, sym, tf)
                for sym in dict.fromkeys(all_needed_symbols)
            )
        )
        shared_loader: _HistoryDataLoader | None = None
        try:
            if needs_history_fetch or use_live_quotes:
                try:
                    shared_loader = self._loader_factory(self.store)
                except (DataLoaderError, ValueError, OSError) as exc:
                    logger.warning(
                        "Unable to initialize data loader for /radar [%s]: %s",
                        tf,
                        exc,
                    )
                    if needs_history_fetch:
                        for sym in dict.fromkeys(all_needed_symbols):
                            if refresh or not _is_symbol_cached(self.store, sym, tf):
                                fetch_errors[sym] = str(exc)

            if shared_loader is not None and needs_history_fetch:
                with self._fetch_lock:
                    target_syms = tuple(
                        dict.fromkeys(
                            sym
                            for sym in all_needed_symbols
                            if refresh or not _is_symbol_cached(self.store, sym, tf)
                        )
                    )
                    for idx, sym in enumerate(target_syms):
                        try:
                            shared_loader.update_symbol_history(sym, timeframe=tf)
                        except AuthenticationError as exc:
                            logger.warning(
                                "Cache sync aborted due to auth error on %s [%s]: %s",
                                sym,
                                tf,
                                exc,
                            )
                            for remaining in target_syms[idx:]:
                                fetch_errors[remaining] = str(exc)
                            break
                        except (DataLoaderError, ValueError, OSError) as exc:
                            logger.warning(
                                "Auto-fetch failed for %s [%s]: %s", sym, tf, exc
                            )
                            fetch_errors[sym] = str(exc)

            if shared_loader is not None and use_live_quotes:
                quote_targets = list(
                    dict.fromkeys([*active_watchlist, "SPY", "TLT"])
                )
                live_quotes = self._fetch_live_quotes(
                    quote_targets, loader=shared_loader
                )
        finally:
            if shared_loader is not None:
                close_fn = getattr(shared_loader, "close", None)
                if callable(close_fn):
                    close_fn()

        live_quotes_used = bool(live_quotes)
        live_quotes_at_utc = ref_utc if live_quotes_used else None

        default_df = self._load_closed_series(params.regime_symbol, tf, ref_utc)
        if default_df is None or default_df.empty:
            raise self._missing_cache_error(
                params.regime_symbol, tf, fetch_errors, lang=clean_lang
            )

        regime_snapshots: dict[str, RegimeSnapshot] = {}
        regime_frames: dict[str, pd.DataFrame] = {}
        default_regime, _ = self._evaluate_regime_with_series(
            default_df, params, regime_symbol=params.regime_symbol
        )
        regime_snapshots[params.regime_symbol] = default_regime
        regime_frames[params.regime_symbol] = default_df

        for rsym in unique_regime_symbols:
            if rsym == params.regime_symbol:
                continue
            r_df = self._load_closed_series(rsym, tf, ref_utc)
            if r_df is None or r_df.empty:
                logger.warning(
                    "Missing %s [%s] cache for /radar; falling back to %s.",
                    rsym,
                    tf,
                    params.regime_symbol,
                )
                continue
            try:
                r_snap, _ = self._evaluate_regime_with_series(
                    r_df, params, regime_symbol=rsym
                )
            except Exception as exc:
                logger.warning(
                    "Failed evaluating HMM regime on %s [%s] for /radar (%s); falling back to %s.",
                    rsym,
                    tf,
                    exc,
                    params.regime_symbol,
                )
                continue
            regime_snapshots[rsym] = r_snap
            regime_frames[rsym] = r_df

        prelim_rows: list[_RadarCandidate] = []
        issue_rows: list[RadarSymbolRow] = []
        news_candidates: list[str] = []

        for sym in active_watchlist:
            mapped_rsym = symbol_regime_map.get(sym, params.regime_symbol)
            sym_regime = regime_snapshots.get(mapped_rsym, default_regime)
            sym_regime_df = regime_frames.get(sym_regime.symbol, default_df)
            resolved_k = self._resolve_effective_symbol_kalman(
                sym, tf, params, overrides
            )
            kp = resolved_k.params
            sym_min_bars = max(10, kp.kalman_zscore_window)
            q_live_px, q_chg_pct, q_ts = live_quotes.get(sym, (None, None, None))
            sym_df = self._load_closed_series(sym, tf, ref_utc)
            if sym_df is None or sym_df.empty:
                issue_rows.append(
                    RadarSymbolRow(
                        symbol=sym,
                        status="MISSING",
                        regime_symbol=sym_regime.symbol,
                        regime=sym_regime.regime,
                        regime_allows_long=sym_regime.allows_long,
                        entry_zscore=kp.entry_zscore,
                        exit_zscore=kp.exit_zscore,
                        param_source=resolved_k.source,
                        live_price=q_live_px,
                        daily_change_pct=q_chg_pct,
                        quote_time_utc=q_ts,
                    )
                )
                continue
            if len(sym_df) < sym_min_bars:
                issue_rows.append(
                    RadarSymbolRow(
                        symbol=sym,
                        status="INSUFFICIENT",
                        regime_symbol=sym_regime.symbol,
                        regime=sym_regime.regime,
                        regime_allows_long=sym_regime.allows_long,
                        entry_zscore=kp.entry_zscore,
                        exit_zscore=kp.exit_zscore,
                        param_source=resolved_k.source,
                        live_price=q_live_px,
                        daily_change_pct=q_chg_pct,
                        quote_time_utc=q_ts,
                    )
                )
                continue

            try:
                sym_kalman_gen = KalmanSignalGenerator(
                    process_var=kp.kalman_process_var,
                    measurement_var=kp.kalman_measurement_var,
                    zscore_window=kp.kalman_zscore_window,
                )
                k_out = sym_kalman_gen.transform_causal(sym_df["close"])
            except (ValueError, KeyError):
                issue_rows.append(
                    RadarSymbolRow(
                        symbol=sym,
                        status="NON_FINITE",
                        regime_symbol=sym_regime.symbol,
                        regime=sym_regime.regime,
                        regime_allows_long=sym_regime.allows_long,
                        entry_zscore=kp.entry_zscore,
                        exit_zscore=kp.exit_zscore,
                        param_source=resolved_k.source,
                        live_price=q_live_px,
                        daily_change_pct=q_chg_pct,
                        quote_time_utc=q_ts,
                    )
                )
                continue

            last = k_out.iloc[-1]
            zscore = float(last["kalman_zscore"])
            trend = float(last["kalman_trend"])
            close_px = float(sym_df["close"].iloc[-1])
            if not (
                math.isfinite(zscore)
                and math.isfinite(trend)
                and trend > 0
                and math.isfinite(close_px)
            ):
                issue_rows.append(
                    RadarSymbolRow(
                        symbol=sym,
                        status="NON_FINITE",
                        regime_symbol=sym_regime.symbol,
                        regime=sym_regime.regime,
                        regime_allows_long=sym_regime.allows_long,
                        entry_zscore=kp.entry_zscore,
                        exit_zscore=kp.exit_zscore,
                        param_source=resolved_k.source,
                        live_price=q_live_px,
                        daily_change_pct=q_chg_pct,
                        quote_time_utc=q_ts,
                    )
                )
                continue

            shock_active, shock_reason, atr_series = self._compute_crash_guard_context(
                sym_df, sym_regime_df
            )
            holding_rec = manual_holdings.get(sym)
            is_owned = holding_rec is not None
            reg_above_sma = True
            trend_rising = True
            wave_crossed = False
            peak_close: float | None = None
            entry_atr: float | None = None
            if is_owned:
                bull_df = self.bull_exit_evaluator.transform_causal(
                    target_df=sym_df,
                    kalman_trend=k_out["kalman_trend"],
                    regime_df=sym_regime_df,
                )
                if not bull_df.empty:
                    last_b = bull_df.iloc[-1]
                    reg_above_sma = bool(last_b["regime_above_sma"])
                    trend_rising = bool(last_b["kalman_trend_rising"])
                resolved_px = (
                    q_live_px
                    if q_live_px is not None
                    and math.isfinite(q_live_px)
                    and q_live_px > 0.0
                    else close_px
                )
                peak_close, entry_atr, wave_crossed = infer_causal_position_context(
                    symbol_df=sym_df,
                    kalman_out=k_out,
                    atr_series=atr_series,
                    entry_zscore=kp.entry_zscore,
                    base_exit_zscore=kp.exit_zscore,
                    position_entry_price=(
                        holding_rec.avg_entry_price if holding_rec is not None else None
                    ),
                    resolved_price=resolved_px,
                )
                if zscore >= kp.exit_zscore or wave_crossed:
                    news_candidates.append(sym)
            if zscore <= kp.entry_zscore:
                prelim_allowed, _ = evaluate_entry_guard(
                    config=self.config.crash_guard,
                    regime=sym_regime.regime,
                    prob_crash=sym_regime.prob_crash,
                    zscore=zscore,
                    shock_cooldown_active=shock_active,
                    shock_reason=shock_reason,
                    live_daily_change_pct=q_chg_pct,
                )
                if prelim_allowed:
                    news_candidates.append(sym)

            prelim_rows.append(
                _RadarCandidate(
                    symbol=sym,
                    close_px=close_px,
                    trend=trend,
                    zscore=zscore,
                    bar_timestamp=sym_df.index[-1],
                    regime=sym_regime,
                    kp=kp,
                    source=resolved_k.source,
                    live_price=q_live_px,
                    daily_change_pct=q_chg_pct,
                    quote_time_utc=q_ts,
                    shock_active=shock_active,
                    shock_reason=shock_reason,
                    is_owned=is_owned,
                    holding_entry_price=(
                        holding_rec.avg_entry_price if holding_rec is not None else None
                    ),
                    reg_above_sma=reg_above_sma,
                    trend_rising=trend_rising,
                    wave_crossed_base=wave_crossed,
                    peak_close=peak_close,
                    entry_atr=entry_atr,
                )
            )

        news_assessments: dict[str, Any] = {}
        if use_live_quotes and self.news_monitor is not None and news_candidates:
            candidate_set = set(news_candidates)
            candidate_regimes = [
                item.regime.symbol
                for item in prelim_rows
                if item.symbol in candidate_set
            ]
            news_query_symbols = list(
                dict.fromkeys(
                    [
                        *news_candidates,
                        *candidate_regimes,
                        params.regime_symbol,
                        *DEFAULT_MACRO_NEWS_SYMBOLS,
                    ]
                )
            )
            try:
                news_assessments = self.news_monitor.assess_symbols(
                    news_query_symbols,
                    now_utc=ref_utc,
                    lookback_hours=self.config.news_lookback_hours,
                    severity_threshold=self.config.news_severity_threshold,
                )
            except Exception as exc:
                logger.warning("News risk check failed in /radar: %s", exc)

        macro_status: MacroShieldStatus | None = None
        if self.config.macro_shield_enabled and self.macro_shield_store is not None:
            try:
                macro_status = self.macro_shield_store.evaluate(
                    ref_utc, lookahead_days=1
                )
            except Exception as exc:
                logger.warning("Macro shield check failed in /radar: %s", exc)

        market_stress: MarketStressSnapshot | None = None
        if self.config.market_stress.enabled and self.market_stress_monitor is not None:
            spy_chg = live_quotes.get("SPY", (None, None, None))[1]
            tlt_chg = live_quotes.get("TLT", (None, None, None))[1]
            try:
                market_stress = self.market_stress_monitor.evaluate(
                    ref_utc,
                    spy_change_pct=spy_chg,
                    tlt_change_pct=tlt_chg,
                    allow_network=use_live_quotes,
                )
            except Exception as exc:
                logger.warning("Market stress check failed in /radar: %s", exc)

        ok_rows: list[RadarSymbolRow] = []
        for item in prelim_rows:
            sym_regime = item.regime
            kp = item.kp
            eff_exit_z = kp.exit_zscore
            bull_active = False
            bull_ride_holding = False
            bull_should_exit = False
            if item.is_owned:
                e_blocked = False
                if self.earnings_store is not None:
                    try:
                        ref_date = ref_utc.astimezone(TIMEZONE_ET).date()
                        e_blocked = self.earnings_store.check_blackout(
                            item.symbol,
                            ref_date,
                            days_before=self.config.earnings_blackout_days_before,
                            days_after=self.config.earnings_blackout_days_after,
                            allow_network=use_live_quotes,
                        ).is_blocked
                    except Exception:
                        e_blocked = False
                sym_n = news_assessments.get(item.symbol)
                mac_n = select_macro_news_for_symbol(
                    news_assessments,
                    symbol=item.symbol,
                    regime_symbol=sym_regime.symbol,
                    default_regime_symbol=params.regime_symbol,
                )
                sym_bad = bool(
                    sym_n is not None
                    and (sym_n.is_high_risk or sym_n.score > self.config.bull_max_news_score)
                )
                mac_bad = bool(
                    mac_n is not None
                    and mac_n.symbol != item.symbol
                    and mac_n.is_high_risk
                )
                macro_bad = bool(
                    (macro_status is not None and macro_status.is_blocked)
                    or (market_stress is not None and market_stress.is_stressed)
                )
                px_for_gain = (
                    item.live_price
                    if item.live_price is not None and math.isfinite(item.live_price)
                    else item.close_px
                )
                gain_pct = (
                    (px_for_gain / item.holding_entry_price - 1.0) * 100.0
                    if item.holding_entry_price is not None
                    and item.holding_entry_price > 0
                    else None
                )
                bull_dec = evaluate_bull_exit(
                    config=self.config.bull_exit,
                    base_exit_zscore=kp.exit_zscore,
                    zscore=item.zscore,
                    regime=sym_regime.regime,
                    prob_calm=sym_regime.prob_calm,
                    prob_crash=sym_regime.prob_crash,
                    shock_cooldown_active=item.shock_active,
                    regime_above_sma=item.reg_above_sma,
                    kalman_trend_rising=item.trend_rising,
                    current_close=item.close_px,
                    kalman_trend=item.trend,
                    peak_close=item.peak_close,
                    entry_atr=item.entry_atr,
                    profit_ride_armed=item.wave_crossed_base,
                    unrealized_gain_pct=gain_pct,
                    news_clean=not (sym_bad or mac_bad or macro_bad),
                    earnings_blocked=e_blocked,
                )
                eff_exit_z = bull_dec.effective_exit_zscore
                bull_active = bull_dec.bull_active
                bull_should_exit = bull_dec.should_exit
                bull_ride_holding = bool(
                    bull_dec.holding_ride_active and item.zscore >= kp.exit_zscore
                )

            gate_status, gate_reason, gate_detail = self._evaluate_radar_row_gate(
                symbol=item.symbol,
                regime=sym_regime,
                zscore=item.zscore,
                entry_zscore=kp.entry_zscore,
                exit_zscore=eff_exit_z,
                shock_cooldown_active=item.shock_active,
                shock_reason=item.shock_reason,
                daily_change_pct=item.daily_change_pct,
                ref_utc=ref_utc,
                allow_network=use_live_quotes,
                news_assessments=news_assessments,
                default_regime_symbol=params.regime_symbol,
                macro_status=macro_status,
                market_stress=market_stress,
            )
            if item.is_owned and gate_status == "NONE":
                if bull_should_exit:
                    gate_status = "EXIT"
                elif bull_ride_holding:
                    gate_status = "BULL_RIDE"
            ok_rows.append(
                RadarSymbolRow(
                    symbol=item.symbol,
                    status="OK",
                    close_price=item.close_px,
                    kalman_trend=item.trend,
                    kalman_zscore=item.zscore,
                    deviation_pct=(item.close_px / item.trend - 1.0) * 100.0,
                    bar_timestamp=item.bar_timestamp,
                    regime_symbol=sym_regime.symbol,
                    regime=sym_regime.regime,
                    regime_allows_long=sym_regime.allows_long,
                    entry_zscore=kp.entry_zscore,
                    exit_zscore=eff_exit_z,
                    base_exit_zscore=kp.exit_zscore,
                    bull_exit_active=bull_active,
                    is_owned=item.is_owned,
                    param_source=item.source,
                    live_price=item.live_price,
                    daily_change_pct=item.daily_change_pct,
                    quote_time_utc=item.quote_time_utc,
                    gate_status=gate_status,
                    gate_reason=gate_reason,
                    gate_detail=gate_detail,
                )
            )

        ok_rows.sort(
            key=lambda row: row.kalman_zscore
            if row.kalman_zscore is not None
            else float("inf")
        )
        ordered_regimes = tuple(
            regime_snapshots[rsym]
            for rsym in unique_regime_symbols
            if rsym in regime_snapshots
        )
        return RadarSnapshot(
            timeframe=tf,
            generated_at_utc=ref_utc,
            regime=default_regime,
            rows=tuple(ok_rows + issue_rows),
            entry_zscore=params.entry_zscore,
            exit_zscore=params.exit_zscore,
            regimes=ordered_regimes,
            regime_mode=effective_mode,
            live_quotes_used=live_quotes_used,
            live_quotes_at_utc=live_quotes_at_utc,
            bars_refreshed=refresh,
            shock_gap_down_pct=self.config.crash_guard.shock_gap_down_pct,
            hmm_crash_prob_threshold=self.config.crash_guard.hmm_crash_prob_threshold,
            macro_status=macro_status,
            market_stress=market_stress,
        )

    def _ensure_macro_store(self) -> MacroShieldStore:
        if self.macro_shield_store is None:
            path = self.config.macro_shield_path or DataPaths.from_root(
                self.config.data_dir
            ).macro_shield
            self.macro_shield_store = MacroShieldStore(state_path=path)
        return self.macro_shield_store

    def get_macro_overview(
        self,
        *,
        days: int = 14,
        now_utc: datetime | None = None,
        allow_network: bool = True,
    ) -> MacroOverviewSnapshot:
        """Return Macro Shield status, upcoming calendar, VIX/TLT-SPY stress, and macro news."""
        ref_utc = (now_utc or datetime.now(timezone.utc)).astimezone(timezone.utc)
        ref_date = ref_utc.astimezone(TIMEZONE_ET).date()
        bounded_days = max(1, min(int(days), 90))
        macro_store = self._ensure_macro_store()
        status = macro_store.evaluate(ref_utc, lookahead_days=1)
        events = macro_store.list_upcoming(ref_date, days=bounded_days)

        spy_chg: float | None = None
        tlt_chg: float | None = None
        if allow_network:
            try:
                loader = self._loader_factory(self.store)
                try:
                    q_map = self._fetch_live_quotes(["SPY", "TLT"], loader=loader)
                    spy_chg = q_map.get("SPY", (None, None, None))[1]
                    tlt_chg = q_map.get("TLT", (None, None, None))[1]
                finally:
                    close_fn = getattr(loader, "close", None)
                    if callable(close_fn):
                        close_fn()
            except Exception as exc:
                logger.debug("Live SPY/TLT quote fetch skipped in /macro: %s", exc)

        stress_snap: MarketStressSnapshot | None = None
        if self.market_stress_monitor is not None:
            try:
                stress_snap = self.market_stress_monitor.evaluate(
                    ref_utc,
                    spy_change_pct=spy_chg,
                    tlt_change_pct=tlt_chg,
                    allow_network=allow_network,
                )
            except Exception as exc:
                logger.warning("Market stress check failed in /macro: %s", exc)

        macro_news_items: list[Any] = []
        if allow_network and self.news_monitor is not None:
            try:
                assessments = self.news_monitor.assess_symbols(
                    DEFAULT_MACRO_NEWS_SYMBOLS,
                    now_utc=ref_utc,
                    lookback_hours=self.config.news_lookback_hours,
                    severity_threshold=self.config.news_severity_threshold,
                )
                for sym in DEFAULT_MACRO_NEWS_SYMBOLS:
                    item = assessments.get(sym)
                    if item is not None and item.score > 0:
                        macro_news_items.append(item)
            except Exception as exc:
                logger.warning("Macro news check failed in /macro: %s", exc)

        return MacroOverviewSnapshot(
            status=status,
            events=events,
            stress=stress_snap,
            macro_news=tuple(macro_news_items),
            days=bounded_days,
            generated_at_utc=ref_utc,
        )

    def enable_manual_macro_shield(
        self,
        *,
        hours: float | None = 24.0,
        reason: str = "",
        now_utc: datetime | None = None,
    ) -> ManualShieldState:
        """Enable persistent manual/timed rumor shield in ``macro_shield.json``."""
        return self._ensure_macro_store().set_manual_shield(
            hours=hours,
            reason=reason,
            now_utc=now_utc,
        )

    def clear_manual_macro_shield(self) -> ManualShieldState:
        """Disable any active manual rumor shield."""
        return self._ensure_macro_store().clear_manual_shield()

    def add_custom_macro_event(
        self,
        event_date: date,
        name: str,
        *,
        impact: str = "HIGH",
        time_et: str | None = None,
    ) -> MacroEvent:
        """Add or update a custom sensitive date in ``macro_shield.json``."""
        return self._ensure_macro_store().add_custom_event(
            event_date=event_date,
            name=name,
            impact=impact,
            time_et=time_et,
        )

    def remove_custom_macro_event(
        self,
        event_date: date,
        name: str | None = None,
    ) -> int:
        """Remove custom event(s) matching ``event_date``."""
        return self._ensure_macro_store().remove_custom_event(
            event_date=event_date,
            name=name,
        )

    def render_symbol_chart(
        self,
        symbol: str,
        timeframe: str | None = None,
        now_utc: datetime | None = None,
        *,
        overrides: QuantOverrides | None = None,
        lang: str = DEFAULT_LANGUAGE,
    ) -> ChartRenderResult:
        """Render a causal 2-panel Price/Kalman/HMM + Z-score PNG chart into memory."""
        clean_lang = normalize_language(lang)
        try:
            clean_sym = _validate_single_symbol(symbol, "symbol")
        except ValueError as exc:
            raise ValueError(t("bot.err.invalid_symbol", lang=clean_lang)) from exc
        tf = (timeframe or self.config.timeframe).strip().lower()
        if tf not in SUPPORTED_TIMEFRAMES:
            raise ValueError(
                f"Unsupported timeframe '{tf}'. Expected {SUPPORTED_TIMEFRAMES}."
            )

        params = ResolvedQuantParams.from_config(self.config, overrides)
        eff_regime_sym = self._resolve_symbol_regime(clean_sym, overrides)
        ref_utc = (now_utc or datetime.now(timezone.utc)).astimezone(timezone.utc)
        fetch_errors = self._ensure_cached_symbols([eff_regime_sym, clean_sym], tf)
        spy_df = self._load_closed_series(eff_regime_sym, tf, ref_utc)
        sym_df = self._load_closed_series(clean_sym, tf, ref_utc)
        if spy_df is None or spy_df.empty:
            raise self._missing_cache_error(
                eff_regime_sym, tf, fetch_errors, lang=clean_lang
            )
        if sym_df is None or sym_df.empty:
            raise self._missing_cache_error(
                clean_sym, tf, fetch_errors, lang=clean_lang
            )

        common_idx = spy_df.index.intersection(sym_df.index).sort_values()
        if len(common_idx) < max(35, self.config.hmm_vol_window + 30):
            raise ValueError(
                t(
                    "bot.err.insufficient_overlap",
                    lang=clean_lang,
                    regime_symbol=eff_regime_sym,
                    symbol=clean_sym,
                    count=len(common_idx),
                )
            )

        spy_aligned = spy_df.loc[common_idx]
        sym_aligned = sym_df.loc[common_idx]
        valid_mask = (spy_aligned["close"] > 0) & (sym_aligned["close"] > 0)
        spy_aligned = spy_aligned.loc[valid_mask]
        sym_aligned = sym_aligned.loc[valid_mask]
        common_idx = spy_aligned.index
        if len(common_idx) < max(35, self.config.hmm_vol_window + 30):
            raise ValueError(
                t(
                    "bot.err.insufficient_valid",
                    lang=clean_lang,
                    regime_symbol=eff_regime_sym,
                    symbol=clean_sym,
                    count=len(common_idx),
                )
            )

        resolved_k = self._resolve_effective_symbol_kalman(
            clean_sym, tf, params, overrides
        )
        kp = resolved_k.params
        regime_snap, hmm_out = self._evaluate_regime_with_series(
            spy_aligned, params, regime_symbol=eff_regime_sym
        )
        kalman_out = KalmanSignalGenerator(
            process_var=kp.kalman_process_var,
            measurement_var=kp.kalman_measurement_var,
            zscore_window=kp.kalman_zscore_window,
        ).transform_causal(sym_aligned["close"])

        tail_n = min(MAX_CHART_BARS, len(common_idx))
        raw_plot_idx = common_idx[-tail_n:]
        plot_idx = (
            raw_plot_idx
            if isinstance(raw_plot_idx, pd.DatetimeIndex)
            else pd.DatetimeIndex(raw_plot_idx)
        )
        close_tail = sym_aligned["close"].iloc[-tail_n:]
        trend_tail = kalman_out["kalman_trend"].iloc[-tail_n:]
        z_tail = kalman_out["kalman_zscore"].iloc[-tail_n:]
        reg_tail = hmm_out["regime"].iloc[-tail_n:].to_numpy(dtype=int)

        with _MATPLOTLIB_LOCK:
            import matplotlib

            matplotlib.use("Agg")
            import matplotlib.dates as mdates
            import matplotlib.patches as mpatches
            import matplotlib.pyplot as plt

            plt.style.use("seaborn-v0_8-whitegrid")
            fig, (ax_price, ax_z) = plt.subplots(
                2,
                1,
                figsize=(12, 7.5),
                sharex=True,
                gridspec_kw={"height_ratios": [2.2, 1.0]},
            )
            try:
                _shade_hmm_regimes(ax_price, plot_idx, reg_tail)
                ax_price.plot(
                    plot_idx,
                    close_tail,
                    color="#1f2d3d",
                    linewidth=1.6,
                    label=t("chart.label_close", lang=clean_lang, symbol=clean_sym),
                )
                ax_price.plot(
                    plot_idx,
                    trend_tail,
                    color="#2980b9",
                    linewidth=1.5,
                    linestyle="--",
                    label=t("chart.label_kalman_trend", lang=clean_lang),
                )
                patches = [
                    mpatches.Patch(
                        color=REGIME_COLORS[k],
                        alpha=0.25,
                        label=get_regime_label(k, lang=clean_lang),
                    )
                    for k in (0, 1, 2)
                ]
                handles, _ = ax_price.get_legend_handles_labels()
                ax_price.legend(
                    handles=[*handles, *patches],
                    loc="upper left",
                    fontsize=8,
                    ncol=2,
                    framealpha=0.92,
                )
                ax_price.set_ylabel(t("chart.ylabel_price", lang=clean_lang))
                ax_price.set_title(
                    t(
                        "chart.live.title",
                        lang=clean_lang,
                        symbol=clean_sym,
                        timeframe=tf,
                        regime_symbol=eff_regime_sym,
                        bars=tail_n,
                    ),
                    fontsize=11.5,
                    fontweight="bold",
                )

                ax_z.plot(
                    plot_idx,
                    z_tail,
                    color="#34495e",
                    linewidth=1.2,
                    label=t("chart.label_kalman_zscore", lang=clean_lang),
                )
                ax_z.axhline(
                    kp.entry_zscore,
                    color="#00897b",
                    linestyle="--",
                    label=t(
                        "chart.live.buy_threshold",
                        lang=clean_lang,
                        threshold=f"{kp.entry_zscore:+.1f}",
                    ),
                )
                ax_z.axhline(
                    kp.exit_zscore,
                    color="#c0392b",
                    linestyle="--",
                    label=t(
                        "chart.live.exit_threshold",
                        lang=clean_lang,
                        threshold=f"{kp.exit_zscore:+.1f}",
                    ),
                )
                ax_z.axhline(0.0, color="#7f8c8d", linestyle=":", linewidth=0.9)
                ax_z.set_ylabel(t("chart.ylabel_zscore", lang=clean_lang))
                ax_z.set_xlabel(t("chart.xlabel_time_utc", lang=clean_lang))
                ax_z.legend(loc="upper left", fontsize=8, ncol=3, framealpha=0.92)
                ax_z.xaxis.set_major_formatter(
                    mdates.DateFormatter("%m-%d %H:%M" if tf != "1d" else "%Y-%m-%d")
                )

                buf = io.BytesIO()
                fig.tight_layout()
                fig.savefig(buf, format="png", dpi=150, bbox_inches="tight")
                png_bytes = buf.getvalue()
            finally:
                plt.close(fig)

        return ChartRenderResult(
            symbol=clean_sym,
            timeframe=tf,
            png_bytes=png_bytes,
            last_bar_utc=plot_idx[-1],
            close_price=float(close_tail.iloc[-1]),
            kalman_trend=float(trend_tail.iloc[-1]),
            kalman_zscore=float(z_tail.iloc[-1]),
            regime=regime_snap,
        )

    def _resolve_bull_exit_config(
        self,
        *,
        bull_exit: bool | None = None,
        bull_exit_boost: float | None = None,
    ) -> BullExitConfig:
        base = self.config.bull_exit
        enabled = base.enabled if bull_exit is None else bool(bull_exit)
        boost = base.exit_z_boost if bull_exit_boost is None else float(bull_exit_boost)
        return BullExitConfig(
            enabled=enabled,
            exit_z_boost=boost,
            max_exit_zscore=base.max_exit_zscore,
            min_prob_calm=base.min_prob_calm,
            max_prob_crash=base.max_prob_crash,
            regime_sma_window=base.regime_sma_window,
            require_positive_kalman_slope=base.require_positive_kalman_slope,
            profit_ride_lock_enabled=base.profit_ride_lock_enabled,
            profit_ride_trailing_atr_mult=base.profit_ride_trailing_atr_mult,
            profit_ride_trend_break_exit=base.profit_ride_trend_break_exit,
            profit_ride_trend_break_max_zscore=base.profit_ride_trend_break_max_zscore,
            profit_ride_min_unrealized_gain_pct=base.profit_ride_min_unrealized_gain_pct,
            exit_armed_on_event_risk=base.exit_armed_on_event_risk,
        )

    def run_cached_backtest(
        self,
        symbol: str,
        timeframe: str = "1d",
        exit_on_crash: bool = False,
        *,
        slippage_bps: float | None = None,
        bull_exit: bool | None = None,
        bull_exit_boost: float | None = None,
        overrides: QuantOverrides | None = None,
        lang: str = DEFAULT_LANGUAGE,
    ) -> BacktestCommandResult:
        """Run causal A/B backtest on cached data and render equity PNG into memory."""
        clean_lang = normalize_language(lang)
        try:
            clean_sym = _validate_single_symbol(symbol, "symbol")
        except ValueError as exc:
            raise ValueError(t("bot.err.invalid_symbol", lang=clean_lang)) from exc
        tf = timeframe.strip().lower()
        if tf not in SUPPORTED_TIMEFRAMES:
            raise ValueError(
                f"Unsupported timeframe '{tf}'. Expected {SUPPORTED_TIMEFRAMES}."
            )

        effective_slippage_bps = 5.0 if slippage_bps is None else float(slippage_bps)
        if not math.isfinite(effective_slippage_bps) or effective_slippage_bps < 0:
            raise ValueError(
                f"slippage_bps ({effective_slippage_bps}) must be finite and >= 0."
            )

        params = ResolvedQuantParams.from_config(self.config, overrides)
        eff_regime_sym = self._resolve_symbol_regime(clean_sym, overrides)
        fetch_errors = self._ensure_cached_symbols([eff_regime_sym, clean_sym], tf)
        for req_sym in (eff_regime_sym, clean_sym):
            if not _is_symbol_cached(self.store, req_sym, tf):
                raise self._missing_cache_error(req_sym, tf, fetch_errors, lang=clean_lang)

        resolved_k = self._resolve_effective_symbol_kalman(
            clean_sym, tf, params, overrides
        )
        kp = resolved_k.params
        cfg = BacktestConfig(
            target_symbol=clean_sym,
            regime_symbol=eff_regime_sym,
            timeframe=tf,
            data_dir=self.config.data_dir,
            file_format=self.config.file_format,
            hmm_n_states=self.config.hmm_n_states,
            hmm_vol_window=self.config.hmm_vol_window,
            hmm_min_train_bars=params.min_train_bars,
            hmm_retrain_interval=params.retrain_interval,
            hmm_window_type=params.window_type,
            hmm_rolling_window=params.rolling_window,
            hmm_random_state=self.config.hmm_random_state,
            kalman_process_var=kp.kalman_process_var,
            kalman_measurement_var=kp.kalman_measurement_var,
            kalman_zscore_window=kp.kalman_zscore_window,
            entry_zscore=kp.entry_zscore,
            exit_zscore=kp.exit_zscore,
            slippage_rate=effective_slippage_bps / 10_000.0,
            exit_on_crash_regime=exit_on_crash,
            bull_exit=self._resolve_bull_exit_config(
                bull_exit=bull_exit, bull_exit_boost=bull_exit_boost
            ),
        )
        ab_result = run_ab_comparison(cfg)
        blocked_buys = _count_blocked_buys(ab_result)

        with tempfile.TemporaryDirectory(prefix="radar-bt-") as tmp_dir:
            chart_path = Path(tmp_dir) / f"backtest_{clean_sym}_{tf}.png"
            with _MATPLOTLIB_LOCK:
                plot_backtest_results(
                    ab_result, output_path=chart_path, show=False, lang=lang
                )
            png_bytes = chart_path.read_bytes()

        return BacktestCommandResult(
            ab_result=ab_result,
            png_bytes=png_bytes,
            blocked_buys=blocked_buys,
        )

    def run_cached_multi_backtest(
        self,
        symbols: str | None = None,
        timeframe: str = "1d",
        exit_on_crash: bool = False,
        *,
        slippage_bps: float | None = None,
        bull_exit: bool | None = None,
        bull_exit_boost: float | None = None,
        overrides: QuantOverrides | None = None,
        lang: str = DEFAULT_LANGUAGE,
    ) -> MultiBacktestCommandResult:
        """Run causal A/B backtest across multiple symbols (or active watchlist) without PNG charts."""
        clean_lang = normalize_language(lang)
        tf = timeframe.strip().lower()
        if tf not in SUPPORTED_TIMEFRAMES:
            raise ValueError(
                f"Unsupported timeframe '{tf}'. Expected {SUPPORTED_TIMEFRAMES}."
            )

        effective_slippage_bps = 5.0 if slippage_bps is None else float(slippage_bps)
        if not math.isfinite(effective_slippage_bps) or effective_slippage_bps < 0:
            raise ValueError(
                f"slippage_bps ({effective_slippage_bps}) must be finite and >= 0."
            )

        if symbols is not None and symbols.strip():
            valid_syms, invalid_syms = parse_symbol_tokens(symbols)
            if invalid_syms:
                raise ValueError(
                    t("bot.err.invalid_symbol", lang=clean_lang)
                    + f" ({', '.join(invalid_syms)})"
                )
            if not valid_syms:
                raise ValueError(t("bot.err.invalid_symbol", lang=clean_lang))
            target_symbols = valid_syms
        else:
            target_symbols = self._get_active_watchlist()

        params = ResolvedQuantParams.from_config(self.config, overrides)
        has_explicit_regime = (
            overrides is not None and overrides.regime_symbol is not None
        )
        effective_mode = (
            "fixed" if has_explicit_regime else self.config.regime_mode
        )
        if effective_mode == "auto":
            mappings = self.regime_map_store.resolve_many(
                target_symbols,
                default_regime=params.regime_symbol,
                regime_mode="auto",
                auto_discover=True,
            )
            symbol_regime_map = {
                sym: (
                    mappings[sym].regime_symbol
                    if sym in mappings
                    else params.regime_symbol
                )
                for sym in target_symbols
            }
            regime_label = "auto"
        else:
            symbol_regime_map = {sym: params.regime_symbol for sym in target_symbols}
            regime_label = params.regime_symbol

        unique_regime_symbols = normalize_symbols(tuple(symbol_regime_map.values()))
        fetch_errors = self._ensure_cached_symbols(
            [*unique_regime_symbols, *target_symbols], tf
        )

        results: list[ABComparisonResult] = []
        failed_symbols: list[tuple[str, str]] = []
        blocked_by_symbol: dict[str, int] = {}

        for sym in target_symbols:
            eff_regime_sym = symbol_regime_map[sym]
            missing_req: str | None = None
            for req_sym in (eff_regime_sym, sym):
                if not _is_symbol_cached(self.store, req_sym, tf):
                    missing_req = req_sym
                    break
            if missing_req is not None:
                reason = fetch_errors.get(missing_req) or f"missing {missing_req} [{tf}]"
                failed_symbols.append((sym, reason))
                continue

            resolved_k = self._resolve_effective_symbol_kalman(
                sym, tf, params, overrides
            )
            kp = resolved_k.params
            cfg = BacktestConfig(
                target_symbol=sym,
                regime_symbol=eff_regime_sym,
                timeframe=tf,
                data_dir=self.config.data_dir,
                file_format=self.config.file_format,
                hmm_n_states=self.config.hmm_n_states,
                hmm_vol_window=self.config.hmm_vol_window,
                hmm_min_train_bars=params.min_train_bars,
                hmm_retrain_interval=params.retrain_interval,
                hmm_window_type=params.window_type,
                hmm_rolling_window=params.rolling_window,
                hmm_random_state=self.config.hmm_random_state,
                kalman_process_var=kp.kalman_process_var,
                kalman_measurement_var=kp.kalman_measurement_var,
                kalman_zscore_window=kp.kalman_zscore_window,
                entry_zscore=kp.entry_zscore,
                exit_zscore=kp.exit_zscore,
                slippage_rate=effective_slippage_bps / 10_000.0,
                exit_on_crash_regime=exit_on_crash,
                bull_exit=self._resolve_bull_exit_config(
                    bull_exit=bull_exit, bull_exit_boost=bull_exit_boost
                ),
            )
            try:
                ab_result = run_ab_comparison(cfg)
            except (FileNotFoundError, ValueError) as exc:
                failed_symbols.append((sym, str(exc)))
                continue

            results.append(ab_result)
            blocked_by_symbol[sym] = _count_blocked_buys(ab_result)

        return MultiBacktestCommandResult(
            results=tuple(results),
            failed_symbols=tuple(failed_symbols),
            timeframe=tf,
            requested_symbols=target_symbols,
            regime_label=regime_label,
            window_type=params.window_type,
            rolling_window=params.rolling_window,
            entry_zscore=params.entry_zscore,
            exit_zscore=params.exit_zscore,
            slippage_bps=effective_slippage_bps,
            exit_on_crash=exit_on_crash,
            blocked_by_symbol=blocked_by_symbol,
        )


class ParamsService:
    """Manages per-symbol Tier 2 Kalman parameter inspection, auto-tuning, and overrides."""

    def __init__(
        self,
        config: BotConfig,
        *,
        loader_factory: Callable[[MarketDataStore], _HistoryDataLoader] | None = None,
        secrets: Sequence[str] = (),
    ) -> None:
        self.config = config
        self.store = MarketDataStore(
            data_dir=config.data_dir, file_format=config.file_format
        )
        data_paths = DataPaths.from_root(config.data_dir)
        watchlist_path = config.watchlist_path or data_paths.watchlist
        self.watchlist_store = WatchlistStore(
            state_path=watchlist_path,
            base_watchlist=config.watchlist,
        )
        regime_map_path = config.regime_map_path or data_paths.regime_map
        self.regime_map_store = RegimeMapStore(state_path=regime_map_path)
        symbol_params_path = config.symbol_params_path or DataPaths.from_root(config.data_dir).symbol_params
        self.symbol_params_store = SymbolParamsStore(state_path=symbol_params_path)
        self._loader_factory = loader_factory or _default_loader_factory
        self.secrets = tuple(dict.fromkeys([config.bot_token, *secrets]))
        self._fetch_lock = threading.Lock()

    def _default_kalman(self) -> KalmanParamSet:
        return KalmanParamSet(
            kalman_process_var=self.config.kalman_process_var,
            kalman_measurement_var=self.config.kalman_measurement_var,
            kalman_zscore_window=self.config.kalman_zscore_window,
            entry_zscore=self.config.entry_zscore,
            exit_zscore=self.config.exit_zscore,
        )

    def _refresh_cached(
        self, symbols: Sequence[str], timeframe: str
    ) -> dict[str, str]:
        """Incrementally refresh OHLCV cache for ``symbols`` (falls back to cache on error)."""
        unique_symbols = normalize_symbols(symbols)
        if not unique_symbols:
            return {}
        errors: dict[str, str] = {}
        with self._fetch_lock:
            loader: _HistoryDataLoader | None = None
            try:
                loader = self._loader_factory(self.store)
                for idx, sym in enumerate(unique_symbols):
                    try:
                        loader.update_symbol_history(sym, timeframe=timeframe)
                    except AuthenticationError as exc:
                        safe_err = redact_secrets(str(exc), self.secrets)
                        logger.warning(
                            "Cache refresh aborted on auth error during tune (%s [%s]): %s",
                            sym,
                            timeframe,
                            safe_err,
                        )
                        for remaining in unique_symbols[idx:]:
                            errors[remaining] = safe_err
                        break
                    except (DataLoaderError, ValueError, OSError) as exc:
                        safe_err = redact_secrets(str(exc), self.secrets)
                        logger.warning(
                            "Cache refresh failed during tune (%s [%s]); falling back to cached data: %s",
                            sym,
                            timeframe,
                            safe_err,
                        )
                        errors[sym] = safe_err
            except (DataLoaderError, ValueError, OSError) as exc:
                safe_err = redact_secrets(str(exc), self.secrets)
                logger.warning(
                    "Unable to init loader for cache refresh during tune [%s]: %s",
                    timeframe,
                    safe_err,
                )
                for sym in unique_symbols:
                    errors.setdefault(sym, safe_err)
            finally:
                close_fn = getattr(loader, "close", None)
                if callable(close_fn):
                    close_fn()
        return errors

    def _ensure_cached(self, symbols: Sequence[str], timeframe: str) -> None:
        if not self.config.auto_fetch_missing_cache:
            return
        missing = [
            sym
            for sym in normalize_symbols(symbols)
            if not _is_symbol_cached(self.store, sym, timeframe)
        ]
        if not missing:
            return
        with self._fetch_lock:
            still_missing = [
                sym
                for sym in missing
                if not _is_symbol_cached(self.store, sym, timeframe)
            ]
            if not still_missing:
                return
            loader: _HistoryDataLoader | None = None
            try:
                loader = self._loader_factory(self.store)
                for sym in still_missing:
                    try:
                        loader.update_symbol_history(sym, timeframe=timeframe)
                    except AuthenticationError:
                        break
                    except (DataLoaderError, ValueError, OSError) as exc:
                        logger.warning(
                            "Auto-fetch failed during /params tune (%s [%s]): %s",
                            sym,
                            timeframe,
                            redact_secrets(str(exc), self.secrets),
                        )
            except (DataLoaderError, ValueError, OSError) as exc:
                logger.warning(
                    "Unable to init loader during /params tune: %s",
                    redact_secrets(str(exc), self.secrets),
                )
            finally:
                close_fn = getattr(loader, "close", None)
                if callable(close_fn):
                    close_fn()

    def view_params(
        self,
        symbol: str | None = None,
        timeframe: str | None = None,
        *,
        lang: str = DEFAULT_LANGUAGE,
    ) -> SymbolParamsViewResult:
        """Inspect effective params for one symbol or the entire active watchlist."""
        clean_lang = normalize_language(lang)
        tf = (timeframe or self.config.timeframe).strip().lower()
        if tf not in SUPPORTED_TIMEFRAMES:
            raise ValueError(
                f"Unsupported timeframe '{tf}'. Expected {SUPPORTED_TIMEFRAMES}."
            )
        defaults = self._default_kalman()
        if symbol is not None and symbol.strip():
            try:
                clean_sym = _validate_single_symbol(symbol, "symbol")
            except ValueError as exc:
                raise ValueError(t("bot.err.invalid_symbol", lang=clean_lang)) from exc
            targets = (clean_sym,)
            single_sym: str | None = clean_sym
        else:
            targets = self.watchlist_store.load()
            single_sym = None

        resolved_list = tuple(
            self.symbol_params_store.resolve(
                sym,
                tf,
                defaults,
                use_stored=self.config.use_symbol_params,
            )
            for sym in targets
        )
        regime_map = self.regime_map_store.resolve_many(
            targets,
            default_regime=self.config.regime_symbol,
            regime_mode=self.config.regime_mode,
            auto_discover=False,
        )
        return SymbolParamsViewResult(
            timeframe=tf,
            symbol=single_sym,
            resolved_list=resolved_list,
            default_params=defaults,
            regime_map=regime_map,
        )

    def tune_params(
        self,
        symbol: str | None = None,
        timeframe: str | None = None,
        *,
        objective: str = "sharpe_dd",
        apply: bool = True,
        updated_by: str | None = None,
        lang: str = DEFAULT_LANGUAGE,
        refresh_cache: bool = False,
        preserve_manual: bool | None = None,
        exclude_open_bars: bool = True,
    ) -> ParamsTuneCommandResult:
        """Run causal auto-tuning with Holdout Validation Gate for one symbol or watchlist."""
        clean_lang = normalize_language(lang)
        tf = (timeframe or self.config.timeframe).strip().lower()
        if tf not in SUPPORTED_TIMEFRAMES:
            raise ValueError(
                f"Unsupported timeframe '{tf}'. Expected {SUPPORTED_TIMEFRAMES}."
            )
        if symbol is not None and symbol.strip():
            valid_syms, invalid_syms = parse_symbol_tokens(symbol)
            if invalid_syms or not valid_syms:
                raise ValueError(t("bot.err.invalid_symbol", lang=clean_lang))
            targets = valid_syms
        else:
            targets = self.watchlist_store.load()

        regime_map = self.regime_map_store.resolve_many(
            targets,
            default_regime=self.config.regime_symbol,
            regime_mode=self.config.regime_mode,
            auto_discover=True,
        )
        needed_regimes = [
            m.regime_symbol for m in regime_map.values()
        ]
        if refresh_cache:
            self._refresh_cached([*needed_regimes, *targets], tf)
        else:
            self._ensure_cached([*needed_regimes, *targets], tf)

        tune_cfg = AutoTuneConfig(
            timeframe=tf,
            data_dir=self.config.data_dir,
            file_format=self.config.file_format,
            objective=objective,
            hmm_n_states=self.config.hmm_n_states,
            hmm_vol_window=self.config.hmm_vol_window,
            hmm_min_train_bars=self.config.hmm_min_train_bars,
            hmm_retrain_interval=self.config.hmm_retrain_interval,
            hmm_window_type=self.config.hmm_window_type,
            hmm_rolling_window=self.config.hmm_rolling_window,
            hmm_random_state=self.config.hmm_random_state,
            baseline_params=self._default_kalman(),
        )
        regime_override = (
            self.config.regime_symbol if self.config.regime_mode != "auto" else "auto"
        )
        effective_preserve_manual = (
            (len(targets) > 1) if preserve_manual is None else bool(preserve_manual)
        )
        results, failed = tune_watchlist_params(
            targets,
            config=tune_cfg,
            regime_store=self.regime_map_store,
            default_regime=self.config.regime_symbol,
            regime_override=regime_override,
            params_store=self.symbol_params_store,
            apply=apply,
            preserve_manual=effective_preserve_manual,
            updated_by=updated_by,
            exclude_open_bars=exclude_open_bars,
        )
        return ParamsTuneCommandResult(
            timeframe=tf,
            objective=tune_cfg.objective,
            applied=apply,
            results=results,
            failed_symbols=failed,
        )

    def set_manual_params(
        self,
        symbol: str,
        timeframe: str | None = None,
        *,
        entry_z: float | None = None,
        exit_z: float | None = None,
        kalman_q: float | None = None,
        kalman_r: float | None = None,
        kalman_window: int | None = None,
        updated_by: str | None = None,
        lang: str = DEFAULT_LANGUAGE,
    ) -> SymbolParamProfile:
        """Persist a manual parameter profile merged on top of current/default values."""
        clean_lang = normalize_language(lang)
        try:
            clean_sym = _validate_single_symbol(symbol, "symbol")
        except ValueError as exc:
            raise ValueError(t("bot.err.invalid_symbol", lang=clean_lang)) from exc
        tf = (timeframe or self.config.timeframe).strip().lower()
        if tf not in SUPPORTED_TIMEFRAMES:
            raise ValueError(
                f"Unsupported timeframe '{tf}'. Expected {SUPPORTED_TIMEFRAMES}."
            )
        if all(
            val is None
            for val in (entry_z, exit_z, kalman_q, kalman_r, kalman_window)
        ):
            raise ValueError(
                "Provide at least one parameter to set "
                "(entry_z, exit_z, kalman_q, kalman_r, or kalman_window)."
            )
        current = self.symbol_params_store.resolve(
            clean_sym, tf, self._default_kalman(), use_stored=True
        ).params
        merged = KalmanParamSet(
            kalman_process_var=float(kalman_q) if kalman_q is not None else current.kalman_process_var,
            kalman_measurement_var=float(kalman_r) if kalman_r is not None else current.kalman_measurement_var,
            kalman_zscore_window=int(kalman_window) if kalman_window is not None else current.kalman_zscore_window,
            entry_zscore=float(entry_z) if entry_z is not None else current.entry_zscore,
            exit_zscore=float(exit_z) if exit_z is not None else current.exit_zscore,
        )
        eff_regime = self.regime_map_store.resolve(
            clean_sym,
            default_regime=self.config.regime_symbol,
            regime_mode=self.config.regime_mode,
            auto_discover=False,
        ).regime_symbol
        return self.symbol_params_store.set_manual(
            clean_sym,
            tf,
            merged,
            updated_by=updated_by,
            regime_symbol=eff_regime,
        )

    def reset_params(
        self,
        symbol: str | None = None,
        timeframe: str | None = None,
        *,
        lang: str = DEFAULT_LANGUAGE,
    ) -> tuple[str | None, str, int]:
        """Delete saved profile(s) for one symbol or the entire timeframe."""
        clean_lang = normalize_language(lang)
        tf = (timeframe or self.config.timeframe).strip().lower()
        if tf not in SUPPORTED_TIMEFRAMES:
            raise ValueError(
                f"Unsupported timeframe '{tf}'. Expected {SUPPORTED_TIMEFRAMES}."
            )
        if symbol is not None and symbol.strip():
            try:
                clean_sym = _validate_single_symbol(symbol, "symbol")
            except ValueError as exc:
                raise ValueError(t("bot.err.invalid_symbol", lang=clean_lang)) from exc
            removed = self.symbol_params_store.delete_profile(clean_sym, timeframe=tf)
            return clean_sym, tf, removed
        removed = self.symbol_params_store.clear_all(timeframe=tf)
        return None, tf, removed


class PortfolioService:
    """Fetches read-only Alpaca Paper account equity and open positions."""

    def fetch_paper_portfolio(self) -> PaperAccountSnapshot:
        alpaca_cfg = load_alpaca_config_from_env()
        trader = AlpacaPaperTrader(
            alpaca_config=alpaca_cfg,
            trading_config=PaperTradingConfig(enabled=False),
        )
        try:
            return trader.get_account_snapshot(include_open_orders=True)
        finally:
            trader.close()


class DryRunScanService:
    """Runs an isolated one-off ``main.py scan --run-once --dry-run`` subprocess."""

    def __init__(
        self,
        scanner_script: Path | None = None,
        secrets: Sequence[str] = (),
        *,
        config: BotConfig | None = None,
    ) -> None:
        self.scanner_script = scanner_script or (_PROJECT_ROOT / "main.py")
        self.secrets = tuple(secrets)
        self.config = config

    async def run_dry_scan(
        self,
        timeframe: str = "1h",
        timeout_sec: float = 90.0,
        *,
        symbols: str | None = None,
        provider: str | None = None,
        overrides: QuantOverrides | None = None,
        alert_on_exit: bool | None = None,
        bull_exit: bool | None = None,
        bull_exit_boost: float | None = None,
        max_bar_lag: float | None = None,
        lang: str = DEFAULT_LANGUAGE,
    ) -> tuple[int, str]:
        clean_lang = normalize_language(lang)
        if timeframe not in SUPPORTED_SCANNER_TIMEFRAMES:
            raise ValueError(
                f"Unsupported scanner timeframe '{timeframe}'. Expected {SUPPORTED_SCANNER_TIMEFRAMES}."
            )
        cmd = [
            sys.executable,
            str(self.scanner_script),
            "scan",
            "--run-once",
            "--dry-run",
            "--non-interactive",
            "--no-file-log",
            "--timeframe",
            timeframe,
        ]
        if self.config is not None:
            cmd.extend(
                [
                    "--data-dir",
                    str(self.config.data_dir),
                    "--format",
                    self.config.file_format,
                ]
            )
        if provider is not None:
            clean_provider = provider.strip().lower()
            if clean_provider not in SUPPORTED_PROVIDERS:
                raise ValueError(
                    f"Unsupported provider '{provider}'. Expected {SUPPORTED_PROVIDERS}."
                )
            cmd.extend(["--provider", clean_provider])
        if symbols is not None and symbols.strip():
            valid_syms, invalid_syms = parse_symbol_tokens(symbols)
            if invalid_syms or not valid_syms:
                detail = f" ({', '.join(invalid_syms)})" if invalid_syms else ""
                raise ValueError(t("bot.err.invalid_symbol", lang=clean_lang) + detail)
            cmd.extend(["--symbols", *valid_syms])
        has_regime_override = (
            overrides is not None and overrides.regime_symbol is not None
        )
        has_kalman_override = overrides is not None and any(
            val is not None
            for val in (
                overrides.kalman_process_var,
                overrides.kalman_measurement_var,
                overrides.kalman_zscore_window,
                overrides.entry_zscore,
                overrides.exit_zscore,
            )
        )
        if self.config is not None:
            resolved = ResolvedQuantParams.from_config(self.config, overrides)
            cmd.extend(resolved.to_cli_args())
            effective_regime_mode = (
                "fixed" if has_regime_override else self.config.regime_mode
            )
            cmd.extend(["--regime-mode", effective_regime_mode])
            if has_kalman_override or not self.config.use_symbol_params:
                cmd.append("--no-symbol-params")
            else:
                cmd.append("--symbol-params")
        elif overrides is not None and not overrides.is_empty():
            resolved = ResolvedQuantParams.from_defaults(overrides)
            cmd.extend(resolved.to_cli_args())
            if has_regime_override:
                cmd.extend(["--regime-mode", "fixed"])
            if has_kalman_override:
                cmd.append("--no-symbol-params")
        if alert_on_exit:
            cmd.append("--alert-on-exit")
        if bull_exit is False:
            cmd.append("--no-bull-exit")
        if bull_exit_boost is not None:
            boost_val = float(bull_exit_boost)
            if not math.isfinite(boost_val) or boost_val < 0:
                raise ValueError(
                    f"bull_exit_boost ({boost_val}) must be finite and >= 0."
                )
            cmd.extend(["--bull-exit-boost", str(boost_val)])
        if max_bar_lag is not None:
            lag_val = float(max_bar_lag)
            if not math.isfinite(lag_val) or lag_val < 0:
                raise ValueError(f"max_bar_lag ({lag_val}) must be finite and >= 0.")
            cmd.extend(["--max-bar-lag", str(lag_val)])
        proc = await asyncio.create_subprocess_exec(
            *cmd,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.STDOUT,
        )
        try:
            stdout_bytes, _ = await asyncio.wait_for(
                proc.communicate(), timeout=timeout_sec
            )
        except asyncio.TimeoutError:
            proc.kill()
            await proc.communicate()
            return 124, t("bot.err.dry_scan_timeout", lang=lang, timeout=f"{timeout_sec:.0f}")

        raw_out = stdout_bytes.decode("utf-8", errors="replace").strip()
        return int(proc.returncode or 0), redact_secrets(raw_out, self.secrets)
