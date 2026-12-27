"""Persistent per-symbol Tier 2 Kalman parameter store with atomic hot-reload."""

from __future__ import annotations

import json
import logging
import math
import os
import threading
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Mapping

from radar.data.config import DEFAULT_DATA_DIR, SUPPORTED_TIMEFRAMES
from radar.data.paths import DataPaths
from radar.data.watchlist import validate_symbol_token

logger = logging.getLogger(__name__)

DEFAULT_SYMBOL_PARAMS_PATH: Path = DataPaths.from_root(DEFAULT_DATA_DIR).symbol_params
DEFAULT_PARAMS_STALE_DAYS: float = 30.0
SUPPORTED_PARAM_SOURCES: tuple[str, ...] = ("auto_tuned", "manual", "fallback_default")
SCHEMA_VERSION = 1


def _validate_timeframe(raw: str) -> str:
    clean = raw.strip().lower()
    if clean not in SUPPORTED_TIMEFRAMES:
        raise ValueError(
            f"Unsupported timeframe '{raw}'. Expected one of {SUPPORTED_TIMEFRAMES}."
        )
    return clean


def _profile_key(symbol: str, timeframe: str) -> str:
    return f"{symbol}:{timeframe}"


def _parse_iso_utc(raw: str | None) -> datetime | None:
    if not raw or not isinstance(raw, str):
        return None
    text = raw.strip()
    if not text:
        return None
    if text.endswith("Z"):
        text = text[:-1] + "+00:00"
    try:
        dt = datetime.fromisoformat(text)
    except ValueError:
        return None
    if dt.tzinfo is None:
        return dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


def _as_finite_float(raw: object, *, field_name: str) -> float:
    if isinstance(raw, bool) or not isinstance(raw, (int, float, str)):
        raise ValueError(f"{field_name} must be a finite number.")
    value = float(raw)
    if not math.isfinite(value):
        raise ValueError(f"{field_name} must be finite, got {raw!r}.")
    return value


def _as_int(raw: object, *, field_name: str) -> int:
    if isinstance(raw, bool) or not isinstance(raw, (int, float, str)):
        raise ValueError(f"{field_name} must be an integer.")
    if isinstance(raw, float) and not raw.is_integer():
        raise ValueError(f"{field_name} must be an integer, got {raw!r}.")
    return int(raw)


@dataclass(frozen=True)
class KalmanParamSet:
    """Validated Tier 2 Kalman filter & entry/exit Z-score parameter bundle."""

    kalman_process_var: float = 1e-4
    kalman_measurement_var: float = 1e-3
    kalman_zscore_window: int = 20
    entry_zscore: float = -1.5
    exit_zscore: float = 1.0

    def __post_init__(self) -> None:
        q_val = _as_finite_float(self.kalman_process_var, field_name="kalman_process_var")
        r_val = _as_finite_float(
            self.kalman_measurement_var, field_name="kalman_measurement_var"
        )
        win = _as_int(self.kalman_zscore_window, field_name="kalman_zscore_window")
        ez = _as_finite_float(self.entry_zscore, field_name="entry_zscore")
        xz = _as_finite_float(self.exit_zscore, field_name="exit_zscore")

        if q_val <= 0.0:
            raise ValueError(f"kalman_process_var ({q_val}) must be > 0.")
        if r_val <= 0.0:
            raise ValueError(f"kalman_measurement_var ({r_val}) must be > 0.")
        if win < 5:
            raise ValueError(f"kalman_zscore_window ({win}) must be >= 5.")
        if ez >= xz:
            raise ValueError(
                f"entry_zscore ({ez}) must be strictly less than exit_zscore ({xz})."
            )

        object.__setattr__(self, "kalman_process_var", q_val)
        object.__setattr__(self, "kalman_measurement_var", r_val)
        object.__setattr__(self, "kalman_zscore_window", win)
        object.__setattr__(self, "entry_zscore", ez)
        object.__setattr__(self, "exit_zscore", xz)

    @property
    def qr_ratio(self) -> float:
        """Signal-to-noise ratio ``Q / R`` governing Kalman trend responsiveness."""
        return self.kalman_process_var / self.kalman_measurement_var

    def to_dict(self) -> dict[str, int | float]:
        return {
            "kalman_process_var": self.kalman_process_var,
            "kalman_measurement_var": self.kalman_measurement_var,
            "kalman_zscore_window": self.kalman_zscore_window,
            "entry_zscore": self.entry_zscore,
            "exit_zscore": self.exit_zscore,
        }

    @classmethod
    def from_dict(cls, raw: Mapping[str, object]) -> KalmanParamSet:
        return cls(
            kalman_process_var=_as_finite_float(
                raw.get("kalman_process_var"), field_name="kalman_process_var"
            ),
            kalman_measurement_var=_as_finite_float(
                raw.get("kalman_measurement_var"), field_name="kalman_measurement_var"
            ),
            kalman_zscore_window=_as_int(
                raw.get("kalman_zscore_window"), field_name="kalman_zscore_window"
            ),
            entry_zscore=_as_finite_float(
                raw.get("entry_zscore"), field_name="entry_zscore"
            ),
            exit_zscore=_as_finite_float(
                raw.get("exit_zscore"), field_name="exit_zscore"
            ),
        )


@dataclass(frozen=True)
class TuneMetricsSnapshot:
    """Train, Holdout Validation, and Baseline metrics recorded by the auto-tuner."""

    objective: str
    train_score: float
    train_sharpe: float
    train_return_pct: float
    train_max_dd_pct: float
    train_trades: int
    val_score: float
    val_sharpe: float
    val_return_pct: float
    val_max_dd_pct: float
    val_trades: int
    baseline_val_score: float
    baseline_val_sharpe: float
    baseline_val_return_pct: float
    baseline_val_max_dd_pct: float
    baseline_val_trades: int
    total_bars: int
    train_bars: int
    val_bars: int

    def to_dict(self) -> dict[str, object]:
        return {
            "objective": self.objective,
            "train_score": self.train_score,
            "train_sharpe": self.train_sharpe,
            "train_return_pct": self.train_return_pct,
            "train_max_dd_pct": self.train_max_dd_pct,
            "train_trades": self.train_trades,
            "val_score": self.val_score,
            "val_sharpe": self.val_sharpe,
            "val_return_pct": self.val_return_pct,
            "val_max_dd_pct": self.val_max_dd_pct,
            "val_trades": self.val_trades,
            "baseline_val_score": self.baseline_val_score,
            "baseline_val_sharpe": self.baseline_val_sharpe,
            "baseline_val_return_pct": self.baseline_val_return_pct,
            "baseline_val_max_dd_pct": self.baseline_val_max_dd_pct,
            "baseline_val_trades": self.baseline_val_trades,
            "total_bars": self.total_bars,
            "train_bars": self.train_bars,
            "val_bars": self.val_bars,
        }

    @classmethod
    def from_dict(cls, raw: Mapping[str, object]) -> TuneMetricsSnapshot:
        objective = raw.get("objective")
        return cls(
            objective=str(objective) if isinstance(objective, str) and objective else "sharpe_dd",
            train_score=_as_finite_float(raw.get("train_score", 0.0), field_name="train_score"),
            train_sharpe=_as_finite_float(raw.get("train_sharpe", 0.0), field_name="train_sharpe"),
            train_return_pct=_as_finite_float(
                raw.get("train_return_pct", 0.0), field_name="train_return_pct"
            ),
            train_max_dd_pct=_as_finite_float(
                raw.get("train_max_dd_pct", 0.0), field_name="train_max_dd_pct"
            ),
            train_trades=_as_int(raw.get("train_trades", 0), field_name="train_trades"),
            val_score=_as_finite_float(raw.get("val_score", 0.0), field_name="val_score"),
            val_sharpe=_as_finite_float(raw.get("val_sharpe", 0.0), field_name="val_sharpe"),
            val_return_pct=_as_finite_float(
                raw.get("val_return_pct", 0.0), field_name="val_return_pct"
            ),
            val_max_dd_pct=_as_finite_float(
                raw.get("val_max_dd_pct", 0.0), field_name="val_max_dd_pct"
            ),
            val_trades=_as_int(raw.get("val_trades", 0), field_name="val_trades"),
            baseline_val_score=_as_finite_float(
                raw.get("baseline_val_score", 0.0), field_name="baseline_val_score"
            ),
            baseline_val_sharpe=_as_finite_float(
                raw.get("baseline_val_sharpe", 0.0), field_name="baseline_val_sharpe"
            ),
            baseline_val_return_pct=_as_finite_float(
                raw.get("baseline_val_return_pct", 0.0),
                field_name="baseline_val_return_pct",
            ),
            baseline_val_max_dd_pct=_as_finite_float(
                raw.get("baseline_val_max_dd_pct", 0.0),
                field_name="baseline_val_max_dd_pct",
            ),
            baseline_val_trades=_as_int(
                raw.get("baseline_val_trades", 0), field_name="baseline_val_trades"
            ),
            total_bars=_as_int(raw.get("total_bars", 0), field_name="total_bars"),
            train_bars=_as_int(raw.get("train_bars", 0), field_name="train_bars"),
            val_bars=_as_int(raw.get("val_bars", 0), field_name="val_bars"),
        )


@dataclass(frozen=True)
class SymbolParamProfile:
    """Stored parameter profile (or fallback audit record) for one ``(symbol, timeframe)``."""

    symbol: str
    timeframe: str
    params: KalmanParamSet
    source: str  # "auto_tuned" | "manual" | "fallback_default"
    accepted: bool
    updated_at_utc: str
    reason: str | None = None
    updated_by: str | None = None
    regime_symbol: str | None = None
    metrics: TuneMetricsSnapshot | None = None

    def __post_init__(self) -> None:
        clean_sym = validate_symbol_token(self.symbol)
        clean_tf = _validate_timeframe(self.timeframe)
        clean_source = self.source.strip().lower()
        if clean_source not in SUPPORTED_PARAM_SOURCES:
            raise ValueError(
                f"Unsupported profile source '{self.source}'. "
                f"Expected one of {SUPPORTED_PARAM_SOURCES}."
            )
        object.__setattr__(self, "symbol", clean_sym)
        object.__setattr__(self, "timeframe", clean_tf)
        object.__setattr__(self, "source", clean_source)
        if self.regime_symbol is not None and self.regime_symbol.strip():
            object.__setattr__(
                self, "regime_symbol", validate_symbol_token(self.regime_symbol)
            )
        else:
            object.__setattr__(self, "regime_symbol", None)

    @property
    def is_active(self) -> bool:
        """Return True when this profile should override global defaults."""
        return self.source == "manual" or (self.source == "auto_tuned" and self.accepted)

    def age_days(self, now_utc: datetime | None = None) -> float | None:
        """Return age of this profile in days relative to ``now_utc``."""
        dt = _parse_iso_utc(self.updated_at_utc)
        if dt is None:
            return None
        ref = (now_utc or datetime.now(timezone.utc)).astimezone(timezone.utc)
        return max(0.0, (ref - dt).total_seconds() / 86400.0)

    def to_dict(self) -> dict[str, object]:
        payload: dict[str, object] = {
            "symbol": self.symbol,
            "timeframe": self.timeframe,
            "params": self.params.to_dict(),
            "source": self.source,
            "accepted": self.accepted,
            "updated_at_utc": self.updated_at_utc,
        }
        if self.reason is not None:
            payload["reason"] = self.reason
        if self.updated_by is not None:
            payload["updated_by"] = self.updated_by
        if self.regime_symbol is not None:
            payload["regime_symbol"] = self.regime_symbol
        if self.metrics is not None:
            payload["metrics"] = self.metrics.to_dict()
        return payload

    @classmethod
    def from_dict(cls, raw: Mapping[str, object]) -> SymbolParamProfile:
        sym_raw = raw.get("symbol")
        tf_raw = raw.get("timeframe")
        params_raw = raw.get("params")
        source_raw = raw.get("source")
        ts_raw = raw.get("updated_at_utc")
        if (
            not isinstance(sym_raw, str)
            or not isinstance(tf_raw, str)
            or not isinstance(params_raw, Mapping)
            or not isinstance(source_raw, str)
        ):
            raise ValueError("Invalid SymbolParamProfile JSON entry.")
        metrics_raw = raw.get("metrics")
        metrics = (
            TuneMetricsSnapshot.from_dict(metrics_raw)
            if isinstance(metrics_raw, Mapping)
            else None
        )
        reason_raw = raw.get("reason")
        updated_by_raw = raw.get("updated_by")
        regime_raw = raw.get("regime_symbol")
        accepted_raw = raw.get("accepted", source_raw != "fallback_default")
        return cls(
            symbol=sym_raw,
            timeframe=tf_raw,
            params=KalmanParamSet.from_dict(params_raw),
            source=source_raw,
            accepted=bool(accepted_raw),
            updated_at_utc=(
                ts_raw if isinstance(ts_raw, str) and ts_raw.strip() else ""
            ),
            reason=reason_raw if isinstance(reason_raw, str) and reason_raw else None,
            updated_by=(
                updated_by_raw
                if isinstance(updated_by_raw, str) and updated_by_raw
                else None
            ),
            regime_symbol=(
                regime_raw if isinstance(regime_raw, str) and regime_raw.strip() else None
            ),
            metrics=metrics,
        )


@dataclass(frozen=True)
class ResolvedSymbolParams:
    """Effective Tier 2 Kalman parameters after applying precedence rules."""

    symbol: str
    timeframe: str
    params: KalmanParamSet
    source: str  # "override" | "manual" | "auto_tuned" | "fallback_default" | "default"
    profile: SymbolParamProfile | None = None
    is_stale: bool = False
    age_days: float | None = None


def _parse_profiles(raw: object) -> dict[tuple[str, str], SymbolParamProfile]:
    if not isinstance(raw, dict):
        return {}
    parsed: dict[tuple[str, str], SymbolParamProfile] = {}
    for _, entry in raw.items():
        if not isinstance(entry, Mapping):
            continue
        try:
            profile = SymbolParamProfile.from_dict(entry)
        except (ValueError, TypeError) as exc:
            logger.warning("Skipping invalid symbol_params entry: %s", exc)
            continue
        parsed[(profile.symbol, profile.timeframe)] = profile
    return parsed


class SymbolParamsStore:
    """Atomic JSON store for per-symbol/timeframe Tier 2 Kalman parameters.

    Resolution precedence (highest to lowest):
      1. Explicit command/CLI override (``overrides``)
      2. Manual profile saved via ``/params set`` (``source == "manual"``)
      3. Accepted auto-tuned profile (``source == "auto_tuned"`` and ``accepted``)
      4. Global default parameters (``default_params``)
    """

    def __init__(
        self,
        state_path: str | Path = DEFAULT_SYMBOL_PARAMS_PATH,
    ) -> None:
        self.state_path = Path(state_path)
        self._lock = threading.Lock()
        self._state_stamp: tuple[int, int] | None = self._read_state_stamp()
        self._profiles: dict[tuple[str, str], SymbolParamProfile] = {}
        if self._state_stamp is not None:
            self._profiles = self._read_state()

    def _read_state_stamp(self) -> tuple[int, int] | None:
        try:
            st = self.state_path.stat()
            return (st.st_mtime_ns, st.st_size)
        except OSError:
            return None

    def _read_state(self) -> dict[tuple[str, str], SymbolParamProfile]:
        if not self.state_path.exists():
            return {}
        try:
            raw = json.loads(self.state_path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            logger.warning(
                "Failed reading symbol params '%s': %s", self.state_path, exc
            )
            return {}
        if not isinstance(raw, dict):
            logger.warning(
                "Invalid symbol params format in '%s'; ignoring.", self.state_path
            )
            return {}
        return _parse_profiles(raw.get("profiles"))

    def _sync_from_disk_unlocked(self) -> None:
        current_stamp = self._read_state_stamp()
        if current_stamp == self._state_stamp:
            return
        self._state_stamp = current_stamp
        if current_stamp is None:
            self._profiles = {}
        else:
            self._profiles = self._read_state()

    def _persist_unlocked(
        self,
        profiles: dict[tuple[str, str], SymbolParamProfile],
    ) -> None:
        if not profiles:
            if self.state_path.exists():
                self.state_path.unlink(missing_ok=True)
            self._profiles = {}
            self._state_stamp = self._read_state_stamp()
            return

        self.state_path.parent.mkdir(parents=True, exist_ok=True)
        serialized: dict[str, dict[str, object]] = {
            _profile_key(sym, tf): profiles[(sym, tf)].to_dict()
            for sym, tf in sorted(profiles)
        }
        payload: dict[str, object] = {
            "schema_version": SCHEMA_VERSION,
            "updated_at_utc": datetime.now(timezone.utc).isoformat(),
            "profiles": serialized,
        }
        tmp_path = self.state_path.with_name(
            f".{self.state_path.name}.tmp.{os.getpid()}.{threading.get_ident()}"
        )
        try:
            tmp_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
            os.replace(tmp_path, self.state_path)
            self._profiles = dict(profiles)
            self._state_stamp = self._read_state_stamp()
        finally:
            if tmp_path.exists():
                tmp_path.unlink(missing_ok=True)

    def get_profile(self, symbol: str, timeframe: str) -> SymbolParamProfile | None:
        """Return the stored profile (if any) for ``(symbol, timeframe)``."""
        clean_sym = validate_symbol_token(symbol)
        clean_tf = _validate_timeframe(timeframe)
        with self._lock:
            self._sync_from_disk_unlocked()
            return self._profiles.get((clean_sym, clean_tf))

    def list_profiles(
        self, *, timeframe: str | None = None
    ) -> dict[tuple[str, str], SymbolParamProfile]:
        """Return a copy of stored profiles, optionally filtered by ``timeframe``."""
        clean_tf = _validate_timeframe(timeframe) if timeframe is not None else None
        with self._lock:
            self._sync_from_disk_unlocked()
            if clean_tf is None:
                return dict(self._profiles)
            return {
                k: v for k, v in self._profiles.items() if k[1] == clean_tf
            }

    def resolve(
        self,
        symbol: str,
        timeframe: str,
        default_params: KalmanParamSet,
        *,
        overrides: Mapping[str, float | int | None] | None = None,
        use_stored: bool = True,
        stale_after_days: float = DEFAULT_PARAMS_STALE_DAYS,
        now_utc: datetime | None = None,
    ) -> ResolvedSymbolParams:
        """Resolve effective Tier 2 Kalman params for ``(symbol, timeframe)``."""
        clean_sym = validate_symbol_token(symbol)
        clean_tf = _validate_timeframe(timeframe)
        profile: SymbolParamProfile | None = None
        if use_stored:
            with self._lock:
                self._sync_from_disk_unlocked()
                profile = self._profiles.get((clean_sym, clean_tf))

        age = profile.age_days(now_utc=now_utc) if profile is not None else None
        is_stale = bool(
            profile is not None
            and profile.source == "auto_tuned"
            and age is not None
            and stale_after_days > 0
            and age > stale_after_days
        )

        if profile is not None and profile.is_active:
            base_params = profile.params
            base_source = profile.source
        elif profile is not None and profile.source == "fallback_default":
            base_params = default_params
            base_source = "fallback_default"
        else:
            base_params = default_params
            base_source = "default"

        if overrides:
            has_any = any(v is not None for v in overrides.values())
            if has_any:
                q_ov = overrides.get("kalman_process_var")
                r_ov = overrides.get("kalman_measurement_var")
                w_ov = overrides.get("kalman_zscore_window")
                ez_ov = overrides.get("entry_zscore")
                xz_ov = overrides.get("exit_zscore")
                merged = KalmanParamSet(
                    kalman_process_var=(
                        float(q_ov) if q_ov is not None else base_params.kalman_process_var
                    ),
                    kalman_measurement_var=(
                        float(r_ov) if r_ov is not None else base_params.kalman_measurement_var
                    ),
                    kalman_zscore_window=(
                        int(w_ov) if w_ov is not None else base_params.kalman_zscore_window
                    ),
                    entry_zscore=(
                        float(ez_ov) if ez_ov is not None else base_params.entry_zscore
                    ),
                    exit_zscore=(
                        float(xz_ov) if xz_ov is not None else base_params.exit_zscore
                    ),
                )
                return ResolvedSymbolParams(
                    symbol=clean_sym,
                    timeframe=clean_tf,
                    params=merged,
                    source="override",
                    profile=profile,
                    is_stale=is_stale,
                    age_days=age,
                )

        return ResolvedSymbolParams(
            symbol=clean_sym,
            timeframe=clean_tf,
            params=base_params,
            source=base_source,
            profile=profile,
            is_stale=is_stale,
            age_days=age,
        )

    def save_profile(self, profile: SymbolParamProfile) -> SymbolParamProfile:
        """Persist a single ``SymbolParamProfile`` atomically."""
        with self._lock:
            self._sync_from_disk_unlocked()
            updated = dict(self._profiles)
            updated[(profile.symbol, profile.timeframe)] = profile
            self._persist_unlocked(updated)
            return profile

    def set_manual(
        self,
        symbol: str,
        timeframe: str,
        params: KalmanParamSet,
        *,
        updated_by: str | None = None,
        regime_symbol: str | None = None,
    ) -> SymbolParamProfile:
        """Save a manual user-pinned parameter profile atomically."""
        profile = SymbolParamProfile(
            symbol=symbol,
            timeframe=timeframe,
            params=params,
            source="manual",
            accepted=True,
            updated_at_utc=datetime.now(timezone.utc).isoformat(),
            reason="Manually set by user",
            updated_by=updated_by,
            regime_symbol=regime_symbol,
            metrics=None,
        )
        return self.save_profile(profile)

    def delete_profile(self, symbol: str, timeframe: str | None = None) -> int:
        """Delete stored profile(s) for ``symbol`` (all timeframes if ``timeframe`` is None)."""
        clean_sym = validate_symbol_token(symbol)
        clean_tf = _validate_timeframe(timeframe) if timeframe is not None else None
        with self._lock:
            self._sync_from_disk_unlocked()
            updated = {
                k: v
                for k, v in self._profiles.items()
                if not (k[0] == clean_sym and (clean_tf is None or k[1] == clean_tf))
            }
            removed = len(self._profiles) - len(updated)
            if removed > 0:
                self._persist_unlocked(updated)
            return removed

    def clear_all(self, timeframe: str | None = None) -> int:
        """Delete all stored profiles (optionally scoped to one ``timeframe``)."""
        clean_tf = _validate_timeframe(timeframe) if timeframe is not None else None
        with self._lock:
            self._sync_from_disk_unlocked()
            if clean_tf is None:
                removed = len(self._profiles)
                if removed > 0:
                    self._persist_unlocked({})
                return removed
            updated = {k: v for k, v in self._profiles.items() if k[1] != clean_tf}
            removed = len(self._profiles) - len(updated)
            if removed > 0:
                self._persist_unlocked(updated)
            return removed
