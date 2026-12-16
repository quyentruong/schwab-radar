"""Data loader module for Charles Schwab Quant Signal Scanner.

Provides:
1. Environment-based authentication and client creation via ``schwabdev``.
2. Incremental historical OHLCV downloading (``1d`` for 5 years, ``1h`` for 6 months).
3. Local persistence in ``data/`` as ``.parquet`` or ``.csv`` for backtesting.
4. Batch real-time quote fetching for live signal scanning loops.

Note on Schwab API intraday granularity:
Charles Schwab's ``/marketdata/v1/pricehistory`` endpoint accepts minute
frequencies of ``1, 5, 10, 15, 30`` (not ``60``) and restricts intraday lookback
per request. To obtain 6 months of ``1h`` candles reliably, this module fetches
``30m`` candles in 30-day chunks and resamples them into ``1h`` OHLCV bars.
"""

from __future__ import annotations

import logging
import os
import time
from dataclasses import dataclass
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Callable, Sequence
from zoneinfo import ZoneInfo

import pandas as pd
import requests
from dotenv import dotenv_values, find_dotenv, load_dotenv

logger = logging.getLogger(__name__)

FALLBACK_WATCHLIST: tuple[str, ...] = ("SPY", "QQQ", "NVDA", "AAPL", "MSFT")
DEFAULT_DATA_DIR = Path("data")
SUPPORTED_TIMEFRAMES: tuple[str, ...] = ("1d", "1h", "15m")
SUPPORTED_FORMATS: tuple[str, ...] = ("parquet", "csv")
OHLCV_COLUMNS: tuple[str, ...] = ("open", "high", "low", "close", "volume")

TIMEZONE_ET = ZoneInfo("America/New_York")
DEFAULT_DAILY_LOOKBACK = timedelta(days=365 * 5 + 2)
DEFAULT_HOURLY_LOOKBACK = timedelta(days=183)
DEFAULT_15M_LOOKBACK = timedelta(days=60)
INTRADAY_CHUNK_SIZE = timedelta(days=30)
QUOTES_BATCH_SIZE = 100


# ---------------------------------------------------------------------------
# Custom Exceptions
# ---------------------------------------------------------------------------


class DataLoaderError(Exception):
    """Base exception for all data loader errors."""


class ConfigurationError(DataLoaderError):
    """Raised when required environment config or packages are missing."""


class AuthenticationError(DataLoaderError):
    """Raised when Schwab OAuth credentials or refresh tokens fail/expire."""


class NetworkConnectionError(DataLoaderError):
    """Raised when network connectivity or request timeouts prevent API calls."""


class APIResponseError(DataLoaderError):
    """Raised when Schwab API returns an unexpected HTTP status or payload."""


# ---------------------------------------------------------------------------
# Configuration & Client Initialization
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class SchwabConfig:
    """Configuration credentials required to initialize ``schwabdev.Client``."""

    app_key: str
    app_secret: str
    callback_url: str = "https://127.0.0.1"


def normalize_symbols(symbols: Sequence[str]) -> tuple[str, ...]:
    """Uppercase, strip, and deduplicate ticker symbols while preserving order."""
    return tuple(dict.fromkeys(s.strip().upper() for s in symbols if s and s.strip()))


def parse_watchlist(
    raw: str | None,
    *,
    fallback: Sequence[str] = FALLBACK_WATCHLIST,
) -> tuple[str, ...]:
    """Parse a comma- or whitespace-separated watchlist string into ticker symbols."""
    if raw is None:
        return normalize_symbols(fallback)
    parsed = normalize_symbols(raw.replace(",", " ").split())
    return parsed if parsed else normalize_symbols(fallback)


def load_default_watchlist(
    env_path: str | Path | None = None,
    *,
    fallback: Sequence[str] = FALLBACK_WATCHLIST,
) -> tuple[str, ...]:
    """Load ``DEFAULT_WATCHLIST`` from environment / ``.env`` without mutating ``os.environ``."""
    if env_path is not None:
        values = dotenv_values(dotenv_path=env_path)
        return parse_watchlist(values.get("DEFAULT_WATCHLIST"), fallback=fallback)

    raw_env = os.getenv("DEFAULT_WATCHLIST")
    if raw_env is not None:
        return parse_watchlist(raw_env, fallback=fallback)

    resolved_dotenv = find_dotenv(usecwd=True)
    raw_dotenv = (
        dotenv_values(dotenv_path=resolved_dotenv).get("DEFAULT_WATCHLIST")
        if resolved_dotenv
        else None
    )
    return parse_watchlist(raw_dotenv, fallback=fallback)


DEFAULT_WATCHLIST: tuple[str, ...] = load_default_watchlist()


def load_config_from_env(env_path: str | Path | None = None) -> SchwabConfig:
    """Load Charles Schwab API credentials from environment / ``.env`` file.

    Args:
        env_path: Optional path to a ``.env`` file. If omitted, ``python-dotenv``
            searches upward from the current working directory.

    Returns:
        Validated ``SchwabConfig`` instance.

    Raises:
        ConfigurationError: If ``APP_KEY`` or ``APP_SECRET`` is missing or placeholder.
    """
    load_dotenv(dotenv_path=env_path)

    app_key = (os.getenv("APP_KEY") or "").strip()
    app_secret = (os.getenv("APP_SECRET") or "").strip()
    callback_url = (os.getenv("CALLBACK_URL") or "https://127.0.0.1").strip()

    missing: list[str] = []
    if not app_key or app_key == "your_schwab_app_key_here":
        missing.append("APP_KEY")
    if not app_secret or app_secret == "your_schwab_app_secret_here":
        missing.append("APP_SECRET")

    if missing:
        raise ConfigurationError(
            f"Missing or invalid environment variable(s): {', '.join(missing)}. "
            "Copy .env.example to .env and fill in your Schwab Developer Portal keys."
        )

    return SchwabConfig(
        app_key=app_key,
        app_secret=app_secret,
        callback_url=callback_url,
    )


def create_schwab_client(config: SchwabConfig | None = None) -> Any:
    """Initialize and authenticate a ``schwabdev.Client`` instance.

    Args:
        config: Optional ``SchwabConfig``. Loaded from ``.env`` if omitted.

    Returns:
        Authenticated ``schwabdev.Client`` instance.

    Raises:
        ConfigurationError: If ``schwabdev`` is not installed or config is invalid.
        NetworkConnectionError: If token exchange/refresh fails due to network issues.
        AuthenticationError: If Schwab rejects credentials or token refresh fails.
    """
    resolved_config = config or load_config_from_env()

    try:
        import schwabdev
    except ImportError as exc:
        raise ConfigurationError(
            "The 'schwabdev' library is not installed. Run: pip install -r requirements.txt"
        ) from exc

    try:
        return schwabdev.Client(
            app_key=resolved_config.app_key,
            app_secret=resolved_config.app_secret,
            callback_url=resolved_config.callback_url,
        )
    except (requests.ConnectionError, requests.Timeout, OSError) as exc:
        raise NetworkConnectionError(
            f"Unable to connect to Charles Schwab authentication endpoint: {exc}"
        ) from exc
    except Exception as exc:
        raise AuthenticationError(
            "Failed to initialize or authenticate schwabdev.Client. "
            "If your 7-day refresh token expired, delete ~/.schwabdev/tokens.db "
            f"(or your local token DB) and re-authorize. Original error: {exc}"
        ) from exc


# ---------------------------------------------------------------------------
# Local Storage Layer (.parquet / .csv)
# ---------------------------------------------------------------------------


def _empty_ohlcv_df() -> pd.DataFrame:
    """Return an empty DataFrame with canonical UTC DatetimeIndex and OHLCV columns."""
    empty_index = pd.DatetimeIndex([], tz="UTC", name="timestamp")
    df = pd.DataFrame(index=empty_index, columns=list(OHLCV_COLUMNS), dtype="float64")
    return df


def _normalize_ohlcv_df(df: pd.DataFrame) -> pd.DataFrame:
    """Ensure canonical column types, UTC DatetimeIndex, deduplication, and sorting."""
    if df is None or df.empty:
        return _empty_ohlcv_df()

    normalized = df.copy()

    if "timestamp" in normalized.columns and not isinstance(
        normalized.index, pd.DatetimeIndex
    ):
        normalized["timestamp"] = pd.to_datetime(normalized["timestamp"], utc=True)
        normalized = normalized.set_index("timestamp")

    if not isinstance(normalized.index, pd.DatetimeIndex):
        normalized.index = pd.to_datetime(normalized.index, utc=True)
    elif normalized.index.tz is None:
        normalized.index = normalized.index.tz_localize("UTC")
    else:
        normalized.index = normalized.index.tz_convert("UTC")

    normalized.index.name = "timestamp"

    for col in OHLCV_COLUMNS:
        if col not in normalized.columns:
            normalized[col] = pd.NA
        normalized[col] = pd.to_numeric(normalized[col], errors="coerce")

    normalized = normalized[list(OHLCV_COLUMNS)]
    normalized = normalized.dropna(subset=["open", "high", "low", "close"])
    normalized = normalized[~normalized.index.duplicated(keep="last")]
    normalized = normalized.sort_index()
    return normalized


class MarketDataStore:
    """Manages reading, merging, and atomically saving OHLCV data under ``data/``."""

    def __init__(
        self,
        data_dir: str | Path = DEFAULT_DATA_DIR,
        file_format: str = "parquet",
    ) -> None:
        fmt = file_format.strip().lower()
        if fmt not in SUPPORTED_FORMATS:
            raise ValueError(
                f"Unsupported file_format '{file_format}'. Expected one of {SUPPORTED_FORMATS}."
            )
        self.data_dir = Path(data_dir)
        self.file_format = fmt
        self.data_dir.mkdir(parents=True, exist_ok=True)

    def get_file_path(self, symbol: str, timeframe: str) -> Path:
        """Build the canonical cache path ``data/{SYMBOL}_{timeframe}.{ext}``."""
        clean_symbol = symbol.strip().upper()
        clean_tf = timeframe.strip().lower()
        if not clean_symbol:
            raise ValueError("Symbol must be a non-empty string.")
        if clean_tf not in SUPPORTED_TIMEFRAMES:
            raise ValueError(
                f"Unsupported timeframe '{timeframe}'. Expected one of {SUPPORTED_TIMEFRAMES}."
            )
        return self.data_dir / f"{clean_symbol}_{clean_tf}.{self.file_format}"

    def load(self, symbol: str, timeframe: str) -> pd.DataFrame | None:
        """Load cached OHLCV DataFrame for ``(symbol, timeframe)``, or ``None`` if absent."""
        path = self.get_file_path(symbol, timeframe)
        if not path.exists():
            return None

        try:
            if self.file_format == "parquet":
                df = pd.read_parquet(path)
            else:
                df = pd.read_csv(path, index_col="timestamp", parse_dates=["timestamp"])
        except ImportError as exc:
            raise ConfigurationError(
                "Reading .parquet files requires 'pyarrow'. Run: pip install pyarrow"
            ) from exc

        return _normalize_ohlcv_df(df)

    def save(self, symbol: str, timeframe: str, df: pd.DataFrame) -> Path:
        """Atomically persist normalized OHLCV DataFrame to disk."""
        path = self.get_file_path(symbol, timeframe)
        normalized = _normalize_ohlcv_df(df)
        tmp_path = path.with_name(f".{path.name}.tmp.{os.getpid()}")

        try:
            if self.file_format == "parquet":
                normalized.to_parquet(tmp_path, index=True)
            else:
                normalized.to_csv(tmp_path, index=True)
            os.replace(tmp_path, path)
        except ImportError as exc:
            raise ConfigurationError(
                "Writing .parquet files requires 'pyarrow'. Run: pip install pyarrow"
            ) from exc
        finally:
            if tmp_path.exists():
                tmp_path.unlink(missing_ok=True)

        return path

    @staticmethod
    def merge_ohlcv(
        existing_df: pd.DataFrame | None,
        new_df: pd.DataFrame | None,
    ) -> pd.DataFrame:
        """Merge existing and newly downloaded OHLCV data, keeping latest candles."""
        has_existing = existing_df is not None and not existing_df.empty
        has_new = new_df is not None and not new_df.empty

        if not has_existing and not has_new:
            return _empty_ohlcv_df()
        if not has_existing:
            return _normalize_ohlcv_df(new_df)  # type: ignore[arg-type]
        if not has_new:
            return _normalize_ohlcv_df(existing_df)  # type: ignore[arg-type]

        combined = pd.concat(
            [_normalize_ohlcv_df(existing_df), _normalize_ohlcv_df(new_df)]  # type: ignore[arg-type]
        )
        return _normalize_ohlcv_df(combined)


# ---------------------------------------------------------------------------
# Transformation Helpers
# ---------------------------------------------------------------------------


def _ensure_utc(dt: datetime) -> datetime:
    """Normalize naive or aware datetime to UTC (naive datetimes are treated as UTC)."""
    if dt.tzinfo is None:
        return dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


def _candles_to_dataframe(payload: dict[str, Any]) -> pd.DataFrame:
    """Convert Schwab ``price_history`` JSON payload into a UTC OHLCV DataFrame."""
    candles = payload.get("candles")
    if not candles:
        return _empty_ohlcv_df()

    raw_df = pd.DataFrame(candles)
    if "datetime" not in raw_df.columns:
        raise APIResponseError("Schwab price_history payload missing 'datetime' field in candles.")

    raw_df["timestamp"] = pd.to_datetime(raw_df["datetime"], unit="ms", utc=True)
    raw_df = raw_df.set_index("timestamp")
    return _normalize_ohlcv_df(raw_df)


def _filter_rth_bars(df_et: pd.DataFrame) -> pd.DataFrame:
    """Keep only US Regular Trading Hours (09:30 <= bar_open < 16:00 ET)."""
    dt_index = (
        df_et.index
        if isinstance(df_et.index, pd.DatetimeIndex)
        else pd.DatetimeIndex(df_et.index)
    )
    times = dt_index.time
    rth_mask = (times >= datetime.strptime("09:30", "%H:%M").time()) & (
        times < datetime.strptime("16:00", "%H:%M").time()
    )
    return df_et.loc[rth_mask]


def resample_30m_to_1h(
    df_30m: pd.DataFrame,
    extended_hours: bool = False,
) -> pd.DataFrame:
    """Resample 30-minute OHLCV candles into 1-hour bars aligned to US market open.

    US regular trading hours open at 09:30 ET. Using ``origin="start_day"`` with
    ``offset="30min"`` groups ``09:30 + 10:00 -> 09:30``, ``10:30 + 11:00 -> 10:30``,
    etc., matching standard US equity hourly charts.
    """
    if df_30m is None or df_30m.empty:
        return _empty_ohlcv_df()

    df_et = _normalize_ohlcv_df(df_30m).tz_convert(TIMEZONE_ET)

    if not extended_hours:
        df_et = _filter_rth_bars(df_et)

    if df_et.empty:
        return _empty_ohlcv_df()

    resampled = (
        df_et.resample("1h", origin="start_day", offset="30min", label="left", closed="left")
        .agg(
            {
                "open": "first",
                "high": "max",
                "low": "min",
                "close": "last",
                "volume": "sum",
            }
        )
        .dropna(subset=["open", "high", "low", "close"])
    )
    return _normalize_ohlcv_df(resampled)


# ---------------------------------------------------------------------------
# Schwab Data Loader
# ---------------------------------------------------------------------------


class SchwabDataLoader:
    """Coordinates historical OHLCV caching/updating and real-time quotes via Schwab API."""

    def __init__(
        self,
        client: Any,
        store: MarketDataStore | None = None,
        request_delay: float = 0.25,
        max_retries: int = 3,
        retry_backoff: float = 1.0,
    ) -> None:
        self.client = client
        self.store = store or MarketDataStore()
        self.request_delay = max(0.0, request_delay)
        self.max_retries = max(1, max_retries)
        self.retry_backoff = max(0.1, retry_backoff)

    def _execute_request(self, api_call: Callable[..., Any], *args: Any, **kwargs: Any) -> dict[str, Any]:
        """Execute a ``schwabdev`` request with retry, timeout, and auth error handling."""
        last_error: Exception | None = None

        for attempt in range(self.max_retries):
            try:
                response = api_call(*args, **kwargs)
            except (requests.ConnectionError, requests.Timeout, OSError) as exc:
                last_error = exc
                if attempt + 1 < self.max_retries:
                    sleep_sec = self.retry_backoff * (2**attempt)
                    logger.warning(
                        "Network error (%s). Retrying in %.1fs (%d/%d)...",
                        exc,
                        sleep_sec,
                        attempt + 1,
                        self.max_retries,
                    )
                    time.sleep(sleep_sec)
                    continue
                raise NetworkConnectionError(
                    f"Connection to Schwab API failed after {self.max_retries} attempts: {exc}"
                ) from exc

            status_code = getattr(response, "status_code", None)
            if status_code in (401, 403):
                body_preview = getattr(response, "text", "")[:300]
                raise AuthenticationError(
                    f"Schwab API authentication rejected request (HTTP {status_code}). "
                    "Token may be expired or your app may lack 'Market Data Production' access. "
                    f"Details: {body_preview}"
                )

            if status_code in (429, 500, 502, 503, 504):
                body_preview = getattr(response, "text", "")[:300]
                last_error = APIResponseError(
                    f"Transient HTTP {status_code} from Schwab API: {body_preview}"
                )
                if attempt + 1 < self.max_retries:
                    retry_after_raw = getattr(response, "headers", {}).get("Retry-After")
                    try:
                        sleep_sec = (
                            max(0.0, min(float(retry_after_raw), 60.0))
                            if retry_after_raw is not None
                            else self.retry_backoff * (2**attempt)
                        )
                    except (TypeError, ValueError):
                        sleep_sec = self.retry_backoff * (2**attempt)
                    logger.warning(
                        "Transient HTTP %s. Retrying in %.1fs (%d/%d)...",
                        status_code,
                        sleep_sec,
                        attempt + 1,
                        self.max_retries,
                    )
                    time.sleep(sleep_sec)
                    continue
                raise last_error

            if status_code is not None and status_code >= 400:
                body_preview = getattr(response, "text", "")[:300]
                raise APIResponseError(
                    f"Schwab API returned HTTP {status_code}: {body_preview}"
                )

            try:
                payload = response.json()
            except ValueError as exc:
                raise APIResponseError(f"Invalid JSON payload returned by Schwab API: {exc}") from exc

            if not isinstance(payload, dict):
                raise APIResponseError(
                    f"Expected JSON object from Schwab API, got {type(payload).__name__}."
                )
            return payload

        raise NetworkConnectionError(f"Schwab API request failed: {last_error}")

    def _fetch_price_history_window(
        self,
        symbol: str,
        period_type: str,
        frequency_type: str,
        frequency: int,
        start_dt: datetime,
        end_dt: datetime,
        extended_hours: bool,
    ) -> pd.DataFrame:
        """Fetch a single window of candles from ``client.price_history``."""
        start_ms = int(_ensure_utc(start_dt).timestamp() * 1000)
        end_ms = int(_ensure_utc(end_dt).timestamp() * 1000)

        payload = self._execute_request(
            self.client.price_history,
            symbol=symbol,
            periodType=period_type,
            frequencyType=frequency_type,
            frequency=frequency,
            startDate=start_ms,
            endDate=end_ms,
            needExtendedHoursData=extended_hours,
        )
        return _candles_to_dataframe(payload)

    def _fetch_intraday_chunks(
        self,
        symbol: str,
        frequency: int,
        start_dt: datetime,
        end_dt: datetime,
        extended_hours: bool,
    ) -> pd.DataFrame:
        """Fetch intraday minute candles in 30-day chunks and merge them."""
        chunks: list[pd.DataFrame] = []
        cursor = start_dt
        while cursor < end_dt:
            chunk_end = min(cursor + INTRADAY_CHUNK_SIZE, end_dt)
            chunk_df = self._fetch_price_history_window(
                symbol=symbol,
                period_type="day",
                frequency_type="minute",
                frequency=frequency,
                start_dt=cursor,
                end_dt=chunk_end,
                extended_hours=extended_hours,
            )
            if not chunk_df.empty:
                chunks.append(chunk_df)
            cursor = chunk_end
            if cursor < end_dt and self.request_delay > 0:
                time.sleep(self.request_delay)

        if not chunks:
            return _empty_ohlcv_df()
        return _normalize_ohlcv_df(pd.concat(chunks))

    def fetch_historical_ohlcv(
        self,
        symbol: str,
        timeframe: str = "1d",
        start_dt: datetime | None = None,
        end_dt: datetime | None = None,
        extended_hours: bool = False,
    ) -> pd.DataFrame:
        """Download historical OHLCV candles for a symbol and timeframe.

        Args:
            symbol: Ticker symbol (e.g., ``"SPY"``).
            timeframe: ``"1d"`` (5y), ``"1h"`` (6m), or ``"15m"`` (60d).
            start_dt: Optional UTC/aware start datetime.
            end_dt: Optional UTC/aware end datetime (defaults to now UTC).
            extended_hours: Include pre-market and after-hours data (intraday only).

        Returns:
            Normalized UTC-indexed OHLCV DataFrame.
        """
        clean_symbol = symbol.strip().upper()
        clean_tf = timeframe.strip().lower()
        if clean_tf not in SUPPORTED_TIMEFRAMES:
            raise ValueError(
                f"Unsupported timeframe '{timeframe}'. Expected one of {SUPPORTED_TIMEFRAMES}."
            )

        resolved_end = _ensure_utc(end_dt) if end_dt else datetime.now(timezone.utc)
        lookback_map = {
            "1d": DEFAULT_DAILY_LOOKBACK,
            "1h": DEFAULT_HOURLY_LOOKBACK,
            "15m": DEFAULT_15M_LOOKBACK,
        }
        resolved_start = (
            _ensure_utc(start_dt)
            if start_dt
            else resolved_end - lookback_map[clean_tf]
        )

        if resolved_start >= resolved_end:
            return _empty_ohlcv_df()

        if clean_tf == "1d":
            return self._fetch_price_history_window(
                symbol=clean_symbol,
                period_type="year",
                frequency_type="daily",
                frequency=1,
                start_dt=resolved_start,
                end_dt=resolved_end,
                extended_hours=False,
            )

        if clean_tf == "15m":
            merged_15m = self._fetch_intraday_chunks(
                symbol=clean_symbol,
                frequency=15,
                start_dt=resolved_start,
                end_dt=resolved_end,
                extended_hours=extended_hours,
            )
            if merged_15m.empty or extended_hours:
                return merged_15m
            return _normalize_ohlcv_df(_filter_rth_bars(merged_15m.tz_convert(TIMEZONE_ET)))

        # Intraday 1h: chunk into 30-day windows of 30m candles, then resample to 1h.
        merged_30m = self._fetch_intraday_chunks(
            symbol=clean_symbol,
            frequency=30,
            start_dt=resolved_start,
            end_dt=resolved_end,
            extended_hours=extended_hours,
        )
        return resample_30m_to_1h(merged_30m, extended_hours=extended_hours)

    def update_symbol_history(
        self,
        symbol: str,
        timeframe: str = "1d",
        extended_hours: bool = False,
        force_full: bool = False,
    ) -> pd.DataFrame:
        """Load cached data for ``(symbol, timeframe)`` and fetch only missing/latest bars."""
        clean_symbol = symbol.strip().upper()
        clean_tf = timeframe.strip().lower()
        now_utc = datetime.now(timezone.utc)

        existing_df = None if force_full else self.store.load(clean_symbol, clean_tf)

        if existing_df is not None and not existing_df.empty:
            last_ts = existing_df.index.max().to_pydatetime()
            # Re-fetch a small overlap to refresh any previously open/incomplete bar.
            overlap_map = {
                "1d": timedelta(days=2),
                "1h": timedelta(hours=3),
                "15m": timedelta(hours=1),
            }
            overlap = overlap_map[clean_tf]
            fetch_start = last_ts - overlap

            if fetch_start >= now_utc:
                logger.info("%s [%s] cache is already up to date.", clean_symbol, clean_tf)
                return existing_df

            logger.info(
                "Incremental update %s [%s]: fetching from %s to %s",
                clean_symbol,
                clean_tf,
                fetch_start.isoformat(),
                now_utc.isoformat(),
            )
            new_df = self.fetch_historical_ohlcv(
                symbol=clean_symbol,
                timeframe=clean_tf,
                start_dt=fetch_start,
                end_dt=now_utc,
                extended_hours=extended_hours,
            )
            # For 1h resampling, the leftmost bar in new_df may only contain the
            # second 30m half if fetch_start fell mid-hour; drop it when redundant.
            if clean_tf == "1h" and len(new_df) > 1:
                earliest_new_ts = new_df.index.min()
                if earliest_new_ts in existing_df.index:
                    new_df = new_df.iloc[1:]

            merged_df = self.store.merge_ohlcv(existing_df, new_df)
        else:
            logger.info(
                "Full download %s [%s] (no existing cache found).",
                clean_symbol,
                clean_tf,
            )
            merged_df = self.fetch_historical_ohlcv(
                symbol=clean_symbol,
                timeframe=clean_tf,
                end_dt=now_utc,
                extended_hours=extended_hours,
            )

        saved_path = self.store.save(clean_symbol, clean_tf, merged_df)
        logger.info(
            "Saved %d rows for %s [%s] -> %s",
            len(merged_df),
            clean_symbol,
            clean_tf,
            saved_path,
        )
        return merged_df

    def update_watchlist_history(
        self,
        symbols: Sequence[str] | None = None,
        timeframes: Sequence[str] = SUPPORTED_TIMEFRAMES,
        extended_hours: bool = False,
        force_full: bool = False,
    ) -> dict[str, dict[str, pd.DataFrame]]:
        """Update historical data for every symbol and timeframe in the watchlist.

        Isolates per-symbol errors so one bad ticker does not abort the whole scan,
        while re-raising ``AuthenticationError`` immediately so expired tokens are noticed.
        """
        results: dict[str, dict[str, pd.DataFrame]] = {}
        resolved_symbols = load_default_watchlist() if symbols is None else symbols
        unique_symbols = list(normalize_symbols(resolved_symbols))

        for symbol in unique_symbols:
            results[symbol] = {}
            for tf in timeframes:
                try:
                    results[symbol][tf] = self.update_symbol_history(
                        symbol=symbol,
                        timeframe=tf,
                        extended_hours=extended_hours,
                        force_full=force_full,
                    )
                except AuthenticationError:
                    raise
                except DataLoaderError as exc:
                    logger.error("Failed updating %s [%s]: %s", symbol, tf, exc)
                if self.request_delay > 0:
                    time.sleep(self.request_delay)

        return results

    def get_realtime_quotes(self, symbols: Sequence[str] | None = None) -> pd.DataFrame:
        """Fetch latest real-time quote snapshots for a list of symbols in batch.

        Returns:
            DataFrame indexed by ``symbol`` with columns:
            ``last_price``, ``bid_price``, ``ask_price``, ``mark``, ``open_price``,
            ``high_price``, ``low_price``, ``close_price``, ``net_change``,
            ``net_percent_change``, ``total_volume``, ``quote_time``, ``security_status``.
        """
        resolved_symbols = load_default_watchlist() if symbols is None else symbols
        unique_symbols = list(normalize_symbols(resolved_symbols))
        quote_columns = [
            "symbol",
            "last_price",
            "bid_price",
            "ask_price",
            "mark",
            "open_price",
            "high_price",
            "low_price",
            "close_price",
            "net_change",
            "net_percent_change",
            "total_volume",
            "quote_time",
            "security_status",
        ]
        if not unique_symbols:
            return pd.DataFrame(columns=quote_columns).set_index("symbol")

        rows: list[dict[str, Any]] = []
        for idx in range(0, len(unique_symbols), QUOTES_BATCH_SIZE):
            batch = unique_symbols[idx : idx + QUOTES_BATCH_SIZE]
            payload = self._execute_request(self.client.quotes, batch)

            errors_info = payload.get("errors")
            if errors_info:
                logger.warning("Schwab quotes API reported symbol errors: %s", errors_info)

            for symbol in batch:
                entry = payload.get(symbol)
                if not isinstance(entry, dict):
                    logger.warning("No quote data returned for symbol '%s'.", symbol)
                    continue

                quote = entry.get("quote") or {}
                regular = entry.get("regular") or {}

                raw_ts = quote.get("quoteTime") or quote.get("tradeTime") or regular.get(
                    "regularMarketTradeTime"
                )
                quote_time = (
                    pd.to_datetime(raw_ts, unit="ms", utc=True)
                    if raw_ts is not None
                    else pd.NaT
                )

                rows.append(
                    {
                        "symbol": symbol,
                        "last_price": quote.get("lastPrice")
                        if quote.get("lastPrice") is not None
                        else regular.get("regularMarketLastPrice"),
                        "bid_price": quote.get("bidPrice"),
                        "ask_price": quote.get("askPrice"),
                        "mark": quote.get("mark"),
                        "open_price": quote.get("openPrice"),
                        "high_price": quote.get("highPrice"),
                        "low_price": quote.get("lowPrice"),
                        "close_price": quote.get("closePrice"),
                        "net_change": quote.get("netChange"),
                        "net_percent_change": quote.get("netPercentChange"),
                        "total_volume": quote.get("totalVolume"),
                        "quote_time": quote_time,
                        "security_status": quote.get("securityStatus"),
                    }
                )

        if not rows:
            return pd.DataFrame(columns=quote_columns).set_index("symbol")

        df = pd.DataFrame(rows).set_index("symbol")
        numeric_cols = [
            "last_price",
            "bid_price",
            "ask_price",
            "mark",
            "open_price",
            "high_price",
            "low_price",
            "close_price",
            "net_change",
            "net_percent_change",
            "total_volume",
        ]
        for col in numeric_cols:
            df[col] = pd.to_numeric(df[col], errors="coerce")
        return df

    def get_equity_market_hours(self, target_date: date) -> bool | None:
        """Query Schwab ``market_hours`` endpoint to check if US equities trade on ``target_date``."""
        market_hours_fn = getattr(self.client, "market_hours", None)
        if not callable(market_hours_fn):
            return None

        try:
            payload = self._execute_request(
                market_hours_fn,
                symbols=["equity"],
                date=target_date.isoformat(),
            )
        except AuthenticationError:
            raise
        except Exception as exc:
            logger.debug("market_hours check unavailable: %s", exc)
            return None

        equity_block = payload.get("equity")
        if not isinstance(equity_block, dict):
            return None

        for entry in equity_block.values():
            if isinstance(entry, dict) and "isOpen" in entry:
                return bool(entry["isOpen"])
        return None


# ---------------------------------------------------------------------------
# Example CLI Entrypoint
# ---------------------------------------------------------------------------


def main() -> None:
    """Example workflow: authenticate, update historical cache, and fetch live quotes."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s - %(message)s",
    )

    try:
        client = create_schwab_client()
        store = MarketDataStore(data_dir=DEFAULT_DATA_DIR, file_format="parquet")
        loader = SchwabDataLoader(client=client, store=store)

        watchlist = load_default_watchlist()
        logger.info("Updating historical OHLCV for watchlist: %s", watchlist)
        history = loader.update_watchlist_history(
            symbols=watchlist,
            timeframes=("1d", "1h"),
        )
        for sym, frames in history.items():
            summary = ", ".join(f"{tf}: {len(df)} bars" for tf, df in frames.items())
            print(f"{sym} -> {summary}")

        logger.info("Fetching latest real-time quotes...")
        quotes_df = loader.get_realtime_quotes(watchlist)
        print("\nReal-time Quotes:")
        print(
            quotes_df[
                ["last_price", "bid_price", "ask_price", "net_percent_change", "total_volume"]
            ]
        )
    except DataLoaderError as exc:
        logger.error("Data loader aborted: %s", exc)
        raise SystemExit(1) from exc


if __name__ == "__main__":
    main()
