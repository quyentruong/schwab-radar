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
from datetime import date, datetime, time as dt_time, timedelta, timezone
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

SUPPORTED_PROVIDERS: tuple[str, ...] = ("schwab", "alpaca")
ALPACA_DATA_BASE_URL = "https://data.alpaca.markets"
ALPACA_PAPER_TRADING_BASE_URL = "https://paper-api.alpaca.markets"
SUPPORTED_ALPACA_FEEDS: tuple[str, ...] = ("iex", "sip", "otc")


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
    tokens_db: str = "~/.schwabdev/tokens.db"
    token_encryption: str | None = None
    non_interactive: bool = False


@dataclass(frozen=True)
class AlpacaConfig:
    """Configuration credentials for Alpaca Market Data and Paper Trading APIs."""

    api_key: str
    api_secret: str
    data_base_url: str = ALPACA_DATA_BASE_URL
    trading_base_url: str = ALPACA_PAPER_TRADING_BASE_URL
    feed: str = "iex"


@dataclass(frozen=True)
class MarketSession:
    """US equity trading session metadata for a specific Eastern Time calendar date."""

    is_open: bool
    open_et: datetime | None = None
    close_et: datetime | None = None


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


def _parse_env_bool(raw: str | None, default: bool = False) -> bool:
    if raw is None or not raw.strip():
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


def resolve_data_provider(
    provider: str | None = None,
    env_path: str | Path | None = None,
) -> str:
    """Resolve the active market data provider (``alpaca`` or ``schwab``)."""
    if provider is not None and provider.strip():
        clean = provider.strip().lower()
        if clean not in SUPPORTED_PROVIDERS:
            raise ConfigurationError(
                f"Unsupported data provider '{provider}'. Expected one of {SUPPORTED_PROVIDERS}."
            )
        return clean

    if env_path is not None:
        raw_env = dotenv_values(dotenv_path=env_path).get("DATA_PROVIDER")
    else:
        raw_env = os.getenv("DATA_PROVIDER")
        if raw_env is None:
            resolved_dotenv = find_dotenv(usecwd=True)
            if resolved_dotenv:
                raw_env = dotenv_values(dotenv_path=resolved_dotenv).get("DATA_PROVIDER")

    if raw_env and raw_env.strip():
        clean = raw_env.strip().lower()
        if clean not in SUPPORTED_PROVIDERS:
            raise ConfigurationError(
                f"Unsupported DATA_PROVIDER '{raw_env}'. Expected one of {SUPPORTED_PROVIDERS}."
            )
        return clean

    # Default to Alpaca if ALPACA_API_KEY is configured and APP_KEY is unset; otherwise Schwab.
    alpaca_key = (os.getenv("ALPACA_API_KEY") or "").strip()
    app_key = (os.getenv("APP_KEY") or "").strip()
    if alpaca_key and alpaca_key != "your_alpaca_api_key_here" and (
        not app_key or app_key == "your_schwab_app_key_here"
    ):
        return "alpaca"
    return "schwab"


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
    tokens_db = (os.getenv("SCHWAB_TOKENS_DB") or "~/.schwabdev/tokens.db").strip()
    token_encryption = (os.getenv("SCHWAB_TOKEN_ENCRYPTION") or "").strip() or None
    non_interactive = _parse_env_bool(os.getenv("SCHWAB_NON_INTERACTIVE"), default=False)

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
        tokens_db=tokens_db,
        token_encryption=token_encryption,
        non_interactive=non_interactive,
    )


def load_alpaca_config_from_env(env_path: str | Path | None = None) -> AlpacaConfig:
    """Load Alpaca Market Data / Paper Trading credentials from environment or ``.env``."""
    load_dotenv(dotenv_path=env_path)

    api_key = (os.getenv("ALPACA_API_KEY") or "").strip()
    api_secret = (os.getenv("ALPACA_API_SECRET") or "").strip()
    data_base_url = (os.getenv("ALPACA_DATA_URL") or ALPACA_DATA_BASE_URL).strip().rstrip("/")
    trading_base_url = (
        (os.getenv("ALPACA_PAPER_URL") or ALPACA_PAPER_TRADING_BASE_URL).strip().rstrip("/")
    )
    feed = (os.getenv("ALPACA_DATA_FEED") or "iex").strip().lower()

    missing: list[str] = []
    if not api_key or api_key == "your_alpaca_api_key_here":
        missing.append("ALPACA_API_KEY")
    if not api_secret or api_secret == "your_alpaca_api_secret_here":
        missing.append("ALPACA_API_SECRET")
    if missing:
        raise ConfigurationError(
            f"Missing or invalid environment variable(s): {', '.join(missing)}. "
            "Set your Alpaca Paper API Key & Secret in .env."
        )

    if feed not in SUPPORTED_ALPACA_FEEDS:
        raise ConfigurationError(
            f"Unsupported ALPACA_DATA_FEED '{feed}'. Expected one of {SUPPORTED_ALPACA_FEEDS}."
        )
    if trading_base_url != ALPACA_PAPER_TRADING_BASE_URL:
        raise ConfigurationError(
            "Safety guard: ALPACA_PAPER_URL must point to 'https://paper-api.alpaca.markets'. "
            "Live trading URLs are blocked."
        )

    return AlpacaConfig(
        api_key=api_key,
        api_secret=api_secret,
        data_base_url=data_base_url,
        trading_base_url=trading_base_url,
        feed=feed,
    )


def _raise_noninteractive_auth_error(_auth_url: str | None = None) -> str:
    """Abort OAuth interactive prompt immediately in headless/systemd deployments."""
    raise AuthenticationError(
        "Schwab interactive OAuth login required in non-interactive mode. "
        "Re-authenticate interactively locally and sync tokens.db before restarting."
    )


def get_refresh_token_remaining(client: Any) -> timedelta | None:
    """Return remaining TTL for Schwab's 7-day refresh token, or ``None`` if unavailable."""
    tokens_obj = getattr(client, "tokens", None)
    if tokens_obj is None:
        return None
    issued = getattr(tokens_obj, "_refresh_token_issued", None)
    timeout_sec = getattr(tokens_obj, "_refresh_token_timeout", None)
    if not isinstance(issued, datetime) or not isinstance(timeout_sec, (int, float)):
        return None
    if timeout_sec <= 0:
        return None

    issued_utc = issued.replace(tzinfo=timezone.utc) if issued.tzinfo is None else issued.astimezone(timezone.utc)
    if issued_utc.year <= 1900:
        return None
    expires_at = issued_utc + timedelta(seconds=float(timeout_sec))
    return expires_at - datetime.now(timezone.utc)


def create_schwab_client(
    config: SchwabConfig | None = None,
    *,
    non_interactive: bool | None = None,
) -> Any:
    """Initialize and authenticate a ``schwabdev.Client`` instance.

    Args:
        config: Optional ``SchwabConfig``. Loaded from ``.env`` if omitted.
        non_interactive: Override headless OAuth fail-fast behavior.

    Returns:
        Authenticated ``schwabdev.Client`` instance.

    Raises:
        ConfigurationError: If ``schwabdev`` is not installed or config is invalid.
        NetworkConnectionError: If token exchange/refresh fails due to network issues.
        AuthenticationError: If Schwab rejects credentials or token refresh fails.
    """
    resolved_config = config or load_config_from_env()
    headless = resolved_config.non_interactive if non_interactive is None else non_interactive

    try:
        import schwabdev
    except ImportError as exc:
        raise ConfigurationError(
            "The 'schwabdev' library is not installed. Run: pip install -r requirements.txt"
        ) from exc

    client_kwargs: dict[str, Any] = {
        "app_key": resolved_config.app_key,
        "app_secret": resolved_config.app_secret,
        "callback_url": resolved_config.callback_url,
    }
    if resolved_config.tokens_db and resolved_config.tokens_db != "~/.schwabdev/tokens.db":
        client_kwargs["tokens_db"] = resolved_config.tokens_db
    if resolved_config.token_encryption:
        client_kwargs["encryption"] = resolved_config.token_encryption
    if headless:
        client_kwargs["open_browser_for_auth"] = False
        client_kwargs["call_on_auth"] = _raise_noninteractive_auth_error

    try:
        return schwabdev.Client(**client_kwargs)
    except AuthenticationError:
        raise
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
        """Load cached OHLCV DataFrame for ``(symbol, timeframe)``, or ``None`` if absent.

        If the local cache file is corrupted, renames it to ``*.corrupt.<ts>`` and
        returns ``None`` so the next update re-downloads clean history automatically.
        """
        path = self.get_file_path(symbol, timeframe)
        if not path.exists():
            return None

        try:
            if self.file_format == "parquet":
                df = pd.read_parquet(path)
            else:
                df = pd.read_csv(path, index_col="timestamp", parse_dates=["timestamp"])
            return _normalize_ohlcv_df(df)
        except ImportError as exc:
            raise ConfigurationError(
                "Reading .parquet files requires 'pyarrow'. Run: pip install pyarrow"
            ) from exc
        except Exception as exc:
            corrupt_path = path.with_name(f"{path.name}.corrupt.{int(time.time())}")
            logger.warning(
                "Corrupted cache file '%s' (%s). Moving to '%s' and forcing fresh download.",
                path,
                exc,
                corrupt_path,
            )
            try:
                os.replace(path, corrupt_path)
            except OSError as rename_exc:
                logger.warning("Failed quarantining corrupted cache '%s': %s", path, rename_exc)
            return None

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
# Shared Market Data Loader Base & HTTP Retry Helpers
# ---------------------------------------------------------------------------

QUOTE_COLUMNS: tuple[str, ...] = (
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
)
QUOTE_NUMERIC_COLUMNS: tuple[str, ...] = (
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
)


def _empty_quotes_df() -> pd.DataFrame:
    return pd.DataFrame(columns=list(QUOTE_COLUMNS)).set_index("symbol")


def _finalize_quotes_df(rows: list[dict[str, Any]]) -> pd.DataFrame:
    if not rows:
        return _empty_quotes_df()
    df = pd.DataFrame(rows, columns=list(QUOTE_COLUMNS)).set_index("symbol")
    for col in QUOTE_NUMERIC_COLUMNS:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    return df


def _parse_et_session_time(target_date: date, hhmm: str | None) -> datetime | None:
    if not hhmm or not isinstance(hhmm, str):
        return None
    parts = hhmm.strip().split(":")
    if len(parts) < 2:
        return None
    try:
        hour = int(parts[0])
        minute = int(parts[1])
        return datetime.combine(target_date, dt_time(hour, minute), tzinfo=TIMEZONE_ET)
    except ValueError:
        return None


def _parse_iso_et_datetime(raw_iso: str | None) -> datetime | None:
    if not raw_iso or not isinstance(raw_iso, str):
        return None
    try:
        parsed = datetime.fromisoformat(raw_iso.strip())
    except ValueError:
        return None
    if parsed.tzinfo is None:
        return parsed.replace(tzinfo=TIMEZONE_ET)
    return parsed.astimezone(TIMEZONE_ET)


class _BaseMarketDataLoader:
    """Shared HTTP retry, incremental cache update, and quote formatting helpers."""

    provider_name: str = "base"
    _drop_leading_partial_1h_on_incremental: bool = False

    def __init__(
        self,
        *,
        store: MarketDataStore | None = None,
        request_delay: float = 0.25,
        max_retries: int = 3,
        retry_backoff: float = 1.0,
    ) -> None:
        self.store = store or MarketDataStore()
        self.request_delay = max(0.0, request_delay)
        self.max_retries = max(1, max_retries)
        self.retry_backoff = max(0.1, retry_backoff)

    def _execute_http_json(
        self,
        api_call: Callable[..., Any],
        *args: Any,
        provider_label: str,
        auth_hint: str,
        allow_list_payload: bool = False,
        **kwargs: Any,
    ) -> Any:
        """Execute an HTTP call returning ``requests.Response`` with retry & error mapping."""
        last_error: Exception | None = None

        for attempt in range(self.max_retries):
            try:
                response = api_call(*args, **kwargs)
            except (requests.ConnectionError, requests.Timeout, OSError) as exc:
                last_error = exc
                if attempt + 1 < self.max_retries:
                    sleep_sec = self.retry_backoff * (2**attempt)
                    logger.warning(
                        "%s network error (%s). Retrying in %.1fs (%d/%d)...",
                        provider_label,
                        exc,
                        sleep_sec,
                        attempt + 1,
                        self.max_retries,
                    )
                    time.sleep(sleep_sec)
                    continue
                raise NetworkConnectionError(
                    f"Connection to {provider_label} API failed after {self.max_retries} attempts: {exc}"
                ) from exc

            status_code = getattr(response, "status_code", None)
            if status_code in (401, 403):
                body_preview = getattr(response, "text", "")[:300]
                raise AuthenticationError(
                    f"{provider_label} API authentication rejected request (HTTP {status_code}). "
                    f"{auth_hint} Details: {body_preview}"
                )

            if status_code in (429, 500, 502, 503, 504):
                body_preview = getattr(response, "text", "")[:300]
                last_error = APIResponseError(
                    f"Transient HTTP {status_code} from {provider_label} API: {body_preview}"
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
                        "%s transient HTTP %s. Retrying in %.1fs (%d/%d)...",
                        provider_label,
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
                    f"{provider_label} API returned HTTP {status_code}: {body_preview}"
                )

            try:
                payload = response.json()
            except ValueError as exc:
                raise APIResponseError(
                    f"Invalid JSON payload returned by {provider_label} API: {exc}"
                ) from exc

            expected_types = (dict, list) if allow_list_payload else (dict,)
            if not isinstance(payload, expected_types):
                raise APIResponseError(
                    f"Expected JSON object from {provider_label} API, got {type(payload).__name__}."
                )
            return payload

        raise NetworkConnectionError(f"{provider_label} API request failed: {last_error}")

    def fetch_historical_ohlcv(
        self,
        symbol: str,
        timeframe: str = "1d",
        start_dt: datetime | None = None,
        end_dt: datetime | None = None,
        extended_hours: bool = False,
    ) -> pd.DataFrame:
        raise NotImplementedError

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
            # For 30m->1h resampling, the leftmost bar in new_df may only contain the
            # second 30m half if fetch_start fell mid-hour; drop it when redundant.
            if self._drop_leading_partial_1h_on_incremental and clean_tf == "1h" and len(new_df) > 1:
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
        while re-raising ``AuthenticationError`` immediately so invalid/expired keys are noticed.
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


# ---------------------------------------------------------------------------
# Schwab Data Loader
# ---------------------------------------------------------------------------


class SchwabDataLoader(_BaseMarketDataLoader):
    """Coordinates historical OHLCV caching/updating and real-time quotes via Schwab API."""

    provider_name = "schwab"
    _drop_leading_partial_1h_on_incremental = True

    def __init__(
        self,
        client: Any,
        store: MarketDataStore | None = None,
        request_delay: float = 0.25,
        max_retries: int = 3,
        retry_backoff: float = 1.0,
    ) -> None:
        super().__init__(
            store=store,
            request_delay=request_delay,
            max_retries=max_retries,
            retry_backoff=retry_backoff,
        )
        self.client = client

    def _execute_request(self, api_call: Callable[..., Any], *args: Any, **kwargs: Any) -> dict[str, Any]:
        """Execute a ``schwabdev`` request with retry, timeout, and auth error handling."""
        return self._execute_http_json(
            api_call,
            *args,
            provider_label="Schwab",
            auth_hint="Token may be expired or your app may lack 'Market Data Production' access.",
            **kwargs,
        )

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
        if not unique_symbols:
            return _empty_quotes_df()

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

        return _finalize_quotes_df(rows)

    def get_equity_market_session(self, target_date: date) -> MarketSession | None:
        """Query Schwab ``market_hours`` endpoint for US equity open/close times on ``target_date``."""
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
                is_open = bool(entry["isOpen"])
                open_et: datetime | None = None
                close_et: datetime | None = None
                session_hours = entry.get("sessionHours") or {}
                regular_list = session_hours.get("regularMarket") if isinstance(session_hours, dict) else None
                if isinstance(regular_list, list) and regular_list:
                    first = regular_list[0]
                    if isinstance(first, dict):
                        open_et = _parse_iso_et_datetime(first.get("start"))
                        close_et = _parse_iso_et_datetime(first.get("end"))
                return MarketSession(is_open=is_open, open_et=open_et, close_et=close_et)
        return None

    def get_equity_market_hours(self, target_date: date) -> bool | None:
        """Query Schwab ``market_hours`` endpoint to check if US equities trade on ``target_date``."""
        session = self.get_equity_market_session(target_date)
        return session.is_open if session is not None else None


# ---------------------------------------------------------------------------
# Alpaca Market Data Loader (Static API Key, Zero OAuth Expiry)
# ---------------------------------------------------------------------------


def _alpaca_bars_to_dataframe(bars: list[dict[str, Any]]) -> pd.DataFrame:
    """Convert Alpaca v2 stock bar dicts into a normalized UTC OHLCV DataFrame."""
    if not bars:
        return _empty_ohlcv_df()
    rows = []
    for item in bars:
        if not isinstance(item, dict) or "t" not in item:
            continue
        rows.append(
            {
                "timestamp": item["t"],
                "open": item.get("o"),
                "high": item.get("h"),
                "low": item.get("l"),
                "close": item.get("c"),
                "volume": item.get("v"),
            }
        )
    if not rows:
        return _empty_ohlcv_df()
    raw_df = pd.DataFrame(rows)
    raw_df["timestamp"] = pd.to_datetime(raw_df["timestamp"], utc=True)
    raw_df = raw_df.set_index("timestamp")
    return _normalize_ohlcv_df(raw_df)


class AlpacaDataLoader(_BaseMarketDataLoader):
    """Market data loader using Alpaca Data API v2 + Paper Calendar (static API keys)."""

    provider_name = "alpaca"
    _drop_leading_partial_1h_on_incremental = True

    def __init__(
        self,
        config: AlpacaConfig,
        store: MarketDataStore | None = None,
        session: requests.Session | None = None,
        request_delay: float = 0.05,
        max_retries: int = 3,
        retry_backoff: float = 1.0,
        timeout: float = 15.0,
    ) -> None:
        super().__init__(
            store=store,
            request_delay=request_delay,
            max_retries=max_retries,
            retry_backoff=retry_backoff,
        )
        self.config = config
        self.timeout = timeout
        self._owns_session = session is None
        self._session = session or requests.Session()

    def close(self) -> None:
        """Close the owned HTTP session."""
        if self._owns_session:
            close_fn = getattr(self._session, "close", None)
            if callable(close_fn):
                close_fn()

    def _headers(self) -> dict[str, str]:
        return {
            "APCA-API-KEY-ID": self.config.api_key,
            "APCA-API-SECRET-KEY": self.config.api_secret,
            "Accept": "application/json",
        }

    def _get_json(
        self,
        url: str,
        *,
        params: dict[str, Any] | None = None,
        allow_list_payload: bool = False,
    ) -> Any:
        return self._execute_http_json(
            self._session.get,
            url,
            params=params,
            headers=self._headers(),
            timeout=self.timeout,
            provider_label="Alpaca",
            auth_hint="Verify ALPACA_API_KEY and ALPACA_API_SECRET in .env.",
            allow_list_payload=allow_list_payload,
        )

    def _fetch_alpaca_bars_paginated(
        self,
        *,
        symbol: str,
        alpaca_timeframe: str,
        start_dt: datetime,
        end_dt: datetime,
    ) -> pd.DataFrame:
        url = f"{self.config.data_base_url}/v2/stocks/bars"
        all_bars: list[dict[str, Any]] = []
        page_token: str | None = None

        while True:
            params: dict[str, Any] = {
                "symbols": symbol,
                "timeframe": alpaca_timeframe,
                "start": _ensure_utc(start_dt).strftime("%Y-%m-%dT%H:%M:%SZ"),
                "end": _ensure_utc(end_dt).strftime("%Y-%m-%dT%H:%M:%SZ"),
                "limit": 10000,
                "adjustment": "split",
                "feed": self.config.feed,
                "sort": "asc",
            }
            if page_token:
                params["page_token"] = page_token

            payload = self._get_json(url, params=params)
            bars_block = payload.get("bars")
            if isinstance(bars_block, dict):
                sym_bars = bars_block.get(symbol) or []
            elif isinstance(bars_block, list):
                sym_bars = bars_block
            else:
                sym_bars = []

            if isinstance(sym_bars, list):
                all_bars.extend(sym_bars)

            page_token = payload.get("next_page_token")
            if not page_token:
                break
            if self.request_delay > 0:
                time.sleep(self.request_delay)

        return _alpaca_bars_to_dataframe(all_bars)

    def fetch_historical_ohlcv(
        self,
        symbol: str,
        timeframe: str = "1d",
        start_dt: datetime | None = None,
        end_dt: datetime | None = None,
        extended_hours: bool = False,
    ) -> pd.DataFrame:
        """Download historical OHLCV candles from Alpaca Data API v2.

        Note: For ``1h``, fetches ``30Min`` bars and resamples via ``resample_30m_to_1h()``
        so RTH candle boundaries (09:30, 10:30, ..., 15:30 ET) stay 100% aligned with
        Schwab history and ``signal_scanner.py`` schedules.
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
            return self._fetch_alpaca_bars_paginated(
                symbol=clean_symbol,
                alpaca_timeframe="1Day",
                start_dt=resolved_start,
                end_dt=resolved_end,
            )

        if clean_tf == "15m":
            df_15m = self._fetch_alpaca_bars_paginated(
                symbol=clean_symbol,
                alpaca_timeframe="15Min",
                start_dt=resolved_start,
                end_dt=resolved_end,
            )
            if df_15m.empty or extended_hours:
                return df_15m
            return _normalize_ohlcv_df(_filter_rth_bars(df_15m.tz_convert(TIMEZONE_ET)))

        df_30m = self._fetch_alpaca_bars_paginated(
            symbol=clean_symbol,
            alpaca_timeframe="30Min",
            start_dt=resolved_start,
            end_dt=resolved_end,
        )
        return resample_30m_to_1h(df_30m, extended_hours=extended_hours)

    def get_realtime_quotes(self, symbols: Sequence[str] | None = None) -> pd.DataFrame:
        """Fetch latest snapshots from Alpaca Data API v2 for a list of symbols in batch."""
        resolved_symbols = load_default_watchlist() if symbols is None else symbols
        unique_symbols = list(normalize_symbols(resolved_symbols))
        if not unique_symbols:
            return _empty_quotes_df()

        url = f"{self.config.data_base_url}/v2/stocks/snapshots"
        rows: list[dict[str, Any]] = []
        for idx in range(0, len(unique_symbols), QUOTES_BATCH_SIZE):
            batch = unique_symbols[idx : idx + QUOTES_BATCH_SIZE]
            payload = self._get_json(
                url,
                params={"symbols": ",".join(batch), "feed": self.config.feed},
            )
            for symbol in batch:
                snap = payload.get(symbol)
                if not isinstance(snap, dict):
                    logger.warning("No Alpaca snapshot returned for symbol '%s'.", symbol)
                    continue

                trade = snap.get("latestTrade") or {}
                quote = snap.get("latestQuote") or {}
                daily = snap.get("dailyBar") or {}
                prev_daily = snap.get("prevDailyBar") or {}

                last_price = trade.get("p")
                if last_price is None:
                    last_price = daily.get("c")
                prev_close = prev_daily.get("c")

                net_change = None
                net_pct = None
                try:
                    if last_price is not None and prev_close is not None and float(prev_close) > 0:
                        lp = float(last_price)
                        pc = float(prev_close)
                        net_change = lp - pc
                        net_pct = (lp / pc - 1.0) * 100.0
                except (TypeError, ValueError):
                    pass

                raw_ts = trade.get("t") or quote.get("t") or daily.get("t")
                quote_time = (
                    pd.to_datetime(raw_ts, utc=True) if raw_ts is not None else pd.NaT
                )

                rows.append(
                    {
                        "symbol": symbol,
                        "last_price": last_price,
                        "bid_price": quote.get("bp"),
                        "ask_price": quote.get("ap"),
                        "mark": last_price,
                        "open_price": daily.get("o"),
                        "high_price": daily.get("h"),
                        "low_price": daily.get("l"),
                        "close_price": prev_close,
                        "net_change": net_change,
                        "net_percent_change": net_pct,
                        "total_volume": daily.get("v"),
                        "quote_time": quote_time,
                        "security_status": "Normal",
                    }
                )

        return _finalize_quotes_df(rows)

    def get_equity_market_session(self, target_date: date) -> MarketSession | None:
        """Query Alpaca Paper ``/v2/calendar`` endpoint for US equity holidays & early closes."""
        url = f"{self.config.trading_base_url}/v2/calendar"
        iso_date = target_date.isoformat()
        try:
            payload = self._get_json(
                url,
                params={"start": iso_date, "end": iso_date},
                allow_list_payload=True,
            )
        except AuthenticationError:
            raise
        except Exception as exc:
            logger.debug("Alpaca calendar check unavailable: %s", exc)
            return None

        if not isinstance(payload, list):
            return None

        for entry in payload:
            if isinstance(entry, dict) and entry.get("date") == iso_date:
                open_et = _parse_et_session_time(target_date, entry.get("open"))
                close_et = _parse_et_session_time(target_date, entry.get("close"))
                return MarketSession(is_open=True, open_et=open_et, close_et=close_et)
        return MarketSession(is_open=False, open_et=None, close_et=None)

    def get_equity_market_hours(self, target_date: date) -> bool | None:
        """Return True if US equities trade on ``target_date`` according to Alpaca calendar."""
        session = self.get_equity_market_session(target_date)
        return session.is_open if session is not None else None


# ---------------------------------------------------------------------------
# Provider Factory & CLI Entrypoint
# ---------------------------------------------------------------------------


def create_data_loader(
    provider: str | None = None,
    *,
    store: MarketDataStore | None = None,
    env_path: str | Path | None = None,
    non_interactive: bool | None = None,
) -> SchwabDataLoader | AlpacaDataLoader:
    """Instantiate the configured market data loader (``alpaca`` or ``schwab``)."""
    resolved_provider = resolve_data_provider(provider=provider, env_path=env_path)
    resolved_store = store or MarketDataStore()

    if resolved_provider == "alpaca":
        alpaca_cfg = load_alpaca_config_from_env(env_path=env_path)
        return AlpacaDataLoader(config=alpaca_cfg, store=resolved_store)

    schwab_cfg = load_config_from_env(env_path=env_path)
    client = create_schwab_client(schwab_cfg, non_interactive=non_interactive)
    return SchwabDataLoader(client=client, store=resolved_store)


def main() -> None:
    """Example workflow: authenticate, update historical cache, and fetch live quotes."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s - %(message)s",
    )

    try:
        store = MarketDataStore(data_dir=DEFAULT_DATA_DIR, file_format="parquet")
        loader = create_data_loader(store=store)
        logger.info("Using market data provider: %s", loader.provider_name)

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
    finally:
        close_fn = getattr(locals().get("loader"), "close", None)
        if callable(close_fn):
            close_fn()


if __name__ == "__main__":
    main()
