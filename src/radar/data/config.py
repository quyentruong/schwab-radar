"""Configuration constants, dataclasses, and environment loaders for market data."""

from __future__ import annotations

import os
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path
from typing import Sequence
from zoneinfo import ZoneInfo

from dotenv import dotenv_values, find_dotenv, load_dotenv

from radar.data.exceptions import ConfigurationError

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
    """Load Charles Schwab API credentials from environment / ``.env`` file."""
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
