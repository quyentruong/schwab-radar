"""Sector-based regime symbol resolver and persistent JSON store."""

from __future__ import annotations

import json
import logging
import os
import threading
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable, Mapping, Sequence

import requests
from dotenv import dotenv_values, find_dotenv

from radar.data.config import DEFAULT_DATA_DIR
from radar.data.exceptions import ConfigurationError
from radar.data.paths import DataPaths
from radar.data.watchlist import validate_symbol_token

logger = logging.getLogger(__name__)

SUPPORTED_REGIME_MODES: tuple[str, ...] = ("auto", "fixed")
DEFAULT_REGIME_MODE: str = "auto"
DEFAULT_REGIME_SYMBOL: str = "SPY"
DEFAULT_REGIME_MAP_PATH: Path = DataPaths.from_root(DEFAULT_DATA_DIR).regime_map
DEFAULT_SECTOR_LOOKUP_TIMEOUT: float = 5.0
NEGATIVE_LOOKUP_TTL_SECONDS: float = 6 * 3600.0

_YAHOO_SEARCH_URL = "https://query2.finance.yahoo.com/v1/finance/search"
_YAHOO_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (compatible; schwab-radar/1.0; +https://github.com/schwab-radar)"
    ),
    "Accept": "application/json",
}

# Normalized GICS / Yahoo Finance sector names -> 11 SPDR Sector ETFs.
SECTOR_TO_REGIME_ETF: dict[str, str] = {
    "technology": "XLK",
    "information technology": "XLK",
    "tech": "XLK",
    "financials": "XLF",
    "financial services": "XLF",
    "financial": "XLF",
    "finance": "XLF",
    "industrials": "XLI",
    "industrial": "XLI",
    "industrial goods": "XLI",
    "healthcare": "XLV",
    "health care": "XLV",
    "consumer discretionary": "XLY",
    "consumer cyclical": "XLY",
    "consumer staples": "XLP",
    "consumer defensive": "XLP",
    "energy": "XLE",
    "utilities": "XLU",
    "real estate": "XLRE",
    "materials": "XLB",
    "basic materials": "XLB",
    "communication services": "XLC",
    "communications": "XLC",
    "telecommunication services": "XLC",
}

# Curated built-in mapping for common US equities & ETFs (works offline without API lookup).
BUILTIN_SYMBOL_REGIME_MAP: dict[str, tuple[str, str]] = {
    # Broad Market & Index ETFs
    "SPY": ("SPY", "Broad Market"),
    "VOO": ("SPY", "Broad Market"),
    "IVV": ("SPY", "Broad Market"),
    "VTI": ("SPY", "Broad Market"),
    "VT": ("SPY", "Broad Market"),
    "DIA": ("SPY", "Broad Market"),
    "IWM": ("SPY", "Broad Market"),
    "SCHD": ("SPY", "Dividend ETF"),
    "VYM": ("SPY", "Dividend ETF"),
    "HDV": ("SPY", "Dividend ETF"),
    "DGRO": ("SPY", "Dividend ETF"),
    "VTV": ("SPY", "Value ETF"),
    "VUG": ("QQQ", "Growth ETF"),
    "SCHG": ("QQQ", "Growth ETF"),
    "QQQ": ("QQQ", "Nasdaq 100"),
    "QQQM": ("QQQ", "Nasdaq 100"),
    "TQQQ": ("QQQ", "Nasdaq 100"),
    "SQQQ": ("QQQ", "Nasdaq 100"),
    "QQQI": ("QQQ", "Nasdaq 100"),
    "QNDX": ("QQQ", "Nasdaq 100"),
    # 11 SPDR Sector ETFs (self-mapped)
    "XLK": ("XLK", "Technology"),
    "XLF": ("XLF", "Financials"),
    "XLI": ("XLI", "Industrials"),
    "XLV": ("XLV", "Healthcare"),
    "XLY": ("XLY", "Consumer Discretionary"),
    "XLP": ("XLP", "Consumer Staples"),
    "XLE": ("XLE", "Energy"),
    "XLU": ("XLU", "Utilities"),
    "XLRE": ("XLRE", "Real Estate"),
    "XLB": ("XLB", "Materials"),
    "XLC": ("XLC", "Communication Services"),
    # Technology (XLK)
    "AAPL": ("XLK", "Technology"),
    "MSFT": ("XLK", "Technology"),
    "NVDA": ("XLK", "Technology"),
    "AVGO": ("XLK", "Technology"),
    "AMD": ("XLK", "Technology"),
    "INTC": ("XLK", "Technology"),
    "QCOM": ("XLK", "Technology"),
    "TXN": ("XLK", "Technology"),
    "MU": ("XLK", "Technology"),
    "AMAT": ("XLK", "Technology"),
    "LRCX": ("XLK", "Technology"),
    "KLAC": ("XLK", "Technology"),
    "MRVL": ("XLK", "Technology"),
    "ARM": ("XLK", "Technology"),
    "TSM": ("XLK", "Technology"),
    "ASML": ("XLK", "Technology"),
    "ORCL": ("XLK", "Technology"),
    "CRM": ("XLK", "Technology"),
    "ADBE": ("XLK", "Technology"),
    "NOW": ("XLK", "Technology"),
    "INTU": ("XLK", "Technology"),
    "IBM": ("XLK", "Technology"),
    "CSCO": ("XLK", "Technology"),
    "ACN": ("XLK", "Technology"),
    "PLTR": ("XLK", "Technology"),
    "PANW": ("XLK", "Technology"),
    "CRWD": ("XLK", "Technology"),
    "FTNT": ("XLK", "Technology"),
    "SNOW": ("XLK", "Technology"),
    "DDOG": ("XLK", "Technology"),
    "NET": ("XLK", "Technology"),
    "ANET": ("XLK", "Technology"),
    "DELL": ("XLK", "Technology"),
    "SMCI": ("XLK", "Technology"),
    "SHOP": ("XLK", "Technology"),
    # Financials (XLF)
    "FIS": ("XLF", "Financials"),
    "FI": ("XLF", "Financials"),
    "JPM": ("XLF", "Financials"),
    "BAC": ("XLF", "Financials"),
    "WFC": ("XLF", "Financials"),
    "C": ("XLF", "Financials"),
    "GS": ("XLF", "Financials"),
    "MS": ("XLF", "Financials"),
    "BLK": ("XLF", "Financials"),
    "SCHW": ("XLF", "Financials"),
    "SPGI": ("XLF", "Financials"),
    "MCO": ("XLF", "Financials"),
    "V": ("XLF", "Financials"),
    "MA": ("XLF", "Financials"),
    "AXP": ("XLF", "Financials"),
    "PYPL": ("XLF", "Financials"),
    "COF": ("XLF", "Financials"),
    "USB": ("XLF", "Financials"),
    "PNC": ("XLF", "Financials"),
    "TFC": ("XLF", "Financials"),
    "CB": ("XLF", "Financials"),
    "MMC": ("XLF", "Financials"),
    "PGR": ("XLF", "Financials"),
    "AON": ("XLF", "Financials"),
    "BRK.B": ("XLF", "Financials"),
    "BRK-B": ("XLF", "Financials"),
    "COIN": ("XLF", "Financials"),
    "HOOD": ("XLF", "Financials"),
    "SOFI": ("XLF", "Financials"),
    # Industrials (XLI)
    "BA": ("XLI", "Industrials"),
    "CAT": ("XLI", "Industrials"),
    "GE": ("XLI", "Industrials"),
    "GEV": ("XLI", "Industrials"),
    "HON": ("XLI", "Industrials"),
    "UNP": ("XLI", "Industrials"),
    "UPS": ("XLI", "Industrials"),
    "FDX": ("XLI", "Industrials"),
    "DE": ("XLI", "Industrials"),
    "RTX": ("XLI", "Industrials"),
    "LMT": ("XLI", "Industrials"),
    "NOC": ("XLI", "Industrials"),
    "GD": ("XLI", "Industrials"),
    "ETN": ("XLI", "Industrials"),
    "EMR": ("XLI", "Industrials"),
    "ITW": ("XLI", "Industrials"),
    "MMM": ("XLI", "Industrials"),
    "CSX": ("XLI", "Industrials"),
    "NSC": ("XLI", "Industrials"),
    "WM": ("XLI", "Industrials"),
    "PH": ("XLI", "Industrials"),
    "TDG": ("XLI", "Industrials"),
    "URI": ("XLI", "Industrials"),
    "UBER": ("XLI", "Industrials"),
    # Healthcare (XLV)
    "UNH": ("XLV", "Healthcare"),
    "JNJ": ("XLV", "Healthcare"),
    "LLY": ("XLV", "Healthcare"),
    "ABBV": ("XLV", "Healthcare"),
    "MRK": ("XLV", "Healthcare"),
    "PFE": ("XLV", "Healthcare"),
    "TMO": ("XLV", "Healthcare"),
    "ABT": ("XLV", "Healthcare"),
    "DHR": ("XLV", "Healthcare"),
    "AMGN": ("XLV", "Healthcare"),
    "BMY": ("XLV", "Healthcare"),
    "GILD": ("XLV", "Healthcare"),
    "ISRG": ("XLV", "Healthcare"),
    "SYK": ("XLV", "Healthcare"),
    "VRTX": ("XLV", "Healthcare"),
    "REGN": ("XLV", "Healthcare"),
    "MDT": ("XLV", "Healthcare"),
    "ELV": ("XLV", "Healthcare"),
    "CVS": ("XLV", "Healthcare"),
    "CI": ("XLV", "Healthcare"),
    "BSX": ("XLV", "Healthcare"),
    "ZTS": ("XLV", "Healthcare"),
    # Consumer Discretionary (XLY)
    "AMZN": ("XLY", "Consumer Discretionary"),
    "TSLA": ("XLY", "Consumer Discretionary"),
    "HD": ("XLY", "Consumer Discretionary"),
    "LOW": ("XLY", "Consumer Discretionary"),
    "MCD": ("XLY", "Consumer Discretionary"),
    "SBUX": ("XLY", "Consumer Discretionary"),
    "NKE": ("XLY", "Consumer Discretionary"),
    "BKNG": ("XLY", "Consumer Discretionary"),
    "ABNB": ("XLY", "Consumer Discretionary"),
    "CMG": ("XLY", "Consumer Discretionary"),
    "TJX": ("XLY", "Consumer Discretionary"),
    "ROST": ("XLY", "Consumer Discretionary"),
    "MAR": ("XLY", "Consumer Discretionary"),
    "HLT": ("XLY", "Consumer Discretionary"),
    "GM": ("XLY", "Consumer Discretionary"),
    "F": ("XLY", "Consumer Discretionary"),
    "RIVN": ("XLY", "Consumer Discretionary"),
    "LULU": ("XLY", "Consumer Discretionary"),
    "ORLY": ("XLY", "Consumer Discretionary"),
    "AZO": ("XLY", "Consumer Discretionary"),
    # Consumer Staples (XLP)
    "WMT": ("XLP", "Consumer Staples"),
    "COST": ("XLP", "Consumer Staples"),
    "PG": ("XLP", "Consumer Staples"),
    "KO": ("XLP", "Consumer Staples"),
    "PEP": ("XLP", "Consumer Staples"),
    "PM": ("XLP", "Consumer Staples"),
    "MO": ("XLP", "Consumer Staples"),
    "MDLZ": ("XLP", "Consumer Staples"),
    "CL": ("XLP", "Consumer Staples"),
    "TGT": ("XLP", "Consumer Staples"),
    "KMB": ("XLP", "Consumer Staples"),
    "GIS": ("XLP", "Consumer Staples"),
    "SYY": ("XLP", "Consumer Staples"),
    "STZ": ("XLP", "Consumer Staples"),
    "KR": ("XLP", "Consumer Staples"),
    # Energy (XLE)
    "XOM": ("XLE", "Energy"),
    "CVX": ("XLE", "Energy"),
    "COP": ("XLE", "Energy"),
    "SLB": ("XLE", "Energy"),
    "EOG": ("XLE", "Energy"),
    "OXY": ("XLE", "Energy"),
    "MPC": ("XLE", "Energy"),
    "PSX": ("XLE", "Energy"),
    "VLO": ("XLE", "Energy"),
    "WMB": ("XLE", "Energy"),
    "KMI": ("XLE", "Energy"),
    "HAL": ("XLE", "Energy"),
    "BKR": ("XLE", "Energy"),
    "DVN": ("XLE", "Energy"),
    # Utilities (XLU)
    "NEE": ("XLU", "Utilities"),
    "DUK": ("XLU", "Utilities"),
    "SO": ("XLU", "Utilities"),
    "D": ("XLU", "Utilities"),
    "AEP": ("XLU", "Utilities"),
    "EXC": ("XLU", "Utilities"),
    "SRE": ("XLU", "Utilities"),
    "PEG": ("XLU", "Utilities"),
    "VST": ("XLU", "Utilities"),
    "CEG": ("XLU", "Utilities"),
    "PCG": ("XLU", "Utilities"),
    # Real Estate (XLRE)
    "PLD": ("XLRE", "Real Estate"),
    "AMT": ("XLRE", "Real Estate"),
    "EQIX": ("XLRE", "Real Estate"),
    "CCI": ("XLRE", "Real Estate"),
    "PSA": ("XLRE", "Real Estate"),
    "O": ("XLRE", "Real Estate"),
    "SPG": ("XLRE", "Real Estate"),
    "DLR": ("XLRE", "Real Estate"),
    "WELL": ("XLRE", "Real Estate"),
    "VICI": ("XLRE", "Real Estate"),
    # Materials (XLB)
    "LIN": ("XLB", "Materials"),
    "APD": ("XLB", "Materials"),
    "SHW": ("XLB", "Materials"),
    "ECL": ("XLB", "Materials"),
    "FCX": ("XLB", "Materials"),
    "NEM": ("XLB", "Materials"),
    "NUE": ("XLB", "Materials"),
    "DOW": ("XLB", "Materials"),
    "DD": ("XLB", "Materials"),
    "VMC": ("XLB", "Materials"),
    "MLM": ("XLB", "Materials"),
    # Communication Services (XLC)
    "META": ("XLC", "Communication Services"),
    "GOOGL": ("XLC", "Communication Services"),
    "GOOG": ("XLC", "Communication Services"),
    "NFLX": ("XLC", "Communication Services"),
    "DIS": ("XLC", "Communication Services"),
    "TMUS": ("XLC", "Communication Services"),
    "VZ": ("XLC", "Communication Services"),
    "T": ("XLC", "Communication Services"),
    "CMCSA": ("XLC", "Communication Services"),
    "CHTR": ("XLC", "Communication Services"),
    "EA": ("XLC", "Communication Services"),
    "TTWO": ("XLC", "Communication Services"),
    "SPOT": ("XLC", "Communication Services"),
    "RBLX": ("XLC", "Communication Services"),
    "SNAP": ("XLC", "Communication Services"),
}

SectorLookupFn = Callable[[str], str | None]


@dataclass(frozen=True)
class RegimeMapping:
    """Resolved Tier 1 HMM regime benchmark mapping for a single target symbol."""

    symbol: str
    regime_symbol: str
    sector: str | None = None
    source: str = "fallback"  # "override" | "builtin" | "discovered" | "fallback" | "fixed"


def normalize_regime_mode(
    raw: str | None,
    *,
    default: str = DEFAULT_REGIME_MODE,
) -> str:
    """Validate and normalize ``regime_mode`` (``'auto'`` or ``'fixed'``)."""
    if raw is None or not raw.strip():
        return default
    clean = raw.strip().lower()
    if clean not in SUPPORTED_REGIME_MODES:
        raise ValueError(
            f"Unsupported regime_mode '{raw}'. Expected one of {SUPPORTED_REGIME_MODES}."
        )
    return clean


def load_regime_mode_from_env(
    env_path: str | Path | None = None,
    *,
    default: str = DEFAULT_REGIME_MODE,
) -> str:
    """Load ``REGIME_MODE`` from environment / ``.env`` without mutating ``os.environ``."""
    raw_env: str | None
    if env_path is not None:
        raw_env = dotenv_values(dotenv_path=env_path).get("REGIME_MODE")
    else:
        raw_env = os.getenv("REGIME_MODE")
        if raw_env is None:
            resolved_dotenv = find_dotenv(usecwd=True)
            raw_env = (
                dotenv_values(dotenv_path=resolved_dotenv).get("REGIME_MODE")
                if resolved_dotenv
                else None
            )
    try:
        return normalize_regime_mode(raw_env, default=default)
    except ValueError as exc:
        raise ConfigurationError(str(exc)) from exc


def map_sector_to_regime_etf(sector: str | None) -> str | None:
    """Map a GICS / Yahoo Finance sector string to its SPDR Sector ETF ticker."""
    if not sector or not sector.strip():
        return None
    normalized = " ".join(sector.strip().lower().split())
    return SECTOR_TO_REGIME_ETF.get(normalized)


def lookup_symbol_sector_online(
    symbol: str,
    *,
    timeout: float = DEFAULT_SECTOR_LOOKUP_TIMEOUT,
    http_get: Callable[..., requests.Response] | None = None,
) -> str | None:
    """Look up a stock's sector via Yahoo Finance public search endpoint.

    Returns ``None`` on any network error, timeout, ETF/index without sector,
    or unexpected payload so callers can safely fall back to ``SPY``.
    """
    try:
        clean_sym = validate_symbol_token(symbol)
    except ValueError:
        return None

    getter = http_get or requests.get
    try:
        resp = getter(
            _YAHOO_SEARCH_URL,
            params={"q": clean_sym, "quotesCount": 5, "newsCount": 0},
            headers=_YAHOO_HEADERS,
            timeout=timeout,
        )
        if resp.status_code != 200:
            logger.debug(
                "Sector lookup HTTP %s for %s; falling back.", resp.status_code, clean_sym
            )
            return None
        payload = resp.json()
    except (requests.RequestException, ValueError, OSError) as exc:
        logger.debug("Sector lookup failed for %s: %s", clean_sym, exc)
        return None

    if not isinstance(payload, dict):
        return None
    quotes = payload.get("quotes")
    if not isinstance(quotes, list):
        return None

    for item in quotes:
        if not isinstance(item, dict):
            continue
        item_sym = str(item.get("symbol") or "").strip().upper()
        if item_sym != clean_sym:
            continue
        sector = item.get("sectorDisp") or item.get("sector")
        if isinstance(sector, str) and sector.strip():
            return sector.strip()
        return None
    return None


@dataclass(frozen=True)
class _DiscoveredEntry:
    sector: str | None
    regime_symbol: str
    discovered_at_utc: str


def _parse_overrides(raw: object) -> dict[str, str]:
    if not isinstance(raw, dict):
        return {}
    cleaned: dict[str, str] = {}
    for key, val in raw.items():
        if not isinstance(key, str) or not isinstance(val, str):
            continue
        try:
            sym = validate_symbol_token(key)
            regime_sym = validate_symbol_token(val)
        except ValueError:
            continue
        cleaned[sym] = regime_sym
    return cleaned


def _parse_discovered(raw: object) -> dict[str, _DiscoveredEntry]:
    if not isinstance(raw, dict):
        return {}
    cleaned: dict[str, _DiscoveredEntry] = {}
    for key, val in raw.items():
        if not isinstance(key, str) or not isinstance(val, dict):
            continue
        try:
            sym = validate_symbol_token(key)
            regime_raw = val.get("regime_symbol")
            if not isinstance(regime_raw, str):
                continue
            regime_sym = validate_symbol_token(regime_raw)
        except ValueError:
            continue
        sector_raw = val.get("sector")
        sector = sector_raw.strip() if isinstance(sector_raw, str) and sector_raw.strip() else None
        ts_raw = val.get("discovered_at_utc")
        ts = ts_raw if isinstance(ts_raw, str) and ts_raw.strip() else ""
        cleaned[sym] = _DiscoveredEntry(
            sector=sector,
            regime_symbol=regime_sym,
            discovered_at_utc=ts,
        )
    return cleaned


class RegimeMapStore:
    """Atomic JSON store for per-symbol regime overrides and auto-discovered sector mappings.

    Resolution precedence (in ``auto`` mode):
      1. User override in ``data/state/regime_map.json`` (``overrides``)
      2. Curated built-in sector/ETF table (``BUILTIN_SYMBOL_REGIME_MAP``)
      3. Cached online discovery in ``data/state/regime_map.json`` (``discovered``)
      4. Optional online lookup via Yahoo Finance (persisted atomically when matched)
      5. ``default_regime`` fallback (typically ``SPY``)
    """

    def __init__(
        self,
        state_path: str | Path = DEFAULT_REGIME_MAP_PATH,
        *,
        builtin_map: Mapping[str, tuple[str, str]] | None = None,
        lookup_fn: SectorLookupFn | None = None,
        negative_cache_ttl_seconds: float = NEGATIVE_LOOKUP_TTL_SECONDS,
    ) -> None:
        self.state_path = Path(state_path)
        self.builtin_map: dict[str, tuple[str, str]] = (
            dict(builtin_map) if builtin_map is not None else dict(BUILTIN_SYMBOL_REGIME_MAP)
        )
        self._lookup_fn: SectorLookupFn = lookup_fn or lookup_symbol_sector_online
        self._negative_cache_ttl_seconds = max(0.0, float(negative_cache_ttl_seconds))
        self._negative_cache: dict[str, float] = {}
        self._lock = threading.Lock()
        self._state_stamp: tuple[int, int] | None = self._read_state_stamp()
        self._overrides: dict[str, str] = {}
        self._discovered: dict[str, _DiscoveredEntry] = {}
        if self._state_stamp is not None:
            self._overrides, self._discovered = self._read_state()

    def _read_state_stamp(self) -> tuple[int, int] | None:
        try:
            st = self.state_path.stat()
            return (st.st_mtime_ns, st.st_size)
        except OSError:
            return None

    def _read_state(self) -> tuple[dict[str, str], dict[str, _DiscoveredEntry]]:
        if not self.state_path.exists():
            return {}, {}
        try:
            raw = json.loads(self.state_path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            logger.warning("Failed reading regime map '%s': %s", self.state_path, exc)
            return {}, {}
        if not isinstance(raw, dict):
            logger.warning(
                "Invalid regime map format in '%s'; ignoring.", self.state_path
            )
            return {}, {}
        return _parse_overrides(raw.get("overrides")), _parse_discovered(
            raw.get("discovered")
        )

    def _sync_from_disk_unlocked(self) -> None:
        current_stamp = self._read_state_stamp()
        if current_stamp == self._state_stamp:
            return
        self._state_stamp = current_stamp
        if current_stamp is None:
            self._overrides = {}
            self._discovered = {}
        else:
            self._overrides, self._discovered = self._read_state()

    def _persist_unlocked(
        self,
        overrides: dict[str, str],
        discovered: dict[str, _DiscoveredEntry],
        *,
        updated_by: str | None = None,
    ) -> None:
        if not overrides and not discovered:
            if self.state_path.exists():
                self.state_path.unlink(missing_ok=True)
            self._overrides = {}
            self._discovered = {}
            self._state_stamp = self._read_state_stamp()
            return

        self.state_path.parent.mkdir(parents=True, exist_ok=True)
        payload: dict[str, object] = {
            "overrides": {k: overrides[k] for k in sorted(overrides)},
            "discovered": {
                k: {
                    "sector": discovered[k].sector,
                    "regime_symbol": discovered[k].regime_symbol,
                    "discovered_at_utc": discovered[k].discovered_at_utc,
                }
                for k in sorted(discovered)
            },
            "updated_at_utc": datetime.now(timezone.utc).isoformat(),
        }
        if updated_by:
            payload["updated_by"] = updated_by

        tmp_path = self.state_path.with_name(
            f".{self.state_path.name}.tmp.{os.getpid()}.{threading.get_ident()}"
        )
        try:
            tmp_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
            os.replace(tmp_path, self.state_path)
            self._overrides = dict(overrides)
            self._discovered = dict(discovered)
            self._state_stamp = self._read_state_stamp()
        finally:
            if tmp_path.exists():
                tmp_path.unlink(missing_ok=True)

    def get_overrides(self) -> dict[str, str]:
        """Return a copy of all user-defined symbol -> regime overrides."""
        with self._lock:
            self._sync_from_disk_unlocked()
            return dict(self._overrides)

    def _resolve_local_unlocked(
        self,
        sym: str,
    ) -> RegimeMapping | None:
        override = self._overrides.get(sym)
        if override is not None:
            builtin_entry = self.builtin_map.get(sym)
            disc_entry = self._discovered.get(sym)
            sector = (
                builtin_entry[1]
                if builtin_entry is not None
                else (disc_entry.sector if disc_entry is not None else None)
            )
            return RegimeMapping(
                symbol=sym,
                regime_symbol=override,
                sector=sector,
                source="override",
            )

        builtin_entry = self.builtin_map.get(sym)
        if builtin_entry is not None:
            return RegimeMapping(
                symbol=sym,
                regime_symbol=builtin_entry[0],
                sector=builtin_entry[1],
                source="builtin",
            )

        disc_entry = self._discovered.get(sym)
        if disc_entry is not None:
            return RegimeMapping(
                symbol=sym,
                regime_symbol=disc_entry.regime_symbol,
                sector=disc_entry.sector,
                source="discovered",
            )

        return None

    def resolve(
        self,
        symbol: str,
        *,
        default_regime: str = DEFAULT_REGIME_SYMBOL,
        regime_mode: str = DEFAULT_REGIME_MODE,
        auto_discover: bool = False,
        lookup_fn: SectorLookupFn | None = None,
    ) -> RegimeMapping:
        """Resolve the Tier 1 HMM regime benchmark for a single symbol."""
        result = self.resolve_many(
            (symbol,),
            default_regime=default_regime,
            regime_mode=regime_mode,
            auto_discover=auto_discover,
            lookup_fn=lookup_fn,
        )
        clean_sym = validate_symbol_token(symbol)
        return result[clean_sym]

    def resolve_many(
        self,
        symbols: Sequence[str],
        *,
        default_regime: str = DEFAULT_REGIME_SYMBOL,
        regime_mode: str = DEFAULT_REGIME_MODE,
        auto_discover: bool = False,
        lookup_fn: SectorLookupFn | None = None,
    ) -> dict[str, RegimeMapping]:
        """Resolve regime mappings for multiple symbols, persisting any new discoveries once."""
        clean_mode = normalize_regime_mode(regime_mode)
        clean_default = validate_symbol_token(default_regime)
        cleaned_symbols = tuple(
            dict.fromkeys(validate_symbol_token(s) for s in symbols if s and s.strip())
        )
        if not cleaned_symbols:
            return {}

        if clean_mode == "fixed":
            return {
                sym: RegimeMapping(
                    symbol=sym,
                    regime_symbol=clean_default,
                    sector=None,
                    source="fixed",
                )
                for sym in cleaned_symbols
            }

        resolved: dict[str, RegimeMapping] = {}
        missing: list[str] = []
        now_mono = time.monotonic()
        with self._lock:
            self._sync_from_disk_unlocked()
            for sym in cleaned_symbols:
                local = self._resolve_local_unlocked(sym)
                if local is not None:
                    resolved[sym] = local
                else:
                    exp = self._negative_cache.get(sym)
                    if auto_discover and exp is not None and now_mono < exp:
                        resolved[sym] = RegimeMapping(
                            symbol=sym,
                            regime_symbol=clean_default,
                            sector=None,
                            source="fallback",
                        )
                    else:
                        missing.append(sym)

        if missing and auto_discover:
            active_lookup = lookup_fn or self._lookup_fn
            newly_discovered: dict[str, _DiscoveredEntry] = {}
            failed_lookups: list[str] = []
            now_iso = datetime.now(timezone.utc).isoformat()
            for sym in missing:
                sector = active_lookup(sym)
                mapped_etf = map_sector_to_regime_etf(sector)
                if mapped_etf is not None:
                    newly_discovered[sym] = _DiscoveredEntry(
                        sector=sector,
                        regime_symbol=mapped_etf,
                        discovered_at_utc=now_iso,
                    )
                    resolved[sym] = RegimeMapping(
                        symbol=sym,
                        regime_symbol=mapped_etf,
                        sector=sector,
                        source="discovered",
                    )
                else:
                    failed_lookups.append(sym)
                    resolved[sym] = RegimeMapping(
                        symbol=sym,
                        regime_symbol=clean_default,
                        sector=sector,
                        source="fallback",
                    )

            with self._lock:
                if failed_lookups and self._negative_cache_ttl_seconds > 0.0:
                    exp_ts = time.monotonic() + self._negative_cache_ttl_seconds
                    for sym in failed_lookups:
                        self._negative_cache[sym] = exp_ts
                for sym in newly_discovered:
                    self._negative_cache.pop(sym, None)
                if newly_discovered:
                    self._sync_from_disk_unlocked()
                    merged_discovered = dict(self._discovered)
                    merged_discovered.update(newly_discovered)
                    self._persist_unlocked(
                        dict(self._overrides),
                        merged_discovered,
                        updated_by="auto-discovery",
                    )
        else:
            for sym in missing:
                resolved[sym] = RegimeMapping(
                    symbol=sym,
                    regime_symbol=clean_default,
                    sector=None,
                    source="fallback",
                )

        return {sym: resolved[sym] for sym in cleaned_symbols}

    def set_override(
        self,
        symbol: str,
        regime_symbol: str,
        *,
        updated_by: str | None = None,
    ) -> RegimeMapping:
        """Persist a custom ``symbol -> regime_symbol`` override atomically."""
        clean_sym = validate_symbol_token(symbol)
        clean_regime = validate_symbol_token(regime_symbol)
        with self._lock:
            self._sync_from_disk_unlocked()
            updated_overrides = dict(self._overrides)
            updated_overrides[clean_sym] = clean_regime
            self._persist_unlocked(
                updated_overrides,
                dict(self._discovered),
                updated_by=updated_by,
            )
            self._negative_cache.pop(clean_sym, None)
            builtin_entry = self.builtin_map.get(clean_sym)
            disc_entry = self._discovered.get(clean_sym)
            sector = (
                builtin_entry[1]
                if builtin_entry is not None
                else (disc_entry.sector if disc_entry is not None else None)
            )
        return RegimeMapping(
            symbol=clean_sym,
            regime_symbol=clean_regime,
            sector=sector,
            source="override",
        )

    def clear_override(
        self,
        symbol: str,
        *,
        updated_by: str | None = None,
    ) -> bool:
        """Remove a custom override for ``symbol``. Returns True if one was removed."""
        clean_sym = validate_symbol_token(symbol)
        with self._lock:
            self._sync_from_disk_unlocked()
            if clean_sym not in self._overrides:
                return False
            updated_overrides = dict(self._overrides)
            del updated_overrides[clean_sym]
            self._persist_unlocked(
                updated_overrides,
                dict(self._discovered),
                updated_by=updated_by,
            )
            self._negative_cache.pop(clean_sym, None)
            return True

    def reset_overrides(self) -> None:
        """Remove all custom overrides while preserving cached sector discoveries."""
        with self._lock:
            self._sync_from_disk_unlocked()
            if not self._overrides:
                return
            self._persist_unlocked({}, dict(self._discovered))
