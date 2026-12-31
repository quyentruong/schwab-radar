"""Live Bad-News Radar using Alpaca News API or Yahoo Finance RSS fallback."""

from __future__ import annotations

import json
import logging
import os
import re
import threading
import time
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from email.utils import parsedate_to_datetime
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import requests

from radar.data.config import ALPACA_DATA_BASE_URL, DEFAULT_DATA_DIR
from radar.data.paths import DataPaths

logger = logging.getLogger(__name__)

DEFAULT_NEWS_CACHE_PATH: Path = DataPaths.from_root(DEFAULT_DATA_DIR).news_cache
DEFAULT_NEWS_CACHE_TTL_SECONDS: float = 10 * 60.0
DEFAULT_NEWS_TIMEOUT: float = 5.0
DEFAULT_NEWS_LOOKBACK_HOURS: float = 12.0
DEFAULT_NEWS_SEVERITY_THRESHOLD: int = 3
DEFAULT_NEWS_CRITICAL_THRESHOLD: int = 5
DEFAULT_MACRO_NEWS_SYMBOLS: tuple[str, ...] = ("SPY", "QQQ", "TLT")

_YAHOO_RSS_URL = "https://feeds.finance.yahoo.com/rss/2.0/headline"
_RSS_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (compatible; schwab-radar/1.0; +https://github.com/schwab-radar)"
    ),
    "Accept": "application/rss+xml, application/xml, text/xml, */*",
}

# Weighted negative financial headline keywords (deterministic, zero extra deps).
_CRITICAL_KEYWORDS: tuple[tuple[str, int], ...] = (
    ("chapter 11", 5),
    ("bankruptcy", 5),
    ("bankrupt", 5),
    ("sec investigation", 5),
    ("doj investigation", 5),
    ("accounting fraud", 5),
    ("fraud", 4),
    ("subpoena", 4),
    ("trading halt", 5),
    ("halted", 4),
    ("guidance cut", 4),
    ("cuts guidance", 4),
    ("slashes guidance", 4),
    ("slashes outlook", 4),
    ("cuts outlook", 4),
    ("lowers outlook", 4),
    ("lowers guidance", 4),
    ("profit warning", 4),
    ("data breach", 4),
    ("cyberattack", 4),
    ("ransomware", 4),
    ("ceo resigns", 4),
    ("cfo resigns", 4),
    ("export ban", 4),
    ("sanctions", 3),
    ("product recall", 4),
    ("recall", 3),
    ("delisting", 5),
    ("default", 3),
    ("indictment", 4),
    ("restatement", 4),
)

_HIGH_KEYWORDS: tuple[tuple[str, int], ...] = (
    ("misses estimates", 3),
    ("missed estimates", 3),
    ("earnings miss", 3),
    ("revenue miss", 3),
    ("guidance miss", 3),
    ("downgraded", 2),
    ("downgrade", 2),
    ("price target cut", 2),
    ("slashes target", 2),
    ("cuts price target", 2),
    ("mass layoffs", 3),
    ("layoffs", 2),
    ("tariff", 2),
    ("tariffs", 2),
    ("antitrust", 3),
    ("lawsuit", 2),
    ("sued", 2),
    ("fda rejects", 4),
    ("clinical trial fails", 4),
    ("investigation", 3),
    ("probe", 2),
    ("plunges", 2),
    ("plummets", 2),
    ("crashes", 3),
    ("selloff", 2),
    ("sell-off", 2),
    ("warns", 2),
    ("short seller", 3),
    ("recession", 2),
    ("rate hike", 3),
)

_MACRO_CRITICAL_KEYWORDS: tuple[tuple[str, int], ...] = (
    ("interest rate hike", 4),
    ("emergency rate", 4),
    ("powell warns", 4),
    ("stagflation", 4),
    ("credit downgrade", 4),
    ("sovereign downgrade", 4),
    ("retaliatory tariffs", 4),
    ("emergency tariffs", 4),
    ("chip ban", 4),
)

_MACRO_HIGH_KEYWORDS: tuple[tuple[str, int], ...] = (
    ("raise rates", 3),
    ("raising rates", 3),
    ("rate increase", 3),
    ("higher for longer", 3),
    ("hawkish", 3),
    ("fed warns", 3),
    ("hotter than expected", 3),
    ("inflation surges", 3),
    ("sticky inflation", 3),
    ("treasury yields surge", 3),
    ("bond selloff", 3),
    ("government shutdown", 3),
    ("debt ceiling", 3),
    ("trade war", 3),
    ("new tariffs", 3),
    ("export controls", 3),
)

_RUMOR_CUES: tuple[str, ...] = (
    "rumor",
    "rumors",
    "reportedly",
    "sources say",
    "weighs",
    "mulls",
    "considers",
    "leaked",
    "fears of",
    "braces for",
    "signals possible",
    "could hike",
    "may hike",
)

_MACRO_SUBJECT_CUES: tuple[str, ...] = (
    "fed",
    "fomc",
    "powell",
    "federal reserve",
    "interest rate",
    "rates",
    "tariff",
    "tariffs",
    "white house",
    "treasury",
    "cpi",
    "inflation",
    "sanctions",
    "export",
)

_MACRO_RUMOR_BONUS: int = 3

# Positive/negating cues that reduce false positives when a headline resolves risk.
_POSITIVE_NEGATORS: tuple[tuple[str, int], ...] = (
    ("beats estimates", -3),
    ("raises guidance", -3),
    ("raises outlook", -3),
    ("boosts guidance", -3),
    ("upgraded", -2),
    ("clears investigation", -4),
    ("ends investigation", -3),
    ("settles lawsuit", -2),
    ("dismisses lawsuit", -3),
    ("avoids bankruptcy", -4),
    ("rebounds", -1),
)


@dataclass(frozen=True)
class NewsItem:
    """Normalized headline entry from Alpaca News API or Yahoo Finance RSS."""

    symbol: str
    headline: str
    summary: str
    source: str
    url: str | None
    published_at_utc: datetime


@dataclass(frozen=True)
class NewsRiskAssessment:
    """Aggregated bad-news risk evaluation for a single symbol."""

    symbol: str
    is_high_risk: bool
    is_critical: bool
    score: int
    matched_keywords: tuple[str, ...] = ()
    top_headline: str | None = None
    top_url: str | None = None
    source: str = "none"
    published_at_utc: datetime | None = None
    article_count: int = 0


def _contains_phrase(text: str, phrase: str) -> bool:
    pattern = r"\b" + re.escape(phrase) + r"\b"
    return bool(re.search(pattern, text))


def score_headline(
    headline: str, summary: str = ""
) -> tuple[int, tuple[str, ...]]:
    """Score a news headline/summary for downside shock risk.

    Returns ``(score, matched_keywords)`` where ``score >= 0``.
    """
    combined = f"{headline} {summary}".lower()
    if not combined.strip():
        return 0, ()

    score = 0
    matched: list[str] = []

    for phrase, weight in (
        *_CRITICAL_KEYWORDS,
        *_HIGH_KEYWORDS,
        *_MACRO_CRITICAL_KEYWORDS,
        *_MACRO_HIGH_KEYWORDS,
    ):
        if _contains_phrase(combined, phrase):
            score += weight
            matched.append(phrase)

    has_rumor_cue = any(_contains_phrase(combined, cue) for cue in _RUMOR_CUES)
    has_macro_subject = any(
        _contains_phrase(combined, subj) for subj in _MACRO_SUBJECT_CUES
    )
    if has_rumor_cue and has_macro_subject:
        score += _MACRO_RUMOR_BONUS
        matched.append("macro_rumor")

    if score > 0:
        for phrase, delta in _POSITIVE_NEGATORS:
            if _contains_phrase(combined, phrase):
                score += delta

    return max(0, score), tuple(dict.fromkeys(matched))


def select_highest_risk_news(
    *assessments: NewsRiskAssessment | None,
) -> NewsRiskAssessment | None:
    """Return the highest-risk non-None ``NewsRiskAssessment`` (preferring ``is_high_risk``)."""
    best: NewsRiskAssessment | None = None
    best_rank: tuple[int, int, int] = (-1, -1, -1)
    for item in assessments:
        if item is None:
            continue
        if not item.is_high_risk and item.score <= 0:
            continue
        rank = (1 if item.is_high_risk else 0, 1 if item.is_critical else 0, item.score)
        if rank > best_rank:
            best = item
            best_rank = rank
    return best


def select_macro_news_for_symbol(
    news_map: Mapping[str, NewsRiskAssessment | None],
    *,
    symbol: str,
    regime_symbol: str,
    default_regime_symbol: str,
    macro_symbols: Sequence[str] = DEFAULT_MACRO_NEWS_SYMBOLS,
) -> NewsRiskAssessment | None:
    """Select the highest-risk macro/sector news assessment excluding ``symbol`` itself."""
    clean_sym = symbol.strip().upper()
    candidate_keys = dict.fromkeys(
        key.strip().upper()
        for key in (regime_symbol, default_regime_symbol, *macro_symbols)
        if key and key.strip()
    )
    candidates = [
        cand
        for key in candidate_keys
        if key != clean_sym and (cand := news_map.get(key)) is not None
    ]
    return select_highest_risk_news(*candidates)


def _parse_iso_utc(raw: object) -> datetime | None:
    if not isinstance(raw, str) or not raw.strip():
        return None
    cleaned = raw.strip().replace("Z", "+00:00")
    try:
        dt = datetime.fromisoformat(cleaned)
    except ValueError:
        return None
    return (
        dt.replace(tzinfo=timezone.utc)
        if dt.tzinfo is None
        else dt.astimezone(timezone.utc)
    )


def _parse_rss_datetime(raw: str | None) -> datetime | None:
    if not raw or not raw.strip():
        return None
    try:
        dt = parsedate_to_datetime(raw.strip())
    except (TypeError, ValueError, IndexError):
        return _parse_iso_utc(raw)
    return (
        dt.replace(tzinfo=timezone.utc)
        if dt.tzinfo is None
        else dt.astimezone(timezone.utc)
    )


def fetch_alpaca_news(
    symbols: Sequence[str],
    *,
    api_key: str,
    api_secret: str,
    data_base_url: str = ALPACA_DATA_BASE_URL,
    since_utc: datetime,
    limit: int = 50,
    session: requests.Session | None = None,
    timeout: float = DEFAULT_NEWS_TIMEOUT,
) -> list[NewsItem] | None:
    """Fetch recent news headlines from Alpaca News API (``/v1beta1/news``).

    Returns ``[]`` on a valid empty response, or ``None`` when the API request fails
    so callers can distinguish empty news from errors requiring RSS fallback.
    """
    clean_syms = [s.strip().upper() for s in symbols if s and s.strip()]
    if not clean_syms or not api_key or not api_secret:
        return None

    url = f"{data_base_url.rstrip('/')}/v1beta1/news"
    params = {
        "symbols": ",".join(clean_syms),
        "start": since_utc.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "limit": max(1, min(int(limit), 50)),
        "sort": "desc",
    }
    headers = {
        "APCA-API-KEY-ID": api_key,
        "APCA-API-SECRET-KEY": api_secret,
        "Accept": "application/json",
    }
    http = session or requests.Session()
    owns_session = session is None
    try:
        resp = http.get(url, params=params, headers=headers, timeout=timeout)
        if resp.status_code != 200:
            logger.debug("Alpaca News API returned HTTP %d.", resp.status_code)
            return None
        payload = resp.json()
    except (requests.RequestException, ValueError) as exc:
        logger.debug("Alpaca News API fetch failed: %s", exc)
        return None
    finally:
        if owns_session:
            close_fn = getattr(http, "close", None)
            if callable(close_fn):
                close_fn()

    raw_items = payload.get("news") if isinstance(payload, dict) else None
    if not isinstance(raw_items, list):
        return None

    wanted = set(clean_syms)
    parsed: list[NewsItem] = []
    for entry in raw_items:
        if not isinstance(entry, dict):
            continue
        headline = str(entry.get("headline") or "").strip()
        if not headline:
            continue
        summary = str(entry.get("summary") or "").strip()
        src = str(entry.get("source") or "alpaca").strip() or "alpaca"
        link = str(entry.get("url") or "").strip() or None
        pub = _parse_iso_utc(entry.get("created_at") or entry.get("updated_at"))
        if pub is None or pub < since_utc:
            continue
        entry_syms = entry.get("symbols") or []
        if not isinstance(entry_syms, list):
            continue
        for raw_s in entry_syms:
            sym = str(raw_s).strip().upper()
            if sym in wanted:
                parsed.append(
                    NewsItem(
                        symbol=sym,
                        headline=headline,
                        summary=summary,
                        source=src,
                        url=link,
                        published_at_utc=pub,
                    )
                )
    return parsed


def fetch_yahoo_rss_news(
    symbol: str,
    *,
    since_utc: datetime,
    session: requests.Session | None = None,
    timeout: float = DEFAULT_NEWS_TIMEOUT,
) -> list[NewsItem]:
    """Fetch recent news headlines for ``symbol`` from Yahoo Finance RSS feed."""
    clean_sym = symbol.strip().upper()
    if not clean_sym:
        return []

    http = session or requests.Session()
    owns_session = session is None
    try:
        resp = http.get(
            _YAHOO_RSS_URL,
            params={"s": clean_sym, "region": "US", "lang": "en-US"},
            headers=_RSS_HEADERS,
            timeout=timeout,
        )
        if resp.status_code != 200:
            logger.debug(
                "Yahoo RSS returned HTTP %d for %s.", resp.status_code, clean_sym
            )
            return []
        xml_text = resp.text
    except requests.RequestException as exc:
        logger.debug("Yahoo RSS fetch failed for %s: %s", clean_sym, exc)
        return []
    finally:
        if owns_session:
            close_fn = getattr(http, "close", None)
            if callable(close_fn):
                close_fn()

    try:
        root = ET.fromstring(xml_text)
    except ET.ParseError as exc:
        logger.debug("Yahoo RSS XML parse error for %s: %s", clean_sym, exc)
        return []

    items: list[NewsItem] = []
    for node in root.findall("./channel/item"):
        title = (node.findtext("title") or "").strip()
        if not title:
            continue
        desc = (node.findtext("description") or "").strip()
        link = (node.findtext("link") or "").strip() or None
        pub = _parse_rss_datetime(node.findtext("pubDate"))
        if pub is None or pub < since_utc:
            continue
        items.append(
            NewsItem(
                symbol=clean_sym,
                headline=title,
                summary=desc,
                source="yahoo_rss",
                url=link,
                published_at_utc=pub,
            )
        )
    return items


AlpacaNewsFetcher = Callable[[Sequence[str], datetime], list[NewsItem] | None]
RssNewsFetcher = Callable[[str, datetime], list[NewsItem]]


class NewsRiskMonitor:
    """Monitors recent news per symbol via Alpaca News API with Yahoo RSS fallback."""

    def __init__(
        self,
        *,
        alpaca_api_key: str | None = None,
        alpaca_api_secret: str | None = None,
        alpaca_data_base_url: str = ALPACA_DATA_BASE_URL,
        cache_path: Path | str = DEFAULT_NEWS_CACHE_PATH,
        cache_ttl_seconds: float = DEFAULT_NEWS_CACHE_TTL_SECONDS,
        critical_threshold: int = DEFAULT_NEWS_CRITICAL_THRESHOLD,
        alpaca_fetcher: AlpacaNewsFetcher | None = None,
        rss_fetcher: RssNewsFetcher | None = None,
        clock: Callable[[], float] | None = None,
    ) -> None:
        self.alpaca_api_key = (alpaca_api_key or "").strip()
        self.alpaca_api_secret = (alpaca_api_secret or "").strip()
        self.alpaca_data_base_url = alpaca_data_base_url
        self.cache_path = Path(cache_path)
        self.cache_ttl_seconds = max(30.0, float(cache_ttl_seconds))
        self.critical_threshold = max(1, int(critical_threshold))
        self._alpaca_fetcher = alpaca_fetcher
        self._rss_fetcher = rss_fetcher
        self._clock: Callable[[], float] = clock or time.time
        self._lock = threading.RLock()
        self._cache: dict[str, dict[str, Any]] = {}
        self._loaded = False

    def _has_alpaca_news(self) -> bool:
        if self._alpaca_fetcher is not None:
            return True
        return bool(self.alpaca_api_key and self.alpaca_api_secret)

    def _ensure_loaded(self) -> None:
        if self._loaded:
            return
        self._loaded = True
        if not self.cache_path.exists():
            return
        try:
            raw = json.loads(self.cache_path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            logger.debug("Failed loading news cache '%s': %s", self.cache_path, exc)
            return
        if isinstance(raw, dict):
            entries = raw.get("entries", raw)
            if isinstance(entries, dict):
                self._cache = {
                    str(k).upper(): v
                    for k, v in entries.items()
                    if isinstance(v, dict)
                }

    def _save_atomic(self) -> None:
        self.cache_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "version": 1,
            "updated_at": datetime.now(timezone.utc).isoformat(),
            "entries": self._cache,
        }
        tmp_path = self.cache_path.with_name(
            f".{self.cache_path.name}.tmp.{os.getpid()}.{threading.get_ident()}"
        )
        try:
            tmp_path.write_text(
                json.dumps(payload, indent=2, sort_keys=True),
                encoding="utf-8",
            )
            os.replace(tmp_path, self.cache_path)
        except OSError as exc:
            logger.debug("Failed saving news cache '%s': %s", self.cache_path, exc)
            try:
                if tmp_path.exists():
                    tmp_path.unlink()
            except OSError:
                pass

    def _fetch_items_for_symbols(
        self, symbols: Sequence[str], since_utc: datetime
    ) -> tuple[dict[str, list[NewsItem]], str]:
        by_symbol: dict[str, list[NewsItem]] = {s: [] for s in symbols}
        source_used = "none"

        if self._has_alpaca_news():
            try:
                if self._alpaca_fetcher is not None:
                    items = self._alpaca_fetcher(symbols, since_utc)
                else:
                    items = fetch_alpaca_news(
                        symbols,
                        api_key=self.alpaca_api_key,
                        api_secret=self.alpaca_api_secret,
                        data_base_url=self.alpaca_data_base_url,
                        since_utc=since_utc,
                    )
                if items is not None:
                    source_used = "alpaca_news"
                    for item in items:
                        by_symbol.setdefault(item.symbol, []).append(item)
                    return by_symbol, source_used
                logger.debug(
                    "Alpaca News returned unavailable status; falling back to Yahoo RSS."
                )
            except Exception as exc:
                logger.warning(
                    "Alpaca News fetch error (falling back to Yahoo RSS): %s", exc
                )

        # Fallback to Yahoo Finance RSS per symbol.
        source_used = "yahoo_rss"
        for sym in symbols:
            try:
                if self._rss_fetcher is not None:
                    sym_items = self._rss_fetcher(sym, since_utc)
                else:
                    sym_items = fetch_yahoo_rss_news(sym, since_utc=since_utc)
                by_symbol[sym] = sym_items
            except Exception as exc:
                logger.warning(
                    "Yahoo RSS fetch error for %s (fail-open): %s", sym, exc
                )
                by_symbol[sym] = []

        return by_symbol, source_used

    def _assess_from_items(
        self,
        symbol: str,
        items: Sequence[NewsItem],
        *,
        source: str,
        severity_threshold: int,
    ) -> NewsRiskAssessment:
        best_score = 0
        best_keywords: tuple[str, ...] = ()
        best_item: NewsItem | None = None

        for item in items:
            sc, kws = score_headline(item.headline, item.summary)
            if sc > best_score:
                best_score = sc
                best_keywords = kws
                best_item = item

        is_high = best_score >= severity_threshold
        is_crit = best_score >= self.critical_threshold
        return NewsRiskAssessment(
            symbol=symbol,
            is_high_risk=is_high,
            is_critical=is_crit,
            score=best_score,
            matched_keywords=best_keywords,
            top_headline=best_item.headline if best_item is not None else None,
            top_url=best_item.url if best_item is not None else None,
            source=(best_item.source if best_item is not None else source),
            published_at_utc=(
                best_item.published_at_utc if best_item is not None else None
            ),
            article_count=len(items),
        )

    @staticmethod
    def _serialize_assessment(assessment: NewsRiskAssessment, fetched_at: float) -> dict[str, Any]:
        return {
            "fetched_at": fetched_at,
            "is_high_risk": assessment.is_high_risk,
            "is_critical": assessment.is_critical,
            "score": assessment.score,
            "matched_keywords": list(assessment.matched_keywords),
            "top_headline": assessment.top_headline,
            "top_url": assessment.top_url,
            "source": assessment.source,
            "published_at_utc": (
                assessment.published_at_utc.isoformat()
                if assessment.published_at_utc is not None
                else None
            ),
            "article_count": assessment.article_count,
        }

    def _deserialize_assessment(
        self,
        symbol: str,
        data: dict[str, Any],
        *,
        severity_threshold: int,
    ) -> NewsRiskAssessment:
        raw_kws = data.get("matched_keywords") or []
        kws = tuple(str(k) for k in raw_kws if isinstance(k, str))
        score = int(data.get("score", 0))
        return NewsRiskAssessment(
            symbol=symbol,
            is_high_risk=score >= severity_threshold,
            is_critical=score >= self.critical_threshold,
            score=score,
            matched_keywords=kws,
            top_headline=(
                str(data["top_headline"])
                if data.get("top_headline") is not None
                else None
            ),
            top_url=(
                str(data["top_url"]) if data.get("top_url") is not None else None
            ),
            source=str(data.get("source") or "cache"),
            published_at_utc=_parse_iso_utc(data.get("published_at_utc")),
            article_count=int(data.get("article_count", 0)),
        )

    def assess_symbols(
        self,
        symbols: Sequence[str],
        *,
        now_utc: datetime | None = None,
        lookback_hours: float = DEFAULT_NEWS_LOOKBACK_HOURS,
        severity_threshold: int = DEFAULT_NEWS_SEVERITY_THRESHOLD,
    ) -> dict[str, NewsRiskAssessment]:
        """Assess recent bad-news risk for ``symbols`` with short-TTL atomic caching."""
        ref_utc = (now_utc or datetime.now(timezone.utc)).astimezone(timezone.utc)
        since_utc = ref_utc - timedelta(hours=max(0.5, float(lookback_hours)))
        clean_syms = list(
            dict.fromkeys(s.strip().upper() for s in symbols if s and s.strip())
        )
        if not clean_syms:
            return {}

        now_ts = self._clock()
        results: dict[str, NewsRiskAssessment] = {}
        stale_syms: list[str] = []

        with self._lock:
            self._ensure_loaded()
            for sym in clean_syms:
                cached = self._cache.get(sym)
                if (
                    cached is not None
                    and isinstance(cached.get("fetched_at"), (int, float))
                    and (now_ts - float(cached["fetched_at"])) < self.cache_ttl_seconds
                ):
                    results[sym] = self._deserialize_assessment(
                        sym, cached, severity_threshold=severity_threshold
                    )
                else:
                    stale_syms.append(sym)

        if not stale_syms:
            return results

        items_map, source_used = self._fetch_items_for_symbols(stale_syms, since_utc)
        fresh: dict[str, NewsRiskAssessment] = {}
        for sym in stale_syms:
            fresh[sym] = self._assess_from_items(
                sym,
                items_map.get(sym, ()),
                source=source_used,
                severity_threshold=severity_threshold,
            )

        with self._lock:
            self._ensure_loaded()
            for sym, assessment in fresh.items():
                self._cache[sym] = self._serialize_assessment(assessment, now_ts)
                results[sym] = assessment
            self._save_atomic()

        return results
