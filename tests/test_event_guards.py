"""Unit tests for Layer 2a Earnings Blackout and Layer 2b Live Bad-News Radar."""

from __future__ import annotations

from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from unittest.mock import MagicMock

import pytest

from radar.data.earnings import EarningsCalendarStore, is_likely_etf
from radar.data.news import (
    NewsItem,
    NewsRiskMonitor,
    fetch_alpaca_news,
    fetch_yahoo_rss_news,
    score_headline,
)


def test_earnings_blackout_is_per_symbol_and_skips_etfs(tmp_path: Path) -> None:
    """Earnings blackout blocks only the symbol near earnings, never unrelated symbols or ETFs."""
    fetched_calls: list[str] = []
    dates_by_symbol: dict[str, date | None] = {
        "NVDA": date(2026, 5, 20),
        "AAPL": date(2026, 6, 15),
    }

    def fake_fetcher(sym: str) -> date | None:
        fetched_calls.append(sym)
        return dates_by_symbol.get(sym)

    now_ts = 1_700_000_000.0
    store = EarningsCalendarStore(
        state_path=tmp_path / "earnings_calendar.json",
        fetcher=fake_fetcher,
        clock=lambda: now_ts,
    )
    assert is_likely_etf("SPY") is True
    assert is_likely_etf("NVDA") is False

    ref = date(2026, 5, 19)  # 1 day before NVDA earnings
    statuses = store.check_many(["SPY", "NVDA", "AAPL"], ref, days_before=2, days_after=1)

    assert statuses["SPY"].is_blocked is False
    assert statuses["SPY"].source == "skipped_etf"
    assert statuses["NVDA"].is_blocked is True
    assert statuses["NVDA"].days_delta == 1
    assert statuses["AAPL"].is_blocked is False
    assert "SPY" not in fetched_calls

    # Within TTL, second check serves from cache with zero new calls
    before_count = len(fetched_calls)
    cached_nvda = store.check_blackout("NVDA", ref, days_before=2, days_after=1)
    assert cached_nvda.is_blocked is True
    assert cached_nvda.source == "cache"
    assert len(fetched_calls) == before_count

    # Check window boundary: +1 day after is blocked, +2 days after is clear
    assert store.check_blackout("NVDA", date(2026, 5, 21), days_before=2, days_after=1).is_blocked is True
    assert store.check_blackout("NVDA", date(2026, 5, 22), days_before=2, days_after=1).is_blocked is False


def test_earnings_store_fails_open_on_network_error(tmp_path: Path) -> None:
    def broken_fetcher(_sym: str) -> date | None:
        raise RuntimeError("Yahoo timeout")

    store = EarningsCalendarStore(
        state_path=tmp_path / "earnings_calendar.json",
        fetcher=broken_fetcher,
    )
    status = store.check_blackout("MSFT", date(2026, 5, 19))
    assert status.is_blocked is False
    assert status.source == "unavailable"


def test_score_headline_detects_bad_news_and_positive_negators() -> None:
    score_crit, kws_crit = score_headline("SEC investigation opened over accounting fraud")
    assert score_crit >= 5
    assert "sec investigation" in kws_crit

    score_high, kws_high = score_headline("Chipmaker cuts guidance on export ban worries")
    assert score_high >= 5
    assert "cuts guidance" in kws_high

    score_cleared, _ = score_headline("SEC clears investigation into company practices")
    assert score_cleared < 3

    score_benign, kws_benign = score_headline("Company launches new cloud product line")
    assert score_benign == 0
    assert kws_benign == ()


def test_fetch_alpaca_news_and_yahoo_rss_mocked() -> None:
    now = datetime(2026, 5, 19, 15, 0, tzinfo=timezone.utc)
    since = now - timedelta(hours=12)

    mock_session = MagicMock()
    alpaca_resp = MagicMock()
    alpaca_resp.status_code = 200
    alpaca_resp.json.return_value = {
        "news": [
            {
                "headline": "NVDA slashes outlook amid new export ban",
                "summary": "Shares drop sharply after guidance cut.",
                "source": "benzinga",
                "url": "https://example.com/news/1",
                "created_at": (now - timedelta(hours=1)).isoformat(),
                "symbols": ["NVDA"],
            },
            {
                "headline": "Old unrelated story",
                "summary": "",
                "source": "benzinga",
                "created_at": (now - timedelta(hours=30)).isoformat(),
                "symbols": ["NVDA"],
            },
        ]
    }
    mock_session.get.return_value = alpaca_resp

    items = fetch_alpaca_news(
        ["NVDA"],
        api_key="k",
        api_secret="s",
        since_utc=since,
        session=mock_session,
    )
    assert items is not None
    assert len(items) == 1
    assert items[0].symbol == "NVDA"
    assert items[0].source == "benzinga"

    # API error returns None so caller falls back to Yahoo RSS; empty valid response returns []
    err_resp = MagicMock()
    err_resp.status_code = 500
    mock_session.get.return_value = err_resp
    assert fetch_alpaca_news(
        ["NVDA"], api_key="k", api_secret="s", since_utc=since, session=mock_session
    ) is None

    empty_resp = MagicMock()
    empty_resp.status_code = 200
    empty_resp.json.return_value = {"news": []}
    mock_session.get.return_value = empty_resp
    assert fetch_alpaca_news(
        ["NVDA"], api_key="k", api_secret="s", since_utc=since, session=mock_session
    ) == []

    rss_xml = """<?xml version="1.0" encoding="UTF-8"?>
    <rss version="2.0"><channel>
      <item>
        <title>ACME faces SEC investigation and trading halt</title>
        <description>Regulators issue subpoena.</description>
        <link>https://example.com/rss/1</link>
        <pubDate>Tue, 19 May 2026 14:00:00 +0000</pubDate>
      </item>
    </channel></rss>"""
    rss_resp = MagicMock()
    rss_resp.status_code = 200
    rss_resp.text = rss_xml
    mock_session.get.return_value = rss_resp

    rss_items = fetch_yahoo_rss_news("ACME", since_utc=since, session=mock_session)
    assert len(rss_items) == 1
    assert rss_items[0].source == "yahoo_rss"
    assert "SEC investigation" in rss_items[0].headline


def test_news_risk_monitor_fallback_and_cache(tmp_path: Path) -> None:
    now = datetime(2026, 5, 19, 15, 0, tzinfo=timezone.utc)
    rss_calls: list[str] = []

    def failing_alpaca(_syms: object, _since: datetime) -> list[NewsItem]:
        raise RuntimeError("alpaca down")

    def fake_rss(sym: str, _since: datetime) -> list[NewsItem]:
        rss_calls.append(sym)
        if sym == "NVDA":
            return [
                NewsItem(
                    symbol="NVDA",
                    headline="NVDA hit by sudden guidance cut and export ban",
                    summary="",
                    source="yahoo_rss",
                    url="https://example.com/nvda",
                    published_at_utc=now - timedelta(hours=1),
                )
            ]
        return []

    monitor = NewsRiskMonitor(
        cache_path=tmp_path / "news_cache.json",
        cache_ttl_seconds=600.0,
        alpaca_fetcher=failing_alpaca,
        rss_fetcher=fake_rss,
        clock=lambda: 1000.0,
    )
    res = monitor.assess_symbols(["NVDA", "AAPL"], now_utc=now)
    assert res["NVDA"].is_high_risk is True
    assert res["NVDA"].is_critical is True
    assert res["AAPL"].is_high_risk is False
    assert set(rss_calls) == {"NVDA", "AAPL"}

    # Second call uses atomic cache and recomputes is_high_risk for new severity_threshold
    res_cached = monitor.assess_symbols(
        ["NVDA", "AAPL"], now_utc=now, severity_threshold=3
    )
    assert res_cached["NVDA"].is_critical is True
    assert res_cached["NVDA"].is_high_risk is True
    res_stricter = monitor.assess_symbols(
        ["NVDA", "AAPL"],
        now_utc=now,
        severity_threshold=res_cached["NVDA"].score + 1,
    )
    assert res_stricter["NVDA"].is_high_risk is False
    assert len(rss_calls) == 2

    # Valid empty Alpaca News response ([]) must NOT fall back to Yahoo RSS
    rss_empty_calls: list[str] = []
    monitor_empty = NewsRiskMonitor(
        cache_path=tmp_path / "news_cache_empty.json",
        alpaca_fetcher=lambda _syms, _since: [],
        rss_fetcher=lambda sym, _since: (rss_empty_calls.append(sym), [])[1],
        clock=lambda: 1000.0,
    )
    empty_res = monitor_empty.assess_symbols(["NVDA", "AAPL"], now_utc=now)
    assert empty_res["NVDA"].source == "alpaca_news"
    assert empty_res["NVDA"].is_high_risk is False
    assert rss_empty_calls == []
