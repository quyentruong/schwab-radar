"""Unit tests for data_loader.py using mocked schwabdev responses."""

from __future__ import annotations

import os
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from unittest.mock import MagicMock

import pandas as pd
import pytest
import requests

import radar.data as dl
import radar.data.base as dl_base


def _make_response(status_code: int = 200, json_data: object = None, text: str = "", headers: dict | None = None) -> MagicMock:
    resp = MagicMock()
    resp.status_code = status_code
    resp.text = text
    resp.headers = headers or {}
    if json_data is not None:
        resp.json.return_value = json_data
    else:
        resp.json.side_effect = ValueError("No JSON")
    return resp


def _epoch_ms(iso_str: str) -> int:
    return int(datetime.fromisoformat(iso_str).astimezone(timezone.utc).timestamp() * 1000)


# ---------------------------------------------------------------------------
# Configuration Tests
# ---------------------------------------------------------------------------


def test_load_config_from_env_success(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("APP_KEY", raising=False)
    monkeypatch.delenv("APP_SECRET", raising=False)
    monkeypatch.delenv("CALLBACK_URL", raising=False)

    env_file = tmp_path / ".env"
    env_file.write_text(
        "APP_KEY=test_key_123\nAPP_SECRET=test_secret_456\nCALLBACK_URL=https://127.0.0.1:8182\n",
        encoding="utf-8",
    )

    cfg = dl.load_config_from_env(env_file)
    assert cfg.app_key == "test_key_123"
    assert cfg.app_secret == "test_secret_456"
    assert cfg.callback_url == "https://127.0.0.1:8182"


def test_load_config_from_env_missing_keys_raises(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("APP_KEY", raising=False)
    monkeypatch.delenv("APP_SECRET", raising=False)

    env_file = tmp_path / ".env"
    env_file.write_text("APP_KEY=your_schwab_app_key_here\n", encoding="utf-8")

    with pytest.raises(dl.ConfigurationError):
        dl.load_config_from_env(env_file)


def test_load_default_watchlist_from_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("DEFAULT_WATCHLIST", "OUTER_SHOULD_NOT_BLOCK_ENV_PATH")

    env_file = tmp_path / ".env"
    env_file.write_text("DEFAULT_WATCHLIST=nvda, aapl SPY, nvda\nAPP_KEY=should_not_pollute\n", encoding="utf-8")
    monkeypatch.delenv("APP_KEY", raising=False)
    assert dl.load_default_watchlist(env_file) == ("NVDA", "AAPL", "SPY")
    assert "APP_KEY" not in os.environ

    monkeypatch.setenv("DEFAULT_WATCHLIST", "  ,  ")
    assert dl.load_default_watchlist() == dl.FALLBACK_WATCHLIST

    monkeypatch.setenv("DEFAULT_WATCHLIST", "tsla, meta")
    assert dl.load_default_watchlist() == ("TSLA", "META")


# ---------------------------------------------------------------------------
# Resampling & Storage Tests
# ---------------------------------------------------------------------------


def test_resample_30m_to_1h_rth_alignment() -> None:
    # 2026-01-05 is standard time (EST = UTC-5)
    # 09:30 ET = 14:30 UTC, 10:00 ET = 15:00 UTC, 08:30 ET = 13:30 UTC (pre-market)
    rows = [
        {"timestamp": "2026-01-05T13:30:00Z", "open": 95.0, "high": 96.0, "low": 94.0, "close": 95.5, "volume": 50},
        {"timestamp": "2026-01-05T14:30:00Z", "open": 100.0, "high": 102.0, "low": 99.0, "close": 101.0, "volume": 1000},
        {"timestamp": "2026-01-05T15:00:00Z", "open": 101.0, "high": 105.0, "low": 100.5, "close": 104.0, "volume": 1500},
        {"timestamp": "2026-01-05T15:30:00Z", "open": 104.0, "high": 106.0, "low": 103.0, "close": 105.0, "volume": 800},
    ]
    df_30m = pd.DataFrame(rows)
    df_30m["timestamp"] = pd.to_datetime(df_30m["timestamp"], utc=True)
    df_30m = df_30m.set_index("timestamp")

    df_1h = dl.resample_30m_to_1h(df_30m, extended_hours=False)
    assert len(df_1h) == 2

    # First bar: 09:30 ET (14:30 UTC) combines 09:30 + 10:00 ET
    first_bar = df_1h.iloc[0]
    assert df_1h.index[0] == pd.Timestamp("2026-01-05T14:30:00Z")
    assert first_bar["open"] == 100.0
    assert first_bar["high"] == 105.0
    assert first_bar["low"] == 99.0
    assert first_bar["close"] == 104.0
    assert first_bar["volume"] == 2500

    # With extended_hours=True, 08:30 ET bar is preserved
    df_1h_ext = dl.resample_30m_to_1h(df_30m, extended_hours=True)
    assert len(df_1h_ext) == 3


@pytest.mark.parametrize("file_format", ["parquet", "csv"])
def test_store_save_load_and_merge(tmp_path: Path, file_format: str) -> None:
    store = dl.MarketDataStore(data_dir=tmp_path, file_format=file_format)

    df_old = pd.DataFrame(
        {
            "open": [100.0, 101.0],
            "high": [102.0, 103.0],
            "low": [99.0, 100.0],
            "close": [101.0, 102.0],
            "volume": [1000, 1200],
        },
        index=pd.to_datetime(["2026-01-02T05:00:00Z", "2026-01-03T05:00:00Z"], utc=True),
    )
    df_new = pd.DataFrame(
        {
            "open": [101.0, 103.0],
            "high": [104.0, 105.0],
            "low": [100.0, 102.5],
            "close": [103.5, 104.5],
            "volume": [1500, 2000],
        },
        index=pd.to_datetime(["2026-01-03T05:00:00Z", "2026-01-04T05:00:00Z"], utc=True),
    )

    merged = store.merge_ohlcv(df_old, df_new)
    saved_path = store.save("spy", "1d", merged)
    assert saved_path.exists()
    assert saved_path.name == f"SPY_1d.{file_format}"

    loaded = store.load("SPY", "1d")
    assert loaded is not None
    assert len(loaded) == 3
    # Overlapping candle 2026-01-03 must keep latest close (103.5)
    assert loaded.loc[pd.Timestamp("2026-01-03T05:00:00Z"), "close"] == 103.5


# ---------------------------------------------------------------------------
# SchwabDataLoader Historical, Incremental & Quotes Tests
# ---------------------------------------------------------------------------


def test_fetch_1h_chunks_into_30_day_windows(tmp_path: Path) -> None:
    mock_client = MagicMock()
    mock_client.price_history.return_value = _make_response(
        200,
        {
            "candles": [
                {
                    "datetime": _epoch_ms("2026-10-01T13:30:00Z"),
                    "open": 500.0,
                    "high": 502.0,
                    "low": 499.0,
                    "close": 501.0,
                    "volume": 10000,
                }
            ]
        },
    )

    store = dl.MarketDataStore(data_dir=tmp_path, file_format="csv")
    loader = dl.SchwabDataLoader(client=mock_client, store=store, request_delay=0.0)

    start = datetime(2026, 9, 1, tzinfo=timezone.utc)
    end = start + timedelta(days=75)
    df = loader.fetch_historical_ohlcv("SPY", timeframe="1h", start_dt=start, end_dt=end)

    # 75 days / 30 days = 3 chunk calls
    assert mock_client.price_history.call_count == 3
    for call in mock_client.price_history.call_args_list:
        assert call.kwargs["frequencyType"] == "minute"
        assert call.kwargs["frequency"] == 30
    assert not df.empty


def test_incremental_update_fetches_only_recent_delta(tmp_path: Path) -> None:
    store = dl.MarketDataStore(data_dir=tmp_path, file_format="parquet")
    cached_ts = pd.Timestamp.now(tz="UTC").floor("D") - timedelta(days=5)
    existing_df = pd.DataFrame(
        {
            "open": [400.0],
            "high": [405.0],
            "low": [399.0],
            "close": [404.0],
            "volume": [50000],
        },
        index=pd.DatetimeIndex([cached_ts], tz="UTC", name="timestamp"),
    )
    store.save("NVDA", "1d", existing_df)

    newer_ts_ms = int((cached_ts + timedelta(days=1)).timestamp() * 1000)
    mock_client = MagicMock()
    mock_client.price_history.return_value = _make_response(
        200,
        {
            "candles": [
                {
                    "datetime": newer_ts_ms,
                    "open": 405.0,
                    "high": 410.0,
                    "low": 404.0,
                    "close": 409.0,
                    "volume": 60000,
                }
            ]
        },
    )

    loader = dl.SchwabDataLoader(client=mock_client, store=store, request_delay=0.0)
    updated = loader.update_symbol_history("NVDA", timeframe="1d")

    assert len(updated) == 2
    call_kwargs = mock_client.price_history.call_args.kwargs
    expected_min_start_ms = int((cached_ts - timedelta(days=2)).timestamp() * 1000)
    assert call_kwargs["startDate"] == expected_min_start_ms


def test_get_realtime_quotes_batch(tmp_path: Path) -> None:
    mock_client = MagicMock()
    mock_client.quotes.return_value = _make_response(
        200,
        {
            "SPY": {
                "quote": {
                    "lastPrice": 590.25,
                    "bidPrice": 590.20,
                    "askPrice": 590.30,
                    "mark": 590.25,
                    "openPrice": 588.00,
                    "highPrice": 591.00,
                    "lowPrice": 587.50,
                    "closePrice": 589.00,
                    "netChange": 1.25,
                    "netPercentChange": 0.21,
                    "totalVolume": 35000000,
                    "quoteTime": 1765820000000,
                    "securityStatus": "Normal",
                }
            },
            "NVDA": {
                "quote": {
                    "lastPrice": 140.50,
                    "bidPrice": 140.48,
                    "askPrice": 140.52,
                    "totalVolume": 42000000,
                    "quoteTime": 1765820000000,
                    "securityStatus": "Normal",
                }
            },
        },
    )

    store = dl.MarketDataStore(data_dir=tmp_path, file_format="csv")
    loader = dl.SchwabDataLoader(client=mock_client, store=store, request_delay=0.0)

    quotes_df = loader.get_realtime_quotes(["spy", "NVDA"])
    mock_client.quotes.assert_called_once_with(["SPY", "NVDA"])
    assert list(quotes_df.index) == ["SPY", "NVDA"]
    assert quotes_df.loc["SPY", "last_price"] == 590.25
    assert quotes_df.loc["NVDA", "total_volume"] == 42000000


def test_loader_methods_use_env_watchlist_when_symbols_none(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("DEFAULT_WATCHLIST", "amd, qqq")

    mock_client = MagicMock()
    mock_client.quotes.return_value = _make_response(
        200,
        {
            "AMD": {"quote": {"lastPrice": 120.0}},
            "QQQ": {"quote": {"lastPrice": 510.0}},
        },
    )

    store = dl.MarketDataStore(data_dir=tmp_path, file_format="csv")
    loader = dl.SchwabDataLoader(client=mock_client, store=store, request_delay=0.0)

    quotes_df = loader.get_realtime_quotes()
    mock_client.quotes.assert_called_once_with(["AMD", "QQQ"])
    assert list(quotes_df.index) == ["AMD", "QQQ"]

    with pytest.MonkeyPatch.context() as mp:
        called: list[str] = []

        def _fake_update(symbol: str, timeframe: str, **_kwargs: object) -> pd.DataFrame:
            called.append(f"{symbol}:{timeframe}")
            return dl._empty_ohlcv_df()

        mp.setattr(loader, "update_symbol_history", _fake_update)
        loader.update_watchlist_history(timeframes=("1d",))
        assert called == ["AMD:1d", "QQQ:1d"]


# ---------------------------------------------------------------------------
# Exception & Retry Handling Tests
# ---------------------------------------------------------------------------


def test_401_raises_authentication_error_without_retry(tmp_path: Path) -> None:
    mock_client = MagicMock()
    mock_client.quotes.return_value = _make_response(401, text="Unauthorized token")

    loader = dl.SchwabDataLoader(
        client=mock_client,
        store=dl.MarketDataStore(tmp_path, "csv"),
        max_retries=3,
        retry_backoff=0.1,
    )

    with pytest.raises(dl.AuthenticationError):
        loader.get_realtime_quotes(["SPY"])
    assert mock_client.quotes.call_count == 1


def test_connection_error_retries_then_raises_network_error(tmp_path: Path) -> None:
    mock_client = MagicMock()
    mock_client.quotes.side_effect = requests.ConnectionError("Network unreachable")

    loader = dl.SchwabDataLoader(
        client=mock_client,
        store=dl.MarketDataStore(tmp_path, "csv"),
        max_retries=2,
        retry_backoff=0.1,
    )

    with pytest.raises(dl.NetworkConnectionError):
        loader.get_realtime_quotes(["SPY"])
    assert mock_client.quotes.call_count == 2


def test_429_rate_limit_retries_and_succeeds(tmp_path: Path) -> None:
    mock_client = MagicMock()
    mock_client.quotes.side_effect = [
        _make_response(429, text="Too many requests", headers={"Retry-After": "0.01"}),
        _make_response(200, {"SPY": {"quote": {"lastPrice": 500.0}}}),
    ]

    loader = dl.SchwabDataLoader(
        client=mock_client,
        store=dl.MarketDataStore(tmp_path, "csv"),
        max_retries=3,
        retry_backoff=0.1,
    )

    df = loader.get_realtime_quotes(["SPY"])
    assert mock_client.quotes.call_count == 2
    assert df.loc["SPY", "last_price"] == 500.0


def test_429_clamps_extreme_or_negative_retry_after(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    recorded_sleeps: list[float] = []
    monkeypatch.setattr(dl_base.time, "sleep", lambda sec: recorded_sleeps.append(sec))

    mock_client = MagicMock()
    mock_client.quotes.side_effect = [
        _make_response(429, text="Negative", headers={"Retry-After": "-5"}),
        _make_response(429, text="Huge", headers={"Retry-After": "9999"}),
        _make_response(200, {"SPY": {"quote": {"lastPrice": 501.0}}}),
    ]

    loader = dl.SchwabDataLoader(
        client=mock_client,
        store=dl.MarketDataStore(tmp_path, "csv"),
        max_retries=3,
        retry_backoff=0.1,
    )
    df = loader.get_realtime_quotes(["SPY"])
    assert df.loc["SPY", "last_price"] == 501.0
    assert recorded_sleeps == [0.0, 60.0]


def test_ensure_utc_treats_naive_datetime_as_utc(tmp_path: Path) -> None:
    mock_client = MagicMock()
    mock_client.price_history.return_value = _make_response(200, {"candles": []})

    loader = dl.SchwabDataLoader(
        client=mock_client,
        store=dl.MarketDataStore(tmp_path, "csv"),
        request_delay=0.0,
    )
    naive_start = datetime(2026, 1, 2, 14, 30)
    naive_end = datetime(2026, 1, 3, 14, 30)
    loader.fetch_historical_ohlcv("SPY", timeframe="1d", start_dt=naive_start, end_dt=naive_end)

    kwargs = mock_client.price_history.call_args.kwargs
    assert kwargs["startDate"] == int(naive_start.replace(tzinfo=timezone.utc).timestamp() * 1000)
    assert kwargs["endDate"] == int(naive_end.replace(tzinfo=timezone.utc).timestamp() * 1000)


def test_get_equity_market_hours(tmp_path: Path) -> None:
    mock_client = MagicMock()
    mock_client.market_hours.return_value = _make_response(
        200, {"equity": {"EQ": {"isOpen": True}}}
    )
    loader = dl.SchwabDataLoader(
        client=mock_client,
        store=dl.MarketDataStore(tmp_path, "csv"),
    )
    assert loader.get_equity_market_hours(date(2026, 1, 5)) is True

    mock_client.market_hours.return_value = _make_response(401, text="Expired")
    with pytest.raises(dl.AuthenticationError):
        loader.get_equity_market_hours(date(2026, 1, 5))


# ---------------------------------------------------------------------------
# Production Resilience, Non-Interactive Auth & Alpaca Provider Tests
# ---------------------------------------------------------------------------


def test_corrupt_parquet_quarantined_and_returns_none(tmp_path: Path) -> None:
    store = dl.MarketDataStore(data_dir=tmp_path, file_format="parquet")
    bad_path = store.get_file_path("SPY", "1h")
    bad_path.parent.mkdir(parents=True, exist_ok=True)
    bad_path.write_bytes(b"not-a-valid-parquet-file")

    loaded = store.load("SPY", "1h")
    assert loaded is None
    assert not bad_path.exists()
    corrupt_files = list(bad_path.parent.glob("SPY_1h.parquet.corrupt.*"))
    assert len(corrupt_files) == 1


def test_schwab_refresh_token_ttl_and_noninteractive_auth_guard(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    class FakeTokens:
        def __init__(self, issued: datetime, timeout: int) -> None:
            self._refresh_token_issued = issued
            self._refresh_token_timeout = timeout

    fake_client = MagicMock()
    fake_client.tokens = FakeTokens(
        issued=datetime.now(timezone.utc) - timedelta(days=5),
        timeout=7 * 24 * 3600,
    )
    rem = dl.get_refresh_token_remaining(fake_client)
    assert rem is not None
    assert timedelta(hours=47) < rem < timedelta(hours=49)

    fake_schwabdev = MagicMock()

    def fake_client_init(**kwargs):
        # Simulate schwabdev invoking call_on_auth when refresh token expired
        kwargs["call_on_auth"]("https://api.schwabapi.com/auth")
        return MagicMock()

    fake_schwabdev.Client.side_effect = fake_client_init
    monkeypatch.setitem(__import__("sys").modules, "schwabdev", fake_schwabdev)

    cfg = dl.SchwabConfig(app_key="k", app_secret="s", non_interactive=True)
    with pytest.raises(dl.AuthenticationError, match="non-interactive"):
        dl.create_schwab_client(cfg)


def test_alpaca_loader_bars_snapshots_and_calendar(tmp_path: Path) -> None:
    session = MagicMock()
    # Page 1 + Page 2 for 30Min -> 1h resample
    page1 = _make_response(
        200,
        {
            "bars": {
                "SPY": [
                    {"t": "2026-01-05T14:00:00Z", "o": 499.0, "h": 500.0, "l": 498.0, "c": 499.5, "v": 100},  # 09:00 ET pre-market
                    {"t": "2026-01-05T14:30:00Z", "o": 500.0, "h": 502.0, "l": 499.0, "c": 501.0, "v": 1000}, # 09:30 ET
                ]
            },
            "next_page_token": "tok2",
        },
    )
    page2 = _make_response(
        200,
        {
            "bars": {
                "SPY": [
                    {"t": "2026-01-05T15:00:00Z", "o": 501.0, "h": 503.0, "l": 500.5, "c": 502.5, "v": 1200}, # 10:00 ET
                ]
            },
            "next_page_token": None,
        },
    )
    snap_resp = _make_response(
        200,
        {
            "SPY": {
                "latestTrade": {"p": 505.0, "t": "2026-01-05T16:00:00Z"},
                "latestQuote": {"bp": 504.9, "ap": 505.1, "t": "2026-01-05T16:00:00Z"},
                "dailyBar": {"o": 500.0, "h": 506.0, "l": 499.0, "c": 505.0, "v": 100000},
                "prevDailyBar": {"c": 500.0},
            }
        },
    )
    cal_open = _make_response(200, [{"date": "2026-07-03", "open": "09:30", "close": "13:00"}])
    cal_holiday = _make_response(200, [])
    session.get.side_effect = [page1, page2, snap_resp, cal_open, cal_holiday]

    cfg = dl.AlpacaConfig(api_key="PK_123", api_secret="SK_456", feed="iex")
    loader = dl.AlpacaDataLoader(
        config=cfg,
        store=dl.MarketDataStore(tmp_path, "parquet"),
        session=session,
        request_delay=0.0,
    )

    df_1h = loader.fetch_historical_ohlcv(
        "SPY",
        timeframe="1h",
        start_dt=datetime(2026, 1, 5, 14, 0, tzinfo=timezone.utc),
        end_dt=datetime(2026, 1, 5, 16, 0, tzinfo=timezone.utc),
    )
    assert len(df_1h) == 1
    assert df_1h.index[0] == pd.Timestamp("2026-01-05T14:30:00Z")
    assert df_1h.iloc[0]["close"] == 502.5
    assert df_1h.iloc[0]["volume"] == 2200

    quotes = loader.get_realtime_quotes(["SPY"])
    assert quotes.loc["SPY", "last_price"] == 505.0
    assert pytest.approx(quotes.loc["SPY", "net_percent_change"]) == 1.0

    early_session = loader.get_equity_market_session(date(2026, 7, 3))
    assert early_session is not None
    assert early_session.is_open is True
    assert early_session.close_et is not None
    assert early_session.close_et.hour == 13

    closed_session = loader.get_equity_market_session(date(2026, 7, 4))
    assert closed_session is not None
    assert closed_session.is_open is False


def test_alpaca_config_blocks_live_url(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("ALPACA_API_KEY", "PK_TEST")
    monkeypatch.setenv("ALPACA_API_SECRET", "SK_TEST")
    monkeypatch.setenv("ALPACA_PAPER_URL", "https://api.alpaca.markets")
    with pytest.raises(dl.ConfigurationError, match="Safety guard"):
        dl.load_alpaca_config_from_env()


def test_parse_symbol_tokens_valid_and_invalid() -> None:
    valid, invalid = dl.parse_symbol_tokens("nvda, brk.b  bf-b ../etc BAD$SYM nvda 123")
    assert valid == ("NVDA", "BRK.B", "BF-B")
    assert invalid == ("../etc", "BAD$SYM", "123")


def test_watchlist_store_overlay_hot_reload_and_env_update(tmp_path: Path) -> None:
    wl_path = tmp_path / "watchlist.json"
    store_a = dl.WatchlistStore(state_path=wl_path, base_watchlist=("SPY", "NVDA", "AAPL"))
    store_b = dl.WatchlistStore(state_path=wl_path, base_watchlist=("SPY", "NVDA", "AAPL"))

    assert store_a.load() == ("SPY", "NVDA", "AAPL")
    assert store_a.get_state().is_customized is False

    added, skipped, effective = store_a.add_symbols(["TSLA", "NVDA", "AMD"], updated_by="discord:1")
    assert added == ("TSLA", "AMD")
    assert skipped == ("NVDA",)
    assert effective == ("SPY", "NVDA", "AAPL", "TSLA", "AMD")
    assert wl_path.exists()

    # Second instance hot-reloads without restarting
    assert store_b.load() == ("SPY", "NVDA", "AAPL", "TSLA", "AMD")

    # Removing a base symbol records it in overlay `removed`
    removed, not_found, effective = store_b.remove_symbols(["AAPL", "META"], updated_by="discord:2")
    assert removed == ("AAPL",)
    assert not_found == ("META",)
    assert effective == ("SPY", "NVDA", "TSLA", "AMD")

    # Simulate editing DEFAULT_WATCHLIST in .env (+META, -NVDA) and restarting service
    restarted = dl.WatchlistStore(state_path=wl_path, base_watchlist=("SPY", "META", "AAPL"))
    state = restarted.get_state()
    assert state.added == ("TSLA", "AMD")
    assert state.removed == ("AAPL",)
    assert state.effective_symbols == ("SPY", "META", "TSLA", "AMD")

    # Re-adding a previously removed base symbol clears it from `removed`
    re_added, _, effective = restarted.add_symbols(["AAPL"])
    assert re_added == ("AAPL",)
    assert restarted.get_state().removed == ()
    assert effective == ("SPY", "META", "AAPL", "TSLA", "AMD")

    # Reset deletes overlay JSON and restores base list
    restored = restarted.reset()
    assert restored == ("SPY", "META", "AAPL")
    assert not wl_path.exists()
    assert store_a.get_state().is_customized is False


def test_watchlist_store_guards_empty_and_max_size(tmp_path: Path) -> None:
    wl_path = tmp_path / "watchlist.json"
    store = dl.WatchlistStore(state_path=wl_path, base_watchlist=("SPY", "NVDA"), max_size=3)

    with pytest.raises(ValueError, match="ít nhất 1 mã"):
        store.remove_symbols(["SPY", "NVDA"])

    with pytest.raises(ValueError, match="giới hạn tối đa 3"):
        store.add_symbols(["TSLA", "AMD"])


def test_watchlist_store_hides_stale_removed_and_data_cli_uses_overlay(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import radar.data.cli as data_cli

    wl_path = tmp_path / "watchlist.json"
    monkeypatch.setenv("DEFAULT_WATCHLIST", "SPY,NVDA")

    # Simulate removing NVDA, then later deleting NVDA from .env leaving only SPY
    store = dl.WatchlistStore(state_path=wl_path, base_watchlist=("SPY", "NVDA"))
    store.remove_symbols(["NVDA"])
    shrunk = dl.WatchlistStore(state_path=wl_path, base_watchlist=("SPY",))
    state = shrunk.get_state()
    assert state.removed == ()
    assert state.is_customized is False
    assert state.effective_symbols == ("SPY",)

    # Simulate all base symbols being in `removed` -> fallback to base
    all_removed = dl.WatchlistStore(state_path=wl_path, base_watchlist=("NVDA",))
    assert all_removed.get_state().effective_symbols == ("NVDA",)
    assert all_removed.load() == ("NVDA",)

    # Verify `main.py data` without --symbols reads overlay watchlist.json
    store.reset()
    store.add_symbols(["TSLA"])
    captured_symbols: list[tuple[str, ...]] = []

    class FakeLoader:
        provider_name = "alpaca"

        def update_watchlist_history(
            self,
            symbols: tuple[str, ...],
            timeframes: tuple[str, ...],
            force_full: bool = False,
        ) -> dict[str, dict[str, pd.DataFrame]]:
            captured_symbols.append(tuple(symbols))
            return {}

        def close(self) -> None:
            pass

    monkeypatch.setattr(data_cli, "create_data_loader", lambda **kwargs: FakeLoader())
    args = data_cli.build_parser().parse_args(
        ["--data-dir", str(tmp_path), "--skip-quotes", "--timeframes", "1d"]
    )
    assert data_cli.run_from_args(args) == 0
    assert captured_symbols == [("SPY", "NVDA", "TSLA")]


def test_holdings_store_atomic_persistence_and_hot_reload(tmp_path: Path) -> None:
    """HoldingsStore persists atomically, hot-reloads across instances, and validates input."""
    path = tmp_path / "holdings.json"
    writer = dl.HoldingsStore(state_path=path)
    reader = dl.HoldingsStore(state_path=path)

    assert reader.load_symbols() == ()
    changed, skipped, all_syms = writer.add_symbols(
        ["nvda"], avg_entry_price=120.25, updated_by="pytest", note="swing"
    )
    assert changed == ("NVDA",)
    assert skipped == ()
    assert all_syms == ("NVDA",)

    # Second instance hot-reloads from disk automatically
    rec = reader.get_holding("NVDA")
    assert rec is not None
    assert rec.avg_entry_price == pytest.approx(120.25)
    assert rec.note == "swing"

    # Re-adding without changes is skipped; updating price persists
    changed2, skipped2, _ = writer.add_symbols(["NVDA"])
    assert changed2 == ()
    assert skipped2 == ("NVDA",)

    changed3, _, _ = writer.add_symbols(["NVDA"], avg_entry_price=125.0)
    assert changed3 == ("NVDA",)
    rec_updated = reader.get_holding("NVDA")
    assert rec_updated is not None
    assert rec_updated.avg_entry_price == pytest.approx(125.0)

    with pytest.raises(ValueError, match="single symbol"):
        writer.add_symbols(["AAPL", "MSFT"], avg_entry_price=150.0)
    with pytest.raises(ValueError, match="> 0"):
        writer.add_symbols(["AAPL"], avg_entry_price=-5.0)

    removed, not_found, remaining = writer.remove_symbols(["NVDA", "MISSING"])
    assert removed == ("NVDA",)
    assert not_found == ("MISSING",)
    assert remaining == ()
    assert not path.exists()
    assert reader.load_symbols() == ()


def test_data_paths_and_store_nested_layout(tmp_path: Path) -> None:
    """MarketDataStore persists OHLCV under cache/ohlcv/{tf}/{SYMBOL}_{tf}.{ext}."""
    paths = dl.DataPaths.from_root(tmp_path)
    assert paths.watchlist == tmp_path / "state" / "watchlist.json"
    assert paths.holdings == tmp_path / "state" / "holdings.json"
    assert paths.earnings_calendar == tmp_path / "cache" / "earnings_calendar.json"
    assert paths.news_cache == tmp_path / "cache" / "news_cache.json"
    assert paths.ohlcv_path("nvda", "1h", "parquet") == (
        tmp_path / "cache" / "ohlcv" / "1h" / "NVDA_1h.parquet"
    )

    store = dl.MarketDataStore(data_dir=tmp_path, file_format="csv")
    df = pd.DataFrame(
        {
            "open": [100.0, 101.0],
            "high": [101.0, 102.0],
            "low": [99.0, 100.0],
            "close": [100.5, 101.5],
            "volume": [1000.0, 1200.0],
        },
        index=pd.DatetimeIndex(
            ["2026-01-02T14:30:00Z", "2026-01-02T15:30:00Z"],
            name="timestamp",
        ),
    )
    saved = store.save("NVDA", "1h", df)
    assert saved == tmp_path / "cache" / "ohlcv" / "1h" / "NVDA_1h.csv"
    assert saved.exists()
    assert store.list_cached_files("1h") == [saved]
    assert store.list_cached_files("1d") == []


def test_migrate_legacy_data_layout_idempotent_and_safe(tmp_path: Path) -> None:
    """migrate_legacy_data_layout moves flat files safely without overwriting destinations."""
    # Create legacy flat files
    (tmp_path / "watchlist.json").write_text('{"added": ["NVDA"]}', encoding="utf-8")
    (tmp_path / "news_cache.json").write_text("{}", encoding="utf-8")
    (tmp_path / "NVDA_1h.parquet").write_bytes(b"legacy-nvda")
    (tmp_path / "SPY_1d.csv").write_text("timestamp,open,high,low,close,volume\n", encoding="utf-8")
    # Pre-existing destination must NOT be overwritten
    existing_wl = tmp_path / "state" / "holdings.json"
    existing_wl.parent.mkdir(parents=True, exist_ok=True)
    existing_wl.write_text('{"new": true}', encoding="utf-8")
    (tmp_path / "holdings.json").write_text('{"old": true}', encoding="utf-8")

    # Dry-run leaves disk untouched
    dry = dl.migrate_legacy_data_layout(tmp_path, dry_run=True)
    assert dry.dry_run is True
    assert len(dry.moved) == 4
    assert len(dry.skipped) == 1
    assert dry.errors == ()
    assert (tmp_path / "watchlist.json").exists()

    # Real run moves files and preserves existing destination
    real = dl.migrate_legacy_data_layout(tmp_path, dry_run=False)
    assert real.dry_run is False
    assert len(real.moved) == 4
    assert len(real.skipped) == 1
    assert real.errors == ()
    assert (tmp_path / "state" / "watchlist.json").exists()
    assert (tmp_path / "cache" / "news_cache.json").exists()
    assert (tmp_path / "cache" / "ohlcv" / "1h" / "NVDA_1h.parquet").read_bytes() == b"legacy-nvda"
    assert (tmp_path / "cache" / "ohlcv" / "1d" / "SPY_1d.csv").exists()
    assert existing_wl.read_text(encoding="utf-8") == '{"new": true}'
    assert (tmp_path / "holdings.json").exists()

    # Second run only skips the conflicting holdings.json
    second = dl.migrate_legacy_data_layout(tmp_path, dry_run=False)
    assert second.moved == ()
    assert len(second.skipped) == 1


def test_market_data_store_prune_unused(tmp_path: Path) -> None:
    """prune_unused deletes only stale unprotected OHLCV files and orphaned temp/corrupt artifacts."""
    import os

    store = dl.MarketDataStore(data_dir=tmp_path, file_format="csv")
    df = pd.DataFrame(
        {
            "open": [100.0],
            "high": [101.0],
            "low": [99.0],
            "close": [100.5],
            "volume": [1000.0],
        },
        index=pd.DatetimeIndex(["2026-01-02T14:30:00Z"], name="timestamp"),
    )

    p_keep = store.save("NVDA", "1h", df)
    p_recent_unused = store.save("AAPL", "1h", df)
    p_old_unused = store.save("OLD", "1h", df)
    p_old_corrupt = p_old_unused.with_name("OLD_1h.csv.corrupt.12345")
    p_old_corrupt.write_text("bad", encoding="utf-8")
    p_fresh_tmp = p_old_unused.with_name(".OLD_1h.csv.tmp.999")
    p_fresh_tmp.write_text("tmp", encoding="utf-8")

    now_ts = 1_800_000_000.0
    old_ts = now_ts - 45 * 86400.0
    recent_ts = now_ts - 2 * 86400.0
    very_fresh_ts = now_ts - 3600.0

    for p in (p_keep, p_old_unused, p_old_corrupt):
        os.utime(p, (old_ts, old_ts))
    os.utime(p_recent_unused, (recent_ts, recent_ts))
    os.utime(p_fresh_tmp, (very_fresh_ts, very_fresh_ts))

    dry = store.prune_unused({"NVDA"}, max_age_days=30, dry_run=True, now_ts=now_ts)
    assert dry.dry_run is True
    assert set(dry.removed) == {p_old_unused, p_old_corrupt}
    assert p_old_unused.exists()

    real = store.prune_unused({"NVDA"}, max_age_days=30, dry_run=False, now_ts=now_ts)
    assert set(real.removed) == {p_old_unused, p_old_corrupt}
    assert not p_old_unused.exists()
    assert not p_old_corrupt.exists()
    assert p_keep.exists()
    assert p_recent_unused.exists()
    assert p_fresh_tmp.exists()


def test_data_cli_migrate_and_prune_dry_run_flags(tmp_path: Path) -> None:
    """CLI --prune --dry-run must not mutate disk; --prune-days < 0 exits cleanly with code 2."""
    from radar.data import cli as data_cli

    legacy_wl = tmp_path / "watchlist.json"
    legacy_wl.write_text('{"added": ["NVDA"]}', encoding="utf-8")

    # --prune --dry-run must NOT auto-migrate legacy files
    prune_dry_args = data_cli.build_parser().parse_args(
        ["--data-dir", str(tmp_path), "--prune", "--dry-run"]
    )
    assert data_cli.run_from_args(prune_dry_args) == 0
    assert legacy_wl.exists()
    assert not (tmp_path / "state" / "watchlist.json").exists()

    # --prune-days < 0 exits with code 2
    bad_args = data_cli.build_parser().parse_args(
        ["--data-dir", str(tmp_path), "--prune", "--prune-days", "-1"]
    )
    with pytest.raises(SystemExit) as exc_info:
        data_cli.run_from_args(bad_args)
    assert exc_info.value.code == 2

    # --migrate moves legacy file cleanly
    migrate_args = data_cli.build_parser().parse_args(
        ["--data-dir", str(tmp_path), "--migrate"]
    )
    assert data_cli.run_from_args(migrate_args) == 0
    assert not legacy_wl.exists()
    assert (tmp_path / "state" / "watchlist.json").exists()

