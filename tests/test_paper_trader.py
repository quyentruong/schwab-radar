"""Unit tests for Alpaca Paper Auto-Trading execution and risk guards."""

from __future__ import annotations

from unittest.mock import MagicMock

import pandas as pd
import pytest

import radar.data as dl
import radar.execution as pt
import radar.execution.alpaca_paper as pt_impl


def _make_response(status_code: int = 200, json_data: object = None, text: str = "") -> MagicMock:
    resp = MagicMock()
    resp.status_code = status_code
    resp.text = text
    resp.headers = {}
    if json_data is not None:
        resp.json.return_value = json_data
    else:
        resp.json.side_effect = ValueError("No JSON")
    return resp


def _alpaca_cfg(trading_url: str = dl.ALPACA_PAPER_TRADING_BASE_URL) -> dl.AlpacaConfig:
    return dl.AlpacaConfig(
        api_key="PK_TEST_KEY",
        api_secret="SK_TEST_SECRET",
        trading_base_url=trading_url,
    )


def _sample_snapshot(
    *,
    equity: float = 100_000.0,
    cash: float = 50_000.0,
    positions: dict[str, pt.PaperPosition] | None = None,
    open_order_symbols: frozenset[str] = frozenset(),
) -> pt.PaperAccountSnapshot:
    return pt.PaperAccountSnapshot(
        equity=equity,
        cash=cash,
        buying_power=cash,
        last_equity=equity,
        daily_pnl=0.0,
        daily_pnl_pct=0.0,
        positions=positions or {},
        open_order_symbols=open_order_symbols,
    )


def test_hard_paper_only_guard_blocks_live_alpaca_url() -> None:
    live_cfg = _alpaca_cfg(trading_url="https://api.alpaca.markets")
    with pytest.raises(dl.ConfigurationError, match="Safety guard"):
        pt.AlpacaPaperTrader(
            alpaca_config=live_cfg,
            trading_config=pt.PaperTradingConfig(enabled=True),
        )


def test_execute_buy_default_2000_notional_and_fractional_fallback() -> None:
    session = MagicMock()
    session.request.side_effect = [
        _make_response(422, {"message": "asset NVDA is not fractionable"}),
        _make_response(200, {"id": "ord-123", "status": "accepted", "qty": "15"}),
    ]
    trader = pt.AlpacaPaperTrader(
        alpaca_config=_alpaca_cfg(),
        trading_config=pt.PaperTradingConfig(enabled=True, fill_poll_timeout_seconds=0.0),
        session=session,
    )
    snap = _sample_snapshot(equity=100_000.0, cash=25_000.0)
    bar_ts = pd.Timestamp("2026-12-16T15:30:00Z")

    res = trader.execute_buy(
        symbol="NVDA",
        bar_timestamp=bar_ts,
        reference_price=130.0,
        snapshot=snap,
    )

    assert res.executed is True
    assert res.action == "BUY_SUBMITTED"
    assert res.order_id == "ord-123"
    assert res.qty == 15.0
    assert res.notional == 1950.0  # 15 * 130
    first_body = session.request.call_args_list[0].kwargs["json"]
    second_body = session.request.call_args_list[1].kwargs["json"]
    assert first_body["notional"] == "2000.0"
    assert second_body["qty"] == "15"
    assert first_body["client_order_id"] == pt.build_client_order_id("NVDA", "BUY", bar_ts)


def test_execute_buy_risk_guards_and_dry_run() -> None:
    session = MagicMock()
    trader = pt.AlpacaPaperTrader(
        alpaca_config=_alpaca_cfg(),
        trading_config=pt.PaperTradingConfig(enabled=True, max_open_positions=2, min_cash_reserve_pct=0.10),
        session=session,
    )
    bar_ts = pd.Timestamp("2026-12-16T15:30:00Z")

    # 1. Duplicate holding skipped
    snap_holding = _sample_snapshot(
        positions={
            "NVDA": pt.PaperPosition("NVDA", 10.0, 1300.0, 125.0, 130.0, 50.0, 0.04),
        }
    )
    r1 = trader.execute_buy(symbol="NVDA", bar_timestamp=bar_ts, snapshot=snap_holding)
    assert r1.action == "SKIPPED"
    assert "Already holding" in (r1.reason or "")

    # 2. Pending open order skipped
    snap_pending = _sample_snapshot(open_order_symbols=frozenset({"QQQ"}))
    r2 = trader.execute_buy(symbol="QQQ", bar_timestamp=bar_ts, snapshot=snap_pending)
    assert r2.action == "SKIPPED"
    assert "Pending open order" in (r2.reason or "")

    # 3. Max open positions skipped
    snap_full = _sample_snapshot(
        positions={
            "AAPL": pt.PaperPosition("AAPL", 5.0, 1000.0, 200.0, 200.0, 0.0, 0.0),
            "MSFT": pt.PaperPosition("MSFT", 5.0, 2000.0, 400.0, 400.0, 0.0, 0.0),
        }
    )
    r3 = trader.execute_buy(symbol="NVDA", bar_timestamp=bar_ts, snapshot=snap_full)
    assert r3.action == "SKIPPED"
    assert "Max open positions" in (r3.reason or "")

    # 4. Cash reserve guard skipped (equity=100k, reserve=10k, cash=11k -> spendable 1k < 2k)
    snap_low_cash = _sample_snapshot(equity=100_000.0, cash=11_000.0)
    r4 = trader.execute_buy(symbol="NVDA", bar_timestamp=bar_ts, snapshot=snap_low_cash)
    assert r4.action == "SKIPPED"
    assert "Insufficient cash" in (r4.reason or "")

    # 5. Dry-run never calls API
    dry_trader = pt.AlpacaPaperTrader(
        alpaca_config=_alpaca_cfg(),
        trading_config=pt.PaperTradingConfig(enabled=True, dry_run=True),
        session=session,
    )
    r5 = dry_trader.execute_buy(symbol="NVDA", bar_timestamp=bar_ts, snapshot=_sample_snapshot())
    assert r5.action == "DRY_RUN"
    assert r5.executed is False
    assert session.request.call_count == 0


def test_handle_crash_regime_profitable_only_vs_all() -> None:
    snap = _sample_snapshot(
        positions={
            "NVDA": pt.PaperPosition("NVDA", 10.0, 2200.0, 200.0, 220.0, 200.0, 0.10),   # Profitable -> close
            "AAPL": pt.PaperPosition("AAPL", 10.0, 1800.0, 200.0, 180.0, -200.0, -0.10),  # Losing -> keep
        }
    )
    session = MagicMock()
    session.request.return_value = _make_response(200, {"id": "sell-1", "status": "accepted", "qty": "10"})

    # Default policy: profitable only
    trader_tp = pt.AlpacaPaperTrader(
        alpaca_config=_alpaca_cfg(),
        trading_config=pt.PaperTradingConfig(
            enabled=True,
            crash_exit_policy="profitable",
            fill_poll_timeout_seconds=0.0,
        ),
        session=session,
    )
    bar_ts = pd.Timestamp("2026-12-16T15:30:00Z")
    results_tp = trader_tp.handle_crash_regime(watchlist=("NVDA", "AAPL"), bar_timestamp=bar_ts, snapshot=snap)

    assert len(results_tp) == 1
    assert results_tp[0].symbol == "NVDA"
    assert results_tp[0].action == "CRASH_TP_SUBMITTED"
    assert results_tp[0].executed is True
    assert session.request.call_count == 1
    assert session.request.call_args.kwargs["url"].endswith("/v2/positions/NVDA")

    # Policy "all": liquidate both profitable and losing positions
    session.reset_mock()
    session.request.return_value = _make_response(200, {"id": "sell-any", "status": "accepted", "qty": "10"})
    trader_all = pt.AlpacaPaperTrader(
        alpaca_config=_alpaca_cfg(),
        trading_config=pt.PaperTradingConfig(
            enabled=True,
            crash_exit_policy="all",
            fill_poll_timeout_seconds=0.0,
        ),
        session=session,
    )
    results_all = trader_all.handle_crash_regime(watchlist=("NVDA", "AAPL"), bar_timestamp=bar_ts, snapshot=snap)
    assert [r.symbol for r in results_all] == ["AAPL", "NVDA"]
    assert all(r.executed for r in results_all)


def test_max_open_positions_counts_pending_orders_and_non_fractionable_too_expensive() -> None:
    session = MagicMock()
    trader = pt.AlpacaPaperTrader(
        alpaca_config=_alpaca_cfg(),
        trading_config=pt.PaperTradingConfig(enabled=True, fixed_notional=2000.0, max_open_positions=2),
        session=session,
    )
    bar_ts = pd.Timestamp("2026-12-16T15:30:00Z")

    # 1 position + 1 pending open order = 2 effective positions -> blocks new BUY for MSFT
    snap = _sample_snapshot(
        positions={"AAPL": pt.PaperPosition("AAPL", 5.0, 1000.0, 200.0, 200.0, 0.0, 0.0)},
        open_order_symbols=frozenset({"NVDA"}),
    )
    res_cap = trader.execute_buy(symbol="MSFT", bar_timestamp=bar_ts, snapshot=snap)
    assert res_cap.action == "SKIPPED"
    assert "Max open positions/orders" in (res_cap.reason or "")

    # Non-fractionable stock whose 1 share ($2,500) exceeds notional ($2,000) -> clear SKIPPED reason
    session.request.return_value = _make_response(422, {"message": "asset BKNG is not fractionable"})
    res_expensive = trader.execute_buy(
        symbol="BKNG",
        bar_timestamp=bar_ts,
        reference_price=2500.0,
        snapshot=_sample_snapshot(),
    )
    assert res_expensive.action == "SKIPPED"
    assert "exceeds target notional" in (res_expensive.reason or "")


def test_paper_trader_auth_fail_fast_429_retry_and_invalid_json(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(pt_impl.time, "sleep", lambda _s: None)
    session = MagicMock()
    trader = pt.AlpacaPaperTrader(
        alpaca_config=_alpaca_cfg(),
        trading_config=pt.PaperTradingConfig(enabled=True),
        session=session,
        max_retries=3,
    )
    bar_ts = pd.Timestamp("2026-12-16T15:30:00Z")

    # HTTP 401 fail-fast (1 attempt, no retry) -> captured in FAILED or handle_crash_regime
    session.request.return_value = _make_response(401, {"message": "Invalid credentials"})
    crash_res = trader.handle_crash_regime(watchlist=("NVDA",), bar_timestamp=bar_ts, snapshot=None)
    assert len(crash_res) == 1
    assert crash_res[0].action == "FAILED"
    assert "authentication rejected" in (crash_res[0].reason or "").lower()
    assert session.request.call_count == 1

    # HTTP 429 retries and handles invalid JSON on 200 OK cleanly
    session.reset_mock()
    bad_json_resp = _make_response(200, None, "<html>bad gateway</html>")
    session.request.side_effect = [
        _make_response(429, text="rate limited"),
        bad_json_resp,
    ]
    res_bad_json = trader.execute_buy(
        symbol="NVDA",
        bar_timestamp=bar_ts,
        snapshot=_sample_snapshot(),
    )
    assert res_bad_json.action == "FAILED"
    assert "Invalid JSON" in (res_bad_json.reason or "")
    assert session.request.call_count == 2


def test_execute_buy_polls_for_fill_avg_price(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(pt_impl.time, "sleep", lambda _s: None)
    session = MagicMock()
    session.request.side_effect = [
        _make_response(200, {"id": "ord-fill-1", "status": "accepted", "notional": "2000"}),
        _make_response(200, {"id": "ord-fill-1", "status": "new"}),
        _make_response(
            200,
            {
                "id": "ord-fill-1",
                "status": "filled",
                "filled_qty": "8.1426",
                "filled_avg_price": "245.62",
            },
        ),
    ]
    trader = pt.AlpacaPaperTrader(
        alpaca_config=_alpaca_cfg(),
        trading_config=pt.PaperTradingConfig(
            enabled=True,
            fill_poll_timeout_seconds=5.0,
            fill_poll_interval_seconds=0.1,
        ),
        session=session,
    )
    res = trader.execute_buy(
        symbol="NVDA",
        bar_timestamp=pd.Timestamp("2026-12-16T15:30:00Z"),
        reference_price=245.50,
        snapshot=_sample_snapshot(equity=100_000.0, cash=25_000.0),
    )

    assert res.executed is True
    assert res.action == "BUY_SUBMITTED"
    assert res.status == "filled"
    assert res.filled_avg_price == pytest.approx(245.62)
    assert res.filled_qty == pytest.approx(8.1426)
    assert res.qty == pytest.approx(8.1426)
    assert res.reference_price == pytest.approx(245.50)
    assert res.notional == pytest.approx(round(8.1426 * 245.62, 2))
    assert "Filled Paper BUY" in (res.reason or "")
    assert "245.62" in (res.reason or "")
    assert session.request.call_count == 3
    assert session.request.call_args_list[2].kwargs["method"] == "GET"
    assert session.request.call_args_list[2].kwargs["url"].endswith("/v2/orders/ord-fill-1")


def test_execute_buy_fill_poll_timeout_and_error_fail_open(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(pt_impl.time, "sleep", lambda _s: None)
    clock = {"t": 0.0}

    def _fake_monotonic() -> float:
        clock["t"] += 0.6
        return clock["t"]

    monkeypatch.setattr(pt_impl.time, "monotonic", _fake_monotonic)

    # 1. Timeout while still accepted -> keeps submitted result without failing
    session = MagicMock()
    session.request.side_effect = [
        _make_response(200, {"id": "ord-slow", "status": "accepted", "notional": "2000"}),
        _make_response(200, {"id": "ord-slow", "status": "accepted", "notional": "2000"}),
        _make_response(200, {"id": "ord-slow", "status": "accepted", "notional": "2000"}),
    ]
    trader = pt.AlpacaPaperTrader(
        alpaca_config=_alpaca_cfg(),
        trading_config=pt.PaperTradingConfig(
            enabled=True,
            fill_poll_timeout_seconds=1.0,
            fill_poll_interval_seconds=0.5,
        ),
        session=session,
    )
    res_timeout = trader.execute_buy(
        symbol="AAPL",
        bar_timestamp=pd.Timestamp("2026-12-16T15:30:00Z"),
        reference_price=210.0,
        snapshot=_sample_snapshot(),
    )
    assert res_timeout.executed is True
    assert res_timeout.status == "accepted"
    assert res_timeout.filled_avg_price is None
    assert res_timeout.reference_price == pytest.approx(210.0)

    # 2. HTTP error during fill poll -> fail-open, still returns executed=True
    clock["t"] = 0.0
    session.reset_mock()
    session.request.side_effect = [
        _make_response(200, {"id": "ord-err", "status": "accepted", "notional": "2000"}),
        _make_response(500, {"message": "temporary error"}),
    ]
    res_err = trader.execute_buy(
        symbol="MSFT",
        bar_timestamp=pd.Timestamp("2026-12-16T15:30:00Z"),
        reference_price=420.0,
        snapshot=_sample_snapshot(),
    )
    assert res_err.executed is True
    assert res_err.action == "BUY_SUBMITTED"
    assert res_err.status == "accepted"
    assert res_err.filled_avg_price is None


def test_execute_exit_polls_for_fill_avg_price(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(pt_impl.time, "sleep", lambda _s: None)
    session = MagicMock()
    session.request.side_effect = [
        _make_response(200, {"id": "sell-fill-1", "status": "accepted", "qty": "10"}),
        _make_response(
            200,
            {
                "id": "sell-fill-1",
                "status": "filled",
                "filled_qty": "10",
                "filled_avg_price": "221.40",
            },
        ),
    ]
    trader = pt.AlpacaPaperTrader(
        alpaca_config=_alpaca_cfg(),
        trading_config=pt.PaperTradingConfig(
            enabled=True,
            fill_poll_timeout_seconds=4.0,
            fill_poll_interval_seconds=0.1,
        ),
        session=session,
    )
    snap = _sample_snapshot(
        positions={
            "NVDA": pt.PaperPosition("NVDA", 10.0, 2200.0, 200.0, 220.0, 200.0, 0.10),
        }
    )
    res = trader.execute_exit(
        symbol="NVDA",
        bar_timestamp=pd.Timestamp("2026-12-16T15:30:00Z"),
        snapshot=snap,
    )
    assert res is not None
    assert res.executed is True
    assert res.status == "filled"
    assert res.filled_avg_price == pytest.approx(221.40)
    assert res.filled_qty == pytest.approx(10.0)
    assert res.reference_price == pytest.approx(220.0)
    assert res.notional == pytest.approx(2214.0)


def test_execute_buy_and_exit_unfilled_terminal_status_marks_failed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(pt_impl.time, "sleep", lambda _s: None)
    session = MagicMock()
    session.request.side_effect = [
        _make_response(200, {"id": "ord-rej", "status": "accepted", "notional": "2000"}),
        _make_response(200, {"id": "ord-rej", "status": "rejected"}),
    ]
    trader = pt.AlpacaPaperTrader(
        alpaca_config=_alpaca_cfg(),
        trading_config=pt.PaperTradingConfig(
            enabled=True,
            fill_poll_timeout_seconds=4.0,
            fill_poll_interval_seconds=0.1,
        ),
        session=session,
    )
    snap = _sample_snapshot(
        equity=100_000.0,
        cash=25_000.0,
        positions={
            "NVDA": pt.PaperPosition("NVDA", 10.0, 2200.0, 200.0, 220.0, 200.0, 0.10),
        },
    )
    buy_res = trader.execute_buy(
        symbol="AAPL",
        bar_timestamp=pd.Timestamp("2026-12-16T15:30:00Z"),
        reference_price=210.0,
        snapshot=snap,
    )
    assert buy_res.action == "FAILED"
    assert buy_res.executed is False
    assert buy_res.status == "rejected"
    assert buy_res.account_cash == pytest.approx(25_000.0)
    assert buy_res.open_positions_count == 1
    assert "rejected" in (buy_res.reason or "").lower()

    session.reset_mock()
    session.request.side_effect = [
        _make_response(200, {"id": "sell-can", "status": "accepted", "qty": "10"}),
        _make_response(200, {"id": "sell-can", "status": "canceled"}),
    ]
    exit_res = trader.execute_exit(
        symbol="NVDA",
        bar_timestamp=pd.Timestamp("2026-12-16T15:30:00Z"),
        snapshot=snap,
    )
    assert exit_res is not None
    assert exit_res.action == "FAILED"
    assert exit_res.executed is False
    assert exit_res.status == "canceled"
    assert exit_res.account_cash == pytest.approx(25_000.0)
    assert exit_res.open_positions_count == 1
    assert "canceled" in (exit_res.reason or "").lower()
