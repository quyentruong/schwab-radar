"""Unit tests for sector-based regime mapping and persistent RegimeMapStore."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import pytest
import requests

from radar.data import (
    DEFAULT_REGIME_MODE,
    RegimeMapStore,
    load_regime_mode_from_env,
    lookup_symbol_sector_online,
    map_sector_to_regime_etf,
    normalize_regime_mode,
)


class _DummyResponse:
    def __init__(self, status_code: int, payload: object = None, *, bad_json: bool = False) -> None:
        self.status_code = status_code
        self._payload = payload
        self._bad_json = bad_json

    def json(self) -> object:
        if self._bad_json:
            raise ValueError("Invalid JSON")
        return self._payload


def test_default_regime_mode_is_auto() -> None:
    assert DEFAULT_REGIME_MODE == "auto"
    assert normalize_regime_mode(None) == "auto"
    assert normalize_regime_mode("FIXED") == "fixed"
    with pytest.raises(ValueError):
        normalize_regime_mode("invalid")


def test_load_regime_mode_from_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    env_file = tmp_path / ".env"
    env_file.write_text("REGIME_MODE=fixed\n", encoding="utf-8")
    assert load_regime_mode_from_env(env_path=env_file) == "fixed"

    env_file.write_text("", encoding="utf-8")
    assert load_regime_mode_from_env(env_path=env_file) == "auto"

    monkeypatch.setenv("REGIME_MODE", "fixed")
    assert load_regime_mode_from_env() == "fixed"


def test_map_sector_to_regime_etf_handles_gics_and_yahoo_names() -> None:
    assert map_sector_to_regime_etf("Technology") == "XLK"
    assert map_sector_to_regime_etf("Information Technology") == "XLK"
    assert map_sector_to_regime_etf("Financial Services") == "XLF"
    assert map_sector_to_regime_etf("Financials") == "XLF"
    assert map_sector_to_regime_etf("Industrials") == "XLI"
    assert map_sector_to_regime_etf("Consumer Cyclical") == "XLY"
    assert map_sector_to_regime_etf("Consumer Defensive") == "XLP"
    assert map_sector_to_regime_etf("Basic Materials") == "XLB"
    assert map_sector_to_regime_etf("Health Care") == "XLV"
    assert map_sector_to_regime_etf("Unknown Sector") is None
    assert map_sector_to_regime_etf(None) is None


def test_lookup_symbol_sector_online_success_and_failures() -> None:
    def ok_get(*_args: Any, **_kwargs: Any) -> Any:
        return _DummyResponse(
            200,
            {
                "quotes": [
                    {"symbol": "OTHER", "sectorDisp": "Energy"},
                    {"symbol": "ACME", "sectorDisp": "Industrials"},
                ]
            },
        )

    assert lookup_symbol_sector_online("acme", http_get=ok_get) == "Industrials"

    def err_status(*_args: Any, **_kwargs: Any) -> Any:
        return _DummyResponse(503, None)

    assert lookup_symbol_sector_online("ACME", http_get=err_status) is None

    def timeout_get(*_args: Any, **_kwargs: Any) -> Any:
        raise requests.Timeout("timed out")

    assert lookup_symbol_sector_online("ACME", http_get=timeout_get) is None

    def bad_json_get(*_args: Any, **_kwargs: Any) -> Any:
        return _DummyResponse(200, bad_json=True)

    assert lookup_symbol_sector_online("ACME", http_get=bad_json_get) is None
    assert lookup_symbol_sector_online("BAD!TICKER", http_get=ok_get) is None


def test_regime_map_store_precedence_persistence_and_hot_reload(tmp_path: Path) -> None:
    state_path = tmp_path / "regime_map.json"
    calls: list[str] = []

    def fake_lookup(sym: str) -> str | None:
        calls.append(sym)
        if sym == "NEWCO":
            return "Energy"
        return None

    store_a = RegimeMapStore(state_path=state_path, lookup_fn=fake_lookup)
    store_b = RegimeMapStore(state_path=state_path, lookup_fn=fake_lookup)

    # Built-in mappings resolve without online lookup.
    assert store_a.resolve("FIS").regime_symbol == "XLF"
    assert store_a.resolve("FIS").source == "builtin"
    assert store_a.resolve("BA").regime_symbol == "XLI"
    assert store_a.resolve("SCHD").regime_symbol == "SPY"
    assert store_a.resolve("NVDA").regime_symbol == "XLK"
    assert calls == []

    # Fixed mode always returns default_regime.
    fixed = store_a.resolve("FIS", default_regime="QQQ", regime_mode="fixed")
    assert fixed.regime_symbol == "QQQ"
    assert fixed.source == "fixed"

    # Auto-discovery caches matched symbol once and falls back for unknown.
    resolved = store_a.resolve_many(["NEWCO", "NOSEC"], auto_discover=True)
    assert resolved["NEWCO"].regime_symbol == "XLE"
    assert resolved["NEWCO"].source == "discovered"
    assert resolved["NOSEC"].regime_symbol == "SPY"
    assert resolved["NOSEC"].source == "fallback"
    assert calls == ["NEWCO", "NOSEC"]

    # Second resolve uses disk cache for NEWCO without re-querying.
    calls.clear()
    assert store_b.resolve("NEWCO", auto_discover=True).regime_symbol == "XLE"
    assert calls == []

    # Override beats built-in & discovered and hot-reloads in another store instance.
    ov = store_a.set_override("NVDA", "SMH", updated_by="discord:123")
    assert ov.regime_symbol == "SMH"
    assert ov.source == "override"
    # Ensure mtime changes on fast filesystems.
    st = state_path.stat()
    os.utime(state_path, ns=(st.st_atime_ns, st.st_mtime_ns + 1_000_000))
    assert store_b.resolve("NVDA").regime_symbol == "SMH"
    assert store_b.resolve("NVDA").source == "override"

    # Clearing override reverts NVDA back to built-in XLK.
    assert store_a.clear_override("NVDA", updated_by="discord:123") is True
    assert store_a.clear_override("NVDA") is False
    st2 = state_path.stat()
    os.utime(state_path, ns=(st2.st_atime_ns, st2.st_mtime_ns + 1_000_000))
    assert store_b.resolve("NVDA").regime_symbol == "XLK"
    assert store_b.resolve("NVDA").source == "builtin"


def test_regime_map_store_negative_cache_skips_repeat_lookup_and_invalid_env_raises_config_error(
    tmp_path: Path,
) -> None:
    from radar.data import ConfigurationError

    bad_env = tmp_path / ".env"
    bad_env.write_text("REGIME_MODE=bogus\n", encoding="utf-8")
    with pytest.raises(ConfigurationError):
        load_regime_mode_from_env(env_path=bad_env)

    calls: list[str] = []

    def fail_lookup(sym: str) -> str | None:
        calls.append(sym)
        return None

    store = RegimeMapStore(
        state_path=tmp_path / "regime_map.json",
        lookup_fn=fail_lookup,
        negative_cache_ttl_seconds=60.0,
    )
    first = store.resolve("ASST", auto_discover=True)
    second = store.resolve("ASST", auto_discover=True)
    assert first.regime_symbol == "SPY"
    assert first.source == "fallback"
    assert second.regime_symbol == "SPY"
    assert second.source == "fallback"
    assert calls == ["ASST"]  # Second call served from negative TTL cache.

    # Setting an override clears negative cache entry cleanly.
    store.set_override("ASST", "QQQ")
    assert store.resolve("ASST", auto_discover=True).regime_symbol == "QQQ"
