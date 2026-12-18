"""Factory function to create the configured market data loader."""

from __future__ import annotations

from pathlib import Path

from radar.data.alpaca import AlpacaDataLoader
from radar.data.config import (
    load_alpaca_config_from_env,
    load_config_from_env,
    resolve_data_provider,
)
from radar.data.schwab import SchwabDataLoader, create_schwab_client
from radar.data.store import MarketDataStore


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
