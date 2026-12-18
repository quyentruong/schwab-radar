"""Instance process lock, secret collection, and preflight checks."""

from __future__ import annotations

import contextlib
import os
from datetime import datetime
from pathlib import Path
from typing import Any, Iterator, Sequence

try:
    import fcntl
except ImportError:  # pragma: no cover - non-POSIX fallback
    fcntl = None  # type: ignore[assignment]

from radar.data import (
    TIMEZONE_ET,
    MarketDataStore,
    get_refresh_token_remaining,
)
from radar.execution import AlpacaPaperTrader
from radar.scanner.models import ScannerConfig
from radar.telemetry import DEFAULT_LOG_DIR, redact_secrets


@contextlib.contextmanager
def _acquire_instance_lock(lock_path: Path) -> Iterator[None]:
    """Ensure only one daemon instance runs per lock file via non-blocking ``flock``."""
    if fcntl is None:  # pragma: no cover
        yield
        return

    lock_path.parent.mkdir(parents=True, exist_ok=True)
    fh = lock_path.open("a+", encoding="utf-8")
    try:
        try:
            fcntl.flock(fh.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            raise RuntimeError(
                f"Another scanner instance is already running (lock held: '{lock_path}')."
            ) from exc
        fh.seek(0)
        fh.truncate(0)
        fh.write(f"{os.getpid()}\n")
        fh.flush()
        yield
    finally:
        try:
            fcntl.flock(fh.fileno(), fcntl.LOCK_UN)
        except OSError:
            pass
        fh.close()


def _collect_env_secrets(extra: Sequence[str] = ()) -> tuple[str, ...]:
    secrets = list(extra)
    for var_name in (
        "APP_KEY",
        "APP_SECRET",
        "ALPACA_API_KEY",
        "ALPACA_API_SECRET",
        "DISCORD_WEBHOOK_URL",
        "DISCORD_BOT_TOKEN",
    ):
        val = (os.getenv(var_name) or "").strip()
        if val:
            secrets.append(val)
    return tuple(dict.fromkeys(s for s in secrets if s))


def run_preflight_checks(
    *,
    config: ScannerConfig,
    loader: Any,
    paper_trader: AlpacaPaperTrader | None,
) -> bool:
    """Validate environment, permissions, timezone, API connectivity, and cache readiness."""
    checks: list[tuple[str, str, str]] = []
    all_ok = True

    def add(status: str, name: str, detail: str) -> None:
        nonlocal all_ok
        if status == "FAIL":
            all_ok = False
        checks.append((status, name, detail))

    log_target = (
        config.audit_log_path.parent if config.audit_log_path else DEFAULT_LOG_DIR
    )
    for label, path in (("data_dir", Path(config.data_dir)), ("log_dir", log_target)):
        try:
            path.mkdir(parents=True, exist_ok=True)
            probe = path / f".preflight.{os.getpid()}"
            probe.write_text("ok", encoding="utf-8")
            probe.unlink(missing_ok=True)
            add("PASS", f"Writable {label}", str(path))
        except Exception as exc:
            add("FAIL", f"Writable {label}", f"{path}: {exc}")

    try:
        now_et = datetime.now(TIMEZONE_ET)
        add(
            "PASS",
            "Timezone America/New_York",
            now_et.strftime("%Y-%m-%d %H:%M:%S %Z"),
        )
    except Exception as exc:
        add("FAIL", "Timezone America/New_York", str(exc))

    if config.discord_webhook_url:
        add("PASS", "Discord Webhook", "Configured")
    elif config.dry_run:
        add("WARN", "Discord Webhook", "Not set (allowed in --dry-run)")
    else:
        add("FAIL", "Discord Webhook", "Missing DISCORD_WEBHOOK_URL")

    try:
        quotes = loader.get_realtime_quotes([config.regime_symbol])
        if quotes is None or quotes.empty:
            add(
                "FAIL",
                f"{config.provider.upper()} Quotes",
                f"Empty quote for {config.regime_symbol}",
            )
        else:
            last_p = quotes.iloc[0].get("last_price")
            add(
                "PASS",
                f"{config.provider.upper()} Quotes",
                f"{config.regime_symbol}=${last_p}",
            )

        if config.provider == "schwab":
            rem = get_refresh_token_remaining(getattr(loader, "client", None))
            if rem is not None:
                rem_h = rem.total_seconds() / 3600.0
                if rem_h <= 0:
                    add("FAIL", "Schwab 7-Day Token", "Refresh token expired")
                elif rem_h < config.token_warn_hours:
                    add(
                        "WARN",
                        "Schwab 7-Day Token",
                        f"{rem_h:.1f}h remaining (< {config.token_warn_hours:.0f}h)",
                    )
                else:
                    add(
                        "PASS",
                        "Schwab 7-Day Token",
                        f"{rem_h / 24.0:.1f} days remaining",
                    )
    except Exception as exc:
        add("FAIL", f"{config.provider.upper()} Auth/API", redact_secrets(str(exc)))

    if paper_trader is not None:
        try:
            snap = paper_trader.get_account_snapshot(include_open_orders=False)
            add(
                "PASS",
                "Alpaca Paper Account",
                f"Equity=${snap.equity:,.2f}, Cash=${snap.cash:,.2f}, Positions={len(snap.positions)}",
            )
        except Exception as exc:
            add("FAIL", "Alpaca Paper Account", redact_secrets(str(exc)))

    store = MarketDataStore(data_dir=config.data_dir, file_format=config.file_format)
    spy_cached = store.load(config.regime_symbol, config.timeframe)
    if spy_cached is not None and len(spy_cached) >= config.hmm_min_train_bars:
        add(
            "PASS",
            f"Cache {config.regime_symbol} [{config.timeframe}]",
            f"{len(spy_cached)} bars ready",
        )
    else:
        count = 0 if spy_cached is None else len(spy_cached)
        add(
            "WARN",
            f"Cache {config.regime_symbol} [{config.timeframe}]",
            f"{count} bars cached (will auto-download on first scan)",
        )

    print("\n=== SCHWAB RADAR PREFLIGHT CHECK ===")
    for status, name, detail in checks:
        print(f"[{status:4s}] {name:<28s} : {detail}")
    print(f"Result: {'PASS' if all_ok else 'FAIL'}\n")
    return all_ok
