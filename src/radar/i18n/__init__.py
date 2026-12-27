"""Lightweight zero-dependency i18n helpers for English and Vietnamese Discord output."""

from __future__ import annotations

import json
import logging
import os
from functools import lru_cache
from pathlib import Path
from types import MappingProxyType
from typing import Mapping

from dotenv import dotenv_values, load_dotenv

logger = logging.getLogger(__name__)

DEFAULT_LANGUAGE: str = "en"
DEFAULT_LANGUAGE_MODE: str = "auto"
SUPPORTED_LANGUAGES: tuple[str, ...] = ("en", "vi")
SUPPORTED_LANGUAGE_MODES: tuple[str, ...] = ("auto", "en", "vi")
DEFAULT_LANGUAGE_STATE_PATH: Path = Path("data/state/language.json")

_LOCALES_DIR = Path(__file__).resolve().parent / "locales"


def normalize_language(raw: str | None, *, default: str = DEFAULT_LANGUAGE) -> str:
    """Normalize a concrete language code to ``'en'`` or ``'vi'``."""
    clean = (raw or "").strip().lower()
    if not clean:
        return default
    if clean == "vi" or clean.startswith("vi-") or clean.startswith("vi_"):
        return "vi"
    if clean == "en" or clean.startswith("en-") or clean.startswith("en_"):
        return "en"
    raise ValueError(
        f"Unsupported language '{raw}'. Expected one of {SUPPORTED_LANGUAGES}."
    )


def normalize_language_mode(
    raw: str | None, *, default: str = DEFAULT_LANGUAGE_MODE
) -> str:
    """Normalize a language mode string to ``'auto'``, ``'en'``, or ``'vi'``."""
    clean = (raw or "").strip().lower()
    if not clean:
        return default
    if clean == "auto":
        return "auto"
    if clean in {"vi", "vietnamese"} or clean.startswith("vi-") or clean.startswith("vi_"):
        return "vi"
    if clean in {"en", "english"} or clean.startswith("en-") or clean.startswith("en_"):
        return "en"
    raise ValueError(
        f"Unsupported language mode '{raw}'. Expected one of {SUPPORTED_LANGUAGE_MODES}."
    )


def load_language_mode_from_env(env_path: str | Path | None = None) -> str:
    """Load ``RADAR_LANG`` from environment or ``.env`` (defaults to ``'auto'``)."""
    raw: str | None
    if env_path is not None:
        env_values = {
            k: (v or "") for k, v in dotenv_values(dotenv_path=env_path).items()
        }
        env_val = os.getenv("RADAR_LANG")
        raw = env_val if env_val is not None else env_values.get("RADAR_LANG")
    else:
        load_dotenv()
        raw = os.getenv("RADAR_LANG")
    return normalize_language_mode(raw, default=DEFAULT_LANGUAGE_MODE)


def _locale_to_lang(locale: object) -> str | None:
    """Extract ``'vi'`` or ``'en'`` from a Discord Locale enum or string."""
    if locale is None:
        return None
    raw_val = getattr(locale, "value", locale)
    text = str(raw_val).strip().lower()
    if text == "vi" or text.startswith("vi-") or text.startswith("vi_"):
        return "vi"
    if text == "en" or text.startswith("en-") or text.startswith("en_"):
        return "en"
    return None


def resolve_effective_language(
    mode: str | None,
    *,
    discord_locale: object = None,
    default: str = DEFAULT_LANGUAGE,
) -> str:
    """Resolve a mode (``auto`` | ``en`` | ``vi``) into a concrete language (``en`` | ``vi``)."""
    clean_mode = normalize_language_mode(mode, default=DEFAULT_LANGUAGE_MODE)
    if clean_mode in SUPPORTED_LANGUAGES:
        return clean_mode
    detected = _locale_to_lang(discord_locale)
    if detected is not None:
        return detected
    return default if default in SUPPORTED_LANGUAGES else DEFAULT_LANGUAGE


@lru_cache(maxsize=len(SUPPORTED_LANGUAGES))
def load_catalog(lang: str) -> Mapping[str, str]:
    """Load and cache a read-only translation catalog for ``lang``."""
    clean_lang = normalize_language(lang)
    path = _LOCALES_DIR / f"{clean_lang}.json"
    raw = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError(f"Locale catalog '{path}' must be a JSON object.")
    return MappingProxyType({str(k): str(v) for k, v in raw.items()})


def t(
    key: str,
    *,
    lang: str = DEFAULT_LANGUAGE,
    **kwargs: object,
) -> str:
    """Translate ``key`` into ``lang`` with safe fallback to English."""
    clean_lang = normalize_language(lang)
    catalog = load_catalog(clean_lang)
    template = catalog.get(key)
    if template is None and clean_lang != DEFAULT_LANGUAGE:
        logger.debug("Missing i18n key '%s' for lang='%s'; falling back to en.", key, clean_lang)
        template = load_catalog(DEFAULT_LANGUAGE).get(key)
    if template is None:
        logger.warning("Unknown i18n key '%s'.", key)
        return key
    if not kwargs:
        return template
    try:
        return template.format(**kwargs)
    except (KeyError, ValueError, IndexError) as exc:
        logger.warning("Failed formatting i18n key '%s' (%s): %s", key, clean_lang, exc)
        return template


def get_regime_label(regime: int, *, lang: str = DEFAULT_LANGUAGE) -> str:
    """Return a localized human-readable HMM regime label."""
    if regime in (0, 1, 2):
        return t(f"regime.label.{regime}", lang=lang)
    return t("regime.label.unknown", lang=lang, regime=regime)


from radar.i18n.store import LanguageState, LanguageStore  # noqa: E402

__all__ = [
    "DEFAULT_LANGUAGE",
    "DEFAULT_LANGUAGE_MODE",
    "DEFAULT_LANGUAGE_STATE_PATH",
    "SUPPORTED_LANGUAGES",
    "SUPPORTED_LANGUAGE_MODES",
    "LanguageState",
    "LanguageStore",
    "get_regime_label",
    "load_catalog",
    "load_language_mode_from_env",
    "normalize_language",
    "normalize_language_mode",
    "resolve_effective_language",
    "t",
]
