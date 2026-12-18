"""Native discord.py app_commands.Translator for English and Vietnamese."""

from __future__ import annotations

from collections.abc import Callable

import discord
from discord import app_commands

from radar.i18n import SUPPORTED_LANGUAGES, normalize_language_mode, t


def _discord_locale_to_lang(locale: discord.Locale) -> str | None:
    """Map supported Discord client locales to ``'en'`` or ``'vi'``."""
    if locale == discord.Locale.vietnamese:
        return "vi"
    if locale in (discord.Locale.american_english, discord.Locale.british_english):
        return "en"
    return None


class RadarCommandTranslator(app_commands.Translator):
    """Translates slash command descriptions, parameters, and choices via ``radar.i18n``.

    When ``mode_provider`` returns ``'en'`` or ``'vi'``, that fixed language is
    returned for every Discord client locale so switching ``/language`` updates
    slash command descriptions on re-sync even if the user's Discord UI locale
    differs. When it returns ``'auto'``, translations follow each client locale.
    """

    def __init__(self, *, mode_provider: Callable[[], str] | None = None) -> None:
        super().__init__()
        self._mode_provider = mode_provider

    async def translate(
        self,
        string: app_commands.locale_str,
        locale: discord.Locale,
        context: app_commands.TranslationContextTypes,
    ) -> str | None:
        key = string.extras.get("key")
        if not isinstance(key, str) or not key:
            return None

        mode = "auto"
        if self._mode_provider is not None:
            mode = normalize_language_mode(self._mode_provider(), default="auto")

        if mode in SUPPORTED_LANGUAGES:
            lang = mode
        else:
            detected = _discord_locale_to_lang(locale)
            if detected is None:
                return None
            lang = detected

        translated = t(key, lang=lang)
        # Discord enforces max 100 characters for command/parameter/choice labels.
        return translated[:100]
