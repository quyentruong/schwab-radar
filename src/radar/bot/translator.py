"""Native discord.py app_commands.Translator for English and Vietnamese."""

from __future__ import annotations

import discord
from discord import app_commands

from radar.i18n import t


def _discord_locale_to_lang(locale: discord.Locale) -> str | None:
    """Map supported Discord client locales to ``'en'`` or ``'vi'``."""
    if locale == discord.Locale.vietnamese:
        return "vi"
    if locale in (discord.Locale.american_english, discord.Locale.british_english):
        return "en"
    return None


class RadarCommandTranslator(app_commands.Translator):
    """Translates slash command descriptions, parameters, and choices via ``radar.i18n``."""

    async def translate(
        self,
        string: app_commands.locale_str,
        locale: discord.Locale,
        context: app_commands.TranslationContextTypes,
    ) -> str | None:
        lang = _discord_locale_to_lang(locale)
        if lang is None:
            return None
        key = string.extras.get("key")
        if not isinstance(key, str) or not key:
            return None
        translated = t(key, lang=lang)
        # Discord enforces max 100 characters for command/parameter/choice labels.
        return translated[:100]
