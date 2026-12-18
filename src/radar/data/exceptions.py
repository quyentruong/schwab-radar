"""Custom exception hierarchy for market data loading and storage."""

from __future__ import annotations


class DataLoaderError(Exception):
    """Base exception for all data loader errors."""


class ConfigurationError(DataLoaderError):
    """Raised when required environment config or packages are missing."""


class AuthenticationError(DataLoaderError):
    """Raised when API OAuth credentials, API keys, or refresh tokens fail/expire."""


class NetworkConnectionError(DataLoaderError):
    """Raised when network connectivity or request timeouts prevent API calls."""


class APIResponseError(DataLoaderError):
    """Raised when a market data API returns an unexpected HTTP status or payload."""
