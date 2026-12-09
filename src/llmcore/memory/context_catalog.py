"""Bound model catalog lookups on the context preparation path."""

import asyncio
import logging
from dataclasses import dataclass, field
from time import monotonic

from ..exceptions import ConfigError

logger = logging.getLogger(__name__)


@dataclass(slots=True)
class _CatalogEntry:
    provider: object
    lock: asyncio.Lock = field(default_factory=asyncio.Lock)
    expires_at: float = 0
    windows: dict[str, int | None] | None = None


class ContextCatalog:
    """Share recent discoveries only within one configured provider instance."""

    def __init__(self, settings):
        ttl = settings.get("model_catalog_ttl_ms", 15000)
        timeout = settings.get("model_catalog_timeout_ms", 1500)
        if type(ttl) is not int or ttl < 0 or type(timeout) is not int or timeout < 1:
            raise ConfigError("Context model catalog TTL must be nonnegative and its timeout must be positive")
        self._ttl = ttl / 1000
        self._timeout = timeout / 1000
        self._entries: dict[int, _CatalogEntry] = {}

    async def windows(self, provider) -> tuple[dict[str, int | None] | None, bool]:
        if not self._ttl:
            return await self._fetch(provider), False
        key = id(provider)
        # Keep the adapter alive with its snapshot so identities cannot be recycled.
        if (entry := self._entries.get(key)) is None:
            entry = self._entries[key] = _CatalogEntry(provider)
        async with entry.lock:
            if monotonic() < entry.expires_at:
                return entry.windows, True
            entry.windows = await self._fetch(provider)
            entry.expires_at = monotonic() + self._ttl
            return entry.windows, False

    async def _fetch(self, provider) -> dict[str, int | None] | None:
        try:
            async with asyncio.timeout(self._timeout):
                details = await provider.get_models_details()
            windows = {}
            for row in details:
                size = row.context_length
                windows.setdefault(row.id, size if type(size) is int and size > 0 else None)
            return windows
        except Exception as exc:
            logger.debug("Model catalog unavailable for context preparation (%s)", type(exc).__name__)
            return None
