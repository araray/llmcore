"""Context discovery shares bounded results without mixing provider instances."""

import asyncio
from types import SimpleNamespace

import pytest

from llmcore.exceptions import ConfigError
from llmcore.memory import context_catalog
from llmcore.memory.manager import MemoryManager


class Provider:
    def __init__(self, window):
        self.window = window
        self.calls = 0

    async def get_models_details(self):
        self.calls += 1
        await asyncio.sleep(0)
        return [SimpleNamespace(id="shared", context_length=self.window)]

    def get_max_context_length(self, model):
        return 4096


@pytest.mark.asyncio
async def test_context_preparation_coalesces_per_instance_and_refreshes_after_ttl(monkeypatch):
    now = [10]
    monkeypatch.setattr(context_catalog, "monotonic", lambda: now[0])
    manager = MemoryManager({"context_management": {"model_catalog_ttl_ms": 600}}, None, None, None)
    alpha, beta = Provider(16384), Provider(32768)
    results = await asyncio.gather(*(
        manager._get_precise_context_length(provider, "shared") for provider in (alpha, beta, alpha, beta)
    ))
    assert results == [16384, 32768, 16384, 32768]
    assert alpha.calls == beta.calls == 1

    alpha.window = 24576
    assert await manager._get_precise_context_length(alpha, "shared") == 16384
    now[0] += 1
    assert await manager._get_precise_context_length(alpha, "shared") == 24576
    assert alpha.calls == 2 and beta.calls == 1
    assert await manager._get_precise_context_length(alpha, "unknown") == 4096
    assert alpha.calls == 2


@pytest.mark.asyncio
async def test_catalog_timeout_shares_fallback_and_does_not_cache_a_cancelled_call(monkeypatch):
    now = [10]
    monkeypatch.setattr(context_catalog, "monotonic", lambda: now[0])
    lookup = context_catalog.ContextCatalog({"model_catalog_timeout_ms": 10})
    blocked = asyncio.Event()
    entered = asyncio.Event()

    class SlowProvider(Provider):
        async def get_models_details(self):
            self.calls += 1
            entered.set()
            await blocked.wait()
            return [SimpleNamespace(id="shared", context_length=self.window)]

    provider = SlowProvider(8192)
    cancelled = asyncio.create_task(lookup.windows(provider))
    await entered.wait()
    cancelled.cancel()
    with pytest.raises(asyncio.CancelledError):
        await cancelled
    assert await lookup.windows(provider) == (None, False)
    assert await lookup.windows(provider) == (None, True)
    assert provider.calls == 2

    now[0] += 16
    blocked.set()
    assert await lookup.windows(provider) == ({"shared": 8192}, False)
    assert provider.calls == 3


@pytest.mark.asyncio
async def test_zero_ttl_keeps_model_discovery_uncached():
    lookup = context_catalog.ContextCatalog({"model_catalog_ttl_ms": 0})
    provider = Provider(8192)
    assert await lookup.windows(provider) == ({"shared": 8192}, False)
    provider.window = 16384
    assert await lookup.windows(provider) == ({"shared": 16384}, False)


@pytest.mark.parametrize("settings", [
    {"model_catalog_timeout_ms": 0}, {"model_catalog_ttl_ms": -1}, {"model_catalog_ttl_ms": True},
])
def test_invalid_catalog_settings_are_rejected(settings):
    with pytest.raises(ConfigError, match="catalog TTL"):
        context_catalog.ContextCatalog(settings)
