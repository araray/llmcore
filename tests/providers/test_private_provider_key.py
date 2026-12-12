"""The host credential resolver does not put returned keys into provider config exports."""

import asyncio
import threading
from types import SimpleNamespace

import pytest
from confy.loader import Config

from llmcore.api import LLMCore
from llmcore.exceptions import ConfigError
from llmcore.providers.manager import PROVIDER_MAP, ProviderManager


class KeyedProvider:
    def __init__(self, settings, *, log_raw_payloads=False):
        self.key = settings.get("api_key")
        if not self.key:
            raise ConfigError("Missing key")
        if settings.get("fail"):
            raise RuntimeError(f"Unexpected provider error containing {self.key}")


def test_private_key_has_resolver_precedence_and_never_enters_config(monkeypatch):
    monkeypatch.setitem(PROVIDER_MAP, "keyed", KeyedProvider)
    monkeypatch.setenv("BACKUP_KEY", "env-test-value")
    config = Config(defaults={
        "llmcore": {"default_provider": "keyed"},
        "providers": {
            "keyed": {"base_url": "https://example.invalid"},
            "backup": {"type": "keyed", "api_key_env_var": "BACKUP_KEY"},
        },
    })
    before = config.as_dict()
    lookups = []

    def resolve(name, kind, settings):
        lookups.append((name, kind, dict(settings)))
        return "keyring-test-value"

    manager = ProviderManager(config, api_key_resolver=resolve)
    assert lookups == [("keyed", "keyed", {"base_url": "https://example.invalid"})]
    assert manager.get_provider("keyed").key == "keyring-test-value"
    assert manager.get_provider("backup").key == "env-test-value"
    assert config.as_dict() == before


def test_missing_provider_can_load_later_without_replacing_clients(monkeypatch, caplog):
    monkeypatch.setitem(PROVIDER_MAP, "keyed", KeyedProvider)
    config = Config(defaults={
        "llmcore": {"default_provider": "keyed"},
        "providers": {
            "keyed": {"api_key": "configured-test-value"},
            "added": {"type": "keyed"},
            "broken": {"type": "keyed", "fail": True},
        },
    })
    manager = ProviderManager(config)
    original = manager.get_provider("keyed")
    assert manager.get_available_providers() == ["keyed"]
    assert not manager.ensure_configured_provider("unknown")
    assert manager.ensure_configured_provider("added", api_key_resolver=lambda *_: "keyring-test-value")
    added = manager.get_provider("added")
    assert added.key == "keyring-test-value"
    assert manager.ensure_configured_provider("added", api_key_resolver=lambda *_: "old-test-value")
    assert manager.get_provider("added") is added
    assert manager.get_provider("keyed") is original
    assert not manager.ensure_configured_provider("broken", api_key_resolver=lambda *_: "keyring-test-value")
    assert "keyring-test-value" not in caplog.text
    assert "api_key" not in config.get("providers.added")


def test_compatible_cloud_provider_does_not_borrow_openai_environment_key(monkeypatch):
    for name in ("groq", "keyed"):
        monkeypatch.setitem(PROVIDER_MAP, name, KeyedProvider)
    monkeypatch.setenv("OPENAI_API_KEY", "openai-test-value")
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    config = Config(defaults={
        "llmcore": {"default_provider": "keyed"},
        "providers": {"keyed": {"api_key": "value"}, "groq": {}},
    })
    manager = ProviderManager(config)
    assert "groq" not in manager.get_available_providers()
    assert manager.ensure_configured_provider("groq", api_key_resolver=lambda *_: "groq-test-value")
    assert manager.get_provider("groq").key == "groq-test-value"


@pytest.mark.asyncio
@pytest.mark.parametrize("outcome", ["attach", "cancel", "profile", "environment", "race", "close", "reload"])
async def test_async_private_key_is_published_only_to_the_current_provider(monkeypatch, outcome):
    closed = []

    class Provider(KeyedProvider):
        async def close(self):
            closed.append(self)

    monkeypatch.setitem(PROVIDER_MAP, "keyed", Provider)
    monkeypatch.delenv("ASYNC_TEST_KEY", raising=False)
    settings = {
        "keyed": {"api_key": "fixture-configured"},
        "Work": {"type": "keyed", "base_url": "https://first.invalid", "api_key_env_var": "ASYNC_TEST_KEY"},
    }
    config = {"llmcore.default_provider": "keyed", "providers": settings}
    manager = ProviderManager(config)
    client = SimpleNamespace(config=config, _provider_manager=manager)
    original = manager.get_provider("keyed")
    loop = asyncio.get_running_loop()
    entered = asyncio.Event()
    finished = asyncio.Event()
    release = threading.Event()
    addresses = []

    def resolve(name, provider_type, config):
        addresses.append((name, provider_type, config["base_url"]))
        loop.call_soon_threadsafe(entered.set)
        try:
            assert release.wait(5)
            return "fixture-keyring"
        finally:
            loop.call_soon_threadsafe(finished.set)

    loading = asyncio.create_task(LLMCore.ensure_configured_provider_async(client, "work", api_key_resolver=resolve))
    try:
        await asyncio.wait_for(entered.wait(), 5)
        assert manager.get_available_providers() == ["keyed"]
        if outcome == "cancel":
            loading.cancel()
            with pytest.raises(asyncio.CancelledError):
                await loading
        elif outcome == "profile":
            settings["Work"]["base_url"] = "https://second.invalid"
        elif outcome == "environment":
            monkeypatch.setenv("ASYNC_TEST_KEY", "fixture-environment")
        elif outcome == "race":
            assert manager.ensure_configured_provider("work", api_key_resolver=lambda *_: "fixture-winner")
        elif outcome == "close":
            await manager.close_providers()
        elif outcome == "reload":
            client.config = {**config, "providers": {"keyed": settings["keyed"]}}
        release.set()
        await asyncio.wait_for(finished.wait(), 5)
        if outcome != "cancel":
            assert await loading is (outcome == "attach")
        assert addresses == [("work", "keyed", "https://first.invalid")]
        assert manager.get_provider("keyed") is original
        assert "api_key" not in settings["Work"]
        if outcome == "attach":
            assert manager.get_provider("work").key == "fixture-keyring"
        elif outcome == "race":
            assert manager.get_provider("work").key == "fixture-winner"
        else:
            assert manager.get_available_providers() == ["keyed"]
        if outcome == "environment":
            assert await manager.ensure_configured_provider_async("work", api_key_resolver=resolve)
            assert manager.get_provider("work").key == "fixture-environment"
            assert len(addresses) == 1
        if outcome == "close":
            assert closed == [original]
    finally:
        release.set()
        await asyncio.gather(loading, return_exceptions=True)
        if outcome != "close":
            await manager.close_providers()


@pytest.mark.asyncio
async def test_cancelled_provider_factory_closes_only_the_adapters_already_built(monkeypatch):
    opened = []
    closed = []

    class Provider(KeyedProvider):
        def __init__(self, settings, **options):
            super().__init__(settings, **options)
            opened.append(settings["_instance_name"])

        async def close(self):
            closed.append(self.key)

    monkeypatch.setitem(PROVIDER_MAP, "keyed", Provider)
    monkeypatch.delenv("WORK_API_KEY", raising=False)
    config = {"llmcore.default_provider": "keyed", "providers": {
        "keyed": {"api_key": "fixture-configured"},
        "work": {"type": "keyed"},
    }}
    loop = asyncio.get_running_loop()
    entered = asyncio.Event()
    finished = asyncio.Event()
    release = threading.Event()

    def resolve(*_):
        loop.call_soon_threadsafe(entered.set)
        try:
            assert release.wait(5)
            return "fixture-keyring"
        finally:
            loop.call_soon_threadsafe(finished.set)

    loading = asyncio.create_task(ProviderManager.create(config, api_key_resolver=resolve))
    try:
        await asyncio.wait_for(entered.wait(), 5)
        loading.cancel()
        with pytest.raises(asyncio.CancelledError):
            await loading
        release.set()
        await asyncio.wait_for(finished.wait(), 5)
        assert opened == ["keyed"]
        assert closed == ["fixture-configured"]
    finally:
        release.set()
        await asyncio.gather(loading, return_exceptions=True)
