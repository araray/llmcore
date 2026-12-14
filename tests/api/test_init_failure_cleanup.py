# tests/api/test_init_failure_cleanup.py
"""A failed ``LLMCore.create()`` must not leave resources open.

This is not tidiness. ``StorageManager`` is constructed *before* the providers,
and its aiosqlite backend starts a **non-daemon** worker thread. When provider
setup then failed, that thread outlived the exception — so a caller that caught
the ``ConfigError`` and carried on could never exit, because interpreter
shutdown blocks forever joining it.

Observed symptom: ``llmcore-runtimes estimate`` falls back to a runtimes-only
path when the library cannot fully start. It computed the correct answer and
then hung until killed, with stdout never flushed. Nothing in the error
message pointed at storage.
"""

from __future__ import annotations

import asyncio

import pytest

from llmcore import LLMCore
from llmcore.exceptions import ConfigError, InitializationError


@pytest.mark.parametrize("use_key_resolver", [False, True], ids=["sync-providers", "async-providers"])
async def test_explicit_pool_can_start_without_the_default_provider(tmp_path, monkeypatch, use_key_resolver):
    pytest.importorskip("openai")
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("LLMCORE_TEST_POOL_KEY", "offline-fixture")
    profile = tmp_path / "llmcore.toml"
    profile.write_text(
        '[llmcore]\ndefault_provider="unavailable-default"\n'
        '[storage.session]\ntype="json"\npath="sessions"\n'
        '[storage.vector]\ntype=""\n[embedding]\nenabled=false\n'
        '[providers.review-deepseek]\ntype="deepseek"\nbase_url="https://fixture.invalid/v1"\n'
        'api_key_env_var="LLMCORE_TEST_POOL_KEY"\n'
        '[routing.pools.review]\ntargets=["review-deepseek:deepseek-chat"]\n',
        encoding="utf-8",
    )

    def resolve_key(_instance, _provider, _settings):
        return None

    options = {
        "config_file_path": str(profile), "env_prefix": None, "load_dotenv_file": False,
        "config_overrides": {"storage.session.path": str(tmp_path / "sessions")},
        "provider_api_key_resolver": resolve_key if use_key_resolver else None,
    }
    with pytest.raises(InitializationError, match="unavailable-default") as exc:
        await LLMCore.create(**options)
    assert exc.value.stage == "providers"

    async with await LLMCore.create(require_default_provider=False, **options) as client:
        assert client.config.get("llmcore.default_provider") == "unavailable-default"
        with pytest.raises(ConfigError, match="unavailable-default"):
            client.get_provider()
        [(member, quote)] = client.preview_guarded_pool("review", guarded_output_tokens=100, stream=True)
        assert (member.instance, member.model) == ("review-deepseek", "deepseek-chat")
        assert quote.output_limit == 100


@pytest.mark.parametrize("repeat", [False, True], ids=["once", "during-cleanup"])
async def test_cancelled_startup_releases_the_open_sqlite_store(tmp_path, monkeypatch, repeat):
    from llmcore.storage.manager import StorageManager

    initializing_providers = asyncio.Event()
    closing_providers = asyncio.Event()
    finish_closing = asyncio.Event()
    stores = []

    class TrackedStorage(StorageManager):
        async def initialize_storages(self):
            await super().initialize_storages()
            stores.append(self)

    class HeldProviders:
        def __init__(self, *args, **kwargs):
            pass

        async def initialize(self):
            initializing_providers.set()
            await asyncio.Future()

        async def close_all(self):
            closing_providers.set()
            await finish_closing.wait()

    monkeypatch.setattr("llmcore.api.StorageManager", TrackedStorage)
    monkeypatch.setattr("llmcore.api.ProviderManager", HeldProviders)
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("USERPROFILE", str(tmp_path))
    startup = asyncio.create_task(LLMCore.create(
        config_overrides={
            "storage.session.type": "sqlite", "storage.session.path": str(tmp_path / "sessions.db"),
            "storage.vector.type": "",
        },
        env_prefix=None, load_dotenv_file=False,
    ))
    try:
        await asyncio.wait_for(initializing_providers.wait(), timeout=5)
        [manager] = stores
        storage = manager.session_storage
        assert storage._conn is not None
        monitor = manager.health_manager._monitors["session_sqlite"]._task
        assert monitor is not None and not monitor.done()
        startup.cancel("profile reload cancelled")
        await asyncio.wait_for(closing_providers.wait(), timeout=5)
        if repeat:
            startup.cancel("second cancellation")
            await asyncio.sleep(0)
            assert not startup.done()
            assert storage._conn is not None
        finish_closing.set()
        with pytest.raises(asyncio.CancelledError, match="profile reload cancelled"):
            await startup
        assert storage._conn is None
        assert monitor.done()
    finally:
        finish_closing.set()
        if not startup.done():
            startup.cancel()
            await asyncio.gather(startup, return_exceptions=True)
        for manager in stores:
            if manager.session_storage._conn is not None:
                await manager.close()


class _Spy:
    """A faithful enough StorageManager double: it opens, then records closes.

    ``initialize_storages()`` is part of the real sequence (api.py line 622),
    and leaving it out made the double raise ``AttributeError`` *before* the
    failure under test, which is how this file's first draft passed for the
    wrong reason.
    """

    def __init__(self, *args, **kwargs) -> None:
        self.closed = 0
        self.opened = 0

    async def initialize_storages(self) -> None:
        self.opened += 1

    async def close(self) -> None:
        self.closed += 1

    async def close_all(self) -> None:
        self.closed += 1


@pytest.fixture
def failing_providers(monkeypatch):
    """Make provider setup fail the way a bad default provider does."""
    storage = _Spy()
    monkeypatch.setattr("llmcore.api.StorageManager", lambda *a, **k: storage)

    def explode(*args, **kwargs):
        raise ConfigError("Default provider 'nope' is not configured")

    monkeypatch.setattr("llmcore.api.ProviderManager", explode)
    return storage


class TestInitializationFailureReleasesResources:
    @pytest.mark.asyncio
    async def test_storage_is_closed_when_providers_fail(self, failing_providers):
        with pytest.raises(ConfigError):
            await LLMCore.create()
        assert failing_providers.closed == 1, (
            "storage opened before the failure was left open; its aiosqlite "
            "worker thread is non-daemon, so the process cannot exit"
        )

    @pytest.mark.asyncio
    async def test_the_original_failure_is_still_what_propagates(self, failing_providers):
        """Cleanup must not replace the error worth reporting."""
        with pytest.raises(ConfigError, match="not configured"):
            await LLMCore.create()

    @pytest.mark.asyncio
    async def test_the_cause_is_chained(self, monkeypatch):
        """`raise ... from e`, so the real traceback survives the wrapping."""
        monkeypatch.setattr("llmcore.api.StorageManager", lambda *a, **k: _Spy())

        def explode(*args, **kwargs):
            raise RuntimeError("the actual problem")

        monkeypatch.setattr("llmcore.api.ProviderManager", explode)
        with pytest.raises(ConfigError) as excinfo:
            await LLMCore.create()
        assert isinstance(excinfo.value.__cause__, RuntimeError)

    @pytest.mark.asyncio
    async def test_cleanup_errors_do_not_mask_the_failure(self, monkeypatch):
        """A manager that throws on close is not a reason to lose the reason
        initialization failed."""

        class Hostile:
            async def initialize_storages(self) -> None:
                return None

            async def close(self) -> None:
                raise OSError("cannot close")

        monkeypatch.setattr("llmcore.api.StorageManager", lambda *a, **k: Hostile())

        def explode(*args, **kwargs):
            raise ConfigError("the real reason")

        monkeypatch.setattr("llmcore.api.ProviderManager", explode)
        with pytest.raises(ConfigError, match="the real reason"):
            await LLMCore.create()

    @pytest.mark.asyncio
    async def test_a_manager_that_never_got_built_is_skipped(self, monkeypatch):
        """Initialization can fail before storage exists at all, and cleanup
        must not turn that into an AttributeError."""

        def explode(*args, **kwargs):
            raise ConfigError("failed very early")

        monkeypatch.setattr("llmcore.api.StorageManager", explode)
        with pytest.raises(ConfigError, match="failed very early"):
            await LLMCore.create()
