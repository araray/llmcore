"""Release cached embedding clients and SQLite when a client is retired."""

import asyncio

import pytest

from llmcore import LLMCore


@pytest.mark.parametrize("shutdown", ["normal", "error", "cancelled"])
async def test_close_drains_embedding_and_storage(tmp_path, monkeypatch, shutdown):
    pytest.importorskip("openai")
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("USERPROFILE", str(tmp_path))
    settings = {
        "llmcore.default_provider": "openai",
        "llmcore.provider_warm_up_enabled": False,
        "llmcore.embedding_warm_up_enabled": False,
        "providers.openai.api_key": "fixture-only",
        "embedding.openai.api_key": "fixture-only",
        "storage.session.type": "sqlite",
        "storage.session.path": str(tmp_path / "sessions.db"),
        "storage.vector.type": "",
    }
    client = await LLMCore.create(config_overrides=settings, env_prefix=None, load_dotenv_file=False)
    embedding = await client._embedding_manager.get_model("openai:text-embedding-3-small")
    sdk = embedding._client
    storage = client._storage_manager.session_storage
    started = asyncio.Event()
    release = asyncio.Event()
    task = None
    original_close = client._media_manager.close

    async def close_media():
        if shutdown == "error":
            raise OSError("media close failed")
        started.set()
        await release.wait()
        await original_close()

    if shutdown != "normal":
        monkeypatch.setattr(client._media_manager, "close", close_media)
    try:
        assert storage._conn is not None and not sdk.is_closed()
        if shutdown == "normal":
            await client.close()
        elif shutdown == "error":
            with pytest.raises(OSError, match="media close failed"):
                await client.close()
        else:
            task = asyncio.create_task(client.close())
            await asyncio.wait_for(started.wait(), timeout=5)
            task.cancel("close interrupted")
            await asyncio.sleep(0)
            assert not task.done()
            release.set()
            with pytest.raises(asyncio.CancelledError, match="close interrupted"):
                await task
        assert sdk.is_closed()
        assert client._embedding_manager.get_cached_models() == []
        assert storage._conn is None
    finally:
        release.set()
        if task is not None:
            await asyncio.gather(task, return_exceptions=True)
        if not sdk.is_closed():
            await client._embedding_manager.close()
        if storage._conn is not None:
            monkeypatch.setattr(client._media_manager, "close", original_close)
            await client.close()
