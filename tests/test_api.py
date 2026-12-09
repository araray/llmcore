import logging
from unittest.mock import AsyncMock

import pytest

from llmcore import ConfigError, InitializationError, LLMCore


@pytest.mark.asyncio
async def test_startup_error_retains_storage_fields(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("HOME", str(tmp_path))
    profile = tmp_path / "invalid.toml"
    profile.write_text('[storage.vector]\ntype="pgvector"\ndb_url="bogus://localhost/db"\n')

    with pytest.raises(ConfigError) as caught:
        await LLMCore.create(config_file_path=str(profile))

    error = caught.value
    assert isinstance(error, InitializationError)
    assert error.stage == "storage"
    assert "storage.vector.db_url" in error.fields
    assert isinstance(error.__cause__, ConfigError)


@pytest.mark.asyncio
async def test_startup_failure_cleans_up_without_logging_cause(tmp_path, monkeypatch, caplog):
    from llmcore import api

    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("HOME", str(tmp_path))
    failure = RuntimeError("private fixture credential detail")
    close = AsyncMock()
    monkeypatch.setattr(api.StorageManager, "initialize_storages", AsyncMock(side_effect=failure))
    monkeypatch.setattr(api.StorageManager, "close", close)

    with caplog.at_level(logging.ERROR, logger="llmcore"), pytest.raises(InitializationError) as caught:
        await LLMCore.create()

    assert caught.value.stage == "storage"
    assert caught.value.__cause__ is failure
    close.assert_awaited_once()
    assert str(failure) not in caplog.text
