"""The OpenAI key is not sent to another vendor's embedding endpoint.

``DeepInfraEmbedding`` reuses the OpenAI client. When no DeepInfra key was
configured it built that client with no key at all, and the SDK then reads
``OPENAI_API_KEY`` from the environment: the client for
``api.deepinfra.com`` held the OpenAI key.
"""

from __future__ import annotations

import socket
from typing import Any

import pytest

pytest.importorskip("openai")

from llmcore.embedding.deepinfra import DeepInfraEmbedding
from llmcore.embedding.openai import OpenAIEmbedding
from llmcore.exceptions import ConfigError

OPENAI_KEY = "sk-openai-key-for-openai-only"
VARIABLES = ("OPENAI_API_KEY", "DEEPINFRA_TOKEN", "DEEPINFRA_API_KEY", "OPENAI_BASE_URL")


@pytest.fixture(autouse=True)
def environment(monkeypatch):
    for name in VARIABLES:
        monkeypatch.delenv(name, raising=False)

    def refuse(_self: socket.socket, address: Any, *_args: Any) -> None:
        raise AssertionError(f"a test tried to open a connection to {address!r}")

    monkeypatch.setattr(socket.socket, "connect", refuse)


class TestDeepInfra:
    async def test_the_openai_key_is_not_borrowed(self, monkeypatch):
        monkeypatch.setenv("OPENAI_API_KEY", OPENAI_KEY)
        embedding = DeepInfraEmbedding({})

        with pytest.raises(ConfigError) as raised:
            await embedding.initialize()

        message = str(raised.value)
        assert "DEEPINFRA_TOKEN or DEEPINFRA_API_KEY" in message
        assert "OPENAI_API_KEY is used only for OpenAI" in message
        assert OPENAI_KEY not in message
        assert embedding._client is None

    @pytest.mark.parametrize("variable", ["DEEPINFRA_TOKEN", "DEEPINFRA_API_KEY"])
    async def test_its_own_variable_is_used(self, monkeypatch, variable):
        monkeypatch.setenv("OPENAI_API_KEY", OPENAI_KEY)
        monkeypatch.setenv(variable, "di-key")
        embedding = DeepInfraEmbedding({})

        await embedding.initialize()

        assert embedding._client.api_key == "di-key"
        assert "deepinfra.com" in str(embedding._client.base_url)

    async def test_a_configured_key_is_used(self, monkeypatch):
        monkeypatch.setenv("OPENAI_API_KEY", OPENAI_KEY)
        embedding = DeepInfraEmbedding({"api_key": "di-configured"})

        await embedding.initialize()

        assert embedding._client.api_key == "di-configured"

    async def test_a_named_variable_is_used(self, monkeypatch):
        monkeypatch.setenv("OPENAI_API_KEY", OPENAI_KEY)
        monkeypatch.setenv("MY_DEEPINFRA_KEY", "di-named")
        embedding = DeepInfraEmbedding({"api_key_env_var": "MY_DEEPINFRA_KEY"})

        await embedding.initialize()

        assert embedding._client.api_key == "di-named"

    async def test_no_key_anywhere(self):
        with pytest.raises(ConfigError, match="No API key for DeepInfra embeddings"):
            await DeepInfraEmbedding({}).initialize()


class TestOpenAI:
    async def test_openai_still_reads_its_own_variable(self, monkeypatch):
        monkeypatch.setenv("OPENAI_API_KEY", OPENAI_KEY)
        embedding = OpenAIEmbedding({})

        await embedding.initialize()

        assert embedding._client.api_key == OPENAI_KEY
        assert "api.openai.com" in str(embedding._client.base_url)
