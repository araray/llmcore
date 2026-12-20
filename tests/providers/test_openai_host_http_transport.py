# tests/providers/test_openai_host_http_transport.py
"""A host's own transport on the direct (httpx) transport.

A host that puts a gateway in front of a model reads the gateway's headers
(a call identifier) and the raw event stream of each exchange, and its tests
answer requests with a mock transport. ``http_transport`` lets it do both
without reaching into the provider's private client; ``http_trust_env``
keeps the environment's proxies from redirecting its requests.
"""

from __future__ import annotations

import json
from typing import Any

import httpx
import pytest

from llmcore.exceptions import ConfigError, ProviderError
from llmcore.models import Message, Role
from llmcore.providers.openai_provider import OpenAIProvider

CTX = [Message(role=Role.USER, content="hello")]


def _completion(content: str = "hi") -> dict[str, Any]:
    return {
        "id": "chatcmpl-1", "object": "chat.completion", "created": 1, "model": "m",
        "choices": [{"index": 0, "message": {"role": "assistant", "content": content}, "finish_reason": "stop"}],
        "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
    }


def _provider(**config: Any) -> OpenAIProvider:
    return OpenAIProvider({"api_key": "k", "_instance_name": "gateway", "base_url": "http://gateway.test/v1",
                           "transport": "httpx", "max_retries": 0, **config})


class _Seeing(httpx.AsyncBaseTransport):
    """Answers through ``inner`` and keeps each response's status, a header and its raw bytes."""

    def __init__(self, inner: httpx.AsyncBaseTransport) -> None:
        self.inner = inner
        self.seen: list[tuple[int, str | None, bytearray]] = []

    async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
        response = await self.inner.handle_async_request(request)
        raw = bytearray()
        self.seen.append((response.status_code, response.headers.get("x-call-id"), raw))
        source = response.stream

        class Tee(httpx.AsyncByteStream):
            async def __aiter__(self):
                async for chunk in source:  # type: ignore[union-attr]
                    raw.extend(chunk)
                    yield chunk

        response.stream = Tee()
        return response


@pytest.mark.asyncio
async def test_requests_go_through_the_hosts_transport():
    bodies: list[dict[str, Any]] = []

    def answer(request: httpx.Request) -> httpx.Response:
        bodies.append(json.loads(request.content))
        return httpx.Response(200, json=_completion("pong"), headers={"x-call-id": "call-7"})

    seeing = _Seeing(httpx.MockTransport(answer))
    reply = await _provider(http_transport=seeing).chat_completion(CTX, model="m")

    assert reply["choices"][0]["message"]["content"] == "pong"
    assert bodies[0]["model"] == "m"
    assert seeing.seen[0][:2] == (200, "call-7")


@pytest.mark.asyncio
async def test_a_refused_request_is_seen_by_the_transport_and_the_error_keeps_its_status():
    refusal = json.dumps({"error": {"message": "refused"}}).encode()
    seeing = _Seeing(httpx.MockTransport(lambda r: httpx.Response(
        403, stream=httpx.ByteStream(refusal), headers={"x-call-id": "call-8", "content-type": "application/json"})))
    with pytest.raises(ProviderError) as caught:
        await _provider(http_transport=seeing).chat_completion(CTX, model="m")
    assert caught.value.status_code == 403
    assert seeing.seen[0][:2] == (403, "call-8")
    assert b"refused" in seeing.seen[0][2]


@pytest.mark.asyncio
async def test_the_transport_sees_a_streams_raw_lines_even_those_the_parser_skips():
    chunk = json.dumps({"id": "c", "object": "chat.completion.chunk", "created": 1, "model": "m",
                        "choices": [{"index": 0, "delta": {"content": "a"}, "finish_reason": "stop"}]})
    body = f"data: {chunk}\n\nnot an event\n\ndata: [DONE]\n\n".encode()
    seeing = _Seeing(httpx.MockTransport(
        lambda r: httpx.Response(200, stream=httpx.ByteStream(body), headers={"content-type": "text/event-stream"})))
    stream = await _provider(http_transport=seeing).chat_completion(CTX, model="m", stream=True)
    contents = [c["choices"][0]["delta"].get("content") async for c in stream if c.get("choices")]
    assert "a" in contents
    assert bytes(seeing.seen[0][2]) == body


def test_the_direct_client_can_be_told_to_ignore_the_environments_proxies(monkeypatch):
    monkeypatch.setenv("HTTPS_PROXY", "http://proxy.invalid:3128")
    monkeypatch.setenv("HTTP_PROXY", "http://proxy.invalid:3128")
    assert _provider()._get_http()._mounts  # the environment's proxy is mounted by default
    assert not _provider(http_trust_env=False)._get_http()._mounts


@pytest.mark.parametrize("config, message", [
    ({"transport": "sdk", "http_transport": httpx.MockTransport(lambda r: httpx.Response(200))}, "transport"),
    ({"http_transport": object()}, "AsyncBaseTransport"),
    ({"http_trust_env": "no"}, "boolean"),
    ({"transport": "sdk", "http_trust_env": False}, "transport"),
])
def test_misconfigured_host_options_are_refused_when_the_provider_is_built(config, message):
    with pytest.raises(ConfigError, match=message):
        _provider(**config)
