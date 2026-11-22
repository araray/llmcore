"""Exercise the DeepSeek tap through the actual SDK and a local TCP peer."""

import asyncio
import hmac
import json
from contextlib import aclosing

import pytest

from llmcore.exceptions import ProviderError
from llmcore.models import Message
from llmcore.routing.context_manifest import AttemptContextPolicy
from llmcore.routing.observations import ObservationRequest
from llmcore.routing.scheduling import call_provider

KEY = b"x" * 32
MODEL = "deepseek-v4-flash"


def _digest(direction, body):
    return hmac.digest(KEY, b"http-" + direction + b"\0" + body, "sha256").hex()[:32]


async def _request(reader):
    head = await reader.readuntil(b"\r\n\r\n")
    headers = dict(line.lower().split(b":", 1) for line in head.split(b"\r\n")[1:] if b":" in line)
    return await reader.readexactly(int(headers[b"content-length"]))


def _response(status, body, *, content_type=b"application/json", extra=b"", length=None):
    size = str(len(body) if length is None else length).encode()
    return (b"HTTP/1.1 " + status + b"\r\nContent-Type: " + content_type
            + b"\r\nConnection: close\r\nContent-Length: " + size + b"\r\n" + extra + b"\r\n" + body)


def _provider(server, monkeypatch):
    pytest.importorskip("openai")
    pytest.importorskip("httpx2")
    from llmcore.providers.deepseek_provider import DeepSeekProvider

    monkeypatch.setenv("NO_PROXY", "127.0.0.1")
    port = server.sockets[0].getsockname()[1]
    return DeepSeekProvider({"api_key": "test-token", "base_url": f"http://127.0.0.1:{port}/v1"})


def _call(provider, *, stream=False, observations=None):
    return call_provider(provider, schedule=None, model=MODEL, instance="local", observations=observations,
                         stream=stream, context=[Message(role="user", content="Exact café request.")])


@pytest.mark.asyncio
async def test_overlapping_requests_on_one_client_keep_separate_byte_evidence(monkeypatch):
    both = asyncio.Event()
    delivered = {}

    async def peer(reader, writer):
        try:
            data = await _request(reader)
            name = json.loads(data)["messages"][-1]["content"]
            body = json.dumps({"id": name, "model": MODEL, "object": "chat.completion", "created": 1,
                               "choices": [{"index": 0, "message": {"role": "assistant", "content": name},
                                            "finish_reason": "stop"}]}).encode()
            delivered[name] = (data, body)
            if len(delivered) == 2:
                both.set()
            await asyncio.wait_for(both.wait(), 5)
            writer.write(_response(b"200 OK", body))
            await writer.drain()
        finally:
            writer.close()
            await writer.wait_closed()

    async def query(name):
        events = []
        request = ObservationRequest(lambda _: None, None, AttemptContextPolicy(KEY, http_observer=events.append))
        reply = await call_provider(provider, schedule=None, model=MODEL, observations=request,
                                    context=[Message(role="user", content=name)])
        assert reply["id"] == name and {event.request_id for event in events} == {request.id}
        sent, received = delivered[name]
        assert events[0].fingerprint == _digest(b"request", sent)
        assert events[-1].fingerprint == _digest(b"response", received)

    server = await asyncio.start_server(peer, "127.0.0.1", 0)
    async with server:
        provider = _provider(server, monkeypatch)
        try:
            await asyncio.gather(query("north"), query("south"))
        finally:
            await provider.close()


@pytest.mark.asyncio
async def test_passive_capture_retains_exact_bytes_and_separates_an_sdk_retry(monkeypatch):
    requests = []
    body = json.dumps({"id": "response", "model": MODEL, "object": "chat.completion", "created": 1,
                       "choices": [{"index": 0, "message": {"role": "assistant", "content": "Verified."},
                                    "finish_reason": "stop"}]}).encode()
    refused = b'{"error":{"message":"Retry locally"}}'

    async def peer(reader, writer):
        try:
            requests.append(await _request(reader))
            if len(requests) == 1:
                writer.write(_response(b"503 Unavailable", refused, extra=b"Retry-After-Ms: 1\r\n"))
            else:
                writer.write(_response(b"200 OK", body))
            await writer.drain()
        finally:
            writer.close()
            await writer.wait_closed()

    events, attempts, raw = [], [], []

    def observe(event):
        events.append(event)
        return event.phase != "progress"  # A sink drop cannot change SDK behavior.

    def observe_body(event):
        raw.append(event)
        raise ValueError("simulated optional storage failure")

    server = await asyncio.start_server(peer, "127.0.0.1", 0)
    async with server:
        provider = _provider(server, monkeypatch)
        try:
            request = ObservationRequest(attempts.append, None, AttemptContextPolicy(
                KEY, capture_manifest=False, http_observer=observe, http_body_observer=observe_body,
            ))
            captured = await _call(provider, observations=request)
            plain = await _call(provider)
        finally:
            await provider.close()

    assert captured == plain and len(requests) == 3 and len(set(requests)) == 1
    assert [row.phase for row in attempts] == ["resolved", "adapter_entered", "finished"]
    assert attempts[1].http_observation == "enabled" and attempts[1].context_manifest is None
    assert {(row.request_id, row.attempt_id) for row in events} == {(request.id, attempts[1].attempt_id)}
    assert [row.status_code for row in events if row.phase == "headers"] == [503, 200]
    for n, expected in ((1, refused), (2, body)):
        outgoing, headers, *progress, end = [row for row in events if row.exchange == n]
        assert outgoing.byte_count == len(requests[0]) and outgoing.fingerprint == _digest(b"request", requests[0])
        assert headers.response_mode == "raw_stream" and len(progress) >= 1
        assert end.outcome == "eof" and end.byte_count == len(expected)
        assert end.fingerprint == _digest(b"response", expected) and end.dropped_before >= 1
        for direction, supplied, outcome in (("request", requests[0], "buffered"), ("response", expected, "eof")):
            *data, terminal = [event for event in raw if event.exchange == n and event.direction == direction]
            cursor = 0
            for part in data:
                assert part.offset == cursor and part.outcome is None
                assert part.data == supplied[cursor:cursor + len(part.data)]
                cursor += len(part.data)
            assert cursor == len(supplied) == terminal.offset
            assert terminal.data is None and terminal.outcome == outcome and terminal.attempt_id == end.attempt_id
    assert "test-token" not in repr(events) and "Exact café" not in repr(events)
    assert "test-token" not in repr(raw) and "Exact café" not in repr(raw)


@pytest.mark.asyncio
@pytest.mark.parametrize("end", ["eof", "closed", "failed"])
async def test_raw_sse_bytes_keep_a_separate_end_state_from_the_sdk_chunks(monkeypatch, end):
    frame = b"data: " + json.dumps({
        "id": "response", "model": MODEL, "object": "chat.completion.chunk", "created": 1,
        "choices": [{"index": 0, "delta": {"content": "Verified."}}],
    }).encode() + b"\n\n"
    suffix = b"data: [DONE]\n\n"
    release, completed = asyncio.Event(), asyncio.Event()

    async def peer(reader, writer):
        try:
            await _request(reader)
            writer.write(_response(b"200 OK", frame, content_type=b"text/event-stream", length=len(frame + suffix)))
            await writer.drain()
            await release.wait()
            if end == "eof":
                writer.write(suffix)
                await writer.drain()
        finally:
            writer.close()
            await writer.wait_closed()
            completed.set()

    events = []
    server = await asyncio.start_server(peer, "127.0.0.1", 0)
    async with server:
        provider = _provider(server, monkeypatch)
        try:
            request = ObservationRequest(lambda _: None, None, AttemptContextPolicy(
                KEY, capture_manifest=False, http_observer=events.append,
            ))
            async with aclosing(await _call(provider, stream=True, observations=request)) as stream:
                first = await anext(stream)
                assert first["choices"][0]["delta"]["content"] == "Verified."
                assert [(row.phase, row.byte_count) for row in events[-2:]] == [("headers", None), ("progress", len(frame))]
                release.set()
                if end == "failed":
                    from httpx2 import RemoteProtocolError

                    with pytest.raises(ProviderError) as error:
                        await anext(stream)
                    assert isinstance(error.value.__cause__.__cause__, RemoteProtocolError)
                elif end == "eof":
                    assert [chunk async for chunk in stream] == []
        finally:
            release.set()
            await provider.close()
            await asyncio.wait_for(completed.wait(), 5)
    tail = events[-1]
    expected = frame + suffix if end == "eof" else frame
    assert tail.phase == "end" and tail.outcome == end and tail.byte_count == len(expected)
    assert tail.fingerprint == _digest(b"response", expected)
