"""Exercise native chat taps through the actual SDK and a local TCP peer."""

import asyncio
import hmac
import json
import zlib
from contextlib import aclosing

import pytest

from llmcore.exceptions import ProviderError, ProviderRequestNotSent
from llmcore.models import Message
from llmcore.routing.context_manifest import AttemptContextPolicy
from llmcore.routing.observations import ObservationRequest
from llmcore.routing.scheduling import call_provider

KEY = b"x" * 32
MODELS = {
    "deepseek": "deepseek-v4-flash", "kimi": "moonshot-v1-8k",
    "gpuai": "gpuai/qwen3.8-flash", "poe": "gpt-5.4-mini",
}
VLLM_MODEL = "qwen4"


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


def _provider(server, monkeypatch, name="deepseek", **options):
    pytest.importorskip("openai")
    pytest.importorskip("httpx2")
    from llmcore.providers.deepseek_provider import DeepSeekProvider
    from llmcore.providers.gpuai_provider import GpuAiProvider
    from llmcore.providers.kimi_provider import KimiProvider
    from llmcore.providers.poe_provider import PoeProvider
    from llmcore.providers.vllm_provider import VLLMProvider

    monkeypatch.setenv("NO_PROXY", "127.0.0.1")
    port = server.sockets[0].getsockname()[1]
    provider_type = {
        "deepseek": DeepSeekProvider, "kimi": KimiProvider, "gpuai": GpuAiProvider,
        "poe": PoeProvider, "vllm": VLLMProvider,
    }[name]
    if name == "vllm":
        options = {"transport": "httpx", **options}
    elif name == "gpuai":
        monkeypatch.delenv("GPUAI_API_KEY", raising=False)
        monkeypatch.delenv("GPU_AI_API_KEY", raising=False)
    return provider_type({"api_key": "test-token", "base_url": f"http://127.0.0.1:{port}/v1",
                          "default_model": MODELS.get(name, VLLM_MODEL), **options})


def _call(provider, *, stream=False, observations=None, **params):
    return call_provider(provider, schedule=None, model=provider.default_model, instance="local",
                         observations=observations, stream=stream,
                         context=[Message(role="user", content="Exact café request.")], **params)


@pytest.mark.asyncio
@pytest.mark.parametrize(("name", "scenario"), [
    ("vllm", "disconnect"), ("deepseek", "disconnect"),
    ("deepseek", "retry"), ("vllm", "cancel"),
])
async def test_close_http_observations_when_no_response_headers_arrive(monkeypatch, name, scenario):
    entered, release, exited = asyncio.Event(), asyncio.Event(), asyncio.Event()
    seen, events, bodies = [], [], []

    async def peer(reader, writer):
        try:
            seen.append(await _request(reader))
            entered.set()
            if scenario == "cancel":
                await release.wait()
            if len(seen) == 2:
                payload = {"id": "retried", "model": MODELS[name], "object": "chat.completion", "created": 1,
                           "choices": [{"index": 0, "message": {"role": "assistant", "content": "Recovered."},
                                        "finish_reason": "stop"}]}
                writer.write(_response(b"200 OK", json.dumps(payload).encode()))
                await writer.drain()
        finally:
            writer.close()
            await writer.wait_closed()
            exited.set()

    server = await asyncio.start_server(peer, "127.0.0.1", 0)
    async with server:
        provider = _provider(server, monkeypatch, name, max_retries=int(scenario == "retry"))
        if name == "deepseek":
            monkeypatch.setattr(provider._client, "max_retries", int(scenario == "retry"))
        try:
            observations = ObservationRequest(lambda _: None, None, AttemptContextPolicy(
                KEY, http_observer=events.append, http_body_observer=bodies.append,
            ))
            if scenario == "cancel":
                task = asyncio.create_task(_call(provider, observations=observations))
                try:
                    await asyncio.wait_for(entered.wait(), 5)
                finally:
                    task.cancel()
                    with pytest.raises(asyncio.CancelledError):
                        await task
                outcome = "cancelled"
            elif scenario == "retry":
                result = await _call(provider, observations=observations)
                assert result["choices"][0]["message"]["content"] == "Recovered."
                outcome = "unavailable"
            else:
                with pytest.raises(ProviderError):
                    await _call(provider, observations=observations)
                outcome = "failed"
        finally:
            release.set()
            await provider.close()
            await asyncio.wait_for(exited.wait(), 5)

    assert len(seen) == (2 if scenario == "retry" else 1)
    [start, end] = [event for event in events if event.exchange == 1]
    assert start.phase == "request" and start.fingerprint == _digest(b"request", seen[0])
    assert end.phase == "end" and end.outcome == outcome and end.status_code is None
    assert start.sequence == 1 and end.sequence == 2
    assert (end.byte_count, end.fragments) == ((None, None) if outcome == "unavailable" else (0, 0))
    [terminal] = [row for row in bodies if row.exchange == 1 and row.direction == "response"]
    assert terminal.data is None and terminal.outcome == outcome and terminal.offset == 0
    if scenario == "retry":
        later = [event for event in events if event.exchange == 2]
        assert later[0].phase == "request" and later[0].sequence == 3
        assert later[-1].phase == "end" and later[-1].outcome == "eof"


def test_certified_no_send_keeps_its_request_only_http_evidence():
    from llmcore.routing.http_observation import HttpCapture, http_scope

    events = []
    capture = HttpCapture("request", "attempt", 0, KEY, events.append)
    with pytest.raises(ProviderRequestNotSent):
        with http_scope(capture):
            capture.begin(b"request")
            raise ProviderRequestNotSent("fixture", "The connection was refused before send.")
    [request] = events
    assert request.phase == "request" and capture.awaiting_headers is None
    with http_scope(capture):
        capture.begin(b"next")
    assert [(event.exchange, event.phase, event.outcome) for event in events[1:]] == [
        (2, "request", None), (2, "end", "unavailable"),
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize(("name", "transport"), [
    ("deepseek", "sdk"), ("kimi", "sdk"), ("vllm", "httpx"), ("gpuai", "sdk"), ("gpuai", "httpx"),
    ("poe", "sdk"), ("poe", "httpx"),
])
async def test_overlapping_requests_on_one_client_keep_separate_byte_evidence(monkeypatch, name, transport):
    model = MODELS.get(name, VLLM_MODEL)
    both = asyncio.Event()
    delivered = {}

    async def peer(reader, writer):
        try:
            data = await _request(reader)
            name = json.loads(data)["messages"][-1]["content"]
            body = json.dumps({"id": name, "model": model, "object": "chat.completion", "created": 1,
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
        reply = await call_provider(provider, schedule=None, model=model, observations=request,
                                    context=[Message(role="user", content=name)])
        assert reply["id"] == name and {event.request_id for event in events} == {request.id}
        sent, received = delivered[name]
        assert events[0].fingerprint == _digest(b"request", sent)
        assert events[-1].fingerprint == _digest(b"response", received)

    server = await asyncio.start_server(peer, "127.0.0.1", 0)
    async with server:
        provider = _provider(server, monkeypatch, name, transport=transport)
        try:
            await asyncio.gather(query("north"), query("south"))
        finally:
            await provider.close()


@pytest.mark.asyncio
@pytest.mark.parametrize(("advertised", "modality", "sends_media"), [
    (["text"], "image", False), (["text", "image"], "image", True), (None, "image", True),
    (["text", "image"], "audio", False),
])
async def test_vllm_honors_advertised_input_modalities(monkeypatch, advertised, modality, sends_media):
    paths = []
    image = "data:image/png;base64,YQ=="

    async def peer(reader, writer):
        try:
            head = await reader.readuntil(b"\r\n\r\n")
            method, path, _ = head.splitlines()[0].split(b" ")
            paths.append((method, path))
            if method == b"GET":
                entry = {"id": VLLM_MODEL}
                if advertised is not None:
                    entry["architecture"] = {"input_modalities": advertised}
                payload = {"data": [entry]}
            else:
                headers = dict(line.lower().split(b":", 1) for line in head.splitlines()[1:] if b":" in line)
                request = json.loads(await reader.readexactly(int(headers[b"content-length"])))
                assert request["messages"][-1]["content"][-1]["image_url"]["url"] == image
                payload = {"id": "vision-fixture", "model": VLLM_MODEL, "choices": [
                    {"index": 0, "message": {"role": "assistant", "content": "seen"}, "finish_reason": "stop"},
                ]}
            writer.write(_response(b"200 OK", json.dumps(payload).encode()))
            await writer.drain()
        finally:
            writer.close()
            await writer.wait_closed()

    server = await asyncio.start_server(peer, "127.0.0.1", 0)
    async with server:
        provider = _provider(server, monkeypatch, "vllm")
        try:
            metadata = {"inline_images": [image]} if modality == "image" else {
                "content_parts": [{"type": "input_audio", "input_audio": {"format": "wav", "data": "YQ=="}}],
            }
            context = [Message(role="user", content="Inspect", metadata=metadata)]
            if sends_media:
                result = await provider.chat_completion(context)
                assert result["id"] == "vision-fixture"
                assert paths == [(b"GET", b"/v1/models"), (b"POST", b"/v1/chat/completions")]
            else:
                for _ in range(2):
                    with pytest.raises(ProviderError, match=f"does not accept {modality} input") as caught:
                        await provider.chat_completion(context)
                    assert caught.value.retryable is False
                assert paths == [(b"GET", b"/v1/models")]
        finally:
            await provider.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("name", MODELS)
async def test_passive_capture_retains_exact_bytes_and_separates_an_sdk_retry(monkeypatch, name):
    requests = []
    body = json.dumps({"id": "response", "model": MODELS[name], "object": "chat.completion", "created": 1,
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
        provider = _provider(server, monkeypatch, name)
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
async def test_kimi_negotiation_keeps_each_serialized_request_under_one_attempt(monkeypatch):
    requests = []
    response = {"id": "negotiated", "model": MODELS["kimi"], "object": "chat.completion", "created": 1,
                "choices": [{"index": 0, "message": {"role": "assistant", "content": "Verified."},
                             "finish_reason": "stop"}]}

    async def peer(reader, writer):
        try:
            requests.append(await _request(reader))
            if len(requests) == 1:
                failure = b'{"error":{"message":"invalid presence_penalty: only 0 is allowed for this model"}}'
                writer.write(_response(b"400 Bad Request", failure))
            else:
                writer.write(_response(b"200 OK", json.dumps(response).encode()))
            await writer.drain()
        finally:
            writer.close()
            await writer.wait_closed()

    events, frames, attempts = [], [], []
    server = await asyncio.start_server(peer, "127.0.0.1", 0)
    async with server:
        provider = _provider(server, monkeypatch, "kimi")
        monkeypatch.setattr(type(provider), "_REJECTED_PARAMS", {})
        try:
            request = ObservationRequest(attempts.append, None, AttemptContextPolicy(
                KEY, capture_manifest=False, http_observer=events.append, http_body_observer=frames.append,
            ))
            reply = await _call(provider, observations=request, presence_penalty=0.3)
        finally:
            await provider.close()

    first, second = map(json.loads, requests)
    assert first.pop("presence_penalty") == 0.3 and first == second
    assert reply["id"] == "negotiated" and [row.phase for row in attempts] == ["resolved", "adapter_entered", "finished"]
    assert [(row.exchange, row.status_code) for row in events if row.phase == "headers"] == [(1, 400), (2, 200)]
    assert {row.attempt_id for row in events} == {attempts[0].attempt_id}
    assert [row.data for row in frames if row.direction == "request" and row.data is not None] == requests


@pytest.mark.asyncio
@pytest.mark.parametrize("name", ["kimi", "deepseek"])
@pytest.mark.parametrize("mode", ["json", "sse", "close_after_delta", "close_before_delta", "failed_sse"])
async def test_native_responses_http_observation(monkeypatch, name, mode):
    requests, targets, closed = [], [], asyncio.Event()
    body = {
        "id": "responses", "object": "response", "status": "completed", "created_at": 1, "model": MODELS[name],
        "output": [{"id": "message", "type": "message", "role": "assistant", "status": "completed",
                    "content": [{"type": "output_text", "text": "Verified.", "annotations": []}]}],
        "usage": {"input_tokens": 9, "output_tokens": 4, "total_tokens": 13},
    }
    streaming = mode != "json"
    early_close = mode.startswith("close_")
    delta = {"type": "response.output_text.delta", "item_id": "message", "output_index": 0,
             "content_index": 0, "sequence_number": 1, "delta": "Verified."}
    terminal = {"type": "response.completed", "sequence_number": 2, "response": body}
    if mode == "failed_sse":
        terminal = {**terminal, "type": "response.failed", "response": {
            **body, "status": "failed", "error": {"code": "server_error", "message": "Fixture rejected."},
        }}
    first_frame = b"data: " + json.dumps(delta).encode() + b"\n\n"
    sse = first_frame + b"data: " + json.dumps(terminal).encode() + b"\n\n"
    content_type = b"text/event-stream" if streaming else b"application/json"
    response = sse if streaming else json.dumps(body).encode()

    async def peer(reader, writer):
        try:
            targets.append(await reader.readline())
            requests.append(await _request(reader))
            served = first_frame if early_close else response
            writer.write(_response(b"200 OK", served, content_type=content_type, length=len(response)))
            await writer.drain()
            if early_close:
                assert await reader.read() == b""
                closed.set()
        finally:
            writer.close()
            await writer.wait_closed()

    attempts, exchanges, frames = [], [], []
    server = await asyncio.start_server(peer, "127.0.0.1", 0)
    async with server:
        provider = _provider(server, monkeypatch, name, responses_api="always")
        try:
            request = ObservationRequest(attempts.append, None, AttemptContextPolicy(
                KEY, http_observer=exchanges.append, http_body_observer=frames.append,
            ))
            output = await _call(provider, stream=streaming, observations=request)
            assert attempts[1].http_observation == "enabled"
            if streaming:
                async with aclosing(output):
                    if mode != "close_before_delta":
                        first = await anext(output)
                        assert first["choices"][0]["delta"]["content"] == "Verified."
                    if mode == "sse":
                        chunks = [chunk async for chunk in output]
                        assert chunks[-1]["usage"]["total_tokens"] == 13
                    elif mode == "failed_sse":
                        with pytest.raises(ProviderError, match="Fixture rejected"):
                            await anext(output)
            else:
                assert output["choices"][0]["message"]["content"] == "Verified."
                assert output["usage"]["total_tokens"] == 13
            if early_close:
                await asyncio.wait_for(closed.wait(), 3)
            elif mode != "failed_sse":
                baseline = await _call(provider, stream=streaming)
                if streaming:
                    assert [chunk async for chunk in baseline] == [first, *chunks]
                else:
                    assert baseline == output
        finally:
            await provider.close()
    assert targets == [b"POST /v1/responses HTTP/1.1\r\n"] * (2 if mode in {"json", "sse"} else 1)
    if mode in {"json", "sse"}:
        assert requests[0] == requests[1]
    assert json.loads(requests[0])["store"] is False
    assert [(row.exchange, row.endpoint) for row in exchanges if row.phase == "request"] == [(1, "responses")]
    assert {row.attempt_id for row in exchanges} == {attempts[0].attempt_id}
    retained = {"close_before_delta": b"", "close_after_delta": first_frame}.get(mode, response)
    drained = mode in {"json", "sse"}
    expected_outcome = {"request": "buffered", "response": "eof" if drained else "closed"}
    for direction, expected in (("request", requests[0]), ("response", retained)):
        *parts, seal = [row for row in frames if row.direction == direction]
        assert b"".join(row.data for row in parts) == expected
        assert seal.offset == len(expected)
        assert seal.outcome == expected_outcome[direction]


@pytest.mark.asyncio
@pytest.mark.parametrize("end", ["eof", "closed", "failed"])
@pytest.mark.parametrize(("name", "encoding"), [("deepseek", "identity"), ("kimi", "gzip"), ("gpuai", "identity")])
async def test_raw_sse_bytes_keep_a_separate_end_state_from_the_sdk_chunks(monkeypatch, end, name, encoding):
    frame = b"data: " + json.dumps({
        "id": "response", "model": MODELS[name], "object": "chat.completion.chunk", "created": 1,
        "choices": [{"index": 0, "delta": {"content": "Verified."}}],
    }).encode() + b"\n\n"
    suffix = b"data: [DONE]\n\n"
    headers = b""
    if encoding == "gzip":
        compressor = zlib.compressobj(wbits=31)
        frame = compressor.compress(frame) + compressor.flush(zlib.Z_SYNC_FLUSH)
        suffix = compressor.compress(suffix) + compressor.flush(zlib.Z_FINISH)
        headers = b"Content-Encoding: gzip\r\n"
    release, completed = asyncio.Event(), asyncio.Event()

    async def peer(reader, writer):
        try:
            await _request(reader)
            writer.write(_response(b"200 OK", frame, content_type=b"text/event-stream",
                                   extra=headers, length=len(frame + suffix)))
            await writer.drain()
            await release.wait()
            if end == "eof":
                writer.write(suffix)
                await writer.drain()
        finally:
            writer.close()
            await writer.wait_closed()
            completed.set()

    events, bodies = [], []
    server = await asyncio.start_server(peer, "127.0.0.1", 0)
    async with server:
        provider = _provider(server, monkeypatch, name)
        try:
            request = ObservationRequest(lambda _: None, None, AttemptContextPolicy(
                KEY, capture_manifest=False, http_observer=events.append, http_body_observer=bodies.append,
            ))
            async with aclosing(await _call(provider, stream=True, observations=request)) as stream:
                first = await anext(stream)
                assert first["choices"][0]["delta"]["content"] == "Verified."
                assert next(row for row in events if row.phase == "headers").content_encoding == encoding
                assert events[-1].phase == "progress" and events[-1].byte_count == len(frame)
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
    *parts, terminal = [row for row in bodies if row.direction == "response"]
    assert b"".join(part.data for part in parts) == expected
    assert terminal.offset == len(expected) and terminal.outcome == end
def test_live_response_progress_continues_after_the_private_sample_cap(monkeypatch):
    from llmcore.routing import http_observation

    now = 1_000
    monkeypatch.setattr(http_observation.time, "monotonic_ns", lambda: now)
    records, live = [], []
    capture = http_observation.HttpCapture("req", "attempt", now, b"x" * 32, records.append,
                                            progress_observer=live.append)
    body = capture.begin(b"request")
    for _ in range(http_observation.MAX_PROGRESS + 5):
        body.progress(b"data")
    assert len(live) == 1 and live[0].fragments == http_observation.MAX_PROGRESS + 1
    assert len([row for row in records if row.phase == "progress"]) == http_observation.MAX_PROGRESS
    now += 1_000_000_000
    body.progress(b"tail")
    assert live[-1].fragments == http_observation.MAX_PROGRESS + 6
    assert live[-1].byte_count == 4 * live[-1].fragments
    assert live[-1].elapsed_ns == 1_000_000_000
    body.end("eof")
    assert records[-1].fragments == live[-1].fragments
    assert records[-1].sequence == http_observation.MAX_PROGRESS + 2
