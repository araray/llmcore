import importlib.util
import json
import secrets

import pytest

from llmcore.exceptions import ConfigError, ProviderError, StreamCompletionUnconfirmed
from llmcore.api import LLMCore
from llmcore.models import Message, Role, Tool
from llmcore.providers.openai_provider import OpenAIProvider
from llmcore.providers.manager import ProviderManager


def _sse(events):
    return "".join(f"data: {json.dumps(event)}\n\n" for event in events)


@pytest.fixture
def stored_responses(monkeypatch):
    pytest.importorskip("openai")
    http = pytest.importorskip("httpx2" if importlib.util.find_spec("httpx2") else "httpx")
    requests = []
    response_id = "resp_original"
    tool = {"type": "function_call", "id": "fc_fixture", "call_id": "call_fixture", "name": "read_file",
            "arguments": '{"path":"notes.txt"}', "status": "completed"}
    terminal = {"id": response_id, "object": "response", "status": "completed", "created_at": 1,
                "model": "gpt-5-fixture-revision", "store": True, "background": True, "output": [tool],
                "usage": {"input_tokens": 20, "output_tokens": 7, "total_tokens": 27}}
    created = {"type": "response.created", "sequence_number": 0,
               "response": {**terminal, "status": "queued", "output": [], "usage": None}}
    queued = {**created, "type": "response.queued", "sequence_number": 1}
    remaining = [
        queued, queued,
        {"type": "response.output_item.added", "sequence_number": 2, "output_index": 0,
         "item": {**tool, "arguments": "", "status": "in_progress"}},
        {"type": "response.function_call_arguments.delta", "sequence_number": 3, "output_index": 0,
         "item_id": tool["id"], "delta": tool["arguments"]},
        {"type": "response.function_call_arguments.done", "sequence_number": 4, "output_index": 0,
         "item_id": tool["id"], "arguments": tool["arguments"], "name": tool["name"]},
        {"type": "response.output_item.done", "sequence_number": 5, "output_index": 0, "item": tool},
        {"type": "response.completed", "sequence_number": 6, "response": terminal},
    ]
    options = {"get_status": 200, "get_events": remaining}

    async def transport(_transport, request):
        assert request.url.host == "api.openai.com"
        if request.url.path == "/v1/models":
            return http.Response(200, json={"object": "list", "data": []})
        requests.append((request.method, str(request.url), json.loads(request.content) if request.content else None))
        if request.method == "POST":
            return http.Response(200, headers={"content-type": "text/event-stream"}, text=_sse([created]))
        assert request.method == "GET"
        assert request.url.path == f"/v1/responses/{response_id}"
        assert dict(request.url.params) == {"starting_after": "0", "stream": "true"}
        if options["get_status"] != 200:
            return http.Response(options["get_status"], json={"error": {"message": "Unavailable"}})
        return http.Response(200, headers={"content-type": "text/event-stream"}, text=_sse(options["get_events"]))

    monkeypatch.setattr(http.AsyncHTTPTransport, "handle_async_request", transport)
    config = {"api_key": secrets.token_urlsafe(32), "default_model": "gpt-5-fixture", "responses_api": "always",
              "base_url": "https://api.openai.com/v1", "max_retries": 3}
    return config, requests, options


async def _record_interrupted(provider):
    receipts = []

    async def record(receipt):
        receipts.append(receipt)

    stream = await provider.chat_completion([Message(role=Role.USER, content="Read notes.txt.")],
                                            stream=True, _record_stored_response=record)
    with pytest.raises(StreamCompletionUnconfirmed, match="expected checkpoint or reply"):
        await anext(stream)
    assert len(receipts) == 1
    return receipts[0]


@pytest.mark.asyncio
async def test_resume_original_openai_tool_stream(stored_responses):
    config, requests, _ = stored_responses
    provider = OpenAIProvider(config)
    try:
        receipt = await _record_interrupted(provider)
        assert [method for method, _, _ in requests] == ["POST"]
        assert requests[0][2]["background"] is requests[0][2]["store"] is requests[0][2]["stream"] is True
        assert config["api_key"] not in repr(receipt)
    finally:
        await provider.close()

    recovered = OpenAIProvider(config)
    try:
        chunks = [chunk async for chunk in await recovered.retrieve_stored_response(receipt)]
        assert [method for method, _, _ in requests] == ["POST", "GET"]
        assert chunks[0]["choices"][0]["delta"]["tool_calls"][0]["id"] == "call_fixture"
        assert chunks[1]["choices"][0]["delta"]["tool_calls"][0]["function"]["arguments"] == '{"path":"notes.txt"}'
        assert chunks[-1]["choices"][0]["finish_reason"] == "tool_calls"
        assert chunks[-1]["usage"]["total_tokens"] == 27
    finally:
        await recovered.close()


@pytest.mark.asyncio
async def test_wrong_project_and_missing_response_do_not_resend(stored_responses):
    config, requests, options = stored_responses
    original = OpenAIProvider(config)
    different = OpenAIProvider({**config, "project": secrets.token_urlsafe(18)})
    try:
        receipt = await _record_interrupted(original)
        with pytest.raises(StreamCompletionUnconfirmed, match="different route or credential"):
            await different.retrieve_stored_response(receipt)
        assert [method for method, _, _ in requests] == ["POST"]
        options["get_status"] = 404
        with pytest.raises(ProviderError) as missing:
            await original.retrieve_stored_response(receipt)
        assert missing.value.status_code == 404
        assert [method for method, _, _ in requests] == ["POST", "GET"]
    finally:
        await original.close()
        await different.close()


@pytest.mark.asyncio
async def test_reject_interrupted_lookup_and_unapproved_storage(stored_responses):
    config, requests, options = stored_responses
    provider = OpenAIProvider(config)
    try:
        receipt = await _record_interrupted(provider)
        options["get_events"] = options["get_events"][:-1]
        with pytest.raises(StreamCompletionUnconfirmed, match="expected checkpoint or reply"):
            async for _ in await provider.retrieve_stored_response(receipt):
                pass
        with pytest.raises(ConfigError, match="storage consent"):
            await provider.chat_completion([Message(role=Role.USER, content="Check.")], stream=True,
                                           store=False, _record_stored_response=lambda _: pytest.fail("checkpoint"))
        await provider.chat_completion([Message(role=Role.USER, content="Check.")], stream=True)
        assert [method for method, _, _ in requests] == ["POST", "GET", "POST"]
        assert requests[-1][2]["store"] is False and "background" not in requests[-1][2]
    finally:
        await provider.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("conflict", ["identity", "function_chunk"])
async def test_reject_conflicting_repeated_event_cursor(stored_responses, conflict):
    config, requests, options = stored_responses
    provider = OpenAIProvider(config)
    try:
        receipt = await _record_interrupted(provider)
        events = options["get_events"]
        if conflict == "identity":
            events[1] = {**events[1], "response": {**events[1]["response"], "id": "resp_changed"}}
        else:
            events.insert(4, events[3])
        with pytest.raises(StreamCompletionUnconfirmed, match="invalid event cursor"):
            async for _ in await provider.retrieve_stored_response(receipt):
                pass
        assert [method for method, _, _ in requests] == ["POST", "GET"]
    finally:
        await provider.close()


@pytest.mark.asyncio
async def test_llmcore_reopens_the_same_pinned_session(monkeypatch, tmp_path, stored_responses):
    config, requests, _ = stored_responses
    checkpoints = []

    def configure(manager):
        manager._providers["openai"] = OpenAIProvider(config)
        manager._default_provider_name = "openai"

    async def record(checkpoint):
        checkpoints.append(json.loads(json.dumps(checkpoint)))

    monkeypatch.setattr(ProviderManager, "_load_configured_providers", configure)
    settings = {"storage": {"session": {"type": "json", "path": str(tmp_path / "sessions")},
                             "vector": {"type": ""}}, "embedding": {"enabled": False}}
    core = await LLMCore.create(config_overrides=settings)
    session_id, key = "stored-response-fixture", secrets.token_hex(16)
    try:
        pin = await core.get_session_input_pin(session_id)
        target = core.preview_chat_target("openai:gpt-5-fixture").spec()
        destination = core.preview_chat_destination(target).revision
        stream = await core.chat("Read notes.txt.", session_id=session_id, target=target, stream=True,
                                 session_input_pin=pin, completion_key=key, retain_tool_requests=True,
                                 tools=[Tool(name="read_file", description="Read a local file", parameters={
                                     "type": "object", "properties": {"path": {"type": "string"}}, "required": ["path"],
                                 })], expected_destinations={target: destination}, record_openai_response=record)
        with pytest.raises(StreamCompletionUnconfirmed):
            async for _ in stream:
                pass
        assert len(checkpoints) == 1
        assert await core.get_saved_chat_completion(pin, key) is None
    finally:
        await core.close()

    core = await LLMCore.create(config_overrides=settings)
    try:
        saved = await core.recover_openai_completion(pin, key, target=target, checkpoint=checkpoints[0])
        assert saved.stream_finish_reason == "tool_calls"
        assert saved.assistant.tool_calls[0]["id"] == "call_fixture"
        assert saved.usage.reported_model == "gpt-5-fixture-revision"
        assert saved.usage.prompt_tokens == 20 and saved.usage.completion_tokens == 7
        assert saved.usage.destination_revision == destination
        assert (await core.get_session(session_id)).messages[-2].content == "Read notes.txt."
        assert (await core.recover_openai_completion(pin, key, target=target, checkpoint=checkpoints[0])) == saved
        assert [method for method, _, _ in requests] == ["POST", "GET"]
    finally:
        await core.close()
