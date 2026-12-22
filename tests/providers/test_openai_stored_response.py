import importlib.util
import json
import secrets
from contextlib import asynccontextmanager

import pytest

from llmcore.exceptions import ConfigError, ProviderError, RequestScheduleError, StreamCompletionUnconfirmed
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

    ballot = "The original Council ballot."
    message = {"type": "message", "id": "msg_ballot", "role": "assistant", "status": "completed",
               "content": [{"type": "output_text", "text": ballot, "annotations": []}]}
    text_events = [
        {"type": "response.output_text.delta", "sequence_number": 1, "output_index": 0,
         "content_index": 0, "item_id": message["id"], "delta": ballot},
        {"type": "response.output_text.done", "sequence_number": 2, "output_index": 0,
         "content_index": 0, "item_id": message["id"], "text": ballot},
        {"type": "response.output_item.done", "sequence_number": 3, "output_index": 0, "item": message},
        {"type": "response.completed", "sequence_number": 4, "response": {**terminal, "output": [message]}},
    ]

    async def transport(_transport, request):
        assert request.url.host == "api.openai.com"
        if request.url.path == "/v1/models":
            return http.Response(200, json={"object": "list", "data": []})
        requests.append((request.method, str(request.url), json.loads(request.content) if request.content else None))
        assert request.headers.get("authorization") == f"Bearer {config['api_key']}"
        if options.get("require_slot"):
            assert options.get("slot_active") is True
        events = text_events if options.get("text") else options["get_events"]
        if request.method == "POST":
            opening = [created, *events] if options.get("complete_post") else [created]
            return http.Response(200, headers={"content-type": "text/event-stream"}, text=_sse(opening))
        assert request.method == "GET"
        assert request.url.path == f"/v1/responses/{response_id}"
        assert dict(request.url.params) == {"starting_after": "0", "stream": "true"}
        if options["get_status"] != 200:
            return http.Response(options["get_status"], json={"error": {"message": "Unavailable"}})
        return http.Response(200, headers={"content-type": "text/event-stream"}, text=_sse(events))

    monkeypatch.setattr(http.AsyncHTTPTransport, "handle_async_request", transport)
    config = {"api_key": secrets.token_urlsafe(32), "default_model": "gpt-5-fixture", "responses_api": "always",
              "base_url": "https://api.openai.com/v1", "max_retries": 3}
    return config, requests, options


async def _record_interrupted(provider, tools=None):
    receipts = []

    async def record(receipt):
        receipts.append(receipt)

    stream = await provider.chat_completion([Message(role=Role.USER, content="Read notes.txt.")],
                                            stream=True, tools=tools, _record_stored_response=record)
    with pytest.raises(StreamCompletionUnconfirmed, match="expected checkpoint or reply"):
        await anext(stream)
    assert len(receipts) == 1
    return receipts[0]


@pytest.mark.asyncio
@pytest.mark.parametrize("normalize", [None, True, False])
async def test_native_openai_preserves_optional_tool_arguments(stored_responses, monkeypatch, normalize):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    config, requests, options = stored_responses
    if normalize is not None:
        config["responses_normalize_tool_schemas"] = normalize
    options["complete_post"] = True
    parameters = {"type": "object", "properties": {"files": {"type": "array", "items": {
        "type": "object", "properties": {"path": {"type": "string"}, "edits": {"type": "array"},
                                         "line_edits": {"type": "array"}}, "required": ["path"],
    }}}, "required": ["files"]}
    raw = {"type": "function", "name": "explicit", "strict": True,
           "parameters": {"type": "object", "properties": {}, "additionalProperties": False}}
    provider = OpenAIProvider(config)
    try:
        stream = await provider.chat_completion(
            [Message(role=Role.USER, content="Patch the kept file.")], stream=True,
            tools=[Tool(name="patch_files", description="Patch files", parameters=parameters)], extra_tools=[raw],
        )
        chunks = [chunk async for chunk in stream]
        assert chunks[-1]["choices"][0]["finish_reason"] == "tool_calls"
        [generated, explicit] = requests[0][2]["tools"]
        assert generated["parameters"] == parameters
        if normalize is True:
            assert "strict" not in generated
        else:
            assert generated["strict"] is False
        assert explicit == raw
    finally:
        await provider.close()


@pytest.mark.asyncio
async def test_resume_original_openai_tool_stream(stored_responses):
    config, requests, _ = stored_responses
    reader = Tool(name="read_file", description="Read a file", parameters={
        "type": "object", "properties": {"path": {"type": "string"}, "limit": {"type": "integer"}},
        "required": ["path"],
    })
    provider = OpenAIProvider({**config, "responses_normalize_tool_schemas": True})
    try:
        receipt = await _record_interrupted(provider, tools=[reader])
        assert [method for method, _, _ in requests] == ["POST"]
        assert requests[0][2]["background"] is requests[0][2]["store"] is requests[0][2]["stream"] is True
        assert "strict" not in requests[0][2]["tools"][0]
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
@pytest.mark.parametrize("scheduled", [False, True])
async def test_llmcore_reopens_the_same_pinned_session(monkeypatch, tmp_path, stored_responses, scheduled):
    config, requests, options = stored_responses
    checkpoints = []
    slots = []

    class Schedule:
        @asynccontextmanager
        async def slot(self, instance, model):
            slots.append((instance, model))
            assert not options.get("slot_active")
            options["slot_active"] = True
            try:
                yield
            finally:
                options["slot_active"] = False

    schedule = {"request_schedule": Schedule()} if scheduled else {}
    options["require_slot"] = scheduled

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
        feedback = {}
        if scheduled:
            session = await core._session_manager.load_or_create_session(session_id)
            session.add_message("Read the earlier file.", Role.USER)
            assistant = session.add_message("", Role.ASSISTANT)
            assistant.tool_calls = [{"id": "call_earlier", "type": "function", "function": {
                "name": "read_file", "arguments": '{"path":"earlier.txt"}',
            }}]
            await core._session_manager.save_session(session)
            result = Message(role=Role.TOOL, content="Earlier file content", tool_call_id="call_earlier")
            feedback = {"extra_messages": [result], "required_tool_result_ids": (result.id,),
                        "observe_tool_results": (result.id,)}
        pin = await core.get_session_input_pin(session_id)
        target = core.preview_chat_target("openai:gpt-5-fixture").spec()
        destination = core.preview_chat_destination(target).revision
        stream = await core.chat("Read notes.txt.", session_id=session_id, target=target, stream=True,
                                 session_input_pin=pin, completion_key=key, retain_tool_requests=True,
                                 tools=[Tool(name="read_file", description="Read a local file", parameters={
                                     "type": "object", "properties": {"path": {"type": "string"}}, "required": ["path"],
                                 })], expected_destinations={target: destination}, record_openai_response=record,
                                 **schedule, **feedback)
        with pytest.raises(StreamCompletionUnconfirmed):
            async for _ in stream:
                pass
        assert len(checkpoints) == 1
        assert await core.get_saved_chat_completion(pin, key) is None
        if scheduled:
            assert slots == [("openai", "gpt-5-fixture")]
            assert checkpoints[0]["tool_results"][0]["message_id"] == result.id
    finally:
        await core.close()


    core = await LLMCore.create(config_overrides=settings)
    try:
        if scheduled:
            with pytest.raises(RequestScheduleError, match="requires a provider slot"):
                await core.recover_openai_completion(pin, key, target=target, checkpoint=checkpoints[0])
            assert [method for method, _, _ in requests] == ["POST"]
        saved = await core.recover_openai_completion(pin, key, target=target, checkpoint=checkpoints[0], **schedule)
        assert saved.stream_finish_reason == "tool_calls"
        assert saved.assistant.tool_calls[0]["id"] == "call_fixture"
        assert saved.usage.reported_model == "gpt-5-fixture-revision"
        assert saved.usage.prompt_tokens == 20 and saved.usage.completion_tokens == 7
        assert saved.usage.destination_revision == destination
        if scheduled:
            assert slots == [("openai", "gpt-5-fixture")] * 2 and options["slot_active"] is False
            assert saved.usage.tool_results[0].message_id == result.id and saved.usage.tool_results[0].call_id == "call_earlier"
        assert (await core.get_session(session_id)).messages[-2].content == "Read notes.txt."
        assert (await core.recover_openai_completion(pin, key, target=target, checkpoint=checkpoints[0])) == saved
        assert [method for method, _, _ in requests] == ["POST", "GET"]
    finally:
        await core.close()

@pytest.mark.asyncio
@pytest.mark.parametrize("scheduled", [False, True])
async def test_llmcore_recovers_private_text_without_creating_a_session(monkeypatch, tmp_path, stored_responses, scheduled):
    config, requests, options = stored_responses
    options.update(text=True, require_slot=scheduled)
    checkpoints, slots = [], []

    class Schedule:
        @asynccontextmanager
        async def slot(self, instance, model):
            slots.append((instance, model))
            options["slot_active"] = True
            try:
                yield
            finally:
                options["slot_active"] = False

    def configure(manager):
        manager._providers["openai"] = OpenAIProvider(config)
        manager._default_provider_name = "openai"

    async def record(checkpoint):
        checkpoints.append(checkpoint)

    monkeypatch.setattr(ProviderManager, "_load_configured_providers", configure)
    settings = {"storage": {"session": {"type": "json", "path": str(tmp_path / "sessions")},
                             "vector": {"type": ""}}, "embedding": {"enabled": False}}
    schedule = Schedule() if scheduled else None
    core = await LLMCore.create(config_overrides=settings)
    try:
        target = core.preview_chat_target("openai:gpt-5-fixture").spec()
        destination = core.preview_chat_destination(target).revision
        request = dict(target=target, stream=True, save_session=False, enable_rag=False, native_search=False,
                       expected_destinations={target: destination}, record_openai_text_response=record,
                       request_schedule=schedule)
        with pytest.raises(ConfigError, match="fresh ephemeral"):
            await core.chat_with_usage("Never sent.", session_id="must-not-exist", **request)
        with pytest.raises(StreamCompletionUnconfirmed):
            await core.chat_with_usage("Private Council prompt.", **request)
        [checkpoint] = checkpoints
        assert checkpoint.keys() == {"version", "target", "operation", "scheduled"}
        assert checkpoint["scheduled"] is scheduled
        assert "Private Council prompt" not in repr(checkpoint) and config["api_key"] not in repr(checkpoint)
        assert [method for method, _, _ in requests] == ["POST"]
        assert requests[0][2]["background"] is requests[0][2]["store"] is True
    finally:
        await core.close()

    core = await LLMCore.create(config_overrides=settings)
    try:
        if scheduled:
            with pytest.raises(RequestScheduleError, match="requires a provider slot"):
                await core.recover_openai_text_response(target, checkpoint)
        recovered, usage = await core.recover_openai_text_response(target, checkpoint, request_schedule=schedule)
        assert recovered == "The original Council ballot."
        assert (usage.prompt_tokens, usage.completion_tokens, usage.total_tokens) == (20, 7, 27)
        assert usage.configured_instance == "openai" and usage.reported_model == "gpt-5-fixture-revision"
        assert usage.destination_revision == destination and usage.finish_reason == "stop"
        options["complete_post"] = True
        assert await core.chat_with_usage("Private Council prompt.", **request) == (recovered, usage)
        assert [method for method, _, _ in requests] == ["POST", "GET", "POST"]
        assert slots == [("openai", "gpt-5-fixture")] * (3 if scheduled else 0)
        assert not list((tmp_path / "sessions").rglob("*.json"))
    finally:
        await core.close()
