"""Verify definitive rejection evidence at the native SDK boundary."""

import asyncio
import hashlib
import importlib.util
import json
import socket
from contextlib import asynccontextmanager
from dataclasses import replace
from decimal import Decimal
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from llmcore import LLMCore
from llmcore.context import (
    ContextRecovery,
    ContextRequestRejected,
    ContextRetryRefused,
    HistoryHandoff,
    ToolResultProjection,
    history_handoff_digest,
)
from llmcore.context.tool_feedback import (
    ToolProposalIssue,
    ToolProposalIssueCode,
    ToolProposalSchemaIssue,
    ToolSchemaViolation,
)
from llmcore.exceptions import (
    ConfigError, LLMCoreError, ProviderError, RequestScheduleError, RequiredContextOverflow,
    SessionInputChanged, StreamCompletionUnconfirmed,
)
from llmcore.memory.manager import MemoryManager
from llmcore.model_cards.schema import ModelCard
from llmcore.models import ChatSession, Message, Role, Tool
from llmcore.routing.reservations import DestinationChanged, SpendError, SpendUnconfirmed
from llmcore.sessions import SessionInputPin
from llmcore.sessions.pending_reply import restore_session
from llmcore.usage import ObservedToolResult


OPENROUTER_MODEL = "z-ai/glm-5.3-flash"
OPENROUTER_TARGET = f"openrouter:{OPENROUTER_MODEL}"
OPENAI_TARGET = "openai:openai-fixture"


def _tool_stream_choices(scenario):
    def choice(**delta):
        return {"index": 0, "delta": delta}

    def fragment(index, arguments, **fields):
        return {"index": index, "function": {"arguments": arguments}, **fields}

    if scenario.startswith("tool-named-stop"):
        name = "different" if scenario == "tool-named-stop-wrong" else "read"
        call = fragment(0, '{"key":', id="named")
        call["function"]["name"] = name
        chunks = [
            choice(tool_calls=[call]),
            choice(tool_calls=[fragment(0, '"value"' if scenario == "tool-named-stop-malformed" else '"value"}')]),
        ]
        if scenario == "tool-named-stop-multiple":
            extra = fragment(1, "{}", id="extra")
            extra["function"]["name"] = name
            chunks.append(choice(tool_calls=[extra]))
        if scenario == "tool-named-stop-text":
            chunks.append(choice(content="Unexpected accompanying text"))
        return [*chunks, {**choice(), "finish_reason": "stop"}]

    index_one = fragment(1, '{"co', type="function")
    if scenario == "tool-conflict":
        index_one["function"]["name"] = "different"
    index_zero = fragment(0, '{ "key": ', id="second" if scenario in {"tool-collision", "tool-cap-collision"} else "first")
    index_zero["function"]["name"] = "read"
    end = 'lor": 25}' if scenario == "tool-schema-bound" else 'lor": "green"}'
    end_index_one = fragment(1, end, id="second")
    end_index_one["function"]["name"] = "read"
    reasoning_field = "reasoning" if scenario == "tool-native-vllm" else "reasoning_content"
    chunks = [
        choice(content="Two reads.", **{reasoning_field: "Fixture replay state."}),
        choice(tool_calls=[index_one]),
    ]
    if scenario != "tool-sparse":
        chunks.append(choice(tool_calls=[index_zero]))
    chunks.append(choice(tool_calls=[end_index_one]))
    if scenario != "tool-sparse":
        end = '"value", "key": 2}' if scenario == "tool-json" else '"value" }'
        chunks.append(choice(tool_calls=[fragment(0, end)]))
    reason = "length" if scenario.startswith("tool-cap") else "tool_calls"
    if scenario != "tool-cap-no-finish":
        chunks.append({**choice(), "finish_reason": reason})
    if scenario == "tool-after":
        chunks.append(choice(tool_calls=[fragment(0, " ")]))
    return chunks


@pytest.fixture
async def native(tmp_path, monkeypatch, request):
    pytest.importorskip("openai")
    httpx = pytest.importorskip("httpx")
    from llmcore.providers.deepseek_provider import DeepSeekProvider
    from llmcore.providers.kimi_provider import KimiProvider
    from llmcore.providers.manager import ProviderManager
    from llmcore.providers.openai_provider import OpenAIProvider
    from llmcore.providers.openrouter_provider import OpenRouterProvider

    class Requests(list):
        closed = []

    requests = Requests()
    requests.input_counts = []
    failures = []
    responses = {httpx.Request: httpx.Response}
    transports = {httpx.Request: (httpx.AsyncByteStream, httpx.RemoteProtocolError)}

    async def transport(_client, request):
        assert request.url.path in ("/v1/chat/completions", "/v1/responses", "/v1/responses/input_tokens")
        payload = json.loads(await request.aread())
        requests.append(payload)
        response = responses[type(request)]
        if failures:
            status, code = failures.pop(0)
            if status == 307:
                return response(307, headers={"Location": code or "/v1/chat/completions"})
            error = code if isinstance(code, dict) else {"code": code}
            return response(
                status, json={"error": {"message": "maximum context length", **error}},
                headers={"Retry-After": "17"} if status == 429 else None,
            )
        if request.url.path == "/v1/responses/input_tokens":
            return response(200, json=requests.input_counts.pop(0))
        if request.url.path == "/v1/responses":
            return _responses_fixture_reply(response, payload)
        if payload.get("stream"):
            scenario = payload["messages"][-1]["content"]
            terminal = {"index": 0, "delta": {}, "finish_reason": "length" if scenario == "cap" else "stop"}
            body = {"object": "chat.completion.chunk", "id": "stream-id", "created": 1, "model": payload["model"]}
            if payload.get("provider", {}).get("only") == ["managed/fixture"]:
                body.update(id="gen-managed-fixture", provider="Managed Fixture")
            text = {"index": 0, "delta": {"content": "Saved stream."}, "finish_reason": None}
            if scenario == "finish-with-text":
                text["finish_reason"] = "stop"
            if payload.get("tools"):
                choices = _tool_stream_choices(scenario)
            else:
                choices = [text] if scenario != "empty" else []
                if scenario not in ("missing-finish", "finish-with-text"):
                    if scenario == "tool-finish":
                        terminal["finish_reason"] = "tool_calls"
                        terminal["delta"] = {"tool_calls": [{"index": 0, "id": "tool", "function": {"name": "read"}}]}
                    choices.append(terminal)
                if scenario == "extra-text":
                    choices.append(text)
            chunks = [{**body, "choices": [item]} for item in choices]
            receipt = {**body, "choices": [], "usage": {"prompt_tokens": 11, "completion_tokens": 2,
                                                        "total_tokens": 13}}
            if scenario == "distinct-usage":
                receipt["usage"].update(prompt_tokens=23, total_tokens=25)
            if scenario == "bad-usage":
                receipt["usage"]["total_tokens"] = 12
            if scenario == "wrong-model":
                receipt["model"] = "unquoted-model"
            if scenario == "other-id":
                receipt["id"] = "other-reply"
            if scenario == "bad-id":
                receipt["id"] = 8
            if scenario == "changed-replay-trailer":
                receipt["choices"] = [
                    {"index": 0, "delta": {"replay_reasoning_content": "Changed replay state."}, "finish_reason": None},
                ]
            if scenario not in ("no-usage", "tool-cap-no-usage"):
                chunks.append(receipt)
            if scenario == "context-error-after-text":
                chunks = [
                    {**body, "choices": [text]},
                    {**body, "choices": [], "error": {
                        "code": "context_length_exceeded", "message": "Late gateway error",
                    }},
                ]
            frames = "".join(f"data: {json.dumps(chunk)}\n\n" for chunk in chunks)
            headers = {"Content-Type": "text/event-stream"}
            if scenario in ("transport-failure", "waiting-for-tail", "tool-cap-transport-failure"):
                byte_stream, failure = transports[type(request)]

                class InterruptedBody(byte_stream):
                    async def __aiter__(self):
                        if scenario == "waiting-for-tail":
                            yield f"data: {json.dumps(chunks[0])}\n\n".encode()
                            await asyncio.Future()
                        yield frames.encode()
                        raise failure("Scripted transport interruption after finish")

                    async def aclose(self):
                        requests.closed.append(scenario)

                return response(200, stream=InterruptedBody(), headers=headers)
            return response(200, content=frames + "data: [DONE]\n\n", headers=headers)
        return response(
            200,
            json={
                "id": "complete",
                "object": "chat.completion",
                "created": 1,
                "model": payload["model"],
                "choices": [
                    {
                        "index": 0,
                        "finish_reason": "length" if payload["messages"][-1]["content"] == "Buffered cutoff." else "stop",
                        "message": {"role": "assistant", "content": "Done."},
                    }
                ],
                "usage": {"prompt_tokens": 11, "completion_tokens": 2, "total_tokens": 13},
            },
        )

    def no_network(*args, **kwargs):
        pytest.fail("Fixture may only use its in-process transport")

    def configure(manager):
        for name, provider in (("deepseek", DeepSeekProvider), ("kimi", KimiProvider)):
            manager._providers[name] = provider(
                {
                    "api_key": "fixture",
                    "base_url": "https://offline.invalid/v1",
                    "default_model": f"{name}-fixture",
                    "thinking": "disabled",
                    "responses_api": "never",
                }
            )
        manager._providers["openrouter"] = OpenRouterProvider({
            "api_key": "fixture",
            "base_url": "https://offline.invalid/v1",
            "default_model": OPENROUTER_MODEL,
            "backend": "openai",
            "provider_preferences": {"order": ["z-ai"], "zdr": True},
        })
        manager._providers["openai"] = OpenAIProvider({
            "api_key": "fixture",
            "default_model": "openai-fixture",
            "responses_api": "never",
            "max_retries": 3,
        })
        manager._default_provider_name = "kimi"

    monkeypatch.setattr(socket, "getaddrinfo", no_network)
    monkeypatch.setattr(httpx.AsyncHTTPTransport, "handle_async_request", transport)
    if importlib.util.find_spec("httpx2") is not None:
        import httpx2

        responses[httpx2.Request] = httpx2.Response
        transports[httpx2.Request] = (httpx2.AsyncByteStream, httpx2.RemoteProtocolError)
        monkeypatch.setattr(httpx2.AsyncHTTPTransport, "handle_async_request", transport)
    monkeypatch.setattr(ProviderManager, "_load_configured_providers", configure)
    monkeypatch.setattr(MemoryManager, "_get_precise_context_length", AsyncMock(return_value=8192))
    monkeypatch.setattr(KimiProvider, "estimate_tokens", AsyncMock(return_value=None))
    backend = getattr(request, "param", "json")
    core = await LLMCore.create(
        config_overrides={
            "storage": {
                "vector": {"type": ""},
                "session": {"type": backend, "path": str(tmp_path / "sessions")},
            },
            "embedding": {"enabled": False},
            "routing": {
                "enabled": True,
                "default_pool": "proof",
                "pools": {
                    "proof": {
                        "strategy": "priority",
                        "targets": ["kimi:kimi-fixture", "deepseek:deepseek-fixture"],
                    }
                },
            },
        }
    )
    try:
        yield core, requests, failures
    finally:
        await core.close()


def _responses_fixture_reply(response, payload):
    text = "Saved Responses reply."
    result = {
        "id": "resp_fixture", "object": "response", "status": "completed",
        "created_at": 1, "model": payload["model"],
        "output": [{"id": "msg_fixture", "type": "message", "role": "assistant", "status": "completed",
                    "content": [{"type": "output_text", "text": text, "annotations": []}]}],
        "usage": {"input_tokens": 20, "output_tokens": 4, "total_tokens": 24, "input_tokens_details": {
            "cached_tokens": 10, "cache_write_tokens": 6,
            "cache_write_tokens_details": {"ttl_30m_tokens": 4, "ttl_12h_tokens": 2},
        }},
    }
    events = [
        {"type": "response.created", "response": {**result, "status": "in_progress", "output": [], "usage": None}},
        {"type": "response.output_text.delta", "item_id": "msg_fixture", "output_index": 0,
         "content_index": 0, "delta": text},
    ]
    prompt = payload["input"][-1].get("content")
    if not isinstance(prompt, str):
        prompt = ""
    if prompt.startswith("guarded cutoff") or prompt in {"recorded tool", "recorded conflicting proposal", "recorded undrained proposal"}:
        cutoff = prompt.startswith("guarded cutoff")
        arguments = '{"file":' if cutoff else '{"file":"fixture.txt"}'
        function = {"id": "fc_fixture", "type": "function_call", "name": "read", "call_id": "call_fixture",
                    "arguments": arguments, "status": "incomplete" if cutoff else "completed"}
        result["output"] = [function]
        if cutoff:
            result.update(status="incomplete", incomplete_details={"reason": "max_output_tokens"})
        elif prompt == "recorded conflicting proposal":
            function["arguments"] = '{"file":"different.txt"}'
        events[-1:] = [
            {"type": "response.output_item.added", "output_index": 0, "item": {**function, "arguments": ""}},
            {"type": "response.function_call_arguments.delta", "output_index": 0, "item_id": "fc_fixture",
             "delta": arguments},
        ]
        if prompt == "guarded cutoff conflicting item":
            function["call_id"] = "different_call"
        elif prompt == "guarded cutoff missing usage":
            result.pop("usage")
    if prompt == "guarded missing count":
        result["usage"].pop("output_tokens")
    elif prompt == "guarded conflicting count":
        result["usage"]["total_tokens"] += 1
    elif prompt == "guarded changed identity":
        result["id"] = "resp_other"
    elif prompt == "guarded overrun":
        result["usage"].update(output_tokens=41, total_tokens=61)
    if not payload["stream"]:
        return response(200, json=result)
    if prompt == "late rejection":
        events.append({"type": "response.failed", "response": {
            **result, "status": "failed", "error": {"code": "context_length_exceeded", "message": "late failure"},
        }})
    elif prompt != "recorded missing terminal":
        events.append({"type": f"response.{result['status']}", "response": result})
    if prompt == "recorded undrained proposal":
        events.append({"type": "response.output_text.delta", "item_id": "msg_fixture", "output_index": 1,
                       "content_index": 0, "delta": "Late output."})
    frames = "".join(
        f"event: {event['type']}\ndata: {json.dumps({**event, 'sequence_number': index})}\n\n"
        for index, event in enumerate(events)
    )
    return response(200, content=frames, headers={"Content-Type": "text/event-stream"})


@pytest.mark.parametrize("stream", [False, True], ids=["buffered", "recorded-stream"])
@pytest.mark.parametrize("provider", ["openai", "kimi", "deepseek"])
async def test_responses_recovery_pins_the_api_and_preserves_native_exchange(native, monkeypatch, stream, provider):
    llm, sent, failures = native
    adapter = llm.get_provider(provider)
    setting = "_responses_policy" if provider == "openai" else "responses_api"
    target = f"{provider}:{provider}-fixture#{provider}"
    monkeypatch.setattr(adapter, setting, "always")
    assert llm.can_record_context_stream(target=target)
    assert llm.preview_context_retry_target(target).spec() == target
    old = [Message(role="user", content="Prior request"), Message(role="assistant", content="Old detail. " * 800)]
    call = Message(role="assistant", content="")
    call.tool_calls = [{"id": "keep-call", "type": "function",
                        "function": {"name": "read", "arguments": '{"file":"fixture.txt"}'}}]
    call.metadata = {"reasoning_items": [{"id": "rs_fixture", "type": "reasoning", "summary": [],
                                         "encrypted_content": "fixture-reasoning"}]}
    result = Message(role="tool", content="Verified tool result.", tool_call_id="keep-call")
    await llm._session_manager.save_session(ChatSession(id="responses-retry", messages=[
        Message(role="system", content="Keep the system instruction."), *old,
        Message(role="user", content="Read the file."), call,
    ]))
    pin = await llm.get_session_input_pin("responses-retry")
    completion = "f" * 32
    options = {"session_id": pin.session_id, "extra_messages": [result], "required_tool_result_ids": (result.id,),
               "retain_tool_requests": True,
               "tools": [Tool(name="read", description="Read a file.", parameters={"type": "object"})]}
    observed = {"version": 1, "prompt_tokens": 20, "completion_tokens": 4, "cached_tokens": 10,
                "cache_write_tokens": 6, "cache_write_in_prompt": True, "cache_write_12h_tokens": 2}

    async def send(**kwargs):
        if not stream:
            reply, usage = await llm.chat_with_usage("Continue.", **options, **kwargs)
            assert usage.provider_usage == observed
            return reply
        parts = await llm.chat("Continue.", stream=True, session_input_pin=pin, completion_key=completion,
                               **options, **kwargs)
        return "".join([part async for part in parts])

    failures.append((400, "context_length_exceeded"))
    with pytest.raises(ContextRequestRejected) as rejected:
        await send(target=target, context_recovery=ContextRecovery())
    proof = rejected.value.receipt
    assert proof.api == "responses" and proof.record()["api"] == "responses"
    canonical = json.dumps(
        {name: sent[0][name] for name in ("input", "instructions", "tools")},
        ensure_ascii=False, sort_keys=True, separators=(",", ":"),
    )
    assert proof.input_bytes == len(canonical.encode()) and len(sent) == 1
    if stream:
        assert await llm.get_saved_chat_completion(pin, completion) is None
    retry = ContextRecovery(retry_after=type(proof)(**proof.record()))
    with pytest.raises(ContextRetryRefused, match="did not shrink"):
        await send(context_recovery=retry)
    cut = HistoryHandoff(tuple(message.id for message in old), history_handoff_digest(old), "Prior work summarized.")
    with monkeypatch.context() as changed_route:
        changed_route.setattr(adapter, setting, "never")
        with pytest.raises(ContextRetryRefused, match="native API changed"):
            await send(context_recovery=retry, history_handoff=cut)
    assert len(sent) == 1
    assert await send(context_recovery=retry, history_handoff=cut) == "Saved Responses reply."
    rejected_wire, retried_wire = sent
    assert rejected_wire["input"][-5:] == retried_wire["input"][-5:]
    assert rejected_wire["instructions"] == retried_wire["instructions"]
    assert rejected_wire["tools"] == retried_wire["tools"]
    assert [item.get("type") for item in retried_wire["input"][-4:-1]] == [
        "reasoning", "function_call", "function_call_output",
    ]
    if stream:
        saved = await llm.get_saved_chat_completion(pin, completion)
        assert saved.assistant.content == "Saved Responses reply." and saved.stream_finish_reason == "stop"
        assert saved.usage.provider_usage == observed

    tariff = ModelCard(
        provider="openai", model_id="gpt-6.2-sol", model_type="chat",
        pricing={"per_million_tokens": {"input": 2.0, "output": 10.0, "cached_input": 0.1,
                                        "cache_write": 2.5, "cache_write_12h": 5.0}},
    )
    monkeypatch.setattr(llm, "_bound_model_cards", lambda: SimpleNamespace(get=lambda *_: tariff))
    estimate = llm.estimate_cost("openai", "gpt-6.2-sol", 14, 4, cached_tokens=10,
                                 cache_write_tokens=6, cache_write_12h_tokens=2)
    assert estimate.total_cost == pytest.approx(0.000069)


@pytest.mark.parametrize("provider", ["openai", "kimi", "deepseek"])
async def test_responses_state_and_late_failure_cannot_authorize_context_retry(native, monkeypatch, provider):
    llm, sent, _ = native
    target = f"{provider}:{provider}-fixture#{provider}"
    setting = "_responses_policy" if provider == "openai" else "responses_api"
    monkeypatch.setattr(llm.get_provider(provider), setting, "always")
    if provider == "openai":
        for options in (
            {"previous_response_id": "prior"},
            {"truncation": "auto"},
            {"extra_body": {"conversation": "prior"}},
            {"extra_body": {"input": ["replacement"]}},
            {"extra_body": {"prompt": {"id": "fixture-template"}}},
            {"extra_body": {"context_management": [{"type": "compaction", "compact_threshold": 512}]}},
        ):
            with pytest.raises(ConfigError, match="Responses recovery requires|requires the prepared Responses fields"):
                await llm.chat("Check.", target=target, context_recovery=ContextRecovery(), **options)
    assert not sent
    pin = await llm.get_session_input_pin("responses-late-error")
    completion = "c" * 32
    stream = await llm.chat(
        "late rejection", target=target, stream=True, session_id=pin.session_id,
        session_input_pin=pin, completion_key=completion, context_recovery=ContextRecovery(),
    )
    assert await anext(stream) == "Saved Responses reply."
    with pytest.raises(LLMCoreError) as failed:
        await anext(stream)
    assert not isinstance(failed.value, ContextRequestRejected)
    assert len(sent) == 1 and await llm.get_saved_chat_completion(pin, completion) is None


async def test_responses_local_input_limit_reports_no_send(native, monkeypatch):
    from llmcore.context.recovery import LocalInputLimitRejection

    llm, sent, _ = native
    monkeypatch.setattr(llm.get_provider("openai"), "_responses_policy", "always")
    with pytest.raises(ContextRequestRejected) as failed:
        await llm.chat("Check.", target=OPENAI_TARGET, context_recovery=ContextRecovery(max_input_tokens=1))
    assert isinstance(failed.value.receipt, LocalInputLimitRejection)
    assert failed.value.receipt.record()["api"] == "responses"
    assert failed.value.request_not_sent and failed.value.receipt.input_limit == 1
    assert not sent


async def test_local_preview_matches_prepared_chat_without_provider_io(native, monkeypatch):
    from llmcore.context.history_handoff import HistoryHandoff, history_handoff_digest

    core, sent, _ = native
    provider = core._provider_manager.get_provider("deepseek")
    core._provider_manager._providers["preview-route"] = provider
    session = ChatSession(id="preview")
    covered = [session.add_message("Old request", Role.USER), session.add_message("Old reply", Role.ASSISTANT)]
    handoff = HistoryHandoff(tuple(message.id for message in covered), history_handoff_digest(covered), "Old work summarized")
    session.add_message("Recent request", Role.USER)
    call = {"id": "read-1", "type": "function", "function": {"name": "read", "arguments": "{}"}}
    assistant = session.add_message("Read call", Role.ASSISTANT)
    assistant.tool_calls = [call]
    result = session.add_message("Native tool result", Role.TOOL)
    result.tool_call_id = "read-1"
    await core._session_manager.save_session(session)
    before = (await core.get_session("preview")).model_dump()
    args = {
        "session_id": "preview", "system_message": "System authority", "provider_name": "preview-route",
        "tools": [Tool(name="read", description="Read a fixture", parameters={"type": "object"})],
        "history_handoff": handoff, "request_guidance": "Scope guidance",
    }
    with monkeypatch.context() as isolated:
        def forbidden(*args, **kwargs):
            pytest.fail("Local preview attempted provider discovery or tokenization")

        isolated.setattr(core._memory_manager, "_get_precise_context_length", forbidden)
        isolated.setattr(provider, "count_message_tokens", forbidden)
        preview = await core.preview_context_for_chat("Draft request", local_only=True, **args)
        assert not sent
        assert core.get_last_interaction_context_info("preview") is None
        assert (await core.get_session("preview")).model_dump() == before
        with pytest.raises(ValueError, match="cannot run RAG"):
            await core.preview_context_for_chat("Draft request", local_only=True, enable_rag=True)

    assert preview["configured_instance"] == "preview-route"
    assert preview["provider"] == "deepseek" and preview["model"] == "deepseek-fixture"
    assert preview["tool_schema_tokens"] > 0
    assert preview["prompt_tokens"] == preview["final_token_count"] + preview["tool_schema_tokens"]
    evidence = preview["preparation_evidence"]
    assert "compacted_history" in evidence["sources"]
    assert any(action == "history_handoff" and count == 2 for action, _, count in evidence["changes"])
    await core.chat("Draft request", save_session=False, **args)
    planned = [(message["role"], message["content"]) for message in preview["prepared_messages"]]
    assert planned == [(message["role"], message["content"]) for message in sent[0]["messages"]]
    assert sent[0]["messages"][-2]["tool_call_id"] == "read-1"
    assert sent[0]["messages"][-1]["content"].endswith("Draft request")


@pytest.mark.parametrize("provider", ["openrouter", "kimi", "deepseek"])
@pytest.mark.parametrize("stream", [False, True])
async def test_prepared_native_input_matches_chat_completions_before_dispatch(native, provider, stream):
    from llmcore.routing.context_manifest import AttemptContextPolicy

    core, requests, _ = native
    model = OPENROUTER_MODEL if provider == "openrouter" else f"{provider}-fixture"
    session = ChatSession(id="native-size")
    session.add_message("Original task.", Role.USER)
    old = session.add_message("Earlier read.", Role.ASSISTANT)
    old.tool_calls = [{"id": "read-old", "type": "function", "function": {
        "name": "read", "arguments": json.dumps({"path": "old.py", "data": "á" * 1600}, ensure_ascii=False),
    }}]
    old.metadata["reasoning_content"] = "Native reasoning replay. " * 100
    if provider == "openrouter":
        old.metadata["reasoning_details"] = [{"type": "reasoning.encrypted", "data": "opaque-replay" * 80}]
    old_result = session.add_message("Earlier feedback. " * 100, Role.TOOL)
    old_result.tool_call_id = "read-old"
    current = session.add_message("Current read.", Role.ASSISTANT)
    current.tool_calls = [{"id": "read-live", "type": "function",
                           "function": {"name": "read", "arguments": '{"path":"current.py"}'}}]
    result = session.add_message("Current live tool result.", Role.TOOL)
    result.tool_call_id = "read-live"
    await core._session_manager.save_session(session)
    compacted = HistoryHandoff(
        (old.id, old_result.id), history_handoff_digest([old, old_result]), "Earlier read summary.",
    )

    measurements = []
    for handoff in (None, compacted):
        events = []
        policy = AttemptContextPolicy(b"o" * 32, http_observer=events.append, capture_native_input=True)
        options = {
            "target": f"{provider}:{model}", "session_id": session.id, "stream": stream,
            "save_session": False, "history_handoff": handoff,
            "tools": [Tool(name="read", description="Read a file", parameters={"type": "object"})],
            "response_format": {"type": "json_object"},
            "attempt_context": policy, "attempt_observer": events.append,
        }
        reply = await core.chat("Continue the original task.", **options)
        if stream:
            async for _ in reply:
                pass
        event, = [item for item in events if item.phase == "native_input_prepared"]
        post, = [item for item in events if item.phase == "request"]
        assert events.index(event) < events.index(post)
        assert (event.request_id, event.attempt_id) == (post.request_id, post.attempt_id)
        estimate = event.native_input
        body = requests[-1]
        assert event.provider == provider and event.model == body["model"] == model
        assert estimate.version == 1 and estimate.exchange == post.exchange == 1
        encoded = json.dumps({key: body[key] for key in ("messages", "tools", "response_format")},
                             ensure_ascii=False, sort_keys=True, separators=(",", ":"))
        assert estimate.input_bytes == len(encoded.encode())
        assert estimate.input_tokens == (len(encoded) + 3) // 4
        assert post.byte_count > estimate.input_bytes
        assert "current.py" not in repr(event) and "opaque-replay" not in repr(event)
        assert any(item.get("tool_call_id") == "read-live" and item["content"] == result.content
                   for item in body["messages"])
        assert any(item.get("tool_calls") == current.tool_calls for item in body["messages"])
        if handoff is None:
            replay, = [item for item in body["messages"] if item.get("tool_calls") == old.tool_calls]
            if provider == "openrouter":
                assert replay["reasoning"] == old.metadata["reasoning_content"]
                assert replay["reasoning_details"] == old.metadata["reasoning_details"]
            else:
                assert replay["reasoning_content"] == old.metadata["reasoning_content"]
        else:
            assert not any(item.get("tool_calls") == old.tool_calls for item in body["messages"])
        measurements.append(estimate)
    assert measurements[0].input_bytes - measurements[1].input_bytes > 6000
    assert measurements[0].input_tokens > measurements[1].input_tokens


async def test_native_size_only_observer_does_not_require_http_capture(native):
    from llmcore.routing.context_manifest import AttemptContextPolicy

    core, requests, _ = native
    events = []
    policy = AttemptContextPolicy(b"s" * 32, capture_manifest=False, capture_native_input=True)
    await core.chat("Text in português.", target=OPENROUTER_TARGET, save_session=False,
                    attempt_context=policy, attempt_observer=events.append)
    assert all(event.http_observation is None and event.context_manifest is None for event in events)
    prepared, = [event for event in events if event.phase == "native_input_prepared"]
    body, = requests
    encoded = json.dumps({"messages": body["messages"]}, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    assert prepared.native_input.input_bytes == len(encoded.encode())
    assert prepared.native_input.input_tokens == (len(encoded) + 3) // 4
    assert prepared.attempt_id == events[-1].attempt_id
    assert events[-1].prompt_tokens == 11


@pytest.mark.parametrize("dispatch", ["chat", "usage", "stream", "fallback"])
async def test_separate_conversation_and_active_handoffs_reach_native_sdk(native, dispatch):
    from llmcore.exceptions import ContextError
    from llmcore.routing.context_manifest import AttemptContextPolicy, handoff_context_identity

    core, sent, failures = native
    session = ChatSession(id="two-cuts")
    system = session.add_message("Original system authority.", Role.SYSTEM)
    prior = [session.add_message("Previous turn.", Role.USER), session.add_message("Previous reply.", Role.ASSISTANT)]
    task = session.add_message("Original task with exact whitespace. \nKeep this paragraph.", Role.USER)

    def exchange(path, result):
        request = session.add_message("", Role.ASSISTANT)
        request.tool_calls = [{"id": "read", "type": "function",
                               "function": {"name": "read", "arguments": json.dumps({"path": path})}}]
        reply = session.add_message(result, Role.TOOL)
        reply.tool_call_id = "read"
        return request, reply

    settled = exchange("old.py", "Retired native result.")
    current = exchange("live.py", "Current native result.")
    await core._session_manager.save_session(session)
    original = (await core.get_session(session.id)).model_dump(mode="json")

    def cut(messages, text):
        return HistoryHandoff(tuple(m.id for m in messages), history_handoff_digest(messages), text)

    older = cut(prior, "Saved prior conversation summary.")
    active = cut(settled, "Settled active work summary.")
    base = {"session_id": session.id, "history_handoff": older, "active_history_handoff": active,
            "request_guidance": "Scoped workspace guidance."}
    query = "Continue the admitted task."
    planned = await core.preview_context_for_chat(query, local_only=True, provider_name="deepseek", **base)
    assert not sent and planned["preparation_evidence"]["sources"].count("compacted_active_history") == 1
    expected = [
        system.content, older.text, task.content, active.text, None, current[1].content,
        f"{base['request_guidance']}\n\n{query}",
    ]
    assert [item["content"] for item in planned["prepared_messages"] if item["role"] != "assistant"
            or item["content"]] == [content for content in expected if content is not None]

    key = b"a" * 32
    events = []
    options = {**base, "attempt_observer": events.append, "attempt_context": AttemptContextPolicy(key),
               "save_session": False, "required_tool_result_ids": (current[1].id,)}
    if dispatch == "fallback":
        failures.append((429, "rate_limit_exceeded"))
        await core.chat(query, pool="proof", context_recovery=ContextRecovery(), **options)
        assert [body["model"] for body in sent] == ["kimi-fixture", "deepseek-fixture"]
    elif dispatch == "usage":
        await core.chat_with_usage(query, target="deepseek:deepseek-fixture", **options)
    elif dispatch == "stream":
        reply = await core.chat(query, target="deepseek:deepseek-fixture", stream=True, **options)
        async for _ in reply:
            pass
    else:
        await core.chat(query, target="deepseek:deepseek-fixture", **options)
    assert sent
    for body in sent:
        assert [m["content"] for m in body["messages"] if not m.get("tool_calls")] == [
            text for text in expected if text is not None
        ]
        assert [m["tool_calls"] for m in body["messages"] if m.get("tool_calls")] == [current[0].tool_calls]
        assert body["messages"][-2]["tool_call_id"] == current[1].tool_call_id
    manifests = [event.context_manifest for event in events if event.phase == "adapter_entered"]
    assert len(manifests) == len(sent)
    for manifest in manifests:
        a, b = manifest.history_handoff, manifest.active_history_handoff
        assert (a.start, a.end, a.position) == (1, 3, 2)
        assert (b.start, b.end, b.position) == (4, 6, 4)
        assert a.identity == handoff_context_identity(key, older)
        assert b.identity == handoff_context_identity(key, active)
    assert (await core.get_session(session.id)).model_dump(mode="json") == original

    sent.clear()
    for invalid, match in (
        ({"history_handoff": active}, "overlap"),
        ({"history_handoff": cut([*prior, task], "Covered task.")}, "cover the active task"),
        ({"active_history_handoff": cut(current, "No task before this interval.")}, "after its saved user task"),
        ({"active_history_handoff": HistoryHandoff(active.source_message_ids, "changed", active.text)}, "digest changed"),
    ):
        with pytest.raises(ContextError, match=match):
            await core.chat(query, target="deepseek:deepseek-fixture", **{**options, **invalid})
    assert not sent


async def test_guarded_preview_matches_smaller_fallback_sdk_input(native, priced_guard, monkeypatch):
    core, sent, failures = native
    original_card = core.get_chat_model_card

    def card(provider, model):
        result = original_card(provider, model)
        if provider.get_name() == "deepseek":
            result.context.max_input_tokens = 2048
        return result

    monkeypatch.setattr(core, "get_chat_model_card", card)
    session = ChatSession(id="guarded-preview")
    old = "Earlier history" + " record" * 3200
    session.add_message(old, Role.USER)
    session.add_message("Earlier answer.", Role.ASSISTANT)
    session.add_message("Recent input.", Role.USER)
    session.add_message("Recent answer.", Role.ASSISTANT)
    await core._session_manager.save_session(session)
    pin = await core.get_session_input_pin(session.id)
    draft = "Compare the fallback input."
    common = {"session_id": session.id, "system_message": "Shared system authority.",
              "request_guidance": "Repository guidance."}
    offers = core.preview_guarded_pool("proof", guarded_output_tokens=priced_guard.output_limit, stream=True)

    def forbidden(*args, **kwargs):
        pytest.fail("A preview using a quote read the adapter window")

    previews = []
    with monkeypatch.context() as isolated:
        for _, quote in offers:
            adapter = core.get_provider(quote.configured_instance)
            isolated.setattr(adapter, "get_max_context_length", forbidden)
            options = {"provider_name": quote.configured_instance, "model_name": quote.model}
            details = await core.preview_context_for_chat(
                draft, local_only=True, guarded_input_limit=quote.input_limit, **options, **common,
            )
            assert details["max_context_length"] == quote.input_limit
            stricter = await core.preview_context_for_chat(
                draft, local_only=True, guarded_input_limit=quote.input_limit,
                guarded_output_limit=800, **options, **common,
            )
            assert stricter["max_context_length"] == quote.input_limit
            assert stricter["reserved_response_tokens"] == max(800, details["reserved_response_tokens"])
            previews.append(details)
        with pytest.raises(RequiredContextOverflow) as refused:
            await core.preview_context_for_chat(draft, local_only=True, guarded_input_limit=64, **common)
        assert refused.value.required_input > refused.value.available_input
        for local_only, limit in [(False, 2048), (True, True), (True, 0), (True, -1), (True, 2.5)]:
            with pytest.raises(ValueError, match="requires local_only=True and a positive integer"):
                await core.preview_context_for_chat(draft, local_only=local_only, guarded_input_limit=limit)
        for window, reserve in [(None, 800), (2048, True), (2048, 0), (2048, 1.5)]:
            with pytest.raises(ValueError, match="requires a guarded input limit and a positive integer"):
                await core.preview_context_for_chat(
                    draft, local_only=True, guarded_input_limit=window, guarded_output_limit=reserve,
                )
        assert await core.get_session_input_pin(session.id) == pin
        assert not sent
        priced_guard.admit.assert_not_awaited()

    failures.append((429, "rate_limit"))
    text, usage = await core.chat_with_usage(
        draft, pool="proof", stream=True, spend_guard=priced_guard, save_session=False, **common,
    )
    assert text == "Saved stream." and usage.configured_instance == "deepseek"
    assert [payload["model"] for payload in sent] == ["kimi-fixture", "deepseek-fixture"]

    def text_input(messages):
        return [(message["role"], message["content"]) for message in messages]

    for details, payload in zip(previews, sent, strict=True):
        assert text_input(details["prepared_messages"]) == text_input(payload["messages"])
    assert any(message["content"] == old for message in sent[0]["messages"])
    assert all(message["content"] != old for message in sent[1]["messages"])
    assert len(sent[1]["messages"]) < len(sent[0]["messages"])
    assert sent[1]["messages"][-1]["content"].endswith(draft)


async def test_session_input_pin_refuses_before_routing_and_distinguishes_an_empty_session(native, monkeypatch):
    llm, sent, _ = native
    pin = await llm.get_session_input_pin("starting")
    assert pin == SessionInputPin("starting", None)
    await llm._session_manager.save_session(ChatSession(id="starting"))
    assert pin != await llm.get_session_input_pin("starting")

    route = AsyncMock(side_effect=AssertionError("Routing must not run on an invalid session pin"))
    monkeypatch.setattr(llm, "_resolve_routing", route)
    with pytest.raises(SessionInputChanged) as refused:
        await llm.chat("retry", session_id="starting", session_input_pin=pin)
    assert refused.value.request_not_sent is True
    with pytest.raises(ValueError, match="selected persistent session"):
        await llm.chat("retry", session_id="other", session_input_pin=pin)
    assert not sent
    route.assert_not_awaited()


async def test_session_input_pin_preserves_system_seed_and_blocks_resend_after_save(native):
    llm, sent, _ = native
    args = {"target": "kimi:kimi-fixture", "session_id": "starting", "system_message": "Original system."}
    pin = await llm.get_session_input_pin("starting")
    text, _ = await llm.chat_with_usage("Original user.", **args, session_input_pin=pin)
    assert text == "Done."
    assert [message["content"] for message in sent[0]["messages"]] == ["Original system.", "Original user."]
    with pytest.raises(SessionInputChanged):
        await llm.chat_with_usage("Original user.", **args, session_input_pin=pin)
    assert len(sent) == 1
    assert [message.content for message in (await llm.get_session("starting")).messages] == [
        "Original system.", "Original user.", "Done.",
    ]


@pytest.mark.parametrize("native", ["json", "sqlite"], indirect=True)
@pytest.mark.parametrize(("prompt", "finish"), [("Original user.", "stop"), ("Buffered cutoff.", "length")])
async def test_saved_completion_binds_the_attempt_and_complete_session_head(native, prompt, finish):
    llm, sent, _ = native
    pin = await llm.get_session_input_pin("saved")
    key = "1" * 32
    assert await llm.get_saved_chat_completion(pin, key) is None
    with pytest.raises(ValueError, match="pinned, persistent"):
        await llm.chat("Invalid call", session_id="saved", completion_key=key)
    assert not sent
    text, usage = await llm.chat_with_usage(
        prompt, session_id="saved", target="kimi:kimi-fixture", session_input_pin=pin, completion_key=key,
    )
    recovered = await llm.get_saved_chat_completion(pin, key)
    assert recovered.assistant.content == text
    assert recovered.output_pin == await llm.get_session_input_pin("saved")
    assert recovered.usage == usage
    assert recovered.usage.finish_reason == finish and recovered.stream_finish_reason is None
    with pytest.raises(SessionInputChanged):
        await llm.get_saved_chat_completion(pin, "2" * 32)

    session = await llm.get_session("saved")
    session.messages[0].content = "Modified input"
    await llm._session_manager.save_session(session)
    with pytest.raises(SessionInputChanged):
        await llm.get_saved_chat_completion(pin, key)
    assert len(sent) == 1


@pytest.mark.parametrize("arguments,reason,decision,issue", [
    ("not JSON", "malformed", False, None),
    ('{"unexpected":1}', "rejected", False, None),
    ('{"unexpected":1}', "rejected", ToolProposalIssue(ToolProposalIssueCode.ARGUMENT_SCHEMA, 1),
     {"code": "argument_schema", "call": 1}),
    ('{"unexpected":1}', "rejected", ToolProposalIssue(ToolProposalIssueCode.EXCLUSIVE_TOOL, 2), None),
])
async def test_a_rejected_native_group_is_saved_without_its_calls(native, monkeypatch, arguments, reason, decision, issue):
    llm, _, _ = native
    adapter = llm.get_provider("kimi")
    monkeypatch.setattr(adapter, "chat_completion", AsyncMock(return_value={
        "model": "kimi-fixture", "message": {"role": "assistant", "content": "", "tool_calls": [
            {"id": "wire_call", "type": "function", "function": {"name": "read", "arguments": arguments}},
        ]},
    }))
    pin = await llm.get_session_input_pin("rejected")
    key = "3" * 32
    tool = Tool(name="read", description="Read a file.", parameters={"type": "object"})
    await llm.chat_with_usage(
        "Read it.", target="kimi:kimi-fixture", session_id=pin.session_id, tools=[tool],
        retain_tool_requests=True, session_input_pin=pin, completion_key=key, validate_tool_proposal=lambda calls: decision,
    )
    saved = await llm.get_saved_chat_completion(pin, key)
    assert saved.assistant.tool_calls is None and saved.assistant.metadata["llmcore_tool_proposal_rejection"] == reason
    assert saved.assistant.metadata.get("llmcore_tool_proposal_issue") == issue
    assert arguments not in (await llm.get_session(pin.session_id)).model_dump_json()
    if issue is not None:
        session = await llm.get_session(pin.session_id)
        session.messages[-1].metadata["llmcore_tool_proposal_issue"]["call"] = 2
        await llm._session_manager.save_session(session)
        with pytest.raises(SessionInputChanged):
            await llm.get_saved_chat_completion(pin, key)


@pytest.mark.parametrize("case", ["declared", "wrong-bound", "unknown-property", "other-tool", "within-bounds"])
async def test_saved_schema_diagnosis_contains_only_proven_limits(native, monkeypatch, case):
    llm, _, _ = native
    adapter = llm.get_provider("kimi")
    arguments = json.dumps({"ranges": [{"offset": 1 if case == "within-bounds" else 0}], "private": "raw-marker"})
    monkeypatch.setattr(adapter, "chat_completion", AsyncMock(return_value={
        "model": "kimi-fixture", "message": {"role": "assistant", "content": "", "tool_calls": [
            {"id": "wire_call", "type": "function", "function": {"name": "read", "arguments": arguments}},
        ]},
    }))
    pin = await llm.get_session_input_pin("schema-bound")
    key = "a" * 32
    schema = {"type": "object", "properties": {"ranges": {"type": "array", "items": {
        "type": "object", "properties": {"offset": {"type": "integer", "minimum": 1}},
    }}}}
    path = ("private",) if case == "unknown-property" else ("ranges", 0, "offset")
    issue = ToolProposalSchemaIssue(
        ToolProposalIssueCode.ARGUMENT_SCHEMA, 1, "other" if case == "other-tool" else "read",
        (ToolSchemaViolation(path, "minimum", 2 if case == "wrong-bound" else 1),),
    )
    await llm.chat_with_usage(
        "Read it.", target="kimi:kimi-fixture", session_id=pin.session_id,
        tools=[Tool(name="read", description="Read a range.", parameters=schema)],
        retain_tool_requests=True, session_input_pin=pin, completion_key=key, validate_tool_proposal=lambda calls: issue,
    )
    saved = await llm.get_saved_chat_completion(pin, key)
    expected = {"code": "argument_schema", "call": 1}
    if case == "declared":
        expected.update(tool="read", violations=[{"path": ["ranges", 0, "offset"], "rule": "minimum", "bound": 1}])
    assert saved.assistant.metadata["llmcore_tool_proposal_issue"] == expected
    assert saved.assistant.tool_calls is None
    assert "raw-marker" not in (await llm.get_session(pin.session_id)).model_dump_json()


@pytest.mark.parametrize(("case", "valid_detail"), [
    ("field-type", True), ("missing", True), ("dictionary-value", True),
    ("forged-type", False), ("already-present", False), ("unknown-path", False), ("valid-dictionary", False),
])
async def test_saved_schema_diagnosis_verifies_types_and_required_properties(native, monkeypatch, case, valid_detail):
    llm, _, _ = native
    schema = {"type": "object", "required": ["path"], "properties": {
        "path": {"type": "string"},
        "edits": {"type": "array", "items": {"type": "object", "additionalProperties": {"type": "string"}}},
    }}
    arguments = {"edits": [{"private-property-marker": "private-value-marker"}]}
    if case not in ("missing", "field-type", "forged-type"):
        arguments["path"] = "answer.txt"
    if case in ("field-type", "forged-type"):
        arguments["path"] = 42
        violation = ToolSchemaViolation(("path",), "type", expected="array" if case == "forged-type" else "string")
    elif case in ("missing", "already-present"):
        violation = ToolSchemaViolation(("path",), "required")
    elif case == "unknown-path":
        violation = ToolSchemaViolation(("edits", 0, "private-property-marker"), "type", expected="string")
    else:
        if case == "dictionary-value":
            arguments["edits"][0]["private-property-marker"] = ["private-value-marker"]
        violation = ToolSchemaViolation(("edits", 0), "additional_type", expected="string")
    adapter = llm.get_provider("kimi")
    monkeypatch.setattr(adapter, "chat_completion", AsyncMock(return_value={
        "model": "kimi-fixture", "message": {"role": "assistant", "content": "", "tool_calls": [{
            "id": "wire_call", "type": "function",
            "function": {"name": "edit", "arguments": json.dumps(arguments)},
        }]},
    }))
    pin = await llm.get_session_input_pin("schema-field")
    key = "b" * 32
    issue = ToolProposalSchemaIssue(ToolProposalIssueCode.ARGUMENT_SCHEMA, 1, "edit", (violation,))
    await llm.chat_with_usage(
        "Edit a file.", target="kimi:kimi-fixture", session_id=pin.session_id,
        tools=[Tool(name="edit", description="Edit the file.", parameters=schema)],
        retain_tool_requests=True, session_input_pin=pin, completion_key=key, validate_tool_proposal=lambda calls: issue,
    )
    saved = await llm.get_saved_chat_completion(pin, key)
    expected = {"code": "argument_schema", "call": 1}
    if valid_detail:
        expected.update(tool="edit", violations=[violation.packet()])
    assert saved.assistant.metadata["llmcore_tool_proposal_issue"] == expected
    assert saved.assistant.tool_calls is None
    assert "private-" not in (await llm.get_session(pin.session_id)).model_dump_json()


@pytest.mark.parametrize(("rule", "bound", "value", "verified"), [
    ("pattern", None, "private-diagnostic-value", True),
    ("pattern", None, "a" * 32, False),
    ("maxLength", 32, "private-diagnostic-value" * 2, True),
    ("maxLength", 30, "private-diagnostic-value" * 2, False),
    ("minLength", 32, "λ" * 31, True),
])
async def test_saved_schema_diagnosis_checks_string_constraints(native, monkeypatch, rule, bound, value, verified):
    llm, _, _ = native
    adapter = llm.get_provider("kimi")
    monkeypatch.setattr(adapter, "chat_completion", AsyncMock(return_value={
        "model": "kimi-fixture", "message": {"role": "assistant", "content": "", "tool_calls": [{
            "id": "wire_call", "type": "function", "function": {"name": "read_saved_text", "arguments": json.dumps({"ref": value})},
        }]},
    }))
    schema = {"type": "object", "properties": {"ref": {"type": "string", "pattern": "^[a-f0-9]{32}$",
                                                        "minLength": 32, "maxLength": 32}}}
    pin = await llm.get_session_input_pin("schema-string")
    key = "c" * 32
    violation = ToolSchemaViolation(("ref",), rule, bound=bound)
    issue = ToolProposalSchemaIssue(ToolProposalIssueCode.ARGUMENT_SCHEMA, 1, "read_saved_text", (violation,))
    await llm.chat_with_usage(
        "Read the saved result.", target="kimi:kimi-fixture", session_id=pin.session_id,
        tools=[Tool(name="read_saved_text", description="Read the archive.", parameters=schema)],
        retain_tool_requests=True, session_input_pin=pin, completion_key=key, validate_tool_proposal=lambda calls: issue,
    )
    saved = await llm.get_saved_chat_completion(pin, key)
    expected = {"code": "argument_schema", "call": 1}
    if verified:
        expected.update(tool="read_saved_text", violations=[violation.packet()])
    assert saved.assistant.metadata["llmcore_tool_proposal_issue"] == expected
    assert saved.assistant.tool_calls is None
    assert value not in (await llm.get_session(pin.session_id)).model_dump_json()


@pytest.mark.parametrize(("constraint", "proposed", "verified"), [
    ({"enum": ["approved-command"]}, "unapproved-command", True),
    ({"enum": ["approved-command"]}, "approved-command", False),
    ({}, "unapproved-command", False),
    ({"enum": [1]}, True, True),
    ({"enum": [1]}, 1.0, False),
    ({"enum": [{"operation": "check"}]}, "unapproved-command", False),
])
async def test_saved_schema_diagnosis_checks_scalar_choices_without_retaining_values(native, monkeypatch, constraint,
                                                                                   proposed, verified):
    llm, _, _ = native
    adapter = llm.get_provider("kimi")
    monkeypatch.setattr(adapter, "chat_completion", AsyncMock(return_value={
        "model": "kimi-fixture", "message": {"role": "assistant", "content": "", "tool_calls": [{
            "id": "wire_call", "type": "function", "function": {
                "name": "verify", "arguments": json.dumps({"command": proposed}),
            },
        }]},
    }))
    pin = await llm.get_session_input_pin("schema-choice")
    key = "c" * 32
    violation = ToolSchemaViolation(("command",), "enum")
    issue = ToolProposalSchemaIssue(ToolProposalIssueCode.ARGUMENT_SCHEMA, 1, "verify", (violation,))
    await llm.chat_with_usage(
        "Check the workspace.", target="kimi:kimi-fixture", session_id=pin.session_id,
        tools=[Tool(name="verify", description="Verify.", parameters={"type": "object", "properties": {"command": constraint}})],
        retain_tool_requests=True, session_input_pin=pin, completion_key=key, validate_tool_proposal=lambda calls: issue,
    )
    saved = await llm.get_saved_chat_completion(pin, key)
    expected = {"code": "argument_schema", "call": 1}
    if verified:
        expected.update(tool="verify", violations=[violation.packet()])
    assert saved.assistant.metadata["llmcore_tool_proposal_issue"] == expected
    assert saved.assistant.tool_calls is None
    retained = (await llm.get_session(pin.session_id)).model_dump_json()
    assert "approved-command" not in retained and "unapproved-command" not in retained


async def test_saved_completion_will_not_claim_an_unretained_tool_group(native, monkeypatch):
    llm, _, _ = native
    adapter = llm.get_provider("kimi")
    completion = AsyncMock(return_value={
        "model": "kimi-fixture", "message": {"role": "assistant", "content": "", "tool_calls": [
            {"id": "wire_call", "type": "function", "function": {"name": "read", "arguments": "not JSON"}},
        ]},
    })
    monkeypatch.setattr(adapter, "chat_completion", completion)
    pin = await llm.get_session_input_pin("invalid")
    tool = Tool(name="read", description="Read a file.", parameters={"type": "object", "properties": {}})
    key = "3" * 32
    await llm.chat(
        "Read it.", target="kimi:kimi-fixture", session_id="invalid", tools=[tool],
        retain_tool_requests=True, session_input_pin=pin, completion_key=key,
    )
    assert (await llm.get_session("invalid")).messages[-1].tool_calls is None
    with pytest.raises(SessionInputChanged):
        await llm.get_saved_chat_completion(pin, key)
    completion.assert_awaited_once()


@pytest.mark.parametrize("scenario", [
    "usage", "strict-provider", "no-usage", "changed-id", "changed-model", "changed-finish",
    "new-text", "new-tool-fragment", "new-reasoning", "changed-replay", "repeated-trailer",
])
@pytest.mark.parametrize("finish_echo", [True, False], ids=["finish-echo", "replay-only"])
def test_openrouter_usage_trailer_can_repeat_only_the_verified_terminal(scenario, finish_echo):
    from llmcore.sessions.completion import NativeStreamEvidence

    evidence = NativeStreamEvidence(allow_tools=True, allow_usage_trailer=scenario != "strict-provider")
    envelope = {"id": "fixture", "model": "fixture-model"}
    tool = {"index": 0, "id": "call", "type": "function", "function": {"name": "read", "arguments": "{}"}}
    evidence.observe({**envelope, "choices": [{"delta": {"tool_calls": [tool]}}]}, "")
    delta = {"role": "assistant", "replay_reasoning_details": [{"type": "reasoning.encrypted", "data": "opaque"}]}
    assert evidence.observe({**envelope, "choices": [{"delta": delta, "finish_reason": "tool_calls"}]}, "")
    trailer_delta = dict(delta)
    if scenario == "changed-id":
        envelope["id"] = "other"
    if scenario == "changed-model":
        envelope["model"] = "other"
    if scenario == "new-text":
        trailer_delta["content"] = "late"
    if scenario == "new-tool-fragment":
        trailer_delta["tool_calls"] = [tool]
    if scenario == "new-reasoning":
        trailer_delta["reasoning_content"] = "late"
    if scenario == "changed-replay":
        trailer_delta["replay_reasoning_details"] = [{"type": "reasoning.encrypted", "data": "different"}]
    reason = "tool_calls" if finish_echo else None
    trailer = {**envelope, "choices": [{
        "delta": trailer_delta, "finish_reason": "stop" if scenario == "changed-finish" else reason,
    }]}
    assert not evidence.observe(trailer, trailer_delta.get("content", ""), reported_usage=scenario != "no-usage")
    if scenario == "repeated-trailer":
        assert not evidence.observe(trailer, "", reported_usage=True)
    if scenario == "usage":
        reason, [call] = evidence.require_terminal()
        assert reason == "tool_calls" and call["id"] == "call"
    else:
        with pytest.raises(StreamCompletionUnconfirmed):
            evidence.require_terminal()


@pytest.mark.parametrize(("provider", "scenario", "reason"), [
    ("deepseek", "complete", "stop"),
    ("kimi", "cap", "length"),
    ("deepseek", "empty", "stop"),
    ("deepseek", "missing-finish", None),
    ("kimi", "tool-finish", None),
    ("kimi", "extra-text", None),
])
async def test_keyed_stream_requires_one_finished_text_choice(native, provider, scenario, reason):
    llm, sent, _ = native
    pin = await llm.get_session_input_pin("streamed")
    key = "4" * 32
    events = []
    stream = await llm.chat(
        scenario, stream=True, session_id="streamed", target=f"{provider}:{provider}-fixture",
        completion_key=key, session_input_pin=pin, attempt_observer=events.append,
    )
    if reason is None:
        with pytest.raises(StreamCompletionUnconfirmed):
            async for _ in stream:
                pass
        assert await llm.get_saved_chat_completion(pin, key) is None
        assert events[-1].outcome == "failed"
    else:
        text = "".join([part async for part in stream])
        assert text == ("" if scenario == "empty" else "Saved stream.")
        recovered = await llm.get_saved_chat_completion(pin, key)
        assert recovered.stream_finish_reason == reason
        assert recovered.assistant.content == text
        assert recovered.usage.assistant_message_id == recovered.assistant.id
        assert recovered.usage.reported_model == f"{provider}-fixture"
        assert recovered.usage.configured_instance == provider
        assert recovered.usage.prompt_tokens == 11 and recovered.usage.completion_tokens == 2
        assert recovered.assistant.metadata["token_usage_source"] == "provider"
        assert events[-1].outcome == "returned"
    assert len(sent) == 1


async def test_close_after_receiving_terminal_delta_does_not_publish_keyed_stream(native):
    llm, _, _ = native
    key = "5" * 32
    pin = await llm.get_session_input_pin("close-early")
    stream = await llm.chat(
        "finish-with-text", stream=True, session_id="close-early", target="kimi:kimi-fixture",
        completion_key=key, session_input_pin=pin,
    )
    assert await anext(stream) == "Saved stream."
    await stream.aclose()
    assert await llm.get_saved_chat_completion(pin, key) is None


async def test_transport_failure_after_finish_does_not_publish_keyed_stream(native):
    llm, sent, _ = native
    key = "6" * 32
    pin = await llm.get_session_input_pin("broken-wire")
    stream = await llm.chat(
        "transport-failure", stream=True, session_id="broken-wire", target="deepseek:deepseek-fixture",
        completion_key=key, session_input_pin=pin,
    )
    assert await anext(stream) == "Saved stream."
    with pytest.raises(ProviderError, match="Connection error"):
        await anext(stream)
    assert await llm.get_saved_chat_completion(pin, key) is None
    assert len(sent) == 1


async def test_stream_without_receipt_keeps_legacy_partial_history(native):
    llm, _, _ = native
    stream = await llm.chat(
        "missing-finish", stream=True, session_id="legacy-stream", target="deepseek:deepseek-fixture",
    )
    assert "".join([part async for part in stream]) == "Saved stream."
    assert (await llm.get_session("legacy-stream")).messages[-1].content == "Saved stream."


@pytest.fixture
def priced_guard(native, monkeypatch):
    llm, _, _ = native

    def card(provider, model):
        return ModelCard(
            provider=provider.get_name(), model_id=model, model_type="chat",
            context={"max_input_tokens": 8192, "max_output_tokens": 256},
            pricing={"per_million_tokens": {"input": 0.002, "output": 0.003}},
        )

    monkeypatch.setattr(llm, "get_chat_model_card", card)
    guard = AsyncMock()
    guard.output_limit = 40
    return guard


async def test_guarded_responses_saves_the_original_charge_at_high_effort(native, priced_guard, monkeypatch):
    llm, sent, _ = native
    provider = llm.get_provider("openai")
    monkeypatch.setattr(provider, "_responses_policy", "always")
    monkeypatch.setitem(llm._provider_manager._providers, "openai-reasoning", provider)
    route = "openai:gpt-6.2-sol#openai-reasoning"
    selected = llm.preview_chat_target(route, guarded_output_tokens=40, guarded_stream=True)
    assert selected.instance == "openai-reasoning"
    expected = llm.preview_chat_destination(route).revision
    await llm._session_manager.save_session(ChatSession(id="guarded-responses", messages=[]))
    pin = await llm.get_session_input_pin("guarded-responses")
    key = "a1" * 16
    stream = await llm.chat(
        "Summarize the requested evidence.", target=route + "?effort=high", stream=True,
        session_id=pin.session_id, session_input_pin=pin, completion_key=key,
        expected_destinations={selected.spec(): expected}, spend_guard=priced_guard,
    )
    assert "".join([part async for part in stream]) == "Saved Responses reply."
    [wire] = sent
    assert wire["model"] == "gpt-6.2-sol" and wire["reasoning"]["effort"] == "high"
    assert wire["max_output_tokens"] == 40 and wire["store"] is False
    priced_guard.admit.assert_awaited_once()
    assert priced_guard.admit.await_args.args[0] == key
    priced_guard.finish.assert_awaited_once_with(
        key, model="gpt-6.2-sol", usage={"prompt_tokens": 20, "completion_tokens": 4},
    )
    saved = await llm.get_saved_chat_completion(pin, key)
    assert saved.spend_attempt_id == key and saved.usage.configured_instance == "openai-reasoning"
    assert len(sent) == 1


@pytest.mark.parametrize("provider", ["openai", "kimi", "deepseek"])
@pytest.mark.parametrize("stream", [False, True], ids=["buffered", "streamed"])
@pytest.mark.parametrize("case", ["complete", "missing-usage", "overrun", "stage-failure", "unsolicited-tool", "redirect"])
async def test_guarded_responses_stages_stateless_text_on_its_original_charge(native, priced_guard, monkeypatch,
                                                                              provider, stream, case):
    from llmcore.routing.reservations import VerifiedTextReply

    llm, sent, failures = native
    adapter = llm.get_provider(provider)
    monkeypatch.setattr(adapter, "_responses_policy" if provider == "openai" else "responses_api", "always")
    model = f"{provider}-fixture"
    target = f"{provider}:{model}#{provider}"
    revision = llm.preview_chat_destination(target).revision
    assert revision
    assert llm.preview_chat_target(target, guarded_output_tokens=40, guarded_stream=stream).spec() == target
    priced_guard.verified_text_reply_limit = 128
    if case == "stage-failure":
        priced_guard.stage_verified_text_reply.side_effect = OSError("Staging unavailable")
    if case == "redirect":
        failures.append((307, "/v1/chat/completions"))
    prompt = {"missing-usage": "guarded missing count", "overrun": "guarded overrun",
              "unsolicited-tool": "recorded tool"}.get(case, "Vote on the proposal.")

    async def submit():
        return await llm.chat_with_usage(
            prompt, target=target, stream=stream, save_session=False, spend_guard=priced_guard,
            expected_destinations={target: revision},
        )

    if case == "complete":
        answer, usage = await submit()
        assert answer == "Saved Responses reply." and usage.destination_revision == revision
    else:
        with pytest.raises(SpendUnconfirmed):
            await submit()

    [wire] = sent
    assert wire["model"] == model and wire["max_output_tokens"] == 40 and wire["store"] is False
    assert wire["stream"] is stream
    assert "tools" not in wire and "messages" not in wire
    attempt, _ = priced_guard.admit.await_args.args
    if case in {"complete", "stage-failure"}:
        priced_guard.stage_verified_text_reply.assert_awaited_once_with(
            attempt, VerifiedTextReply("Saved Responses reply.", "stop", model, revision, 20, 4,
                                       output_limit=40, cached_prompt_tokens=10),
        )
        calls = [call[0] for call in priced_guard.mock_calls]
        assert calls.index("stage_verified_text_reply") < calls.index("finish")
    else:
        priced_guard.stage_verified_text_reply.assert_not_awaited()
    expected = {"prompt_tokens": 20, "completion_tokens": 41 if case == "overrun" else 4}
    if case in {"missing-usage", "redirect"} or (stream and case == "unsolicited-tool"):
        expected = None
    priced_guard.finish.assert_awaited_once_with(attempt, model=model if expected else None, usage=expected)


@pytest.mark.parametrize("protected", [False, True])
async def test_guarded_buffered_responses_counts_input_under_the_same_policy(native, priced_guard, monkeypatch, protected):
    llm, sent, _ = native
    provider = llm.get_provider("openai")
    monkeypatch.setattr(provider, "_responses_policy", "always")
    monkeypatch.setitem(provider.config, "guarded_responses_input_count", True)
    priced_guard.requires_admission_before_input = protected
    sent.input_counts.append({"object": "response.input_tokens", "input_tokens": 20})
    text, _usage = await llm.chat_with_usage("Inspect.", target=OPENAI_TARGET, save_session=False, spend_guard=priced_guard)
    assert text == "Saved Responses reply."
    attempt, quote = priced_guard.admit.await_args.args
    assert quote.input_limit == (8192 if protected else 20)
    assert len(sent) == (1 if protected else 2) and sent[-1]["stream"] is False
    if not protected:
        assert sent[0] == {name: sent[1][name] for name in sent[0]}
    priced_guard.finish.assert_awaited_once_with(
        attempt, usage={"prompt_tokens": 20, "completion_tokens": 4}, model=sent[-1]["model"],
    )


@pytest.mark.parametrize("provider", ["kimi", "deepseek"])
@pytest.mark.parametrize("case", ["complete", "denied", "context", "missing-usage", "redirect", "changed-destination"])
async def test_guarded_native_sdk_responses_preserves_the_budget_and_required_feedback(
    native, priced_guard, monkeypatch, provider, case,
):
    llm, sent, failures = native
    adapter = llm.get_provider(provider)
    model = f"{provider}-fixture"
    target = f"{provider}:{model}#{provider}"
    monkeypatch.setattr(adapter, "responses_api", "always")
    assert llm.preview_chat_target(target, guarded_output_tokens=40, guarded_stream=True).spec() == target
    assert llm.preview_context_retry_target(target, guarded=True).spec() == target
    revision = llm.preview_chat_destination(target).revision
    assert revision
    if case == "denied":
        priced_guard.admit.side_effect = SpendError("Fixture budget denied")
    elif case == "redirect":
        failures.append((307, "/v1/chat/completions"))
    elif case == "context":
        failures.append((400, "context_length_exceeded"))
    elif case == "changed-destination":
        monkeypatch.setattr(adapter._client, "base_url", "https://new-destination.invalid/v1")

    class Schedule:
        @asynccontextmanager
        async def slot(self, instance, selected):
            assert (instance, selected) == (provider, model) and not sent
            yield

    pin, [_, (request, result)] = await feedback_session(llm, "budgeted-responses-worker")
    key = "a2" * 16

    async def consume():
        stream = await llm.chat(
            "guarded missing count" if case == "missing-usage" else "Check the saved evidence.",
            target=target, session_id=pin.session_id, stream=True, request_schedule=Schedule(),
            completion_key=key, session_input_pin=pin, retain_tool_requests=True, spend_guard=priced_guard,
            expected_destinations={target: revision}, extra_messages=[result], required_tool_result_ids=(result.id,),
            observe_tool_results=(result.id,), context_recovery=ContextRecovery(),
        )
        return "".join([delta async for delta in stream])

    if case == "complete":
        assert await consume() == "Saved Responses reply."
        saved = await llm.get_saved_chat_completion(pin, key)
        assert saved.spend_attempt_id == key and saved.usage.destination_revision == revision
        assert saved.usage.tool_results == (
            ObservedToolResult(result.id, request.id, "reused", hashlib.sha256(result.content.encode()).hexdigest()),
        )
        priced_guard.finish.assert_awaited_once_with(key, model=model, usage={"prompt_tokens": 20, "completion_tokens": 4})
    else:
        error = {
            "context": ContextRequestRejected, "changed-destination": DestinationChanged, "denied": SpendError,
            "missing-usage": SpendUnconfirmed, "redirect": SpendUnconfirmed,
        }[case]
        with pytest.raises(error) as rejected:
            await consume()
        assert await llm.get_saved_chat_completion(pin, key) is None
        if case == "context":
            assert rejected.value.receipt.api == "responses"
    assert priced_guard.admit.await_count == (0 if case == "changed-destination" else 1)
    assert len(sent) == (0 if case in {"denied", "changed-destination"} else 1)
    if sent:
        [wire] = sent
        assert wire["model"] == model and wire["max_output_tokens"] == 40
        assert wire["store"] is False and "messages" not in wire
        assert any(item.get("output") == result.content for item in wire["input"])


async def test_spending_store_unavailable_preserves_the_error_without_a_denial_or_send(native, priced_guard):
    from llmcore.routing.reservations import SpendAdmissionUnavailable

    llm, sent, _ = native
    pin = await llm.get_session_input_pin("admission-unavailable")
    key = "a7" * 16
    events = []
    unavailable = SpendAdmissionUnavailable("Spending store temporarily busy")
    priced_guard.admit.side_effect = unavailable
    with pytest.raises(SpendAdmissionUnavailable) as failure:
        await llm.chat_with_usage(
            "Review the candidate.", target="deepseek:deepseek-fixture#deepseek", stream=True, spend_guard=priced_guard,
            session_id=pin.session_id, session_input_pin=pin, completion_key=key, attempt_observer=events.append,
        )
    assert failure.value is unavailable
    assert not sent and await llm.get_saved_chat_completion(pin, key) is None
    priced_guard.finish.assert_not_awaited()
    assert events[-1].outcome == "failed"
    assert all(event.phase not in {"budget_denied", "sdk_entered"} and event.reservation_id is None for event in events)


async def test_guarded_responses_recovers_from_a_counted_input_refusal(native, priced_guard, monkeypatch):
    from llmcore.context.recovery import LocalInputLimitRejection

    llm, sent, _ = native
    provider = llm.get_provider("openai")
    monkeypatch.setattr(provider, "_responses_policy", "always")
    monkeypatch.setitem(provider.config, "guarded_responses_input_count", True)
    pin = await llm.get_session_input_pin("counted-context-recovery")
    target = llm.preview_chat_target(OPENAI_TARGET).spec()
    args = {"target": target, "stream": True, "spend_guard": priced_guard, "session_id": pin.session_id,
            "session_input_pin": pin, "completion_key": "a6" * 16,
            "expected_destinations": {target: llm.preview_chat_destination(target).revision}}

    sent.input_counts.append({"object": "response.input_tokens", "input_tokens": 140})
    with pytest.raises(ContextRequestRejected) as refused:
        await llm.chat_with_usage("Review this reasonably short history and summarize the finding.",
                                  context_recovery=ContextRecovery(max_input_tokens=100), **args)
    assert refused.value.request_not_sent is True and refused.value.status_code is None
    proof = refused.value.receipt
    assert proof.api == "responses" and proof.input_tokens <= proof.input_limit == 100
    assert proof.counted_input_tokens == 140
    assert LocalInputLimitRejection(**proof.record()) == proof
    assert len(sent) == 1
    priced_guard.admit.assert_not_awaited()
    priced_guard.finish.assert_not_awaited()

    retry = ContextRecovery(retry_after=proof, max_input_tokens=100)
    monkeypatch.setitem(provider.config, "guarded_responses_input_count", False)
    with pytest.raises(ContextRetryRefused, match="requires a provider input count"):
        await llm.chat_with_usage("Summarize.", context_recovery=retry, **args)
    assert len(sent) == 1
    monkeypatch.setitem(provider.config, "guarded_responses_input_count", True)
    sent.input_counts.extend([{}, {"object": "response.input_tokens", "input_tokens": 20}])
    with pytest.raises(ContextRetryRefused, match="requires a provider input count"):
        await llm.chat_with_usage("Summarize.", context_recovery=retry, **args)
    assert len(sent) == 2
    priced_guard.admit.assert_not_awaited()
    await llm.chat_with_usage("Summarize.", context_recovery=retry, **args)
    assert len(sent) == 4 and priced_guard.admit.await_count == 1
    assert priced_guard.admit.await_args.args[1].input_limit == 20
    assert await llm.get_saved_chat_completion(pin, args["completion_key"])


@pytest.mark.parametrize("case", ["counted", "denied", "protected", "invalid", "over-window", "overrun", "redirect"])
async def test_guarded_responses_counts_the_prepared_input_before_reserving(native, priced_guard, monkeypatch, case):
    llm, sent, failures = native
    provider = llm.get_provider("openai")
    monkeypatch.setattr(provider, "_responses_policy", "always")
    monkeypatch.setitem(provider.config, "guarded_responses_input_count", True)
    priced_guard.requires_admission_before_input = case == "protected"
    tokens = {"invalid": True, "over-window": 8193, "overrun": 19}.get(case, 20)
    sent.input_counts.append({"object": "response.input_tokens", "input_tokens": tokens})
    if case == "redirect":
        failures.append((307, "/v1/chat/completions"))
    if case == "denied":
        priced_guard.admit.side_effect = SpendError("fixture budget refused")
    pin = await llm.get_session_input_pin("counted-responses")
    key = "a5" * 16
    stream = await llm.chat(
        "Evaluate this fixture.", stream=True, target="openai:gpt-6.2-sol#openai?effort=high",
        session_id=pin.session_id, session_input_pin=pin, completion_key=key, spend_guard=priced_guard,
        system_message="Preserve the tool schema.", tool_choice="auto",
        tools=[Tool(name="read", description="Read fixture data", parameters={"type": "object"})],
        retain_tool_requests=True,
    )
    assert not sent
    errors = {"denied": "admission failed", "over-window": "input limit", "overrun": "admitted token limits"}
    if case in errors:
        with pytest.raises(SpendError, match=errors[case]):
            [chunk async for chunk in stream]
        assert await llm.get_saved_chat_completion(pin, key) is None
    else:
        assert "".join([chunk async for chunk in stream]) == "Saved Responses reply."
        assert (await llm.get_saved_chat_completion(pin, key)).spend_attempt_id == key
    if case == "over-window":
        priced_guard.admit.assert_not_awaited()
    else:
        priced_guard.admit.assert_awaited_once()
        attempt, quote = priced_guard.admit.await_args.args
        assert attempt == key and quote.output_limit == 40
        expected_input = 8192 if case in {"protected", "invalid", "redirect"} else tokens
        assert quote.input_limit == expected_input
    if case in {"denied", "over-window"}:
        assert len(sent) == 1
        priced_guard.finish.assert_not_awaited()
    else:
        priced_guard.finish.assert_awaited_once_with(
            key, usage={"prompt_tokens": 20, "completion_tokens": 4}, model="gpt-6.2-sol",
        )
        if case == "protected":
            assert len(sent) == 1 and sent[0]["stream"] is True
        else:
            count, generation = sent
            assert {"model", "input", "instructions", "tools", "tool_choice", "reasoning"} <= set(count)
            assert not {"stream", "store", "max_output_tokens", "include"} & set(count)
            assert count == {name: generation[name] for name in count}
            assert count["reasoning"]["effort"] == "high" and generation["store"] is False


@pytest.mark.parametrize("fault", ["missing count", "conflicting count", "changed identity", "cutoff", "overrun"])
async def test_guarded_responses_requires_an_identified_terminal_usage_receipt(native, priced_guard, monkeypatch, fault):
    llm, sent, _ = native
    monkeypatch.setattr(llm.get_provider("openai"), "_responses_policy", "always")
    pin = await llm.get_session_input_pin("guarded-responses-terminal")
    key = "a2" * 16
    stream = await llm.chat(
        f"guarded {fault}", target=OPENAI_TARGET, stream=True, session_id=pin.session_id,
        session_input_pin=pin, completion_key=key, spend_guard=priced_guard,
        tools=[Tool(name="read", description="Read fixture data", parameters={"type": "object"})],
        retain_tool_requests=True, accept_truncated_tool_stream=True,
    )
    if fault == "cutoff":
        from llmcore.sessions.completion import TRUNCATED_NATIVE_TOOL_STREAM

        assert [chunk async for chunk in stream] == []
        priced_guard.finish.assert_awaited_once_with(
            key, usage={"prompt_tokens": 20, "completion_tokens": 4}, model="openai-fixture",
        )
        saved = await llm.get_saved_chat_completion(pin, key)
        assert saved.stream_finish_reason == "length" and saved.assistant.metadata[TRUNCATED_NATIVE_TOOL_STREAM] is True
        assert not saved.assistant.tool_calls
    else:
        with pytest.raises(SpendUnconfirmed):
            [chunk async for chunk in stream]
        if fault == "overrun":
            priced_guard.finish.assert_awaited_once_with(
                key, usage={"prompt_tokens": 20, "completion_tokens": 41}, model="openai-fixture",
            )
        else:
            priced_guard.finish.assert_awaited_once_with(key, usage=None, model=None)
        assert await llm.get_saved_chat_completion(pin, key) is None
    assert len(sent) == 1


@pytest.mark.parametrize("provider", ["kimi", "deepseek"])
@pytest.mark.parametrize("case", ["cutoff", "opt-out", "conflicting item", "missing usage", "unbound", "changed destination"])
async def test_guarded_sdk_responses_discards_clipped_tool_arguments(native, priced_guard, monkeypatch, provider, case):
    from llmcore.sessions.completion import TRUNCATED_NATIVE_TOOL_STREAM

    llm, sent, _ = native
    monkeypatch.setattr(llm.get_provider(provider), "responses_api", "always")
    model = f"{provider}-fixture"
    target = f"{provider}:{model}#{provider}"
    revision = llm.preview_chat_destination(target).revision
    pin = await llm.get_session_input_pin("guarded-responses-tool-cutoff")
    key = "b6" * 16
    binding = None if case == "unbound" else {target: "0" * 64 if case == "changed destination" else revision}
    prompt = f"guarded cutoff {case}" if case in {"conflicting item", "missing usage"} else "guarded cutoff"

    async def collect():
        stream = await llm.chat(
            prompt, target=target, stream=True, session_id=pin.session_id, session_input_pin=pin,
            completion_key=key, spend_guard=priced_guard, expected_destinations=binding,
            tools=[Tool(name="read", description="Inspect fixture data", parameters={"type": "object"})],
            retain_tool_requests=True, accept_truncated_tool_stream=case != "opt-out",
            validate_tool_proposal=lambda _: pytest.fail("A clipped proposal must never reach validation"),
        )
        return [chunk async for chunk in stream]

    if case in {"unbound", "changed destination"}:
        error = SpendError if case == "unbound" else DestinationChanged
        with pytest.raises(error):
            await collect()
        priced_guard.admit.assert_not_awaited()
        assert not sent
    elif case != "cutoff":
        with pytest.raises(SpendUnconfirmed):
            await collect()
        priced_guard.finish.assert_awaited_once_with(key, usage=None, model=None)
    else:
        assert await collect() == []
        assert llm.can_recover_guarded_tool_cutoff(target)
        priced_guard.finish.assert_awaited_once_with(key, usage={"prompt_tokens": 20, "completion_tokens": 4}, model=model)
        saved = await llm.get_saved_chat_completion(pin, key)
        assert saved.spend_attempt_id == key and saved.stream_finish_reason == "length"
        assert saved.assistant.metadata[TRUNCATED_NATIVE_TOOL_STREAM] is True and not saved.assistant.tool_calls
        assert "call_fixture" not in saved.assistant.model_dump_json()
        assert sent[0]["store"] is False and sent[0]["stream"] is True
    if case != "cutoff":
        assert await llm.get_saved_chat_completion(pin, key) is None


@pytest.mark.parametrize("fault", ["effort", "destination", "tier", "buffered", "denied"])
async def test_guarded_responses_refuses_unsupported_admission_before_send(native, priced_guard, monkeypatch, fault):
    llm, sent, _ = native
    monkeypatch.setattr(llm.get_provider("openai"), "_responses_policy", "always")
    route = "openai:gpt-6.2-sol#openai"
    if fault == "effort":
        route += "?effort=minimal"
    pin = await llm.get_session_input_pin("guarded-responses-admission")
    key = "a3" * 16
    if fault == "denied":
        priced_guard.admit.side_effect = SpendError("fixture budget refused")
    if fault == "buffered":
        with pytest.raises(SpendError, match="stateless tool-free text"):
            await llm.chat("Inspect the request.", target=route, spend_guard=priced_guard,
                           tools=[Tool(name="read", description="Read a fixture.", parameters={"type": "object"})])
    else:
        with pytest.raises(SpendError):
            stream = await llm.chat(
                "Inspect the request.", target=route, stream=True, session_id=pin.session_id,
                session_input_pin=pin, completion_key=key, spend_guard=priced_guard,
                **({"expected_destinations": {route: "0" * 64}} if fault == "destination" else {}),
                **({"service_tier": "priority"} if fault == "tier" else {}),
            )
            await anext(stream)
    assert not sent
    assert priced_guard.admit.await_count == int(fault == "denied")
    priced_guard.finish.assert_not_awaited()


async def test_guarded_responses_does_not_retry_or_follow_a_redirect(native, priced_guard, monkeypatch):
    llm, sent, failures = native
    monkeypatch.setattr(llm.get_provider("openai"), "_responses_policy", "always")
    pin = await llm.get_session_input_pin("guarded-responses-redirect")
    key = "a4" * 16
    failures.append((307, "/v1/chat/completions"))
    stream = await llm.chat(
        "Inspect the request.", target=OPENAI_TARGET, stream=True, session_id=pin.session_id,
        session_input_pin=pin, completion_key=key, spend_guard=priced_guard,
    )
    with pytest.raises(SpendUnconfirmed):
        await anext(stream)
    assert len(sent) == 1
    priced_guard.finish.assert_awaited_once_with(key, usage=None, model=None)
    assert await llm.get_saved_chat_completion(pin, key) is None


@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("route", ["direct", "pool", "fallback"])
async def test_guarded_context_checks_mandatory_input_before_spend(native, priced_guard, monkeypatch, stream, route):
    from llmcore.context.budgeting import ContextWindowEvidence

    llm, sent, failures = native

    async def context_window(_self, _provider, model, *, observe):
        window = 8192 if route == "fallback" and model == "kimi-fixture" else 128
        observe(ContextWindowEvidence(window, "provider_catalog", "advertised"))
        return window

    monkeypatch.setattr(MemoryManager, "_get_precise_context_length", context_window)
    if route == "fallback":
        failures.append((429, "rate_limit"))
    options = {"target": "kimi:kimi-fixture"} if route == "direct" else {"pool": "proof"}
    with pytest.raises(RequiredContextOverflow) as rejected:
        await llm.chat_with_usage(
            "Keep the full assignment. " + "word " * 300, system_message="Retain the role instructions.",
            stream=stream, spend_guard=priced_guard, require_guarded_context=True, save_session=False, **options,
        )

    assert rejected.value.source == "chat_request"
    assert rejected.value.required_input > rejected.value.available_input == 0
    assert rejected.value.context_window_evidence == ContextWindowEvidence(128, "provider_catalog", "advertised")
    assert rejected.value.request_not_sent is (route != "fallback")
    assert len(sent) == priced_guard.admit.await_count == (1 if route == "fallback" else 0)
    if sent:
        assert sent[0]["model"] == "kimi-fixture"
        priced_guard.finish.assert_awaited_once_with(priced_guard.admit.await_args.args[0], model=None, usage=None)


@pytest.mark.parametrize("advertised,served,window", [(True, 4096, 4096), (True, 16384, 8192), (False, 4096, 8192)])
async def test_guarded_context_keeps_complete_input_and_priced_quote(native, priced_guard, monkeypatch, advertised, served, window):
    from llmcore.context.budgeting import ContextWindowEvidence

    llm, sent, _ = native

    async def context_window(_self, _provider, _model, *, observe):
        source = "provider_cache" if advertised else "default_fallback"
        observe(ContextWindowEvidence(served, source, "advertised" if advertised else "unavailable"))
        return served

    monkeypatch.setattr(MemoryManager, "_get_precise_context_length", context_window)
    await llm.chat_with_usage(
        "Read the exact paragraph.", system_message="Act as the original reviewer.", session_id="guarded-input",
        target="deepseek:deepseek-fixture", spend_guard=priced_guard, require_guarded_context=True,
    )
    assert [(msg["role"], msg["content"]) for msg in sent[0]["messages"]] == [
        ("system", "Act as the original reviewer."), ("user", "Read the exact paragraph."),
    ]
    _, quote = priced_guard.admit.await_args.args
    assert quote.input_limit == 8192 and quote.output_limit == 40
    assert llm.get_last_interaction_context_info("guarded-input").max_context_length == window


@pytest.mark.parametrize("stream", [False, True])
async def test_guarded_quote_requires_current_query_to_fit_without_reactive_policy(native, priced_guard, stream):
    llm, sent, _ = native
    model = "deepseek-fixture"
    draft = " record" * 9000
    with pytest.raises(RequiredContextOverflow) as preview:
        await llm.preview_context_for_chat(
            draft, provider_name="deepseek", model_name=model, local_only=True, guarded_input_limit=8192,
        )
    with pytest.raises(RequiredContextOverflow) as dispatch:
        await llm.chat_with_usage(
            draft, target=f"deepseek:{model}", spend_guard=priced_guard, stream=stream, save_session=False,
        )
    assert dispatch.value.request_not_sent and dispatch.value.source == "chat_request"
    assert dispatch.value.required_input == preview.value.required_input
    assert dispatch.value.available_input == preview.value.available_input
    assert not sent
    priced_guard.admit.assert_not_awaited()


async def test_metered_guarded_streams_keep_receipts_call_local(native, priced_guard, monkeypatch):
    llm, sent, _ = native
    other_guard = AsyncMock()
    other_guard.output_limit = 7
    monkeypatch.setattr(llm, "get_last_interaction_context_info", lambda *args: pytest.fail("used cache"))

    async def send(provider, text, guard):
        return await llm.chat_with_usage(
            text, stream=True, target=f"{provider}:{provider}-fixture", session_id="shared",
            spend_guard=guard, save_session=False,
        )

    first, second = await asyncio.gather(
        send("kimi", "complete", priced_guard), send("deepseek", "distinct-usage", other_guard),
    )
    for (text, usage), provider, tokens, guard in (
        (first, "kimi", 11, priced_guard),
        (second, "deepseek", 23, other_guard),
    ):
        assert text == "Saved stream."
        assert (usage.adapter_provider, usage.configured_instance) == (provider, provider)
        assert usage.model == usage.reported_model == f"{provider}-fixture"
        assert (usage.prompt_tokens, usage.completion_tokens, usage.total_tokens) == (tokens, 2, tokens + 2)
        assert usage.assistant_message_id is None
        guard.finish.assert_awaited_once_with(
            guard.admit.await_args.args[0], model=usage.model,
            usage={"prompt_tokens": tokens, "completion_tokens": 2},
        )
    assert len(sent) == 2


async def test_metered_guarded_stream_refuses_partial_text(native, priced_guard):
    llm, sent, _ = native
    with pytest.raises(SpendUnconfirmed):
        await llm.chat_with_usage(
            "no-usage", stream=True, target="kimi:kimi-fixture", spend_guard=priced_guard, save_session=False,
        )
    assert len(sent) == 1
    priced_guard.finish.assert_awaited_once_with(priced_guard.admit.await_args.args[0], model=None, usage=None)


def test_guarded_stream_preview_qualifies_configured_transport(native, priced_guard, monkeypatch):
    llm, sent, _ = native
    target = "kimi:kimi-fixture#kimi"
    resolved = llm.preview_chat_target(target, guarded_output_tokens=40, guarded_stream=True)
    assert resolved.spec() == target
    with pytest.raises(SpendError, match="requires an output cap"):
        llm.preview_chat_target(target, guarded_stream=True)
    monkeypatch.setattr(llm.get_provider("kimi"), "responses_api", "always")
    assert llm.preview_chat_target(target, guarded_output_tokens=40, guarded_stream=True).spec() == target
    assert llm.preview_chat_target(target, guarded_output_tokens=40).spec() == target
    assert not sent
    priced_guard.admit.assert_not_awaited()


@pytest.mark.parametrize("edge", ["complete", "close", "denied", "release", "queued-cancel", "unread", "throttle"])
async def test_scheduled_guarded_stream_owns_route_until_cleanup(native, priced_guard, edge):
    llm, sent, failures = native
    seen = []
    events = []
    queued = asyncio.Event()

    class Schedule:
        @asynccontextmanager
        async def slot(self, instance, model):
            assert (instance, model) == ("deepseek", "deepseek-fixture")
            priced_guard.admit.assert_not_awaited()
            assert not sent
            if edge == "denied":
                raise TimeoutError("queue expired")
            if edge == "queued-cancel":
                try:
                    queued.set()
                    await asyncio.Future()
                finally:
                    seen.append("queued-cancelled")
            seen.append("entered")
            try:
                yield
            finally:
                if edge == "close":
                    assert sent.closed == ["waiting-for-tail"]
                priced_guard.finish.assert_awaited_once()
                seen.append("released")
                if edge == "release":
                    raise RuntimeError("release failed")

    if edge == "throttle":
        failures.append((429, "rate"))
    pin = await llm.get_session_input_pin("scheduled")
    stream = await llm.chat(
        "waiting-for-tail" if edge == "close" else "complete", stream=True, session_id="scheduled",
        target="deepseek:deepseek-fixture", spend_guard=priced_guard, request_schedule=Schedule(),
        attempt_observer=events.append,
    )
    assert not sent and seen == []
    if edge == "unread":
        await stream.aclose()
    elif edge == "denied":
        with pytest.raises(RequestScheduleError, match="queue expired"):
            await anext(stream)
        assert events[-1].outcome == "schedule_denied"
    elif edge == "queued-cancel":
        waiting = asyncio.create_task(anext(stream))
        await asyncio.wait_for(queued.wait(), 2)
        waiting.cancel()
        with pytest.raises(asyncio.CancelledError):
            await waiting
        assert seen == ["queued-cancelled"] and events[-1].outcome == "cancelled"
    elif edge == "throttle":
        with pytest.raises(SpendUnconfirmed) as error:
            await anext(stream)
        assert error.value.retryable is False
        assert error.value.provider_error.status_code == events[-1].status_code == 429
        assert error.value.provider_error.retry_after_seconds == 17
        assert events[-1].outcome == "unconfirmed"
    else:
        assert await anext(stream) == "Saved stream."
        assert seen == ["entered"]
        priced_guard.finish.assert_not_awaited()
        if edge == "close":
            await stream.aclose()
            assert events[-1].outcome == "closed"
        elif edge == "release":
            with pytest.raises(RequestScheduleError, match="release failed"):
                await anext(stream)
            assert events[-1].outcome == "schedule_release_failed"
        else:
            assert [part async for part in stream] == []
            assert events[-1].outcome == "returned"
    if edge in {"unread", "denied", "queued-cancel"}:
        assert not sent
        priced_guard.admit.assert_not_awaited()
    else:
        assert len(sent) == 1 and seen == ["entered", "released"]
        assert (priced_guard.finish.await_args.kwargs["usage"] is not None) == (edge in {"complete", "release"})
    assert ((await llm.get_session_input_pin("scheduled")) != pin) == (edge == "complete")


@pytest.mark.parametrize("provider", ["kimi", "deepseek"])
@pytest.mark.parametrize("scenario", [
    "complete", "tool-json", "no-usage", "rejected-tool-json", "rejected-tool-schema", "tool-schema-bound", "tool-schema-type",
    "changed-replay-trailer",
])
async def test_saved_guarded_tool_stream_uses_the_completion_key_as_spend_id(native, priced_guard, provider, scenario):
    llm, sent, _ = native
    pin = await llm.get_session_input_pin("guarded-native-tools")
    key = "9" * 32
    tool = Tool(name="read", description="Read fixture data", parameters={
        "type": "object", "properties": {"color": {"type": "integer", "maximum": 24}},
    } if scenario in ("tool-schema-bound", "tool-schema-type") else {"type": "object"})
    validations = []

    def validate(calls):
        validations.append(len(calls))
        if scenario == "rejected-tool-schema":
            return ToolProposalIssue(ToolProposalIssueCode.ARGUMENT_SCHEMA, 2)
        if scenario == "tool-schema-bound":
            return ToolProposalSchemaIssue(
                ToolProposalIssueCode.ARGUMENT_SCHEMA, 2, "read", (ToolSchemaViolation(("color",), "maximum", 24),),
            )
        if scenario == "tool-schema-type":
            return ToolProposalSchemaIssue(
                ToolProposalIssueCode.ARGUMENT_SCHEMA, 2, "read",
                (ToolSchemaViolation(("color",), "type", expected="integer"),),
            )
        return True

    prompt = {"rejected-tool-schema": "complete", "rejected-tool-json": "tool-json"}.get(scenario, scenario)
    stream = await llm.chat(
        prompt,
        stream=True, session_id=pin.session_id, target=f"{provider}:{provider}-fixture",
        tools=[tool], retain_tool_requests=True, completion_key=key, session_input_pin=pin,
        spend_guard=priced_guard,
        **({"validate_tool_proposal": validate}
           if scenario in {"rejected-tool-json", "rejected-tool-schema", "tool-schema-bound", "tool-schema-type", "no-usage"}
           else {}),
    )
    priced_guard.admit.assert_not_awaited()
    assert await anext(stream) == "Two reads."
    priced_guard.finish.assert_not_awaited()
    if scenario in ("complete", "rejected-tool-json", "rejected-tool-schema", "tool-schema-bound", "tool-schema-type"):
        assert [piece async for piece in stream] == []
        priced_guard.finish.assert_awaited_once_with(
            key, model=f"{provider}-fixture", usage={"prompt_tokens": 11, "completion_tokens": 2},
        )
        saved = await llm.get_saved_chat_completion(pin, key)
        assert saved.spend_attempt_id == key and saved.stream_finish_reason == "tool_calls"
        assert saved.usage.reported_model == f"{provider}-fixture"
        if scenario == "complete":
            assert [call["id"] for call in saved.assistant.tool_calls] == ["first", "second"]
            assert saved.assistant.tool_calls[1]["function"]["arguments"] == '{"color": "green"}'
        elif scenario == "rejected-tool-json":
            assert saved.assistant.tool_calls is None and saved.assistant.metadata["llmcore_tool_proposal_rejection"] == "malformed"
        else:
            assert saved.assistant.tool_calls is None
            assert saved.assistant.metadata["llmcore_tool_proposal_rejection"] == "rejected"
            expected = {"code": "argument_schema", "call": 2}
            if scenario == "tool-schema-bound":
                expected.update(tool="read", violations=[{"path": ["color"], "rule": "maximum", "bound": 24}])
            if scenario == "tool-schema-type":
                expected.update(tool="read", violations=[{"path": ["color"], "rule": "type", "expected": "integer"}])
            assert saved.assistant.metadata["llmcore_tool_proposal_issue"] == expected
            assert '"green"' not in (await llm.get_session(pin.session_id)).model_dump_json()
    else:
        with pytest.raises(SpendUnconfirmed):
            async for _ in stream:
                pass
        priced_guard.finish.assert_awaited_once_with(key, model=None, usage=None)
        assert await llm.get_saved_chat_completion(pin, key) is None
    assert priced_guard.admit.await_args.args[0] == key
    assert len(sent) == 1 and sent[0]["stream_options"] == {"include_usage": True}
    assert validations == ([2] if scenario in {"rejected-tool-schema", "tool-schema-bound", "tool-schema-type"} else [])


@pytest.mark.parametrize("provider", ["deepseek", "kimi"])
@pytest.mark.parametrize("scenario", [
    "tool-cap", "tool-cap-opt-out", "tool-cap-no-usage", "tool-cap-collision", "tool-cap-no-finish",
    "tool-cap-transport-failure",
])
async def test_guarded_chat_discards_clipped_tool_arguments_with_terminal_usage(native, priced_guard, scenario, provider):
    from llmcore.sessions.completion import TRUNCATED_NATIVE_TOOL_STREAM

    llm, sent, _ = native
    model = f"{provider}-fixture"
    target = f"{provider}:{model}#{provider}"
    assert llm.can_recover_guarded_tool_cutoff(target)
    pin = await llm.get_session_input_pin("guarded-chat-tool-cutoff")
    key = "d5" * 16
    stream = await llm.chat(
        scenario, target=target, session_id=pin.session_id, stream=True, spend_guard=priced_guard,
        tools=[Tool(name="read", description="Inspect fixture data", parameters={"type": "object"})],
        expected_destinations={target: llm.preview_chat_destination(target).revision},
        retain_tool_requests=True, completion_key=key, session_input_pin=pin,
        accept_truncated_tool_stream=scenario != "tool-cap-opt-out",
        validate_tool_proposal=lambda _: pytest.fail("A clipped proposal must never reach validation"),
    )
    priced_guard.admit.assert_not_awaited()
    if scenario != "tool-cap":
        with pytest.raises(SpendUnconfirmed):
            [chunk async for chunk in stream]
        priced_guard.finish.assert_awaited_once_with(key, usage=None, model=None)
        assert await llm.get_session_input_pin(pin.session_id) == pin
        assert await llm.get_saved_chat_completion(pin, key) is None
    else:
        assert "".join([chunk async for chunk in stream]) == "Two reads."
        priced_guard.finish.assert_awaited_once_with(key, usage={"prompt_tokens": 11, "completion_tokens": 2},
                                                    model=model)
        saved = await llm.get_saved_chat_completion(pin, key)
        assert saved.spend_attempt_id == key and saved.stream_finish_reason == "length"
        assert saved.assistant.metadata[TRUNCATED_NATIVE_TOOL_STREAM] is True and not saved.assistant.tool_calls
        assert "Fixture replay state." not in saved.assistant.model_dump_json()
        assert '"green"' not in (await llm.get_session(pin.session_id)).model_dump_json()
    assert len(sent) == 1 and sent[0]["stream_options"] == {"include_usage": True}


@pytest.mark.parametrize(("binding", "error"), [
    ("absent", SpendError), ("stale", DestinationChanged), ("unsupported-transport", ValueError),
])
async def test_guarded_chat_tool_cutoff_requires_a_supported_native_destination(native, priced_guard, monkeypatch, binding, error):
    llm, sent, _ = native
    target = "kimi:kimi-fixture#kimi" if binding == "unsupported-transport" else "deepseek:deepseek-fixture#deepseek"
    revision = llm.preview_chat_destination(target).revision
    if binding == "unsupported-transport":
        monkeypatch.setattr(llm.get_provider("kimi"), "supports_guarded_tool_cutoff_receipts", False)
        assert not llm.can_recover_guarded_tool_cutoff(target)
    pin = await llm.get_session_input_pin("guarded-deepseek-tool-cutoff")
    expected = {target: "0" * 64 if binding == "stale" else revision}
    with pytest.raises(error):
        await llm.chat(
            "tool-cap", target=target, session_id=pin.session_id, stream=True, spend_guard=priced_guard,
            tools=[Tool(name="read", description="Inspect fixture data", parameters={"type": "object"})],
            expected_destinations=None if binding == "absent" else expected,
            retain_tool_requests=True, completion_key="d6" * 16, session_input_pin=pin, accept_truncated_tool_stream=True,
        )
    assert not sent and await llm.get_session_input_pin(pin.session_id) == pin
    priced_guard.admit.assert_not_awaited()


async def feedback_session(llm, session_id):
    session = ChatSession(id=session_id)
    exchanges = []
    for revision in ("prior", "current"):
        session.add_message(f"Read the {revision} revision.", Role.USER)
        request = session.add_message("", Role.ASSISTANT)
        request.tool_calls = [{
            "id": "reused", "type": "function",
            "function": {"name": "read", "arguments": json.dumps({"revision": revision})},
        }]
        result = Message(role="tool", content=f"Evidence for {revision} café", tool_call_id="reused")
        exchanges.append((request, result))
        if revision == "prior":
            session.messages.append(result.model_copy(update={"session_id": session_id}))
    await llm._session_manager.save_session(session)
    return await llm.get_session_input_pin(session_id), exchanges


@pytest.mark.parametrize("provider,target", [
    ("deepseek", "deepseek:deepseek-fixture#deepseek"),
    ("openrouter", f"{OPENROUTER_TARGET}#openrouter"),
    ("vllm", "vllm:vllm-fixture#vllm"),
])
@pytest.mark.parametrize("case", ["complete", "converted", "redirected", "transport-failure"])
async def test_scheduled_stream_saves_only_tool_results_on_its_one_native_request(native, monkeypatch, provider, target, case):
    llm, sent, failures = native
    if provider == "vllm":
        from llmcore.providers.vllm_provider import VLLMProvider

        llm._provider_manager._providers[provider] = VLLMProvider({
            "base_url": "https://offline.invalid/v1", "transport": "httpx", "default_model": "vllm-fixture",
        })
    pin, [(prior, older), (request, result)] = await feedback_session(llm, "worker")
    if case == "converted":
        adapter = llm.get_provider(provider)
        build = adapter._build_message_payload

        def convert(message, *args):
            wire = build(message, *args)
            if message.id == older.id:
                wire["content"] = "Changed in the adapter"
            return wire

        monkeypatch.setattr(adapter, "_build_message_payload", convert)
    elif case == "redirected":
        failures.append((307, "/v1/other"))

    class Schedule:
        @asynccontextmanager
        async def slot(self, instance, model):
            assert instance == provider and model == target.split(":", 1)[1].split("#")[0]
            assert not sent
            yield

    assert llm.can_observe_scheduled_stream_results(target)
    key = "1" * 32
    stream = await llm.chat(
        "transport-failure" if case == "transport-failure" else "complete",
        session_id=pin.session_id, target=target, stream=True, request_schedule=Schedule(),
        completion_key=key, session_input_pin=pin, retain_tool_requests=True,
        extra_messages=[result], required_tool_result_ids=(result.id,),
        observe_tool_results=(older.id, result.id, "unavailable"),
    )
    assert not sent and await llm.get_saved_chat_completion(pin, key) is None
    if case in {"redirected", "transport-failure"}:
        with pytest.raises(LLMCoreError):
            _ = [delta async for delta in stream]
        assert await llm.get_saved_chat_completion(pin, key) is None
    else:
        assert [delta async for delta in stream] == ["Saved stream."]
        saved = await llm.get_saved_chat_completion(pin, key)
        assert saved.spend_attempt_id is None and saved.stream_finish_reason == "stop"
        expected = [(prior, older), (request, result)] if case == "complete" else [(request, result)]
        assert saved.usage.tool_results == tuple(
            ObservedToolResult(message.id, assistant.id, "reused", hashlib.sha256(message.content.encode()).hexdigest())
            for assistant, message in expected
        )
        assert result.content not in json.dumps(saved.assistant.metadata["llmcore_saved_completion"])
    assert len(sent) == 1


@pytest.mark.parametrize("provider", ["kimi", "deepseek"])
@pytest.mark.parametrize("case", [
    "complete", "changed-feedback", "missing-terminal", "redirect", "busy", "changed-api", "changed-model", "server-state",
])
async def test_scheduled_responses_records_only_verified_native_tool_feedback(native, monkeypatch, provider, case):
    from llmcore.providers import openai_responses as rsp

    llm, sent, failures = native
    adapter = llm.get_provider(provider)
    model = f"{provider}-fixture"
    target = f"{provider}:{model}#{provider}"
    monkeypatch.setattr(adapter, "responses_api", "always")
    assert llm.can_observe_scheduled_stream_results(target)
    assert llm.can_recover_guarded_tool_cutoff(target)
    with pytest.raises(SpendError, match="No supported USD text tariff"):
        llm.preview_chat_target(target, guarded_output_tokens=12)
    revision = llm.preview_chat_destination(target).revision
    assert revision
    pin, [_, (request, result)] = await feedback_session(llm, "responses-worker")
    key = "1" * 32
    if case == "redirect":
        failures.append((307, "/v1/other"))
    elif case == "busy":
        failures.append((503, "busy"))
    elif case in {"changed-feedback", "changed-model", "server-state"}:
        build = rsp.build_responses_request

        def change(*args, **options):
            body = build(*args, **options)
            if case == "changed-feedback":
                current = next(row for row in body["input"] if row.get("output") == result.content)
                current["output"] = "Changed native feedback"
            elif case == "changed-model":
                body["model"] = "unadmitted-model"
            else:
                body["context_management"] = [{"type": "compaction", "compact_threshold": 512}]
            return body

        monkeypatch.setattr(rsp, "build_responses_request", change)

    class Schedule:
        @asynccontextmanager
        async def slot(self, instance, selected):
            assert (instance, selected) == (provider, model) and not sent
            if case == "changed-api":
                monkeypatch.setattr(adapter, "responses_api", "never")
            yield

    stream = await llm.chat(
        "recorded missing terminal" if case == "missing-terminal" else "Check the native feedback.",
        target=target, session_id=pin.session_id, stream=True, request_schedule=Schedule(),
        completion_key=key, session_input_pin=pin, retain_tool_requests=True,
        expected_destinations={target: revision}, extra_messages=[result], required_tool_result_ids=(result.id,),
        observe_tool_results=(result.id,),
    )
    assert not sent and await llm.get_saved_chat_completion(pin, key) is None
    if case in {"complete", "changed-feedback"}:
        assert "".join([delta async for delta in stream]) == "Saved Responses reply."
        saved = await llm.get_saved_chat_completion(pin, key)
        expected = (ObservedToolResult(
            result.id, request.id, "reused", hashlib.sha256(result.content.encode()).hexdigest(),
        ),) if case == "complete" else ()
        assert saved.usage.tool_results == expected and saved.usage.destination_revision == revision
    else:
        with pytest.raises(LLMCoreError):
            _ = [delta async for delta in stream]
        assert await llm.get_saved_chat_completion(pin, key) is None
    assert len(sent) == (0 if case in {"changed-api", "changed-model", "server-state"} else 1)
    if sent:
        assert sent[0]["stream"] is True and sent[0]["store"] is False and "messages" not in sent[0]


@pytest.mark.parametrize("fail_charge", [False, True])
async def test_managed_native_tool_stream_saves_only_a_settled_proposal(native, monkeypatch, fail_charge):
    from llmcore.providers.openrouter_endpoint_prices import OpenRouterEndpointPrice
    from llmcore.providers.openrouter_generation import generation_usage
    from llmcore.providers.openrouter_spending import OpenRouterTextQuote, generation_fingerprint

    llm, sent, _ = native
    provider = llm.get_provider("openrouter")
    endpoint = OpenRouterEndpointPrice(
        model=OPENROUTER_MODEL, tag="managed/fixture", provider_name="Managed Fixture", context_length=4096,
        max_completion_tokens=256, supported_parameters=("max_tokens", "tools"),
        pricing=(("prompt", Decimal("0.00000001")), ("completion", Decimal("0.00000001"))),
    )
    quote = OpenRouterTextQuote.from_catalog([endpoint], OPENROUTER_MODEL, endpoint.tag, 128,
                                             configured_instance="openrouter", local_tools=True)
    generation = "gen-managed-fixture"
    charge = generation_usage({"data": {
        "id": generation, "model": OPENROUTER_MODEL, "provider_name": endpoint.provider_name,
        "is_byok": False, "cancelled": False, "native_tokens_prompt": 25, "native_tokens_completion": 9,
        "total_cost": Decimal("0.00000034"),
    }}, generation)
    monkeypatch.setattr(provider, "prepare_managed_text_quote", AsyncMock(return_value=quote))
    monkeypatch.setattr(provider, "get_generation_usage", AsyncMock(return_value=charge))
    lookup = AsyncMock(wraps=llm._session_manager.get_session_if_exists)
    monkeypatch.setattr(llm._session_manager, "get_session_if_exists", lookup)
    reads_at_stage = []

    async def retain(attempt, generation_id, payload):
        assert (attempt, generation_id) == (key, generation)
        assert payload["finish_reason"] == "tool_calls"
        reads_at_stage.append(lookup.await_count)
        return True

    async def finish(attempt, *, usage, model, charge=None):
        assert attempt == key and usage is None and model is None and charge is not None

    guard = SimpleNamespace(
        output_limit=quote.output_limit, admit=AsyncMock(), finish=finish,
        bind_openrouter_generation=AsyncMock(return_value=generation_fingerprint(generation)),
        require_settled=AsyncMock(side_effect=ValueError if fail_charge else None),
        stage_openrouter_native_completion=retain,
        discard_openrouter_native_completion=AsyncMock(),
    )
    pin, [_, (request, feedback)] = await feedback_session(llm, "managed-tools")
    key = "9" * 32
    target = f"{OPENROUTER_TARGET}#openrouter"
    destination = llm.preview_chat_destination(target)
    tools = [Tool(name="read", description="Read a fixture value.", parameters={"type": "object"})]
    options = {
        "session_id": pin.session_id, "target": target, "stream": True,
        "spend_guard": guard, "openrouter_quote": quote, "expected_destinations": {target: destination.revision},
        "completion_key": key, "session_input_pin": pin, "retain_tool_requests": True,
        "tools": tools, "extra_messages": [feedback], "required_tool_result_ids": (feedback.id,),
        "observe_tool_results": (feedback.id,),
    }
    stream = await llm.chat("complete", **options)
    assert not sent and await llm.get_saved_chat_completion(pin, key) is None
    lookup.reset_mock()
    first = await anext(stream)
    guard.bind_openrouter_generation.assert_awaited_once_with(key, generation)
    provider.get_generation_usage.assert_not_awaited()
    if fail_charge:
        with pytest.raises(SpendUnconfirmed):
            _ = [delta async for delta in stream]
        assert await llm.get_saved_chat_completion(pin, key) is None
    else:
        assert first + "".join([delta async for delta in stream]) == "Two reads."
        saved = await llm.get_saved_chat_completion(pin, key)
        assert saved.spend_attempt_id == key and saved.stream_finish_reason == "tool_calls"
        assert [entry["id"] for entry in saved.assistant.tool_calls] == ["first", "second"]
        assert saved.usage.openrouter_spend["openrouter_generation_sha256"] == generation_fingerprint(generation)
        assert saved.usage.openrouter_spend["reported_fee_usd"] == "0.00000034"
        assert (saved.usage.prompt_tokens, saved.usage.completion_tokens) == (25, 9)
        assert saved.usage.tool_results == (
            ObservedToolResult(feedback.id, request.id, "reused", hashlib.sha256(feedback.content.encode()).hexdigest()),
        )
        assert saved.assistant.metadata["llmcore_saved_completion"]["version"] == 7
        assert generation not in json.dumps(saved.assistant.metadata)
    [native_request] = sent
    assert native_request["provider"]["only"] == [endpoint.tag]
    assert native_request["tools"][0]["function"]["name"] == "read"
    assert any(row.get("tool_call_id") == "reused" and row["content"] == feedback.content
               for row in native_request["messages"])
    guard.require_settled.assert_awaited_once()
    guard.bind_openrouter_generation.assert_awaited_once()
    assert reads_at_stage == [0]
    assert guard.discard_openrouter_native_completion.await_count == int(not fail_charge)


@pytest.mark.parametrize("provider", ["kimi", "deepseek"])
@pytest.mark.parametrize("case", ["complete", "pruned", "converted", "missing-usage", "failed-release"])
async def test_saved_stream_observations_match_the_native_wire(native, priced_guard, monkeypatch, provider, case):
    llm, sent, _ = native
    pin, [(prior, older), (request, result)] = await feedback_session(llm, "worker")
    if case == "pruned":
        prepare = llm._memory_manager.prepare_context

        async def prune(**kwargs):
            details = await prepare(**kwargs)
            details.prepared_messages = [m for m in details.prepared_messages if m.id not in (prior.id, older.id)]
            return details

        monkeypatch.setattr(llm._memory_manager, "prepare_context", prune)
    if case == "converted":
        adapter = llm.get_provider(provider)
        build = adapter._build_message_payload

        def transform(message):
            wire = build(message)
            if message.id == older.id:
                wire["content"] = "Changed in the adapter"
            return wire

        monkeypatch.setattr(adapter, "_build_message_payload", transform)

    class Schedule:
        @asynccontextmanager
        async def slot(self, instance, model):
            assert (instance, model) == (provider, f"{provider}-fixture")
            yield
            priced_guard.finish.assert_awaited_once()
            if case == "failed-release":
                raise RuntimeError("release failed")

    key = "7" * 32
    options = dict(
        session_id=pin.session_id, target=f"{provider}:{provider}-fixture", stream=True, spend_guard=priced_guard,
        request_schedule=Schedule(), completion_key=key, session_input_pin=pin, retain_tool_requests=True,
        extra_messages=[result], required_tool_result_ids=(result.id,),
        observe_tool_results=(older.id, result.id, "unavailable"),
    )
    if case in {"missing-usage", "failed-release"}:
        error = SpendUnconfirmed if case == "missing-usage" else RequestScheduleError
        with pytest.raises(error):
            await llm.chat_with_usage("no-usage" if case == "missing-usage" else "complete", **options)
        assert await llm.get_saved_chat_completion(pin, key) is None
        assert priced_guard.finish.await_args.kwargs["usage"] == (
            None if case == "missing-usage" else {"prompt_tokens": 11, "completion_tokens": 2}
        )
    else:
        text, usage = await llm.chat_with_usage("complete", **options)
        assert text == "Saved stream."
        saved = await llm.get_saved_chat_completion(pin, key)
        assert saved.spend_attempt_id == key and saved.usage == usage
        assert saved.assistant.metadata["llmcore_saved_completion"]["version"] == 3
        observed = [(prior, older), (request, result)] if case == "complete" else [(request, result)]
        assert usage.tool_results == tuple(
            ObservedToolResult(message.id, assistant.id, "reused", hashlib.sha256(message.content.encode()).hexdigest())
            for assistant, message in observed
        )
        # A syntactically valid changed hash cannot be adopted with the original output pin.
        stored = await llm.get_session(pin.session_id)
        marker = stored.messages[-1].metadata["llmcore_saved_completion"]
        assert result.content not in json.dumps(marker)
        entry = marker["tool_results"][-1]
        entry["content_sha256"] = ("1" if entry["content_sha256"][0] == "0" else "0") + entry["content_sha256"][1:]
        await llm._session_manager.save_session(stored)
        with pytest.raises(SessionInputChanged):
            await llm.get_saved_chat_completion(pin, key)
    [wire] = sent
    payloads = [message["content"] for message in wire["messages"] if message["role"] == "tool"]
    assert payloads == {
        "pruned": [result.content], "converted": ["Changed in the adapter", result.content],
    }.get(case, [older.content, result.content])
    assert priced_guard.admit.await_args.args[0] == key


async def test_concurrent_stream_observations_use_only_their_own_completion(native, priced_guard):
    llm, sent, _ = native
    first, [(prior, older), (_, feedback)] = await feedback_session(llm, "first-worker")
    second, [(other_prior, other_old), (current, other_feedback)] = await feedback_session(llm, "second-worker")
    shared_ids = (older.id, other_old.id, other_feedback.id)

    async def send(pin, provider, key, result):
        return await llm.chat_with_usage(
            "complete", stream=True, target=f"{provider}:{provider}-fixture", session_id=pin.session_id,
            session_input_pin=pin, completion_key=key, spend_guard=priced_guard, retain_tool_requests=True,
            extra_messages=[result], observe_tool_results=shared_ids,
        )

    (_, left), (_, right) = await asyncio.gather(
        send(first, "kimi", "1" * 32, feedback), send(second, "deepseek", "2" * 32, other_feedback),
    )
    assert len(sent) == 2
    assert [(item.request_id, item.message_id) for item in left.tool_results] == [(prior.id, older.id)]
    assert [(item.request_id, item.message_id) for item in right.tool_results] == [
        (other_prior.id, other_old.id), (current.id, other_feedback.id),
    ]
    with pytest.raises(ValueError, match="pinned guarded completion"):
        await llm.chat("complete", stream=True, target="kimi:kimi-fixture", spend_guard=priced_guard,
                       observe_tool_results=shared_ids)
    assert len(sent) == 2


async def test_direct_guarded_stream_can_save_empty_observations(native, priced_guard):
    llm, sent, _ = native
    pin, (_, (_, feedback)) = await feedback_session(llm, "worker")
    key = "b" * 32
    stream = await llm.chat(
        "complete", stream=True, target="deepseek:deepseek-fixture", session_id=pin.session_id,
        session_input_pin=pin, completion_key=key, spend_guard=priced_guard, retain_tool_requests=True,
        extra_messages=[feedback], observe_tool_results=("unavailable",),
    )
    assert not sent and await llm.get_saved_chat_completion(pin, key) is None
    assert [delta async for delta in stream] == ["Saved stream."]
    saved = await llm.get_saved_chat_completion(pin, key)
    assert saved.spend_attempt_id == key and saved.usage.tool_results == ()
    marker = saved.assistant.metadata["llmcore_saved_completion"]
    assert marker["version"] == 3 and marker["tool_results"] == []
    assert len(sent) == 1


@pytest.mark.parametrize("native", ["json", "sqlite"], indirect=True)
@pytest.mark.parametrize("change", ["existing", "missing", "edited-during-settlement"])
async def test_guarded_stream_stages_before_reopening_the_session(native, priced_guard, monkeypatch, change):
    llm, sent, _ = native
    session_id = "reply-stage"
    original = None
    if change != "missing":
        original = ChatSession(id=session_id, name="Original")
        original.add_message("Earlier task", Role.USER)
        await llm._session_manager.save_session(original)
        original = await llm.get_session(session_id)
    pin = await llm.get_session_input_pin(session_id)
    key = "a3" * 16
    lookup = AsyncMock(wraps=llm._session_manager.get_session_if_exists)
    monkeypatch.setattr(llm._session_manager, "get_session_if_exists", lookup)
    staged = []
    reads_at_stage = []

    async def retain(attempt, payload):
        assert attempt == key
        reads_at_stage.append(lookup.await_count)
        staged.append(payload)
        return True

    async def finish(*args, **kwargs):
        if change == "edited-during-settlement":
            edited = original.model_copy(update={"name": "Concurrent edit"})
            await llm._session_manager.save_session(edited)

    priced_guard.stage_card_native_completion.side_effect = retain
    priced_guard.finish.side_effect = finish
    stream = await llm.chat(
        "complete", stream=True, target="deepseek:deepseek-fixture", session_id=session_id,
        session_input_pin=pin, completion_key=key, spend_guard=priced_guard,
    )
    if change == "edited-during-settlement":
        with pytest.raises(SpendUnconfirmed, match="session changed before.*publish") as failure:
            async for _ in stream:
                pass
        assert not getattr(failure.value, "request_not_sent", False)
        assert (await llm.get_session(session_id)).name == "Concurrent edit"
        priced_guard.discard_card_native_completion.assert_not_awaited()
        await llm._session_manager.save_session(original)
        priced_guard.read_card_native_completion.return_value = (staged[0], True)
        reply = await llm.recover_card_native_completion(
            pin, key, spend_guard=priced_guard, attempts=[key], verify_reply=lambda reply: None,
        )
        assert reply.assistant.content == "Saved stream."
    else:
        assert [part async for part in stream] == ["Saved stream."]
    assert reads_at_stage == [0]
    [payload] = staged
    assert len(sent) == priced_guard.finish.await_count == 1
    priced_guard.discard_card_native_completion.assert_awaited_once_with(key)
    rebuilt = restore_session(payload["delta"], original, pin)
    assert rebuilt == await llm.get_session(session_id)
    assert (await llm.get_saved_chat_completion(pin, key)).assistant.content == "Saved stream."


async def test_guarded_tools_cannot_open_an_unpinned_stream(native, priced_guard):
    llm, sent, _ = native
    tool = Tool(name="read", description="Read fixture data", parameters={"type": "object"})
    with pytest.raises(SpendError, match="pinned completion"):
        await llm.chat("read", stream=True, tools=[tool], target="kimi:kimi-fixture", spend_guard=priced_guard)
    assert not sent
    priced_guard.admit.assert_not_awaited()


@pytest.mark.parametrize("provider", ["kimi", "deepseek"])
async def test_guarded_stream_dispatch_and_persistent_provider_counts(native, priced_guard, provider):
    llm, sent, _ = native
    events = []
    stream = await llm.chat(
        "complete", stream=True, session_id="charged", target=f"{provider}:{provider}-fixture",
        spend_guard=priced_guard, attempt_observer=events.append,
    )
    assert not sent
    priced_guard.admit.assert_not_awaited()
    assert await anext(stream) == "Saved stream."
    priced_guard.finish.assert_not_awaited()
    assert [part async for part in stream] == []
    attempt, quote = priced_guard.admit.await_args.args
    assert len(sent) == 1
    assert (quote.configured_instance, quote.model) == (provider, f"{provider}-fixture")
    cap = "max_completion_tokens" if provider == "kimi" else "max_tokens"
    assert sent[0][cap] == quote.output_limit == 40
    assert sent[0]["stream_options"] == {"include_usage": True}
    priced_guard.finish.assert_awaited_once_with(
        attempt, model=f"{provider}-fixture", usage={"prompt_tokens": 11, "completion_tokens": 2},
    )
    assistant = (await llm.get_session("charged")).messages[-1]
    assert assistant.content == "Saved stream."
    assert assistant.metadata["token_usage_source"] == "provider"
    assert assistant.metadata["total_tokens"] == 13
    assert events[-1].outcome == "returned" and events[-1].reservation_id == attempt


@pytest.mark.parametrize("scenario", [
    "no-usage", "bad-usage", "wrong-model", "other-id", "bad-id", "missing-finish", "transport-failure", "redirect",
])
async def test_unconfirmed_guarded_stream_does_not_persist_or_retry(native, priced_guard, scenario):
    llm, sent, failures = native
    if scenario == "redirect":
        failures.append((307, "redirect"))
    pin = await llm.get_session_input_pin("charged")
    events = []
    stream = await llm.chat(
        scenario, stream=True, session_id="charged", target="kimi:kimi-fixture",
        spend_guard=priced_guard, attempt_observer=events.append,
    )
    with pytest.raises(SpendUnconfirmed):
        async for _ in stream:
            pass
    priced_guard.finish.assert_awaited_once_with(priced_guard.admit.await_args.args[0], model=None, usage=None)
    assert await llm.get_session_input_pin("charged") == pin
    assert len(sent) == 1 and events[-1].outcome == "unconfirmed"


@pytest.mark.parametrize("action", ["unread", "denied", "closed", "cancelled"])
async def test_guarded_stream_retains_only_started_liability(native, priced_guard, action):
    llm, sent, _ = native
    pin = await llm.get_session_input_pin("charged")
    events = []
    stream = await llm.chat(
        "waiting-for-tail", stream=True, session_id="charged", target="deepseek:deepseek-fixture",
        spend_guard=priced_guard, attempt_observer=events.append,
    )
    if action == "unread":
        await stream.aclose()
        priced_guard.admit.assert_not_awaited()
    elif action == "denied":
        priced_guard.admit.side_effect = ValueError("insufficient")
        with pytest.raises(SpendError, match="admission failed"):
            await anext(stream)
        assert events[-1].outcome == "budget_denied"
    else:
        assert await anext(stream) == "Saved stream."
        if action == "cancelled":
            consumer = asyncio.create_task(anext(stream))
            await asyncio.sleep(0)
            consumer.cancel()
            with pytest.raises(asyncio.CancelledError):
                await consumer
        else:
            await stream.aclose()
        priced_guard.finish.assert_awaited_once_with(priced_guard.admit.await_args.args[0], model=None, usage=None)
        assert events[-1].outcome == action
    if action in ("unread", "denied"):
        assert not sent
        priced_guard.finish.assert_not_awaited()
    else:
        assert len(sent) == 1
    assert await llm.get_session_input_pin("charged") == pin


@pytest.mark.parametrize("provider", ["kimi", "deepseek"])
async def test_native_tool_stream_retains_order_bytes_and_reasoning_for_dependent_feedback(native, provider):
    llm, sent, _ = native
    key = "7" * 32
    pin = await llm.get_session_input_pin("stream-tools")
    tool = Tool(name="read", description="Read a value.", parameters={"type": "object"})
    target = f"{provider}:{provider}-fixture"
    parts = await llm.chat(
        "tool-native", stream=True, session_id=pin.session_id, target=target,
        completion_key=key, session_input_pin=pin, tools=[tool], retain_tool_requests=True,
    )
    assert [part async for part in parts] == ["Two reads."]
    recovered = await llm.get_saved_chat_completion(pin, key)
    assert recovered.stream_finish_reason == "tool_calls"
    calls = recovered.assistant.tool_calls
    assert [call["id"] for call in calls] == ["first", "second"]
    assert [call["function"]["arguments"] for call in calls] == ['{ "key": "value" }', '{"color": "green"}']
    assert recovered.assistant.metadata["reasoning_content"] == "Fixture replay state."

    results = [Message(role="tool", tool_call_id=call["id"], content="Value read") for call in calls]
    await llm.chat(
        "Continue.", session_id=pin.session_id, target=target, tools=[tool],
        extra_messages=results, retain_tool_requests=True, required_tool_result_ids=tuple(r.id for r in results),
    )
    kept = next(msg for msg in sent[-1]["messages"] if msg.get("tool_calls"))
    assert kept["tool_calls"] == calls and kept["reasoning_content"] == "Fixture replay state."
    assert [msg["tool_call_id"] for msg in sent[-1]["messages"] if msg["role"] == "tool"] == ["first", "second"]


@pytest.mark.parametrize("case", ["valid", "auto", "disabled", "wrong", "malformed", "multiple", "text", "other-adapter"])
async def test_vllm_named_tool_stream_can_verify_a_stop_terminal(native, case):
    from llmcore.providers.vllm_provider import VLLMProvider

    llm, sent, _ = native
    llm._provider_manager._providers["vllm"] = VLLMProvider({
        "base_url": "https://offline.invalid/v1", "transport": "httpx", "default_model": "vllm-fixture",
        "allow_named_tool_stop": case != "disabled",
    })
    pin = await llm.get_session_input_pin("named-stop")
    key = "d" * 32
    choice = "auto" if case == "auto" else {"type": "function", "function": {"name": "read"}}
    scenario = f"tool-named-stop-{case}" if case in {"wrong", "malformed", "multiple", "text"} else "tool-named-stop"
    target = "deepseek:deepseek-fixture" if case == "other-adapter" else "vllm:vllm-fixture"
    tool = Tool(name="read", description="Read a value.", parameters={"type": "object"})
    stream = await llm.chat(
        scenario, stream=True, tools=[tool], tool_choice=choice, session_id=pin.session_id,
        target=target, completion_key=key, session_input_pin=pin, retain_tool_requests=True,
    )
    if case != "valid":
        with pytest.raises(StreamCompletionUnconfirmed):
            _ = [part async for part in stream]
        assert await llm.get_saved_chat_completion(pin, key) is None
        assert await llm.get_session_input_pin(pin.session_id) == pin
        return
    assert [part async for part in stream] == []
    assert len(sent) == 1 and sent[0]["tool_choice"] == choice
    saved = await llm.get_saved_chat_completion(pin, key)
    assert saved.stream_finish_reason == "tool_calls"
    assert saved.assistant.tool_calls == [{
        "id": "named", "type": "function", "function": {"name": "read", "arguments": '{"key":"value"}'},
    }]
    assert saved.usage.completion_tokens == 2


@pytest.mark.parametrize("scenario", ["tool-native-vllm", "changed-replay-trailer"])
async def test_vllm_verifies_the_wire_usage_trailer_without_inventing_replay_choices(native, scenario):
    from llmcore.providers.vllm_provider import VLLMProvider

    llm, sent, _ = native
    provider = llm._provider_manager._providers["vllm"] = VLLMProvider({
        "base_url": "https://offline.invalid/v1", "transport": "httpx", "default_model": "vllm-fixture",
    })
    pin = await llm.get_session_input_pin("vllm-replay-trailer")
    key = "a" * 32
    tool = Tool(name="read", description="Read a value.", parameters={"type": "object"})
    parts = await llm.chat(
        scenario, stream=True, session_id=pin.session_id, target="vllm:vllm-fixture",
        completion_key=key, session_input_pin=pin, tools=[tool], retain_tool_requests=True,
    )
    if scenario == "changed-replay-trailer":
        with pytest.raises(StreamCompletionUnconfirmed):
            _ = [part async for part in parts]
        assert await llm.get_saved_chat_completion(pin, key) is None
        assert await llm.get_session_input_pin(pin.session_id) == pin
        assert len(sent) == 1
        return

    assert [part async for part in parts] == ["Two reads."]
    assert len(sent) == 1
    assert sent[0]["stream_options"] == {"include_usage": True}
    saved = await llm.get_saved_chat_completion(pin, key)
    assert saved.stream_finish_reason == "tool_calls"
    assert [call["function"]["arguments"] for call in saved.assistant.tool_calls] == ['{ "key": "value" }', '{"color": "green"}']
    assert saved.assistant.metadata["reasoning_content"] == "Fixture replay state."
    assert (saved.usage.prompt_tokens, saved.usage.completion_tokens) == (11, 2)

    legacy = await provider.chat_completion([Message(role=Role.USER, content=scenario)], stream=True, tools=[tool])
    tail = [frame async for frame in legacy][-1]
    assert tail["choices"][0]["delta"]["replay_reasoning_content"] == "Fixture replay state."


@pytest.mark.parametrize("scenario", [
    "tool-conflict", "tool-collision", "tool-sparse", "tool-json", "tool-cap", "tool-after", "changed-replay-trailer",
])
async def test_ambiguous_native_stream_never_saves_call_fragments(native, scenario):
    llm, sent, _ = native
    key = "8" * 32
    pin = await llm.get_session_input_pin("invalid-tool-stream")
    tool = Tool(name="read", description="Read a value.", parameters={"type": "object"})
    parts = await llm.chat(
        scenario, stream=True, session_id=pin.session_id, target="kimi:kimi-fixture",
        completion_key=key, session_input_pin=pin, tools=[tool], retain_tool_requests=True,
    )
    assert await anext(parts) == "Two reads."
    with pytest.raises(StreamCompletionUnconfirmed):
        await anext(parts)
    assert await llm.get_saved_chat_completion(pin, key) is None and len(sent) == 1


async def test_streamed_native_tool_receipts_require_a_direct_route(native):
    llm, sent, _ = native
    pin = await llm.get_session_input_pin("stream-routes")
    tool = Tool(name="read", description="Read a value.", parameters={"type": "object"})
    call = {
        "stream": True, "session_id": pin.session_id, "completion_key": "9" * 32,
        "session_input_pin": pin, "tools": [tool], "retain_tool_requests": True,
    }
    assert llm.can_record_tool_stream("kimi") is False  # Fixture config uses a default pool.
    with pytest.raises(ValueError, match="direct configured"):
        await llm.chat("Read.", **call)
    assert not sent


@pytest.mark.parametrize("provider", ["kimi", "deepseek"])
@pytest.mark.parametrize("prompt", [
    "recorded text", "recorded tool", "recorded missing terminal", "recorded conflicting proposal",
    "recorded undrained proposal", "guarded missing count",
])
async def test_recorded_direct_responses_requires_a_verified_native_reply(native, monkeypatch, provider, prompt):
    llm, sent, _ = native
    target = f"{provider}:{provider}-fixture#{provider}"
    monkeypatch.setattr(llm.get_provider(provider), "responses_api", "always")
    pin = await llm.get_session_input_pin("recorded-direct-responses")
    key = "7" * 32
    assert llm.can_record_tool_stream(target=target)
    assert llm.can_record_context_stream(target=target)
    assert llm.can_observe_scheduled_stream_results(target)
    reply = await llm.chat(
        prompt, target=target, stream=True, session_id=pin.session_id, session_input_pin=pin,
        completion_key=key, retain_tool_requests=True,
        tools=[Tool(name="read", description="Read a file.", parameters={"type": "object"})],
    )
    if prompt in {"recorded text", "recorded tool"}:
        parts = [part async for part in reply]
        saved = await llm.get_saved_chat_completion(pin, key)
        assert saved is not None and saved.usage.provider_usage["prompt_tokens"] == 20
        if prompt == "recorded text":
            assert "".join(parts) == saved.assistant.content == "Saved Responses reply."
        else:
            [call] = saved.assistant.tool_calls
            assert call["id"] == "call_fixture"
            assert call["function"] == {"name": "read", "arguments": '{"file":"fixture.txt"}'}
    else:
        with pytest.raises((ProviderError, StreamCompletionUnconfirmed)):
            async for _ in reply:
                pass
        assert await llm.get_saved_chat_completion(pin, key) is None
    [wire] = sent
    assert wire["stream"] is True and wire["store"] is False
    assert "verify_stream_terminal" not in wire


@pytest.mark.parametrize("provider", ["kimi", "deepseek"])
async def test_exact_input_rejection_and_strict_retry(native, provider):
    llm, sent, failures = native
    history = [
        Message(role="system", content="Keep the authority."),
        Message(role="user", content="Earlier task."),
        Message(role="assistant", content="Old detail. " * 800),
    ]
    await llm._session_manager.save_session(ChatSession(id="source", messages=history))
    failures.append((400, "context_length_exceeded"))
    with pytest.raises(ContextRequestRejected) as rejection:
        await llm.chat_with_usage(
            "Continue.",
            session_id="source",
            target=f"{provider}:{provider}-fixture",
            context_recovery=ContextRecovery(),
        )
    proof = rejection.value.receipt
    assert (proof.provider, proof.instance, proof.model) == (
        provider,
        provider,
        f"{provider}-fixture",
    )
    assert proof.input_tokens > 1 and proof.input_bytes > 9000 and proof.context_window == 8192
    assert len(sent) == 1
    retry = ContextRecovery(retry_after=proof)
    with pytest.raises(ContextRetryRefused, match="did not shrink"):
        await llm.chat_with_usage("Continue.", session_id="source", context_recovery=retry)
    assert len(sent) == 1 and len((await llm.get_session("source")).messages) == 3

    handoff = HistoryHandoff(
        tuple(m.id for m in history[1:]), history_handoff_digest(history[1:]), "Previously settled."
    )
    text, usage = await llm.chat_with_usage(
        "Continue.",
        session_id="source",
        history_handoff=handoff,
        context_recovery=retry,
    )
    assert text == "Done." and usage.configured_instance == provider
    assert len(sent) == 2 and sent[0]["model"] == sent[1]["model"]
    assert [m["content"] for m in sent[1]["messages"]] == [
        "Keep the authority.",
        "Previously settled.",
        "Continue.",
    ]
    assert len((await llm.get_session("source")).messages) == 5


@pytest.mark.parametrize(
    "status,code", [(400, "other_code"), (307, ""), (429, "context_length_exceeded")]
)
@pytest.mark.parametrize("target", ["kimi:kimi-fixture", OPENAI_TARGET])
async def test_only_a_canonical_400_can_supply_a_retry_receipt(native, status, code, target):
    llm, sent, failures = native
    failures.append((status, code))
    with pytest.raises(LLMCoreError) as failed:
        await llm.chat("Original.", target=target, context_recovery=ContextRecovery())
    assert not isinstance(failed.value, ContextRequestRejected)
    assert len(sent) == 1


@pytest.mark.parametrize("stream", [False, True], ids=["buffered", "streaming"])
@pytest.mark.parametrize(("target", "code"), [
    pytest.param(OPENROUTER_TARGET, "context_length_exceeded", id="openrouter-compat-code"),
    pytest.param(OPENROUTER_TARGET, {"code": 400, "metadata": {"error_type": "context_length_exceeded"}},
                 id="openrouter-typed-metadata"),
    pytest.param(OPENAI_TARGET, "context_length_exceeded", id="openai"),
])
async def test_sdk_fences_a_smaller_retry_and_keeps_the_active_tool_pair(native, stream, target, code):
    llm, sent, failures = native
    provider, model = target.split(":", 1)
    assert not stream or llm.can_record_context_stream(target=target)
    old = [Message(role="user", content="Earlier task."), Message(role="assistant", content="Old detail. " * 800)]
    call = Message(role="assistant", content="")
    call.tool_calls = [{"id": "inspection", "type": "function",
                        "function": {"name": "read", "arguments": '{ "key": "value" }'}}]
    result = Message(role="tool", content="Result from the one completed tool.", tool_call_id="inspection")
    await llm._session_manager.save_session(ChatSession(id="gateway", messages=[
        Message(role="system", content="Keep the authority."), *old, Message(role="user", content="Read."), call,
    ]))
    options = {"session_id": "gateway", "extra_messages": [result], "required_tool_result_ids": (result.id,),
               "retain_tool_requests": True,
               "tools": [Tool(name="read", description="Read a value.", parameters={"type": "object"})]}
    pin = await llm.get_session_input_pin("gateway") if stream else None
    completion = "d" * 32

    async def send(**kwargs):
        if pin is None:
            return await llm.chat_with_usage("Continue.", **options, **kwargs)
        parts = await llm.chat("Continue.", stream=True, session_input_pin=pin, completion_key=completion,
                               **options, **kwargs)
        text = "".join([part async for part in parts])
        saved = await llm.get_saved_chat_completion(pin, completion)
        assert saved.stream_finish_reason == "tool_calls" and saved.assistant.content == text
        return text, saved.usage

    failures.append((400, code))
    with pytest.raises(ContextRequestRejected) as rejection:
        await send(target=target, context_recovery=ContextRecovery())
    proof = rejection.value.receipt
    assert (proof.provider, proof.instance, proof.model) == (provider, provider, model)
    assert proof.input_bytes > 9_000 and proof.input_tokens > 1 and len(sent) == 1
    retry = ContextRecovery(retry_after=proof)
    with pytest.raises(ContextRetryRefused, match="did not shrink"):
        await send(context_recovery=retry)
    assert len(sent) == 1 and len((await llm.get_session("gateway")).messages) == 5
    if pin is not None:
        assert await llm.get_saved_chat_completion(pin, completion) is None

    handoff = HistoryHandoff(tuple(message.id for message in old), history_handoff_digest(old), "Previously settled.")
    answer, usage = await send(context_recovery=retry, history_handoff=handoff)
    assert answer == ("Two reads." if stream else "Done.") and usage.configured_instance == provider
    assert len(sent) == 2 and sent[0]["messages"][-3:] == sent[1]["messages"][-3:]
    assert sent[1]["messages"][-3]["tool_calls"] == call.tool_calls
    assert sent[1]["messages"][-2]["tool_call_id"] == "inspection"
    for body in sent:
        assert body["model"] == model and body["stream"] is stream
        if provider == "openrouter":
            assert body["provider"] == {"order": ["z-ai"], "zdr": True, "allow_fallbacks": False}
            assert body["transforms"] == []
        else:
            assert "provider" not in body and "transforms" not in body


async def test_openai_context_recovery_keeps_the_admitted_sdk_request(native):
    llm, sent, _ = native
    assert llm.preview_context_retry_target(OPENAI_TARGET).instance == "openai"
    for options, error in (
        ({"responses": True}, "requires a compatible native Chat Completions route"),
        ({"extra_body": {"tools": []}}, "requires the prepared Chat Completions fields"),
    ):
        with pytest.raises(ConfigError, match=error):
            await llm.chat("Check.", target=OPENAI_TARGET, context_recovery=ContextRecovery(), **options)
    llm.get_provider("openai").config.pop("responses_api")
    assert not llm.can_record_context_stream(target=OPENAI_TARGET)
    with pytest.raises(ConfigError, match="does not support native context recovery"):
        llm.preview_context_retry_target(OPENAI_TARGET)
    assert not sent


_VLLM_INPUT_REJECTION = {
    "type": "BadRequestError", "param": "input_tokens", "code": 400,
    "message": "This model's maximum context length is 6144 tokens. However, your prompt contains "
               "6145 input tokens, which exceeds this limit even without any output tokens.",
}


@pytest.mark.parametrize("mode", ["buffered", "recorded", "guarded"])
@pytest.mark.parametrize(("instance", "error"), [
    pytest.param("vllm", _VLLM_INPUT_REJECTION, id="vllm"),
    pytest.param("qwen-lan", {"type": "exceed_context_size_error", "code": "context_length_exceeded",
                             "n_prompt_tokens": 6145, "n_ctx": 6144}, id="named-coded-serving-counts"),
])
async def test_vllm_recovery_requires_a_smaller_exact_input_and_preserves_feedback(native, priced_guard, mode, instance, error):
    from llmcore.context.native_input import measure_native_input
    from llmcore.providers.vllm_provider import VLLMProvider

    llm, sent, failures = native
    provider = llm._provider_manager._providers[instance] = VLLMProvider({
        "base_url": "https://offline.invalid/v1", "transport": "httpx", "default_model": "vllm-fixture",
        "_instance_name": instance,
    })
    route = f"{instance}:vllm-fixture#{instance}"
    old = [Message(role="user", content="Earlier task."), Message(role="assistant", content="Old detail. " * 400)]
    call = Message(role="assistant", content="")
    call.tool_calls = [{"id": "inspection", "type": "function",
                        "function": {"name": "read", "arguments": '{ "key": "value" }'}}]
    result = Message(role="tool", content="Result from the one completed tool.", tool_call_id="inspection")
    await llm._session_manager.save_session(ChatSession(id="vllm-context", messages=[
        Message(role="system", content="Keep the authority."), *old, Message(role="user", content="Read."), call,
    ]))
    pin = await llm.get_session_input_pin("vllm-context")
    options = {"session_id": pin.session_id, "extra_messages": [result], "required_tool_result_ids": (result.id,),
               "retain_tool_requests": True,
               "tools": [Tool(name="read", description="Read a value.", parameters={"type": "object"})]}
    if mode == "guarded":
        options.update(spend_guard=priced_guard, expected_destinations={route: provider.chat_destination_revision()})

    async def send(key, **kwargs):
        if mode == "buffered":
            text, _ = await llm.chat_with_usage("Continue.", target=route, **options, **kwargs)
            return text
        parts = await llm.chat("Continue.", target=route, stream=True, session_input_pin=pin, completion_key=key,
                               **options, **kwargs)
        return "".join([part async for part in parts])

    failures.append((400, error))
    with pytest.raises(ContextRequestRejected) as rejected:
        await send("1" * 32, context_recovery=ContextRecovery())
    proof = rejected.value.receipt
    assert (proof.provider, proof.instance, proof.model, proof.context_window) == (instance, instance, "vllm-fixture", 6144)
    assert (proof.input_tokens, proof.input_bytes) == measure_native_input(sent[0])
    assert (proof.serving_input_tokens, proof.serving_context_window) == (6145, 6144)
    assert type(proof)(**proof.record()) == proof
    assert await llm.get_session_input_pin(pin.session_id) == pin
    assert await llm.get_saved_chat_completion(pin, "1" * 32) is None
    if mode == "guarded":
        priced_guard.finish.assert_awaited_once_with("1" * 32, usage=None, model=None)

    retry = ContextRecovery(retry_after=proof)
    with pytest.raises(ContextRetryRefused, match="did not shrink"):
        await send("2" * 32, context_recovery=retry)
    assert len(sent) == 1
    assert priced_guard.admit.await_count == (1 if mode == "guarded" else 0)
    handoff = HistoryHandoff(tuple(message.id for message in old), history_handoff_digest(old), "Previously settled.")
    answer = await send("3" * 32, context_recovery=retry, history_handoff=handoff)
    assert answer == ("Done." if mode == "buffered" else "Two reads.")
    assert len(sent) == 2 and sent[0]["messages"][-3:] == sent[1]["messages"][-3:]
    assert sent[1]["messages"][-3]["tool_calls"] == call.tool_calls
    assert sent[1]["messages"][-2]["tool_call_id"] == "inspection"
    assert all(after < before for before, after in zip(measure_native_input(sent[0]), measure_native_input(sent[1])))
    if mode != "buffered":
        saved = await llm.get_saved_chat_completion(pin, "3" * 32)
        assert saved.stream_finish_reason == "tool_calls"
    if mode == "guarded":
        assert [item.args[0] for item in priced_guard.admit.await_args_list] == ["1" * 32, "3" * 32]
        assert priced_guard.finish.await_args.kwargs == {
            "usage": {"prompt_tokens": 11, "completion_tokens": 2}, "model": "vllm-fixture",
        }


@pytest.mark.parametrize(("status", "error"), [
    (400, {"code": 400, "message": "maximum context length"}),
    (400, {**_VLLM_INPUT_REJECTION, "param": "max_tokens"}),
    (429, _VLLM_INPUT_REJECTION),
    (200, _VLLM_INPUT_REJECTION),
])
async def test_vllm_requires_an_http_input_rejection(native, status, error):
    from llmcore.providers.vllm_provider import VLLMProvider

    llm, sent, failures = native
    llm._provider_manager._providers["vllm"] = VLLMProvider({
        "base_url": "https://offline.invalid/v1", "transport": "httpx", "default_model": "vllm-fixture",
    })
    failures.append((status, error))
    pin = await llm.get_session_input_pin("vllm-not-rejected")
    with pytest.raises((LLMCoreError, SpendError)) as caught:
        parts = await llm.chat(
            "Continue.", stream=True, target="vllm:vllm-fixture", context_recovery=ContextRecovery(),
            session_id=pin.session_id, session_input_pin=pin, completion_key="5" * 32,
        )
        _ = [part async for part in parts]
    assert not isinstance(caught.value, ContextRequestRejected)
    assert len(sent) == 1 and await llm.get_session_input_pin(pin.session_id) == pin


@pytest.mark.parametrize("scenario", ["context-error-after-text", "transport-failure"])
@pytest.mark.parametrize("target", [OPENROUTER_TARGET, OPENAI_TARGET])
async def test_sdk_partial_stream_cannot_authorize_a_context_retry(native, scenario, target):
    llm, sent, _ = native
    assert llm.can_record_context_stream(target=target)
    pin = await llm.get_session_input_pin("partial-gateway")
    completion = "e" * 32
    parts = await llm.chat(
        scenario, stream=True, session_id=pin.session_id, target=target, completion_key=completion,
        session_input_pin=pin, context_recovery=ContextRecovery(),
    )
    assert await anext(parts) == "Saved stream."
    with pytest.raises(LLMCoreError) as failure:
        await anext(parts)
    assert not isinstance(failure.value, ContextRequestRejected) and len(sent) == 1
    assert await llm.get_saved_chat_completion(pin, completion) is None


@pytest.mark.parametrize(
    "status,code",
    [(400, "other_code"), (307, ""), (429, "context_length_exceeded"), (200, "context_length_exceeded"),
     (400, {"code": 400, "metadata": {"error_type": "max_tokens_exceeded"}}),
     (200, {"code": 400, "metadata": {"error_type": "context_length_exceeded"}})],
)
async def test_openrouter_requires_a_definitive_rejection(native, status, code):
    llm, sent, failures = native
    failures.append((status, code))
    with pytest.raises(LLMCoreError) as failed:
        await llm.chat("Check.", target=OPENROUTER_TARGET, context_recovery=ContextRecovery())
    assert not isinstance(failed.value, ContextRequestRejected)
    assert len(sent) == 1


async def test_openrouter_recovery_declines_fallbacks_and_uncertified_transports(native, monkeypatch):
    llm, sent, _ = native
    assert llm.preview_context_retry_target(OPENROUTER_TARGET).instance == "openrouter"
    with pytest.raises(ValueError, match="requires a saved stream"):
        await llm.chat("Check.", target=OPENROUTER_TARGET, stream=True, context_recovery=ContextRecovery())
    with pytest.raises(ConfigError, match="without gateway fallbacks"):
        await llm.chat("Check.", target=OPENROUTER_TARGET, context_recovery=ContextRecovery(), models=["another/model"])
    assert not sent
    await llm.chat("Check.", target=OPENROUTER_TARGET, models=["another/model"])
    assert sent[-1]["models"] == ["another/model"] and "allow_fallbacks" not in sent[-1]["provider"]

    monkeypatch.setattr(llm.get_provider("openrouter"), "_transport", "httpx")
    with pytest.raises(ConfigError, match="does not support native context recovery"):
        llm.preview_context_retry_target(OPENROUTER_TARGET)
    assert len(sent) == 1


async def test_an_earlier_pool_dispatch_fences_a_later_definitive_error(native):
    llm, sent, failures = native
    failures.extend([(429, "rate_limit_exceeded"), (400, "context_length_exceeded")])
    with pytest.raises(LLMCoreError) as failed:
        await llm.chat("Original.", context_recovery=ContextRecovery())
    assert not isinstance(failed.value, ContextRequestRejected)
    assert [req["model"] for req in sent] == ["kimi-fixture", "deepseek-fixture"]


@pytest.mark.parametrize("destination_window", [4096, 8192, 32768])
async def test_authorized_route_requires_a_larger_prepared_window(
    native, monkeypatch, destination_window
):
    llm, sent, failures = native
    monkeypatch.setattr(
        MemoryManager,
        "_get_precise_context_length",
        AsyncMock(
            side_effect=lambda provider, model: (
                8192 if model == "kimi-fixture" else destination_window
            ),
        ),
    )
    failures.append((400, "context_length_exceeded"))
    with pytest.raises(ContextRequestRejected) as rejected:
        await llm.chat(
            "Keep this exact input.", target="kimi:kimi-fixture", context_recovery=ContextRecovery()
        )
    target = llm.preview_context_retry_target("deepseek:deepseek-fixture").spec()
    retry = ContextRecovery(retry_after=rejected.value.receipt, target=target)
    if destination_window <= 8192:
        with pytest.raises(ContextRetryRefused, match="no larger usable"):
            await llm.chat("Keep this exact input.", context_recovery=retry)
        assert len(sent) == 1
    else:
        assert await llm.chat("Keep this exact input.", context_recovery=retry) == "Done."
        assert [req["model"] for req in sent] == ["kimi-fixture", "deepseek-fixture"]
        assert sent[0]["messages"] == sent[1]["messages"]
        assert (
            await llm.chat("Follow up.", context_recovery=ContextRecovery(target=target)) == "Done."
        )
        assert sent[-1]["model"] == "deepseek-fixture"


async def test_bound_route_cannot_drop_a_current_inline_image(native):
    llm, sent, _ = native
    target = llm.preview_context_retry_target("deepseek:deepseek-fixture").spec()
    image = Message(
        role="user",
        content="Diagram",
        metadata={"inline_images": [{"url": "https://offline.invalid/one"}]},
    )
    with pytest.raises(ContextRetryRefused, match="would omit prepared media"):
        await llm.chat(
            "Describe this diagram.",
            extra_messages=[image],
            context_recovery=ContextRecovery(target=target),
        )
    assert sent == []


@pytest.mark.parametrize(("stream", "scheduled"), [(False, False), (True, False), (True, True)],
                         ids=["buffered", "recorded-stream", "scheduled-worker"])
@pytest.mark.parametrize(("adapter", "transport"), [
    ("anthropic", "sdk"), ("anthropic", "httpx"), ("commandcode", "sdk"), ("commandcode", "httpx"),
])
async def test_messages_recovery_pins_signed_feedback_and_api(native, monkeypatch, stream, scheduled, adapter, transport):
    from llmcore.context.recovery import ContextRecoveryDispatch
    from llmcore.providers.anthropic_provider import AnthropicProvider
    from llmcore.providers.commandcode_provider import CommandCodeProvider
    from llmcore.routing.context_manifest import AttemptContextPolicy

    pytest.importorskip("anthropic")
    http = pytest.importorskip("httpx2" if transport == "sdk" else "httpx")
    llm, sent, _ = native
    model = "claude-sonnet-4-6"
    target = f"{adapter}:{model}#{adapter}"
    config = {"api_key": "offline-fixture", "default_model": model, "capability_lookup": False, "backend": transport}
    provider = AnthropicProvider(config) if adapter == "anthropic" else CommandCodeProvider({**config, "max_retries": 0})
    if adapter == "commandcode":
        provider.catalog.load_rows([{"id": model, "supported_endpoints": ["/messages"], "context_length": 1000000}])
    monkeypatch.setattr(AnthropicProvider, "_NO_FORCED_TOOL_CHOICE", set())
    llm._provider_manager._providers[adapter] = provider
    assert llm.preview_context_retry_target(target).spec() == target
    assert llm.can_record_context_stream(target=target)
    assert llm.can_observe_scheduled_stream_results(target)
    signed_call = [
        {"type": "thinking", "thinking": "Checking the file.", "signature": "fixture-signed"},
        {"type": "tool_use", "id": "toolu_keep", "name": "read", "input": {"path": "fixture.txt"}},
    ]
    old = [Message(role="user", content="Older request."), Message(role="assistant", content="Prior detail. " * 800)]
    tool_use = Message(role="assistant", content="", metadata={"anthropic_content": signed_call}, tool_calls=[
        {"id": "toolu_keep", "type": "function", "function": {"name": "read", "arguments": '{"path":"fixture.txt"}'}},
    ])
    await llm._session_manager.save_session(ChatSession(id="anthropic-retry", messages=[
        Message(role="system", content="Workspace instructions."),
        *old, Message(role="user", content="Read the file."), tool_use,
    ]))
    pin = await llm.get_session_input_pin("anthropic-retry")
    result = Message(role="tool", tool_call_id="toolu_keep", content="Verified output.")
    tool = Tool(name="read", description="Read a file.", parameters={"type": "object"})
    shape = {"type": "json_schema", "schema": {"type": "object"}}
    failures = [(400, "invalid_request_error", "prompt is too long: 3000 tokens > 2500 maximum")]
    late = False

    async def serve(_transport, request):
        assert request.method == "POST"
        body = json.loads(await request.aread())
        if request.url.path == "/v1/messages/count_tokens":
            return http.Response(200, json={"input_tokens": (len(json.dumps(body)) + 3) // 4})
        expected_path = "/v1/messages" if adapter == "anthropic" else "/provider/v1/messages"
        assert request.url.path == expected_path
        sent.append(body)
        if failures:
            status, kind, message = failures.pop(0)
            return http.Response(status, json={"type": "error", "error": {"type": kind, "message": message}},
                                 headers={"Location": "https://api.anthropic.com/redirect"} if status == 307 else {})
        content = {"type": "text", "text": "Verified."}
        envelope = {"type": "message", "role": "assistant", "id": "msg_fixture", "model": model,
                    "content": [content], "stop_reason": "end_turn", "stop_sequence": None,
                    "usage": {"input_tokens": 23, "output_tokens": 1}}
        if not stream:
            return http.Response(200, json=envelope)
        events = [
            {"type": "message_start", "message": {**envelope, "content": [], "stop_reason": None}},
            {"type": "content_block_start", "index": 0, "content_block": {**content, "text": ""}},
            {"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": "Verified."}},
            {"type": "content_block_stop", "index": 0},
        ]
        if late:
            events.append({"type": "error", "error": {
                "type": "invalid_request_error", "message": "prompt is too long",
            }})
        else:
            events.extend([{"type": "message_delta", "delta": {"stop_reason": "end_turn", "stop_sequence": None},
                            "usage": {"output_tokens": 1}}, {"type": "message_stop"}])
        return http.Response(200, headers={"content-type": "text/event-stream"}, content="".join(
            f"event: {event['type']}\ndata: {json.dumps(event)}\n\n" for event in events
        ))

    monkeypatch.setattr(http.AsyncHTTPTransport, "handle_async_request", serve)
    if adapter == "anthropic" and transport == "httpx":
        sdk_http = pytest.importorskip("httpx2")

        async def count_tokens(_transport, request):
            assert request.method == "POST" and request.url.path == "/v1/messages/count_tokens"
            return sdk_http.Response(200, json={"input_tokens": (len(await request.aread()) + 3) // 4})

        monkeypatch.setattr(sdk_http.AsyncHTTPTransport, "handle_async_request", count_tokens)

    class Schedule:
        @asynccontextmanager
        async def slot(self, instance, selected):
            assert (instance, selected) == (adapter, model)
            yield

    async def send(**options):
        if scheduled:
            options.setdefault("target", target)
            options.update(request_schedule=Schedule(),
                           expected_destinations={target: llm.preview_chat_destination(target).revision},
                           observe_tool_results=(result.id, "unavailable"))
        request = dict(session_id=pin.session_id, extra_messages=[result], tools=[tool],
                       required_tool_result_ids=(result.id,), retain_tool_requests=True,
                       output_config={"format": shape, "effort": "high"}, **options)
        if stream:
            iterator = await llm.chat("Continue.", **request, stream=True, session_input_pin=pin, completion_key="a" * 32)
            return "".join([piece async for piece in iterator])
        return await llm.chat("Continue.", **request)

    events = []
    with pytest.raises(ContextRequestRejected) as stopped:
        await send(target=target, context_recovery=ContextRecovery(), attempt_observer=events.append,
                   attempt_context=AttemptContextPolicy(key=b"a" * 32, capture_native_input=True))
    proof = stopped.value.receipt
    assert proof.record()["api"] == "anthropic_messages"
    assert proof.provider == adapter and proof.context_window == 2500
    original, = sent
    measured = {key: original[key] for key in ("messages", "system", "tools")}
    measured["output_config"] = {"format": shape}
    assert proof.input_bytes == len(json.dumps(measured, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode())
    [observed] = [event.native_input for event in events if event.phase == "native_input_prepared"]
    assert (observed.exchange, observed.input_tokens, observed.input_bytes) == (1, proof.input_tokens, proof.input_bytes)
    retry = ContextRecovery(retry_after=type(proof)(**proof.record()))
    cut = HistoryHandoff(tuple(message.id for message in old), history_handoff_digest(old), "Earlier request summarized.")
    with pytest.raises(ContextRetryRefused, match="did not shrink"):
        await send(context_recovery=retry)
    with pytest.raises(ContextRetryRefused, match="native API changed"):
        await send(context_recovery=ContextRecovery(retry_after=replace(proof, api="chat_completions")), history_handoff=cut)
    with pytest.raises(ContextRetryRefused, match="complete local Messages request"):
        await provider.chat_completion(
            [Message(role="user", content="Continue.")], extra_body={"container": "opaque"},
            context_recovery=ContextRecoveryDispatch(
                retry, proof.provider, proof.instance, proof.model, proof.context_window, proof.reserved_tokens,
            ),
        )
    assert sent == [original]

    if stream:
        late = True
        with pytest.raises(StreamCompletionUnconfirmed):
            await send(context_recovery=retry, history_handoff=cut)
        assert await llm.get_saved_chat_completion(pin, "a" * 32) is None
        sent.pop()
        late = False
    for status, kind, message in (
        (307, "invalid_request_error", "prompt is too long"),
        (429, "rate_limit_error", "prompt is too long"),
        (413, "request_too_large", "prompt is too long"),
        (400, "invalid_request_error", '{"error":{"type":"invalid_request_error","message":"prompt is too long"}}'),
        (400, "invalid_request_error", "tool_choice: type tool and any are not supported for this model"),
        (400, "invalid_request_error", "prompt is too long: 2 tokens > 3 maximum"),
    ):
        failures.append((status, kind, message))
        with pytest.raises(LLMCoreError) as other:
            await send(context_recovery=retry, history_handoff=cut, tool_choice="any")
        assert not isinstance(other.value, ContextRequestRejected) and len(sent) == 2
        assert sent.pop()["tool_choice"] == {"type": "any"}
        assert not failures
    assert await send(context_recovery=retry, history_handoff=cut) == "Verified."
    _, reduced = sent
    assert reduced["model"] == original["model"] and reduced["tools"] == original["tools"]
    assert reduced["output_config"] == original["output_config"]
    assert "Workspace instructions." in reduced["system"]
    assert reduced["messages"][-3:] == original["messages"][-3:]
    assert {"role": "assistant", "content": signed_call} in reduced["messages"]
    assert any(block.get("tool_use_id") == "toolu_keep" and block["content"] == "Verified output."
               for message in reduced["messages"] for block in message["content"])
    if stream:
        saved = await llm.get_saved_chat_completion(pin, "a" * 32)
        assert saved.assistant.content == "Verified."
        if scheduled:
            assert saved.usage.tool_results == (ObservedToolResult(
                result.id, tool_use.id, result.tool_call_id, hashlib.sha256(result.content.encode()).hexdigest(),
            ),)


@pytest.mark.parametrize("provider", ["kimi", "deepseek"])
async def test_required_local_image_reaches_native_wire_or_refuses_before_send(native, monkeypatch, provider):
    from llmcore.exceptions import RequiredContextOverflow

    llm, sent, _ = native
    target = f"{provider}:{provider}-fixture"
    image = Message(role="user", content="Diagram", metadata={
        "inline_images": [{"data": "aW1hZ2UtZml4dHVyZQ==", "media_type": "image/png"}],
    })
    args = {"target": target, "extra_messages": [image], "require_inline_images": True}
    with pytest.raises(ValueError, match="verified vision"):
        await llm.chat("Describe this diagram.", **args)

    monkeypatch.setattr(llm, "get_chat_model_card", lambda adapter, model: ModelCard(
        provider=adapter.get_name(), model_id=model, model_type="chat", capabilities={"vision": True},
    ))
    with monkeypatch.context() as narrow:
        narrow.setattr(MemoryManager, "_get_precise_context_length", AsyncMock(return_value=32))
        with pytest.raises(RequiredContextOverflow) as blocked:
            await llm.chat_with_usage("Describe this diagram.", **args)
        assert blocked.value.source == "inline_images" and blocked.value.request_not_sent
    assert sent == []
    answer, _ = await llm.chat_with_usage("Describe this diagram.", **args)
    assert answer == "Done."
    [wire] = sent
    media = [part for message in wire["messages"] if isinstance(message["content"], list)
             for part in message["content"] if part["type"] == "image_url"]
    assert media == [{"type": "image_url", "image_url": {"url": "data:image/png;base64,aW1hZ2UtZml4dHVyZQ=="}}]


async def test_required_responses_image_admits_effort_on_one_pinned_route(native, monkeypatch):
    llm, sent, _ = native
    monkeypatch.setattr(llm.get_provider("openai"), "_responses_policy", "auto")
    model = "gpt-6.2-sol"
    image = Message(role="user", content="Diagram", metadata={
        "inline_images": [{"data": "aW1hZ2U=", "media_type": "image/png"}],
    })
    options = {"effort": "low", "extra_messages": [image], "require_inline_images": True}
    target = f"openai:{model}#openai"
    with pytest.raises(ValueError, match="one pinned provider and model"):
        await llm.chat("Describe the diagram.", target=f"openai:{model}", **options)
    with pytest.raises(ValueError, match="direct vision route"):
        await llm.chat("Describe the diagram.", target=target, pool="fallback", **options)
    assert sent == []

    assert await llm.chat("Describe the diagram.", target=target, **options) == "Saved Responses reply."
    [wire] = sent
    assert wire["model"] == model and wire["reasoning"]["effort"] == "low"
    assert wire["input"][-2]["content"] == [
        {"type": "input_text", "text": "Diagram"},
        {"type": "input_image", "image_url": "data:image/png;base64,aW1hZ2U="},
    ]


@pytest.mark.parametrize(("provider", "responses"), [
    ("kimi", False), ("deepseek", False), ("openai", True), ("kimi", True), ("deepseek", True),
])
@pytest.mark.parametrize("bound", ["count", "encoded_bytes"])
async def test_native_image_limit_refuses_before_transport_and_verifies_retry(native, monkeypatch, provider, responses, bound):
    from llmcore.context import ImageLimitRejection, ImageRequestLimits

    llm, sent, _ = native
    target = f"{provider}:{provider}-fixture"
    prefix = []
    if responses:
        setting = "_responses_policy" if provider == "openai" else "responses_api"
        monkeypatch.setattr(llm.get_provider(provider), setting, "always")
        prefix = [
            Message(role="system", content="Keep the system instructions."),
            Message(role="user", content="Review first."),
            Message(role="assistant", content="Reviewed.", metadata={"reasoning_items": [
                {"id": "rs_fixture", "type": "reasoning", "summary": [], "encrypted_content": "fixture-reasoning"},
            ]}),
        ]
    images = [Message(id=label, role="user", content=label, metadata={"inline_images": [
        {"data": data, "media_type": "image/png"},
    ]}) for label, data in (("older", "b2xkZXI="), ("recent", "bmV3"))]
    limit = (ImageRequestLimits(max_count=1) if bound == "count"
             else ImageRequestLimits(max_encoded_bytes=len("data:image/png;base64,bmV3")))
    with pytest.raises(ContextRequestRejected) as rejected:
        await llm.chat("Test both.", target=target, extra_messages=[*prefix, *images],
                       context_recovery=ContextRecovery(image_limits=limit))
    refusal = rejected.value
    proof = refusal.receipt
    assert isinstance(proof, ImageLimitRejection) and refusal.request_not_sent and refusal.status_code is None
    assert proof.image_count == 2 and proof.offload_count == 1 and proof.image_source_ids == ("older",)
    assert proof.record().get("api") == ("responses" if responses else None)
    assert proof.image_encoded_bytes == len("data:image/png;base64,bmV3") + len("data:image/png;base64,b2xkZXI=")
    assert sent == []
    retry = ContextRecovery(retry_after=proof, image_limits=limit)
    with pytest.raises(ContextRetryRefused, match="still exceeds"):
        await llm.chat("Test both.", extra_messages=[*prefix, *images], context_recovery=retry)
    with pytest.raises(ContextRetryRefused, match="selected older|still exceeds"):
        await llm.chat("Test both.", extra_messages=[*prefix, images[0]], context_recovery=retry)
    assert sent == []
    placeholder = Message(role="assistant", content="Saved older image. " * 40)
    result = await llm.chat("Test both.", extra_messages=[*prefix, placeholder, images[1]], context_recovery=retry)
    assert result == ("Saved Responses reply." if responses else "Done.")
    [wire] = sent
    assert wire["model"] == f"{provider}-fixture"
    assert "data:image/png;base64,bmV3" in json.dumps(wire)
    assert "data:image/png;base64,b2xkZXI=" not in json.dumps(wire)
    if responses:
        assert wire["instructions"] == prefix[0].content
        assert "input_indices" not in wire and "messages" not in wire
        assert wire["input"][-2]["content"] == [
            {"type": "input_text", "text": "recent"},
            {"type": "input_image", "image_url": "data:image/png;base64,bmV3"},
        ]


async def test_larger_responses_route_checks_the_exact_image_part(native, monkeypatch):
    from llmcore.providers import openai_responses
    from llmcore.providers.openai_provider import OpenAIProvider

    llm, sent, failures = native
    monkeypatch.setattr(llm.get_provider("openai"), "_responses_policy", "always")
    llm._provider_manager._providers["larger"] = OpenAIProvider({
        "api_key": "fixture", "default_model": "gpt-6.2-sol", "responses_api": "always",
    })
    monkeypatch.setattr(MemoryManager, "_get_precise_context_length", AsyncMock(
        side_effect=lambda adapter, model: 65536 if model == "gpt-6.2-sol" else 8192,
    ))
    image = Message(role="user", content="Diagram caption.", metadata={"inline_images": [
        {"url": "https://offline.invalid/diagram.png", "detail": "high"},
    ]})
    failures.append((400, "context_length_exceeded"))
    with pytest.raises(ContextRequestRejected) as rejected:
        await llm.chat("Inspect the diagram.", target=OPENAI_TARGET, extra_messages=[image],
                       context_recovery=ContextRecovery())
    receipt = rejected.value.receipt
    assert receipt.api == "responses" and len(sent) == 1
    target = llm.preview_context_retry_target("larger:gpt-6.2-sol").spec()
    policy = ContextRecovery(retry_after=receipt, target=target)
    build = openai_responses.build_responses_request

    def replace_image(*args, **kwargs):
        body = build(*args, **kwargs)
        for item in body["input"]:
            if isinstance(parts := item.get("content"), list):
                for part in parts:
                    if part["type"] == "input_image":
                        part["image_url"] = "https://offline.invalid/different.png"
        return body

    with monkeypatch.context() as changed:
        changed.setattr(openai_responses, "build_responses_request", replace_image)
        with pytest.raises(ContextRetryRefused, match="would omit or change prepared media"):
            await llm.chat("Inspect the diagram.", extra_messages=[image], context_recovery=policy)
    assert len(sent) == 1
    assert await llm.chat("Inspect the diagram.", extra_messages=[image], context_recovery=policy) == "Saved Responses reply."
    assert sent[1]["model"] == "gpt-6.2-sol"
    assert sent[1]["input"] == sent[0]["input"]


async def test_bound_route_keeps_the_inline_image_and_its_caption(native):
    llm, sent, _ = native
    target = llm.preview_context_retry_target("kimi:kimi-fixture").spec()
    image = Message(
        role="user",
        content="Diagram",
        metadata={"inline_images": [{"url": "https://offline.invalid/one"}]},
    )
    assert (
        await llm.chat(
            "Describe this diagram.",
            extra_messages=[image],
            context_recovery=ContextRecovery(target=target),
        )
        == "Done."
    )
    [request] = sent
    assert request["messages"][0]["content"] == [
        {"type": "image_url", "image_url": {"url": "https://offline.invalid/one"}},
        {"type": "text", "text": "Diagram"},
    ]


async def test_bound_route_cannot_truncate_the_current_query(native, monkeypatch):
    llm, sent, _ = native
    monkeypatch.setattr(MemoryManager, "_get_precise_context_length", AsyncMock(return_value=1024))
    target = llm.preview_context_retry_target("deepseek:deepseek-fixture").spec()
    with pytest.raises(ContextRetryRefused, match="truncate the current query|exceeds.*budget"):
        await llm.chat("retain " * 5000, context_recovery=ContextRecovery(target=target))
    assert sent == []


@pytest.mark.parametrize("stream", [False, True])
async def test_pinned_native_destination_is_reported_and_refuses_an_endpoint_change(native, priced_guard, stream):
    llm, sent, _ = native
    route = "kimi:kimi-fixture#kimi"
    client = llm.get_provider("kimi")._client
    client.base_url = "https://fixture-user:fixture-password@offline.invalid/v1/?api_key=fixture-query"
    before = llm.preview_chat_destination(route)
    assert before.status == "resolved" and len(before.revision) == 64
    assert not any(secret in repr(before) for secret in ("fixture-user", "fixture-password", "fixture-query"))
    client.base_url = "https://offline.invalid:443/v1"
    assert llm.preview_chat_destination(route) == before
    events = []
    args = {"target": route, "stream": stream, "spend_guard": priced_guard, "save_session": False,
            "expected_destinations": {route: before.revision}, "attempt_observer": events.append}
    _, usage = await llm.chat_with_usage("Inspect this.", **args)
    assert usage.destination_revision == before.revision
    assert events[-1].destination_revision == before.revision and events[-1].outcome == "returned"
    assert len(sent) == priced_guard.admit.await_count == 1

    client.base_url = "https://offline.invalid/other-deployment"
    assert llm.preview_chat_destination(route).revision != before.revision
    with pytest.raises(DestinationChanged):
        await llm.chat_with_usage("Keep this private.", **args)
    assert len(sent) == priced_guard.admit.await_count == 1
    client.base_url = "https://offline.invalid/v1/?deployment=another"
    assert llm.preview_chat_destination(route).status == "unsupported"
    assert llm.preview_chat_destination(route).revision is None


async def test_pinned_default_destination_refuses_deepseek_beta_at_the_sdk_boundary(native, priced_guard):
    llm, sent, _ = native
    route = "deepseek:deepseek-fixture#deepseek"
    selected = llm.preview_chat_destination(route)
    from llmcore.routing.observations import ObservationRequest
    from llmcore.routing.reservations import GuardedAttempt
    from llmcore.routing.scheduling import call_provider

    adapter = llm.get_provider("deepseek")
    quote = llm._quote_chat_request(adapter, "deepseek-fixture", priced_guard.output_limit)
    attempt = GuardedAttempt(priced_guard, quote, expected_destination_revision=selected.revision)
    events = []
    with pytest.raises(DestinationChanged):
        await call_provider(
            adapter, model="deepseek-fixture", instance="deepseek", schedule=None,
            context=[Message(role="user", content="Do not move my request.")],
            use_beta=True, guarded_attempt=attempt, observations=ObservationRequest(events.append, None),
        )
    assert not sent and events[-1].outcome == "failed"
    priced_guard.admit.assert_not_awaited()


@pytest.mark.parametrize("drift", [False, True])
async def test_guarded_pool_rechecks_destination_for_fallback(native, priced_guard, drift):
    llm, sent, failures = native
    peer = llm.get_provider("deepseek")._client
    peer.base_url = "https://approved-peer.invalid/v1"
    offers = llm.preview_guarded_pool("proof", guarded_output_tokens=priced_guard.output_limit, stream=True)
    bindings = {target.spec(): llm.preview_chat_destination(target.spec()).revision for target, _ in offers}
    assert len(set(bindings.values())) == 2
    failures.append((429, "rate_limit"))

    async def after_first_send(*args, **kwargs):
        if drift:
            peer.base_url = "https://unapproved-peer.invalid/v1"

    priced_guard.finish.side_effect = after_first_send
    events = []
    args = {"pool": "proof", "stream": True, "spend_guard": priced_guard, "save_session": False,
            "expected_destinations": bindings, "attempt_observer": events.append}
    if drift:
        with pytest.raises(DestinationChanged):
            await llm.chat_with_usage("Do not move my request.", **args)
        assert len(sent) == priced_guard.admit.await_count == 1
    else:
        _, usage = await llm.chat_with_usage("Use the approved pool.", **args)
        assert usage.configured_instance == "deepseek"
        assert usage.destination_revision == bindings["deepseek:deepseek-fixture#deepseek"]
        assert events[-1].destination_revision == usage.destination_revision
        assert len(sent) == priced_guard.admit.await_count == 2


async def test_guarded_pool_fallback_preserves_required_staged_projection(native, priced_guard):
    llm, sent, failures = native
    offers = llm.preview_guarded_pool("proof", guarded_output_tokens=priced_guard.output_limit, stream=True)
    destinations = {target.spec(): llm.preview_chat_destination(target.spec()).revision for target, _ in offers}
    pin = await llm.get_session_input_pin("guarded-staged-feedback")
    assistant = Message(role=Role.ASSISTANT, content="", tool_calls=[{
        "id": "search", "type": "function", "function": {"name": "read", "arguments": "{}"},
    }])
    result = Message(role=Role.TOOL, content="Old source evidence.", tool_call_id="search", session_id=pin.session_id)
    projected = ToolResultProjection(result.id, history_handoff_digest((result,)), "Source has been superseded.")
    failures.append((429, "rate_limit"))
    response, usage = await llm.chat_with_usage(
        "Continue with current source evidence.", pool="proof", stream=True, spend_guard=priced_guard,
        session_id=pin.session_id, session_input_pin=pin, completion_key="b" * 32, expected_destinations=destinations,
        extra_messages=[assistant, result], required_tool_result_ids=(result.id,),
        required_staged_tool_result_projections=(projected,),
    )
    assert response == "Saved stream." and usage.configured_instance == "deepseek"
    assert [body["model"] for body in sent] == ["kimi-fixture", "deepseek-fixture"]
    for body in sent:
        [wire] = [m for m in body["messages"] if m["role"] == "tool"]
        assert wire["tool_call_id"] == "search" and wire["content"] == projected.text
    stored = (await llm.get_session(pin.session_id)).messages
    assert [(m.id, m.content) for m in stored if m.role == Role.TOOL] == [(result.id, result.content)]


async def test_input_window_retains_verified_required_staged_projection(native):
    llm, sent, _ = native
    session_id = "input-window-staged-projection"
    assistant = Message(role=Role.ASSISTANT, content="", tool_calls=[
        {"id": call_id, "type": "function", "function": {"name": "read", "arguments": "{}"}}
        for call_id in ("search", "sibling")
    ])
    result = Message(role=Role.TOOL, content="Old source evidence.", tool_call_id="search", session_id=session_id)
    sibling = Message(role=Role.TOOL, content="Keep this result.", tool_call_id="sibling", session_id=session_id)
    projection = ToolResultProjection(result.id, history_handoff_digest((result,)), "Source has been superseded.")

    response = await llm.chat(
        "Continue with current source evidence.", target="deepseek:deepseek-fixture#deepseek",
        session_id=session_id, system_message="Preserve the required input.",
        context_recovery=ContextRecovery(max_input_tokens=1024),
        extra_messages=[assistant, result, sibling], required_tool_result_ids=(result.id, sibling.id),
        required_staged_tool_result_projections=(projection,),
    )
    assert isinstance(response, str)
    [wire] = sent
    assert [(m["tool_call_id"], m["content"]) for m in wire["messages"] if m["role"] == "tool"] == [
        ("search", projection.text), ("sibling", sibling.content),
    ]
    saved = await llm.get_session(session_id)
    assert [(m.id, m.content) for m in saved.messages if m.role == Role.TOOL] == [
        (result.id, result.content), (sibling.id, sibling.content),
    ]


@pytest.mark.parametrize("boundary", ["live", "restored", "wrong-allowance", "recorder-error", "after-send"])
@pytest.mark.parametrize("limit_mode", ["fixed", "model-window"])
async def test_saved_guarded_pool_retains_local_refusal_before_fallback(
    native, priced_guard, monkeypatch, boundary, limit_mode,
):
    from llmcore.context.recovery import ContextRecoveryDispatch, GuardedPoolInputRecovery, LocalInputLimitRejection

    llm, sent, failures = native
    check = ContextRecoveryDispatch.check
    limited = "deepseek" if boundary == "after-send" else "kimi"
    recovery = (
        ContextRecovery(enforce_input_window=True)
        if limit_mode == "model-window"
        else ContextRecovery(max_input_tokens=2048)
    )
    limit = 7168 if limit_mode == "model-window" else 2048
    proof = LocalInputLimitRejection(
        limited, limited, f"{limited}-fixture", limit + 1, 8800, 8192, 1024,
        limit - 1 if boundary == "wrong-allowance" else limit,
    )
    retained = []
    measured = []

    def check_input(self, *args, **kwargs):
        measured.append(self.provider)
        if self.provider == limited:
            raise ContextRequestRejected(proof)
        return check(self, *args, **kwargs)

    async def record(refusal):
        assert len(sent) == priced_guard.admit.await_count == int(boundary == "after-send")
        if boundary == "recorder-error":
            raise OSError("receipt store unavailable")
        retained.append(refusal)

    monkeypatch.setattr(ContextRecoveryDispatch, "check", check_input)
    if boundary == "after-send":
        failures.append((429, "rate_limit"))
    offers = llm.preview_guarded_pool("proof", guarded_output_tokens=priced_guard.output_limit, stream=True)
    destinations = {target.spec(): llm.preview_chat_destination(target.spec()).revision for target, _ in offers}
    pin = await llm.get_session_input_pin("pool-native-input")
    key = "e" * 32
    options = dict(
        pool="proof", stream=True, spend_guard=priced_guard,
        session_id=pin.session_id, session_input_pin=pin, completion_key=key, expected_destinations=destinations,
        context_recovery=recovery,
        guarded_pool_input_recovery=GuardedPoolInputRecovery(
            record, (proof,) if boundary in ("restored", "wrong-allowance") else (),
        ),
    )
    if boundary == "wrong-allowance":
        with pytest.raises(ContextRetryRefused, match="differs from its pool or input limit"):
            await llm.chat("Review the original input.", **options)
        assert not measured and not sent and priced_guard.admit.await_count == 0
        return
    stream = await llm.chat("Review the original input.", **options)
    if boundary == "recorder-error":
        with pytest.raises(SpendError, match="retain the guarded pool input refusal"):
            async for _ in stream:
                pass
        assert measured == ["kimi"] and not sent and priced_guard.admit.await_count == 0
        return
    if boundary == "after-send":
        with pytest.raises(SpendUnconfirmed, match="earlier dispatch") as stopped:
            async for _ in stream:
                pass
        assert retained == [proof] and isinstance(stopped.value.__cause__, ContextRequestRejected)
        assert [request["model"] for request in sent] == ["kimi-fixture"]
        assert priced_guard.admit.await_count == 1
        return
    assert [part async for part in stream] == ["Saved stream."]
    saved = await llm.get_saved_chat_completion(pin, key)
    assert saved.usage.configured_instance == "deepseek"
    assert [request["model"] for request in sent] == ["deepseek-fixture"]
    assert priced_guard.admit.await_count == 1
    assert retained == ([proof] if boundary == "live" else [])
    assert "kimi" in measured if boundary == "live" else "kimi" not in measured


@pytest.mark.parametrize("boundary", ["live", "restored", "disabled", "recorder-error", "after-send", "exhausted"])
async def test_saved_guarded_pool_preserves_preparation_refusal_evidence(native, priced_guard, monkeypatch, boundary):
    from dataclasses import replace

    from llmcore.context.budgeting import ContextWindowEvidence
    from llmcore.context.recovery import (
        GuardedPoolInputRecovery,
        PreparationInputRejected,
        PreparationInputRejection,
    )

    llm, sent, failures = native
    measured = []
    retained = []
    restrict = "deepseek-fixture" if boundary == "after-send" else "kimi-fixture"

    async def context_window(_self, _provider, model, *, observe):
        measured.append(model)
        window = 128 if model == restrict else 8192
        observe(ContextWindowEvidence(window, "provider_catalog", "advertised"))
        return window

    async def record(proof):
        assert isinstance(proof, PreparationInputRejection)
        assert proof.preparation_source == "chat_request"
        assert proof.input_tokens > proof.input_limit == 0
        assert "input_bytes" not in proof.record() and "api" not in proof.record()
        assert len(sent) == priced_guard.admit.await_count == int(boundary == "after-send")
        if boundary == "recorder-error":
            raise OSError("receipt store unavailable")
        retained.append(proof)

    monkeypatch.setattr(MemoryManager, "_get_precise_context_length", context_window)
    if boundary == "after-send":
        failures.append((429, "rate_limit"))
    previous = ()
    if boundary in ("restored", "exhausted"):
        previous = (PreparationInputRejection("kimi", "kimi", "kimi-fixture", 341, 0, 128, 500, "chat_request"),)
    if boundary == "exhausted":
        pools = llm._routing_manager._pools
        monkeypatch.setitem(pools, "proof", replace(pools["proof"], max_attempts=1))
    destinations = {
        target.spec(): llm.preview_chat_destination(target.spec()).revision
        for target, _ in llm.preview_guarded_pool("proof", guarded_output_tokens=priced_guard.output_limit, stream=True)
    }
    pin = await llm.get_session_input_pin("pool-preparation-input")
    key = "f" * 32
    stream = await llm.chat(
        "Keep the full assignment. " + "word " * 300, system_message="Retain the role instructions.",
        pool="proof", stream=True, spend_guard=priced_guard, require_guarded_context=True,
        session_id=pin.session_id, completion_key=key, session_input_pin=pin, expected_destinations=destinations,
        context_recovery=ContextRecovery(max_input_tokens=4096),
        guarded_pool_input_recovery=GuardedPoolInputRecovery(record, previous, include_preparation=boundary != "disabled"),
    )
    if boundary in ("live", "restored"):
        assert [part async for part in stream] == ["Saved stream."]
        saved = await llm.get_saved_chat_completion(pin, key)
        assert saved.usage.configured_instance == "deepseek"
        assert [request["model"] for request in sent] == ["deepseek-fixture"]
        assert priced_guard.admit.await_count == 1
        assert len(retained) == int(boundary == "live")
        assert ("kimi-fixture" in measured) is (boundary == "live")
    else:
        expected = {
            "disabled": RequiredContextOverflow, "recorder-error": SpendError,
            "after-send": SpendUnconfirmed, "exhausted": PreparationInputRejected,
        }[boundary]
        with pytest.raises(expected) as stop:
            async for _ in stream:
                pass
        if boundary == "exhausted":
            assert stop.value.receipt == previous[0] and not measured
        if boundary == "after-send":
            assert retained and retained[0].instance == "deepseek"
            assert isinstance(stop.value.__cause__, PreparationInputRejected)
            assert priced_guard.finish.await_args.kwargs == {"model": None, "usage": None}
        assert len(sent) == priced_guard.admit.await_count == int(boundary == "after-send")


@pytest.mark.parametrize("pooled", [False, True], ids=["direct", "pool"])
async def test_preparation_retry_rechecks_original_mandatory_allowance(native, priced_guard, monkeypatch, pooled):
    from llmcore.context.budgeting import ContextWindowEvidence
    from llmcore.context.recovery import ContextRecoveryDispatch, GuardedPoolInputRecovery, PreparationInputRejected

    llm, sent, _ = native
    window = 1024

    async def context_window(_self, _provider, _model, *, observe):
        observe(ContextWindowEvidence(window, "provider_catalog", "advertised"))
        return window

    monkeypatch.setattr(MemoryManager, "_get_precise_context_length", context_window)
    pin = await llm.get_session_input_pin("retained-preparation-retry")
    key = "a" * 32
    target = "kimi:kimi-fixture#kimi"
    specs = [target]
    retain = AsyncMock()
    if pooled:
        specs = [offer.spec() for offer, _ in llm.preview_guarded_pool(
            "proof", guarded_output_tokens=priced_guard.output_limit, stream=True,
        )]
    options = {
        **({"pool": "proof"} if pooled else {"target": target}),
        "stream": True, "spend_guard": priced_guard, "require_guarded_context": True,
        "session_id": pin.session_id, "session_input_pin": pin, "completion_key": key,
        "expected_destinations": {spec: llm.preview_chat_destination(spec).revision for spec in specs},
    }
    initial = {"guarded_pool_input_recovery": GuardedPoolInputRecovery(retain, include_preparation=True)} if pooled else {}

    async def send(message, policy, **kwargs):
        stream = await llm.chat(message, system_message="Keep the instructions.", context_recovery=policy, **options, **kwargs)
        return [part async for part in stream]

    large_input = "Keep the assignment. " + "word " * 1100
    with pytest.raises(PreparationInputRejected) as refused:
        await send(large_input, ContextRecovery(enforce_input_window=True), **initial)
    proof = refused.value.receipt
    assert refused.value.request_not_sent and not sent
    assert proof.input_tokens > proof.input_limit > 0
    assert "input_bytes" not in proof.record()
    if pooled:
        assert retain.await_count == 2 and retain.await_args.args == (proof,)

    # A larger advertised window cannot turn the original mandatory payload into a valid retry.
    window = 12_000
    policy = ContextRecovery(retry_after=proof, enforce_input_window=True)
    unmeasured = ContextRecoveryDispatch(policy, proof.provider, proof.instance, proof.model, window, proof.reserved_tokens)
    with pytest.raises(ContextRetryRefused, match="lacks a measurement"):
        unmeasured.check({"messages": []})
    with pytest.raises(ContextRetryRefused, match="original preparation allowance"):
        await send(large_input, policy)
    with pytest.raises(ContextRequestRejected) as native_refusal:
        await send("Use the retained evidence.", replace(policy, max_input_tokens=10))
    assert native_refusal.value.request_not_sent and native_refusal.value.receipt.input_limit == 10
    assert not sent and await llm.get_saved_chat_completion(pin, key) is None
    priced_guard.admit.assert_not_awaited()

    window = 1024
    assert await send("Use the retained evidence.", policy) == ["Saved stream."]
    assert [wire["model"] for wire in sent] == [proof.model]
    saved = await llm.get_saved_chat_completion(pin, key)
    assert saved.usage.configured_instance == proof.instance
    priced_guard.admit.assert_awaited_once()


async def test_saved_guarded_completion_preserves_its_destination_revision(native, priced_guard):
    llm, sent, _ = native
    route = "deepseek:deepseek-fixture#deepseek"
    revision = llm.preview_chat_destination(route).revision
    pin = await llm.get_session_input_pin("saved-destination")
    key = "d" * 32
    _, usage = await llm.chat_with_usage(
        "Review the candidate.", target=route, stream=True, spend_guard=priced_guard,
        session_id=pin.session_id, session_input_pin=pin, completion_key=key, expected_destinations={route: revision},
    )
    saved = await llm.get_saved_chat_completion(pin, key)
    assert saved.usage == usage and usage.destination_revision == revision
    assert len(sent) == 1


async def test_buffered_retry_preview_excludes_responses_on_a_custom_openai_endpoint(native):
    from llmcore.providers.openai_provider import OpenAIProvider

    llm, sent, _ = native
    adapter = llm._provider_manager._providers["openai-custom"] = OpenAIProvider({
        "api_key": "fixture-key", "base_url": "https://offline.invalid/v1", "transport": "httpx",
        "default_model": "gpt-6-luna", "responses_api": "auto",
    })
    assert llm.preview_buffered_retry_destination(target="openai:gpt-6-luna#openai-custom") is None
    chat = llm.preview_buffered_retry_destination(target="openai:gpt-4o#openai-custom")
    assert chat is not None and chat.revision == adapter.buffered_chat_destination_revision()
    assert not sent


@pytest.mark.parametrize("change", ["none", "before_prepare", "after_prepare", "in_adapter", "missing_pin"])
async def test_direct_buffered_recording_requires_its_original_destination(native, monkeypatch, change):
    from llmcore.providers.vllm_provider import VLLMProvider

    llm, sent, _ = native
    adapter = llm._provider_manager._providers["vllm"] = VLLMProvider({
        "base_url": "https://offline.invalid/v1", "transport": "httpx", "default_model": "vllm-fixture",
    })
    route = "vllm:vllm-fixture#vllm"
    destination = llm.preview_buffered_retry_destination(target=route)
    assert destination.revision == adapter.buffered_chat_destination_revision()
    assert llm.preview_buffered_retry_destination(target="kimi:kimi-fixture#kimi") is None
    pin = await llm.get_session_input_pin("buffered-destination")
    options = {"target": route, "session_id": pin.session_id, "session_input_pin": pin,
               "completion_key": "7" * 32, "expected_destinations": {route: destination.revision}}

    def change_endpoint():
        adapter._get_http().base_url = "https://offline.invalid/other"

    if change == "before_prepare":
        change_endpoint()
    elif change == "after_prepare":
        prepare = llm._prepare_chat_dispatch

        async def prepare_then_change(*args, **kwargs):
            prepared = await prepare(*args, **kwargs)
            change_endpoint()
            return prepared

        monkeypatch.setattr(llm, "_prepare_chat_dispatch", prepare_then_change)
    elif change == "in_adapter":
        dispatch = adapter._chat_via_httpx

        async def change_then_send(*args, **kwargs):
            change_endpoint()
            return await dispatch(*args, **kwargs)

        monkeypatch.setattr(adapter, "_chat_via_httpx", change_then_send)
    elif change == "missing_pin":
        options.pop("session_input_pin")

    if change != "none":
        with pytest.raises(SpendError if change == "missing_pin" else DestinationChanged):
            await llm.chat_with_usage("Inspect the candidate.", **options)
        assert not sent
        assert await llm.get_saved_chat_completion(pin, options["completion_key"]) is None
    else:
        _, usage = await llm.chat_with_usage("Inspect the candidate.", **options)
        saved = await llm.get_saved_chat_completion(pin, options["completion_key"])
        assert saved.usage == usage and usage.destination_revision == destination.revision
        assert len(sent) == 1


async def test_guarded_input_limit_refuses_before_transport_and_spend(native, priced_guard):
    from llmcore.context.recovery import LocalInputLimitRejection

    llm, sent, _ = native
    target = "deepseek:deepseek-fixture#deepseek"
    pin = await llm.get_session_input_pin("local-input-limit")
    args = {
        "target": target,
        "stream": True,
        "spend_guard": priced_guard,
        "session_id": pin.session_id,
        "session_input_pin": pin,
        "completion_key": "6" * 32,
        "expected_destinations": {target: llm.preview_chat_destination(target).revision},
    }
    with pytest.raises(ContextRequestRejected) as refused:
        await llm.chat_with_usage(
            "Long evidence. " * 40, context_recovery=ContextRecovery(max_input_tokens=100), **args,
        )
    proof = refused.value.receipt
    assert isinstance(proof, LocalInputLimitRejection) and refused.value.request_not_sent
    assert refused.value.status_code is None and proof.input_tokens > proof.input_limit == 100
    assert not sent and await llm.get_saved_chat_completion(pin, args["completion_key"]) is None
    priced_guard.admit.assert_not_awaited()

    retry = ContextRecovery(retry_after=proof, max_input_tokens=100)
    with pytest.raises(ContextRequestRejected) as still_too_large:
        await llm.chat_with_usage("Shorter evidence. " * 30, context_recovery=retry, **args)
    assert still_too_large.value.request_not_sent and still_too_large.value.receipt.input_bytes < proof.input_bytes
    assert not sent
    priced_guard.admit.assert_not_awaited()
    with pytest.raises(ContextRetryRefused, match="input limit changed"):
        await llm.chat_with_usage(
            "Complete.", context_recovery=ContextRecovery(retry_after=proof, max_input_tokens=110), **args,
        )
    priced_guard.admit.assert_not_awaited()
    await llm.chat_with_usage("Complete.", context_recovery=retry, **args)
    assert len(sent) == priced_guard.admit.await_count == 1


@pytest.mark.parametrize("provider", ["deepseek", "kimi"])
async def test_scheduled_sdk_stream_enforces_and_preserves_native_context(native, provider):
    from llmcore.context.recovery import LocalInputLimitRejection

    llm, sent, failures = native
    model = f"{provider}-fixture"
    target = llm.preview_chat_target(f"{provider}:{model}").spec()
    destination = llm.preview_chat_destination(target).revision
    pin = await llm.get_session_input_pin("scheduled-context")
    completion = "7" * 32
    active = []

    class Schedule:
        @asynccontextmanager
        async def slot(self, instance, model_name):
            assert (instance, model_name) == (provider, model)
            active.append(True)
            try:
                yield
            finally:
                active.pop()

    async def consume(message, policy):
        parts = await llm.chat(
            message, target=target, stream=True, session_id=pin.session_id,
            session_input_pin=pin, completion_key=completion, request_schedule=Schedule(),
            expected_destinations={target: destination}, context_recovery=policy,
        )
        return "".join([part async for part in parts])

    assert llm.can_record_context_stream(target=target)
    policy = ContextRecovery(max_input_tokens=80)
    with pytest.raises(ContextRequestRejected) as local:
        await consume("Keep the full input. " * 40, policy)
    assert isinstance(local.value.receipt, LocalInputLimitRejection)
    assert local.value.request_not_sent and local.value.receipt.input_limit == 80
    assert not sent and not active and await llm.get_session_input_pin(pin.session_id) == pin
    assert await llm.get_saved_chat_completion(pin, completion) is None

    failures.append((400, "context_length_exceeded"))
    with pytest.raises(ContextRequestRejected) as remote:
        await consume("Review this source.", policy)
    assert remote.value.status_code == 400 and not remote.value.request_not_sent
    assert not active and await llm.get_saved_chat_completion(pin, completion) is None

    answer = await consume("Review.", policy)
    assert answer == "Saved stream." and not active
    assert [body["stream"] for body in sent] == [True, True]
    saved = await llm.get_saved_chat_completion(pin, completion)
    assert saved.assistant.content == answer and saved.stream_finish_reason == "stop"


@pytest.mark.parametrize("provider", ["deepseek", "kimi"])
async def test_guarded_buffered_adapter_checks_native_input_before_spend(native, priced_guard, provider):
    from llmcore.context.recovery import ContextRecoveryDispatch, LocalInputLimitRejection
    from llmcore.routing.reservations import GuardedAttempt

    llm, sent, failures = native
    model = f"{provider}-fixture"
    adapter = llm.get_provider(provider)
    destination = llm.preview_chat_destination(f"{provider}:{model}").revision
    quote = llm._quote_chat_request(adapter, model, priced_guard.output_limit)
    attempt = GuardedAttempt(priced_guard, quote, expected_destination_revision=destination)
    policy = ContextRecovery(max_input_tokens=80)
    context_guard = ContextRecoveryDispatch(policy, provider, provider, model, 8192, quote.output_limit)

    with pytest.raises(ContextRequestRejected) as refusal:
        await adapter.chat_completion(
            [Message(role="user", content="Keep the full input. " * 40)], model=model,
            guarded_attempt=attempt, context_recovery=context_guard,
        )
    proof = refusal.value.receipt
    assert isinstance(proof, LocalInputLimitRejection) and proof.input_tokens > proof.input_limit == 80
    assert refusal.value.request_not_sent and not sent
    priced_guard.admit.assert_not_awaited()
    priced_guard.finish.assert_not_awaited()

    retry = replace(context_guard, policy=replace(policy, retry_after=proof))
    await adapter.chat_completion([Message(role="user", content="Review this.")], model=model,
                                  guarded_attempt=attempt, context_recovery=retry)
    [payload] = sent
    assert payload["stream"] is False
    priced_guard.admit.assert_awaited_once()

    failures.append((400, "context_length_exceeded"))
    with pytest.raises(ContextRequestRejected) as rejected:
        await adapter.chat_completion([Message(role="user", content="Review another.")], model=model,
                                      guarded_attempt=attempt, context_recovery=context_guard)
    assert not rejected.value.request_not_sent and rejected.value.status_code == 400
    assert len(sent) == priced_guard.admit.await_count == 2
    priced_guard.finish.assert_awaited_with(priced_guard.admit.await_args.args[0], usage=None, model=None)


@pytest.mark.parametrize("provider", ["deepseek", "kimi"])
async def test_responses_route_enforces_the_native_input_policy(native, monkeypatch, provider):
    llm, sent, _ = native
    target = f"{provider}:{provider}-fixture"
    monkeypatch.setattr(llm.get_provider(provider), "responses_api", "always")
    with pytest.raises(ContextRequestRejected) as failed:
        await llm.chat("The configured ceiling must still hold.", target=target,
                       context_recovery=ContextRecovery(max_input_tokens=1))
    assert failed.value.request_not_sent and failed.value.receipt.api == "responses"
    assert failed.value.receipt.input_limit == 1
    assert not sent
    assert await llm.chat("Ordinary Responses request.", target=target) == "Saved Responses reply."
    assert len(sent) == 1


@pytest.mark.parametrize("provider", ["deepseek", "kimi"])
@pytest.mark.parametrize("stream", [False, True])
async def test_guarded_native_input_reserves_the_bounded_output(native, priced_guard, provider, stream):
    from llmcore.context.recovery import ContextRecoveryDispatch, LocalInputLimitRejection
    from llmcore.routing.reservations import GuardedAttempt

    llm, sent, _ = native
    adapter = llm.get_provider(provider)
    model = f"{provider}-fixture"
    priced_guard.output_limit = 256
    quote = llm._quote_chat_request(adapter, model, priced_guard.output_limit)
    attempt = GuardedAttempt(priced_guard, quote)
    guard = ContextRecoveryDispatch(ContextRecovery(max_input_tokens=512), provider, provider, model, 512, 64,
                                    reserved_response_tokens=40)
    messages = [Message(role="user", content="abcdefgh" * 145)]

    async def send(options):
        reply = await adapter.chat_completion(messages, model=model, guarded_attempt=attempt, stream=stream,
                                              context_recovery=guard, **options)
        if stream:
            async for _ in reply:
                pass

    with pytest.raises(ContextRequestRejected) as stop:
        await send({})
    proof = stop.value.receipt
    assert isinstance(proof, LocalInputLimitRejection) and stop.value.request_not_sent
    assert proof.reserved_tokens == 256 + 24
    assert proof.input_limit == 232 < proof.input_tokens < 360
    assert not sent and priced_guard.admit.await_count == 0

    await send({"max_tokens": 128})
    assert len(sent) == priced_guard.admit.await_count == 1
    output_key = "max_completion_tokens" if provider == "kimi" else "max_tokens"
    assert sent[0][output_key] == 128


def test_legacy_local_retry_can_honor_a_stricter_guarded_output_reserve():
    from llmcore.context.recovery import ContextRecoveryDispatch, LocalInputLimitRejection

    prior = LocalInputLimitRejection("deepseek", "deepseek", "fixture", 470, 1880, 512, 64, 448)
    body = {"messages": [{"role": "user", "content": "Summarize the retained evidence."}], "max_tokens": 256}
    for cap in (512, 447):
        dispatch = ContextRecoveryDispatch(ContextRecovery(retry_after=prior, max_input_tokens=cap),
                                           "deepseek", "deepseek", "fixture", 512, 64, reserved_response_tokens=40)
        if cap == 512:
            proof = dispatch.check(body, guarded_output_tokens=body["max_tokens"])
            assert proof.reserved_tokens == 280
        else:
            with pytest.raises(ContextRetryRefused, match="limit changed"):
                dispatch.check(body, guarded_output_tokens=body["max_tokens"])
