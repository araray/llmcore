"""Verify definitive rejection evidence at the native SDK boundary."""

import importlib.util
import json
import socket
from unittest.mock import AsyncMock

import pytest

from llmcore import LLMCore
from llmcore.context import (
    ContextRecovery,
    ContextRequestRejected,
    ContextRetryRefused,
    HistoryHandoff,
    history_handoff_digest,
)
from llmcore.exceptions import LLMCoreError, SessionInputChanged
from llmcore.memory.manager import MemoryManager
from llmcore.models import ChatSession, Message, Tool
from llmcore.sessions import SessionInputPin


@pytest.fixture
async def native(tmp_path, monkeypatch, request):
    pytest.importorskip("openai")
    httpx = pytest.importorskip("httpx")
    from llmcore.providers.deepseek_provider import DeepSeekProvider
    from llmcore.providers.kimi_provider import KimiProvider
    from llmcore.providers.manager import ProviderManager

    requests = []
    failures = []
    responses = {httpx.Request: httpx.Response}

    async def transport(_client, request):
        assert request.url.path == "/v1/chat/completions"
        payload = json.loads(await request.aread())
        requests.append(payload)
        response = responses[type(request)]
        if failures:
            status, code = failures.pop(0)
            if status == 307:
                return response(307, headers={"Location": "/v1/chat/completions"})
            return response(
                status, json={"error": {"code": code, "message": "maximum context length"}}
            )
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
                        "finish_reason": "stop",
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
        manager._default_provider_name = "kimi"

    monkeypatch.setattr(socket, "getaddrinfo", no_network)
    monkeypatch.setattr(httpx.AsyncHTTPTransport, "handle_async_request", transport)
    if importlib.util.find_spec("httpx2") is not None:
        import httpx2

        responses[httpx2.Request] = httpx2.Response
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
async def test_saved_completion_binds_the_attempt_and_complete_session_head(native):
    llm, sent, _ = native
    pin = await llm.get_session_input_pin("saved")
    key = "1" * 32
    assert await llm.get_saved_chat_completion(pin, key) is None
    with pytest.raises(ValueError, match="pinned, persistent"):
        await llm.chat("Invalid call", session_id="saved", completion_key=key)
    assert not sent
    text, usage = await llm.chat_with_usage(
        "Original user.", session_id="saved", target="kimi:kimi-fixture", session_input_pin=pin, completion_key=key,
    )
    recovered = await llm.get_saved_chat_completion(pin, key)
    assert recovered.assistant.content == text
    assert recovered.output_pin == await llm.get_session_input_pin("saved")
    assert recovered.usage == usage
    with pytest.raises(SessionInputChanged):
        await llm.get_saved_chat_completion(pin, "2" * 32)

    session = await llm.get_session("saved")
    session.messages[0].content = "Modified input"
    await llm._session_manager.save_session(session)
    with pytest.raises(SessionInputChanged):
        await llm.get_saved_chat_completion(pin, key)
    assert len(sent) == 1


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
async def test_only_a_canonical_400_can_supply_a_retry_receipt(native, status, code):
    llm, sent, failures = native
    failures.append((status, code))
    with pytest.raises(LLMCoreError) as failed:
        await llm.chat("Original.", target="kimi:kimi-fixture", context_recovery=ContextRecovery())
    assert not isinstance(failed.value, ContextRequestRejected)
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
