# tests/api/test_chat_with_usage.py
"""Tests for the :meth:`LLMCore.chat_with_usage` usage-returning surface.

This suite validates the Part 3 §3.2.2 "Option A" usage surface that lets a
caller meter token consumption per call without enabling session
persistence. It covers:

* :class:`llmcore.ChatUsage` value semantics (naming aliases, availability,
  construction from introspection details, immutability).
* The signature/protocol contract a metering caller (e.g. Convergence's
  ``LLMBackendWithUsage``) relies on.
* End-to-end behaviour against a fully **offline** fake provider: token
  counts populated, provider/model recorded, ephemeral-session cleanup,
  caller-supplied-session passthrough, and streaming rejection.

No real network calls are made: a :class:`FakeProvider` is injected into the
provider manager and vector storage is disabled.

Phase: v0.9 — llmcore usage surface (Convergence Spec Part 3 §3.2, gate #10).
"""

from __future__ import annotations

import asyncio
import dataclasses
from typing import Any
from unittest.mock import AsyncMock

import pytest

from llmcore import ChatUsage, LLMCore
from llmcore.models import ContextPreparationDetails, Message, Tool
from llmcore.providers.base import BaseProvider

# ---------------------------------------------------------------------------
# Offline fake provider
# ---------------------------------------------------------------------------

_FAKE_REPLY = "Hello from the fake provider."


class FakeProvider(BaseProvider):
    """A minimal, fully-offline :class:`BaseProvider`.

    Token counting is deterministic (whitespace word count) so assertions on
    prompt/completion token values are stable, and ``chat_completion`` returns
    a canned dict — no network is ever touched.
    """

    def __init__(self, config: dict[str, Any] | None = None, log_raw_payloads: bool = False):
        super().__init__(config or {}, log_raw_payloads)
        self.default_model = "fake-model-1"
        self.chat_completion_calls = 0

    def get_name(self) -> str:
        return "fake"

    async def get_models_details(self) -> list[Any]:
        return []

    def get_supported_parameters(self, model: str | None = None) -> dict[str, Any]:
        # No provider-specific kwargs accepted (keeps chat()'s validation simple).
        return {}

    def get_max_context_length(self, model: str | None = None) -> int:
        return 8192

    async def chat_completion(
        self,
        context: Any,
        model: str | None = None,
        stream: bool = False,
        tools: Any = None,
        tool_choice: str | None = None,
        **kwargs: Any,
    ) -> dict[str, Any]:
        self.chat_completion_calls += 1
        return {"content": _FAKE_REPLY}

    async def count_tokens(self, text: str, model: str | None = None) -> int:
        return max(1, len((text or "").split()))

    async def count_message_tokens(
        self, messages: list[Message], model: str | None = None
    ) -> int:
        total = 0
        for m in messages:
            total += len((getattr(m, "content", "") or "").split())
        return max(1, total)

    def extract_response_content(self, response: dict[str, Any]) -> str:
        return response["content"]

    def extract_delta_content(self, chunk: dict[str, Any]) -> str:
        return chunk.get("content", "")


@pytest.fixture
async def fake_llm(tmp_path, monkeypatch):
    """An :class:`LLMCore` wired to an injected :class:`FakeProvider`.

    Vector storage is disabled and session storage points at a temp dir, so
    construction and ``chat()`` run entirely offline.
    """
    from llmcore.providers.manager import PROVIDER_MAP

    monkeypatch.setitem(PROVIDER_MAP, "fake", FakeProvider)
    llm = await LLMCore.create(
        config_overrides={
            "llmcore": {
                "default_provider": "fake",
                "provider_warm_up_enabled": False,
                "embedding_warm_up_enabled": False,
            },
            "providers": {"fake": {"type": "fake"}},
            "storage": {
                "vector": {"type": ""},
                "session": {"type": "json", "path": str(tmp_path / "sessions")},
            },
        },
        load_dotenv_file=False,
    )
    try:
        yield llm, llm.get_provider("fake")
    finally:
        await llm.close()


# ---------------------------------------------------------------------------
# ChatUsage value object
# ---------------------------------------------------------------------------


class TestChatUsageValue:
    def test_in_out_aliases(self):
        u = ChatUsage(prompt_tokens=1200, completion_tokens=400, total_tokens=1600)
        assert u.tokens_in == 1200
        assert u.tokens_out == 400
        assert u.is_available is True

    def test_empty_is_unavailable(self):
        u = ChatUsage()
        assert u.tokens_in is None
        assert u.tokens_out is None
        assert u.total_tokens is None
        assert u.provider is None
        assert u.model is None
        assert u.is_available is False

    def test_zero_completion_is_still_available(self):
        # 0 is a real count (empty response), not "unavailable".
        u = ChatUsage(prompt_tokens=10, completion_tokens=0)
        assert u.is_available is True
        assert u.tokens_out == 0

    def test_from_context_details_maps_fields(self):
        d = ContextPreparationDetails(final_token_count=11)
        d.provider = "openai"
        d.model = "gpt-4o"
        d.prompt_tokens = 11
        d.completion_tokens = 7
        d.total_tokens = 18
        u = ChatUsage.from_context_details(d)
        assert (u.tokens_in, u.tokens_out, u.total_tokens) == (11, 7, 18)
        assert u.provider == "openai"
        assert u.model == "gpt-4o"

    def test_from_none_is_empty(self):
        assert ChatUsage.from_context_details(None) == ChatUsage()

    def test_frozen(self):
        u = ChatUsage(prompt_tokens=1)
        with pytest.raises(dataclasses.FrozenInstanceError):
            u.prompt_tokens = 2  # type: ignore[misc]


# ---------------------------------------------------------------------------
# Signature / protocol contract (the cross-repo metering contract, gate #10)
# ---------------------------------------------------------------------------


class TestUsageSurfaceContract:
    def test_chat_with_usage_is_async_coroutine(self):
        import inspect

        assert inspect.iscoroutinefunction(LLMCore.chat_with_usage)

    def test_signature_covers_bridge_kwargs(self):
        import inspect

        params = set(inspect.signature(LLMCore.chat_with_usage).parameters)
        # The exact keyword set Convergence's bridge passes (Part 3 §3.2.3).
        required = {
            "message",
            "system_message",
            "provider_name",
            "model_name",
            "enable_rag",
            "save_session",
            "target",
            "pool",
            "lane",
            "profile",
            "complexity",
            "effort",
            "routing",
        }
        assert required <= params, required - params

    def test_chat_str_contract_unchanged(self):
        # chat() still advertises a non-tuple return; we did not break callers.
        import inspect

        ret = inspect.signature(LLMCore.chat).return_annotation
        assert "tuple" not in str(ret)


# ---------------------------------------------------------------------------
# End-to-end behaviour (offline)
# ---------------------------------------------------------------------------


class TestChatWithUsageBehaviour:
    async def test_returns_text_and_usage(self, fake_llm):
        llm, fake = fake_llm
        text, usage = await llm.chat_with_usage(
            message="Count these words please",
            provider_name="fake",
            save_session=False,
        )
        assert text == _FAKE_REPLY
        assert isinstance(usage, ChatUsage)
        assert usage.is_available
        assert usage.tokens_in is not None and usage.tokens_in > 0
        # Completion is the canned reply: 5 whitespace tokens.
        assert usage.tokens_out == len(_FAKE_REPLY.split())
        assert usage.total_tokens == usage.tokens_in + usage.tokens_out
        assert usage.provider == "fake"
        assert usage.model == "fake-model-1"
        assert fake.chat_completion_calls == 1

    async def test_default_provider_used_when_none(self, fake_llm):
        llm, _ = fake_llm  # the fake is the configured default provider
        text, usage = await llm.chat_with_usage(message="hi", save_session=False)
        assert text == _FAKE_REPLY
        assert usage.provider == "fake"

    async def test_exact_pinned_instance_keeps_model_and_effort_in_metered_chat(self, fake_llm, monkeypatch):
        llm, default = fake_llm
        review = FakeProvider()
        llm._provider_manager._providers["review"] = review
        monkeypatch.setattr(review, "get_supported_parameters", lambda model=None: {"effort": ["high"]})
        request = AsyncMock(wraps=review.chat_completion)
        monkeypatch.setattr(review, "chat_completion", request)

        text, usage = await llm.chat_with_usage(
            "Review the example.",
            target="fake:review-model#review",
            effort="high",
            save_session=False,
        )

        assert text == _FAKE_REPLY and usage.is_available
        assert usage.model == "review-model"
        assert default.chat_completion_calls == 0
        request.assert_awaited_once()
        assert request.await_args.kwargs["model"] == "review-model"
        assert request.await_args.kwargs["effort"] == "high"

    async def test_ephemeral_session_leaves_no_residue(self, fake_llm):
        llm, _ = fake_llm
        before_info = dict(llm._transient_last_interaction_info_cache)
        before_raw = dict(llm._transient_last_raw_response_cache)
        before_sess = dict(llm._transient_sessions_cache)
        await llm.chat_with_usage(message="hello world", save_session=False)
        # No new ephemeral keys remain in any transient cache.
        assert llm._transient_last_interaction_info_cache == before_info
        assert llm._transient_last_raw_response_cache == before_raw
        assert llm._transient_sessions_cache == before_sess

    async def test_caller_session_id_is_preserved(self, fake_llm):
        llm, _ = fake_llm
        sid = "real-session-xyz"
        _, usage = await llm.chat_with_usage(
            message="remember me", session_id=sid, save_session=False
        )
        assert usage.is_available
        # Caller-owned session id is NOT cleaned up: introspection still works.
        details = llm.get_last_interaction_context_info(sid)
        assert details is not None
        assert details.prompt_tokens == usage.tokens_in

    async def test_tool_schema_tokens_are_counted_in_prompt_usage(self, fake_llm):
        llm, _ = fake_llm
        sid = "tool-schema-session"
        tool = Tool(
            name="lookup_document",
            description="Lookup a document by identifier.",
            parameters={
                "type": "object",
                "properties": {"document_id": {"type": "string"}},
                "required": ["document_id"],
            },
        )

        _, usage = await llm.chat_with_usage(
            message="use the lookup tool if needed",
            session_id=sid,
            save_session=False,
            tools=[tool],
        )

        details = llm.get_last_interaction_context_info(sid)
        assert details is not None
        assert details.tool_schema_tokens > 0
        assert details.prompt_tokens == details.final_token_count + details.tool_schema_tokens
        assert usage.tokens_in == details.prompt_tokens
        assert details.available_context_tokens == (
            details.max_context_length
            - details.reserved_response_tokens
            - details.tool_schema_tokens
        )

    async def test_stream_kwarg_is_rejected(self, fake_llm):
        llm, _ = fake_llm
        with pytest.raises(ValueError):
            await llm.chat_with_usage(message="x", stream=True)  # type: ignore[call-arg]

    async def test_unsupported_provider_kwarg_rejected(self, fake_llm):
        # Same validation as chat(): unknown provider kwargs raise ValueError.
        llm, _ = fake_llm
        with pytest.raises(ValueError):
            await llm.chat_with_usage(
                message="x", provider_name="fake", temperature=0.5
            )

    async def test_usage_duck_types_for_convergence_bridge(self, fake_llm):
        # Convergence's bridge reads .tokens_in / .tokens_out off the object;
        # assert that drop-in path holds end-to-end.
        llm, _ = fake_llm
        _, usage = await llm.chat_with_usage(message="abc def", save_session=False)
        assert hasattr(usage, "tokens_in") and hasattr(usage, "tokens_out")
        assert isinstance(usage.tokens_in, int) and isinstance(usage.tokens_out, int)


async def test_configured_target_preview_and_dispatch(fake_llm, monkeypatch):
    from llmcore.exceptions import ConfigError
    from llmcore.routing.reservations import SpendError

    llm, fake = fake_llm
    with pytest.raises(ConfigError, match="not configured"):
        llm.preview_chat_target("missing:model")
    with pytest.raises(SpendError, match="lacks guarded transport"):
        llm.preview_chat_target("fake:model", guarded_output_tokens=8)
    target = llm.preview_chat_target("fake:org/model:latest")
    assert target.spec() == "fake:org/model:latest#fake"
    assert fake.chat_completion_calls == 0
    _, usage = await llm.chat_with_usage("one", target=target.spec(), save_session=False)
    assert (usage.provider, usage.model, usage.reported_model) == ("fake", "org/model:latest", None)

    async def reply(*args, **kwargs):
        return {"content": _FAKE_REPLY, "model": "org/model-2026-01"}

    monkeypatch.setattr(fake, "chat_completion", reply)
    _, usage = await llm.chat_with_usage("two", target=target.spec(), save_session=False)
    assert (usage.model, usage.reported_model) == ("org/model:latest", "org/model-2026-01")

async def test_concurrent_calls_keep_their_own_usage_receipts(fake_llm, monkeypatch):
    llm, fake = fake_llm
    entered, release = asyncio.Event(), asyncio.Event()

    async def reply(*args, model=None, **kwargs):
        return {"content": _FAKE_REPLY, "model": f"{model}-revision", "usage": {
            "prompt_tokens": 101 if model == "first" else 202, "completion_tokens": 9,
        }}

    saved = {}

    async def save(session):
        answer = session.messages[-1]
        saved[answer.metadata["model"]] = answer.id
        if not entered.is_set():
            entered.set()
            await release.wait()

    monkeypatch.setattr(fake, "chat_completion", reply)
    monkeypatch.setattr(llm._session_manager, "save_session", save)
    def chat(model, result):
        request = Message(role="assistant", content="", tool_calls=[{
            "id": "reuse", "type": "function", "function": {"name": "read", "arguments": "{}"}
        }])
        return llm.chat_with_usage(
            model, session_id="same", model_name=model, extra_messages=[request, result],
            observe_tool_results=(first_result.id, second_result.id),
        )

    first_result = Message(role="tool", tool_call_id="reuse", content="one")
    second_result = Message(role="tool", tool_call_id="reuse", content="two")
    first = asyncio.create_task(chat("first", first_result))
    try:
        async with asyncio.timeout(5):
            await entered.wait()
            _, second = await chat("second", second_result)
    finally:
        release.set()
        _, original = await first
    assert (original.model, original.reported_model) == ("first", "first-revision")
    assert (second.model, second.reported_model) == ("second", "second-revision")
    assert original.provider_usage["prompt_tokens"] == 101
    assert second.provider_usage["prompt_tokens"] == 202
    assert original.assistant_message_id == saved["first"]
    assert second.assistant_message_id == saved["second"]
    assert original.assistant_message_id != second.assistant_message_id
    assert [r.message_id for r in original.tool_results] == [first_result.id]
    assert [r.message_id for r in second.tool_results] == [second_result.id]


async def test_usage_through_task_spawning_chat_wrapper(fake_llm, monkeypatch):
    llm, _ = fake_llm
    original = llm.chat

    async def wrapped(*args, **kwargs):
        return await asyncio.wait_for(original(*args, **kwargs), timeout=5)

    monkeypatch.setattr(llm, "chat", wrapped)
    _, usage = await llm.chat_with_usage("hello", target="fake:wrapped#fake", save_session=False)
    assert usage.model == "wrapped" and usage.tokens_in > 0


async def test_legacy_introspection_override_only_supplies_unpinned_usage(fake_llm, monkeypatch):
    llm, _ = fake_llm
    await llm.chat("old", session_id="custom", provider_name="fake", save_session=False)

    async def custom(*args, **kwargs):
        return "from an override"

    monkeypatch.setattr(llm, "chat", custom)
    _, ordinary = await llm.chat_with_usage("next", session_id="custom", save_session=False)
    _, pinned = await llm.chat_with_usage("next", session_id="custom", target="fake:another#fake", save_session=False)
    assert ordinary.model == "fake-model-1" and ordinary.reported_model is None
    assert pinned.model is None and pinned.reported_model is None
    assert ordinary.assistant_message_id is pinned.assistant_message_id is None


async def test_receipt_distinguishes_two_configured_instances_of_the_same_adapter(fake_llm):
    llm, first = fake_llm
    second = FakeProvider()
    llm._provider_manager._providers["second"] = second
    _, usage = await llm.chat_with_usage("inspect", target="fake:same#second", save_session=False)
    assert usage.assistant_message_id is None
    assert (usage.provider, usage.model, usage.configured_instance) == ("fake", "same", "second")
    assert first.chat_completion_calls == 0 and second.chat_completion_calls == 1


async def test_failover_between_instances_with_the_same_adapter_and_model(fake_llm, monkeypatch):
    from contextlib import asynccontextmanager
    from llmcore.exceptions import ProviderError
    from llmcore.routing.context_manifest import AttemptContextPolicy
    from llmcore.routing.pools import Pool

    llm, first = fake_llm
    second = FakeProvider()
    llm._provider_manager._providers["backup"] = second
    llm._routing_manager._pools["configured"] = Pool.from_config("configured", {
        "strategy": "priority", "targets": ["fake:same#fake", "fake:same#backup"]
    })
    attempts, contexts, observations = [], [], []
    prepare = llm._memory_manager.prepare_context

    result = Message(role="tool", tool_call_id="read", content="first attempt only")
    request = Message(role="assistant", content="", tool_calls=[{
        "id": "read", "type": "function", "function": {"name": "lookup", "arguments": "{}"}
    }])

    async def observe_context(**kwargs):
        contexts.append(kwargs["provider_name"])
        details = await prepare(**kwargs)
        assert any(m.id == result.id for m in details.prepared_messages)
        if kwargs["provider_name"] == "backup":
            details.prepared_messages = [
                m for m in details.prepared_messages if m.id not in (request.id, result.id)
            ]
            details.max_tokens_for_model = 4096
        return details

    async def busy(**kwargs):
        raise ProviderError("fake", "busy", status_code=429)

    class Schedule:
        @asynccontextmanager
        async def slot(self, provider, model):
            attempts.append((provider, model))
            yield

    monkeypatch.setattr(first, "chat_completion", busy)
    monkeypatch.setattr(llm._memory_manager, "prepare_context", observe_context)
    text, usage = await llm.chat_with_usage(
        "hello", pool="configured", request_schedule=Schedule(), save_session=False,
        extra_messages=[request, result], observe_tool_results=(result.id,), attempt_observer=observations.append,
        attempt_context=AttemptContextPolicy(b"f" * 32),
    )
    assert usage.tool_results == ()
    assert text == _FAKE_REPLY and usage.configured_instance == "backup"
    assert (usage.provider, usage.model) == ("fake", "same")
    assert contexts == ["fake", "backup"]
    assert attempts == [("fake", "same"), ("backup", "same")]
    assert len({event.request_id for event in observations}) == 1
    assert len({event.attempt_id for event in observations}) == 2
    assert [(e.ordinal, e.phase, e.configured_instance) for e in observations] == [
        (1, "resolved", "fake"), (1, "adapter_entered", "fake"), (1, "finished", "fake"),
        (2, "resolved", "backup"), (2, "adapter_entered", "backup"),
        (2, "schedule_releasing", "backup"), (2, "finished", "backup"),
    ]
    prepared = [event.messages for event in observations if event.phase == "adapter_entered"]
    assert prepared[0] - prepared[1] == 2
    before, after = [event.context_manifest for event in observations if event.phase == "adapter_entered"]
    [result_shape] = [row for row in before.messages if row.role == "tool"]
    assert before.messages[result_shape.paired_request - 1].role == "assistant"
    assert "tool" not in {row.role for row in after.messages}
    assert dict(before.estimated_budget)["max_tokens_for_model"] != dict(after.estimated_budget)["max_tokens_for_model"]
    assert "first attempt only" not in repr(before)
    failed, returned = [e for e in observations if e.phase == "finished"]
    assert failed.outcome == "failed" and failed.status_code == 429
    assert returned.outcome == "returned" and returned.requested_pool == "configured"
    assert returned.prompt_tokens is None and usage.tokens_in > 0


@pytest.mark.parametrize(("reasoning", "observed_count"), [(3, 3), (0, 0), (None, None), (8, None), (True, None)])
async def test_attempt_sinks_are_call_local_and_fail_without_changing_provider_input(
    fake_llm, monkeypatch, reasoning, observed_count,
):
    llm, fake = fake_llm
    replies = []
    ready = asyncio.Event()
    first, second = [], []

    async def send(*, context, model, tools, **kwargs):
        replies.append(([m.content for m in context], model, [t.name for t in tools]))
        if len(replies) == 2:
            ready.set()
        await ready.wait()
        return {"content": _FAKE_REPLY, "model": "revision-2",
                "usage": {"prompt_tokens": 90, "completion_tokens": 7,
                          "prompt_tokens_details": {"cached_tokens": 64},
                          "completion_tokens_details": {"reasoning_tokens": reasoning}},
                "secret_body": "full response contents"}

    def record_first(observation):
        if observation.phase == "resolved":
            raise RuntimeError("sink diagnostics are private")
        first.append(observation)
        return observation.phase == "finished"

    monkeypatch.setattr(fake, "chat_completion", send)
    inputs = dict(message="Never record the prompt",
                  tools=[Tool(name="lookup", description="secret tool", parameters={"type": "object"})],
                  target="fake:same#fake", save_session=False)
    original, observed = await asyncio.gather(
        llm.chat_with_usage(**inputs, attempt_observer=record_first),
        llm.chat_with_usage(**inputs, attempt_observer=second.append),
    )
    assert original == observed and replies[0] == replies[1]
    assert (await llm.chat_with_usage(**inputs)) == observed
    assert replies[1] == replies[2]
    assert first[0].request_id != second[0].request_id
    assert first[0].attempt_id != second[0].attempt_id
    assert first[-1].sequence == 3 and first[-1].dropped_before == 2
    assert second[-1].sequence == 3 and second[-1].dropped_before == 0
    assert second[-1].reported_model == "revision-2"
    assert (second[-1].prompt_tokens, second[-1].completion_tokens, second[-1].cached_prompt_tokens) == (90, 7, 64)
    assert first[-1].reasoning_tokens == second[-1].reasoning_tokens == observed_count
    assert second[0].reasoning_tokens is None
    assert "secret" not in repr(second) and "Never record" not in repr(first)
    with pytest.raises(dataclasses.FrozenInstanceError):
        first[-1].outcome = "failed"


@pytest.mark.parametrize("stream", [False, True])
async def test_packing_only_uses_prepared_input_without_fingerprints(fake_llm, monkeypatch, stream):
    from llmcore.routing import context_manifest

    llm, fake = fake_llm
    sent = []

    async def chunks():
        yield {"content": "reply"}

    async def send(**options):
        sent.append([(message.role, message.content) for message in options["context"]])
        return chunks() if stream else {"content": "reply"}

    async def ask(**options):
        reply = await llm.chat("private prompt", stream=stream, save_session=False, **options)
        if stream:
            return "".join([part async for part in reply])
        return reply

    monkeypatch.setattr(fake, "chat_completion", send)
    assert await ask() == "reply"
    full = []
    full_policy = context_manifest.AttemptContextPolicy(b"f" * 32)
    assert await ask(attempt_context=full_policy, attempt_observer=full.append) == "reply"
    [manifest] = [event.context_manifest for event in full if event.phase == "adapter_entered"]

    def fingerprints(*args):
        pytest.fail("packing-only observation attempted to construct fingerprints")

    monkeypatch.setattr(context_manifest, "_Fingerprints", fingerprints)
    summary = []
    lean = context_manifest.AttemptContextPolicy(b"l" * 32, capture_manifest=False, capture_preparation=True)
    assert await ask(attempt_context=lean, attempt_observer=summary.append) == "reply"
    [entered] = [event for event in summary if event.phase == "adapter_entered"]
    assert entered.context_manifest is None
    assert entered.context_packing.estimated_budget == manifest.estimated_budget
    assert entered.context_packing.truncation_observed == manifest.truncation_observed
    assert entered.context_packing.source_counts == manifest.preparation.source_counts == (("query", 1),)
    assert entered.context_packing.changes == manifest.preparation.changes
    assert "private prompt" not in repr(entered)
    assert sent[0] == sent[1] == sent[2]


@pytest.mark.parametrize("close_early", [False, True])
async def test_stream_attempt_only_finishes_when_consumed(fake_llm, monkeypatch, close_early):
    llm, fake = fake_llm
    observations = []

    async def chunks():
        yield {"content": "first"}
        yield {"usage": {"prompt_tokens": 12, "completion_tokens": 5}, "model": "actual"}

    async def send(**kwargs):
        return chunks()

    monkeypatch.setattr(fake, "chat_completion", send)
    stream = await llm.chat("warm up", stream=True, save_session=False, attempt_observer=observations.append)
    assert [event.phase for event in observations] == ["resolved", "adapter_entered", "stream_opened"]
    assert await anext(stream) == "first"
    assert observations[-1].phase == "stream_consumed"
    if close_early:
        await stream.aclose()
    else:
        assert [part async for part in stream] == []
    final = observations[-1]
    assert final.phase == "finished" and final.outcome == ("closed" if close_early else "returned")
    assert final.chunks == (1 if close_early else 2)
    assert final.completion_tokens == (None if close_early else 5)


@pytest.mark.parametrize("change", [None, "signature", "order", "duplicate", "content", "error"])
def test_anthropic_tool_result_proof_requires_one_exact_native_pair(change):
    from copy import deepcopy

    from llmcore.usage import NativeToolResultCapture

    call = {"type": "tool_use", "id": "toolu_one", "name": "read", "input": {"page": 1}}
    thinking = {"type": "thinking", "thinking": "Read.", "signature": "fixture-signature"}
    assistant = Message(role="assistant", content="", metadata={"anthropic_content": [thinking, call]}, tool_calls=[
        {"id": "toolu_one", "type": "function", "function": {"name": "read", "arguments": '{"page":1}'}},
    ])
    result = Message(role="tool", tool_call_id="toolu_one", content="Page one.")
    receipt = NativeToolResultCapture(ContextPreparationDetails(prepared_messages=[assistant, result]), frozenset({result.id}))
    reply = {"type": "tool_result", "tool_use_id": "toolu_one", "content": result.content}
    wire = deepcopy([
        {"role": "assistant", "content": [thinking, call]},
        {"role": "user", "content": [reply, {"type": "text", "text": "Continue."}]},
    ])
    if change == "signature":
        wire[0]["content"][0]["signature"] = "different"
    if change == "order":
        wire[-1]["content"].reverse()
    if change == "duplicate":
        wire[1:1] = deepcopy(wire)
    if change == "content":
        wire[-1]["content"][0]["content"] = "Changed page."
    if change == "error":
        wire[-1]["content"][0]["is_error"] = True
    receipt.observe_anthropic_messages(wire)
    if change is None:
        [proof] = receipt.results
        assert (proof.request_id, proof.message_id, proof.call_id) == (assistant.id, result.id, result.tool_call_id)
    else:
        assert receipt.results == ()


@pytest.mark.parametrize("change", [None, "reasoning", "arguments", "duplicate", "output", "order", "instructions"])
def test_responses_proof_requires_the_exact_stateless_projection(change):
    from copy import deepcopy

    from llmcore.providers.openai_responses import messages_to_input
    from llmcore.usage import NativeToolResultCapture

    assistant = Message(
        role="assistant", content="", tool_calls=[
            {"id": "call_1", "type": "function", "function": {"name": "read", "arguments": '{"page":1}'}},
        ], metadata={"reasoning_items": [{"type": "reasoning", "id": "rs_1", "encrypted_content": "fixture"}]},
    )
    result = Message(role="tool", content="Page one.", tool_call_id="call_1")
    prepared = [Message(role="system", content="Check evidence."), assistant, result]
    capture = NativeToolResultCapture(ContextPreparationDetails(prepared_messages=prepared), frozenset({result.id}))
    instructions, items = messages_to_input(prepared)
    wire = {"instructions": instructions, "input": deepcopy(items)}
    if change == "reasoning":
        wire["input"][0]["encrypted_content"] = "changed"
    if change == "arguments":
        wire["input"][1]["arguments"] = '{"page":2}'
    if change == "duplicate":
        wire["input"].append(wire["input"][-1])
    if change == "output":
        wire["input"][-1]["output"] = "Different."
    if change == "order":
        wire["input"].reverse()
    if change == "instructions":
        wire["instructions"] = "Changed."

    capture.observe_openai_responses(wire)
    if change is None:
        [proof] = capture.results
        assert (proof.request_id, proof.message_id, proof.call_id) == (assistant.id, result.id, result.tool_call_id)
    else:
        assert capture.results == ()


@pytest.mark.parametrize("extra", [
    {"store": True}, {"previous_response_id": "resp_old"}, {"conversation": "conv_old"},
    {"prompt": {"id": "pmpt_old"}}, {"background": True}, {"truncation": "auto"},
])
def test_scheduled_responses_refuses_server_state_even_without_observed_results(extra):
    import json
    from types import SimpleNamespace

    from llmcore.context.native_input import RESPONSES_API
    from llmcore.exceptions import StreamCompletionUnconfirmed
    from llmcore.routing.destination import native_chat_revision
    from llmcore.routing.http_observation import ScheduledChatRequest

    revision = native_chat_revision(SimpleNamespace(base_url="https://api.openai.com/v1/"), api=RESPONSES_API)
    scheduled = ScheduledChatRequest(revision)
    body = {"input": [{"role": "user", "content": "Read the file."}], "store": False, "stream": True, **extra}
    with pytest.raises(StreamCompletionUnconfirmed, match="stateless"):
        scheduled.check("https://api.openai.com/v1/responses", "responses", json.dumps(body).encode())


def test_scheduled_stored_response_explains_the_required_background_mode():
    import json
    from types import SimpleNamespace

    from llmcore.context.native_input import RESPONSES_API
    from llmcore.exceptions import StreamCompletionUnconfirmed
    from llmcore.routing.destination import native_chat_revision
    from llmcore.routing.http_observation import ScheduledChatRequest

    revision = native_chat_revision(SimpleNamespace(base_url="https://api.openai.com/v1/"), api=RESPONSES_API)
    scheduled = ScheduledChatRequest(revision, stored_openai_response=True)
    body = {"input": [{"role": "user", "content": "Review"}], "stream": True, "store": True}
    with pytest.raises(StreamCompletionUnconfirmed, match="stored background"):
        scheduled.check("https://api.openai.com/v1/responses", "responses", json.dumps(body).encode())


def test_openai_scheduled_destination_selects_the_exact_model_protocol():
    from types import SimpleNamespace

    from llmcore.context.native_input import RESPONSES_API
    from llmcore.providers.openai_provider import OpenAIProvider
    from llmcore.routing.destination import native_chat_request_revision

    provider = OpenAIProvider.__new__(OpenAIProvider)
    provider._client = SimpleNamespace(base_url="https://api.openai.com/v1/")
    provider._transport = "sdk"
    provider._responses_policy = "auto"
    revision = provider.chat_destination_for_model("gpt-6-luna")
    assert revision == native_chat_request_revision("https://api.openai.com/v1/responses", api=RESPONSES_API)
    assert revision != native_chat_request_revision("https://api.openai.com/v1/chat/completions")
    assert provider.chat_destination_for_model("gpt-4.1-mini") is None
    provider._transport = "httpx"
    assert provider.chat_destination_for_model("gpt-6-luna") is None
    provider._transport = "sdk"
    provider._client.base_url = "https://other.example/v1/"
    assert provider.chat_destination_for_model("gpt-6-luna") is None


def test_stream_activity_reports_cumulative_payload_counts_and_flushes_before_finish(monkeypatch):
    from llmcore.routing import observations
    from llmcore.routing.context_manifest import AttemptContextPolicy

    now = 100
    monkeypatch.setattr(observations.time, "monotonic_ns", lambda: now)
    published = []
    policy = AttemptContextPolicy(b"x" * 32, capture_manifest=False, stream_activity_observer=published.append)
    request = observations.ObservationRequest(published.append, None, policy)
    attempt = request.begin("fixture", "fixture", "model", streaming=True)
    with attempt.consume_stream():
        attempt.observe_chunk({"choices": [{"delta": {"reasoning_details": [{"text": "private thought"}]}}]})
        assert published[-1].reasoning_chunks == 1 and published[-1].latest_payload == "reasoning"
        for _ in range(25):
            attempt.observe_chunk({"choices": [{"delta": {"reasoning": "private continuation"}}]})
        assert published[-1].chunks == 1
        now += 1_000_000_000
        attempt.observe_chunk({"choices": [{"delta": {"reasoning": "more reasoning"}}]})
        assert published[-1].chunks == 27
        attempt.observe_chunk({"choices": [{"delta": {"content": "private text"}}]})
        assert published[-1].text_chunks == 1 and published[-1].latest_payload == "text"
        attempt.observe_chunk({"choices": [{"delta": {"tool_calls": [{"function": {"arguments": "private args"}}]}}]})
        assert published[-1].tool_call_chunks == 1 and published[-1].latest_payload == "tool_call"
        attempt.observe_chunk({"choices": [{"delta": {"replay_reasoning_content": "private repeat"}}],
                               "usage": {"completion_tokens": 37}})
    sample, finished = published[-2:]
    assert (sample.chunks, sample.reasoning_chunks, sample.text_chunks, sample.tool_call_chunks, sample.usage_chunks) == (
        30, 27, 1, 1, 1,
    )
    assert sample.latest_payload == "tool_call" and sample.attempt_id == finished.attempt_id
    assert finished.phase == "finished" and finished.chunks == sample.chunks
    assert "private" not in repr(published)

async def test_saved_answer_retains_its_configured_service(fake_llm, monkeypatch):
    llm, _ = fake_llm
    second = FakeProvider()
    llm._provider_manager._providers["private"] = second

    async def reply(**kwargs):
        return {"content": _FAKE_REPLY, "model": "build-17"}

    monkeypatch.setattr(second, "chat_completion", reply)
    _, receipt = await llm.chat_with_usage("remember", target="fake:review#private", session_id="saved-review")
    stored = await llm.get_session("saved-review")
    assert receipt.assistant_message_id == stored.messages[-1].id
    answer = stored.messages[-1].metadata
    assert {k: answer[k] for k in ("model", "provider", "configured_instance", "reported_model")} == {
        "model": "review", "provider": "fake", "configured_instance": "private", "reported_model": "build-17"
    }


@pytest.mark.parametrize("pinned", [False, True])
async def test_observes_only_requested_tool_messages_from_this_completion(fake_llm, monkeypatch, pinned):
    import hashlib
    from uuid import uuid4

    from llmcore.exceptions import SessionInputChanged

    llm, _ = fake_llm
    first = Message(role="tool", content="évidence", tool_call_id="reused")
    second = Message(role="tool", content="another result", tool_call_id="next")
    request = Message(role="assistant", content="", tool_calls=[
        {"id": key, "type": "function", "function": {"name": "lookup", "arguments": "{}"}}
        for key in ("reused", "next")
    ])
    question = Message(role="user", content="user supplied")
    ids = (first.id, question.id, "absent")
    options = {}
    if pinned:
        pin = await llm.get_session_input_pin("worker")
        key = uuid4().hex
        options = {"session_input_pin": pin, "completion_key": key}
    _, usage = await llm.chat_with_usage(
        "answer", session_id="worker", extra_messages=[request, first, second, question],
        observe_tool_results=ids, **options,
    )
    [result] = usage.tool_results
    assert result.request_id == request.id
    assert (result.message_id, result.call_id, result.content_sha256) == (
        first.id, "reused", hashlib.sha256(first.content.encode()).hexdigest()
    )
    if pinned:
        saved = await llm.get_saved_chat_completion(pin, key)
        assert saved.usage.tool_results == (result,)
        assert saved.stream_finish_reason is saved.spend_attempt_id is saved.pool is None
        session = await llm.get_session("worker")
        session.messages[-1].metadata["llmcore_saved_completion"]["tool_results"][0]["content_sha256"] = "0" * 64
        await llm._session_manager.save_session(session)
        with pytest.raises(SessionInputChanged):
            await llm.get_saved_chat_completion(pin, key)

    async def previous_cache_only(*args, **kwargs):
        return "custom reply"

    monkeypatch.setattr(llm, "chat", previous_cache_only)
    _, legacy = await llm.chat_with_usage("again", session_id="worker", observe_tool_results=ids)
    assert legacy.tool_results == ()


async def test_observation_respects_pruning_and_ambiguous_ids(fake_llm, monkeypatch):
    from uuid import uuid4

    llm, provider = fake_llm
    prepare = llm._memory_manager.prepare_context
    dropped = Message(role="tool", content="trimmed", tool_call_id="one")
    repeated = Message(role="tool", content="duplicated", tool_call_id="two")

    async def trimmed(**kwargs):
        details = await prepare(**kwargs)
        details.prepared_messages = [
            m for m in details.prepared_messages if m.id not in (dropped.id, repeated.id)
        ] + [repeated, repeated]
        return details

    monkeypatch.setattr(llm._memory_manager, "prepare_context", trimmed)
    pin = await llm.get_session_input_pin("trimmed")
    key = uuid4().hex
    _, receipt = await llm.chat_with_usage(
        "answer", session_id="trimmed", extra_messages=[dropped, repeated],
        observe_tool_results=(dropped.id, repeated.id), session_input_pin=pin, completion_key=key,
    )
    assert receipt.tool_results == ()
    assert (await llm.get_saved_chat_completion(pin, key)).usage.tool_results == ()
    with pytest.raises(ValueError, match="message IDs"):
        await llm.chat_with_usage("invalid", observe_tool_results="all")
    assert provider.chat_completion_calls == 1


@pytest.mark.asyncio
async def test_buffered_provider_usage_is_saved_without_overwriting_context_estimates(fake_llm, monkeypatch):
    from llmcore.sessions.usage_observation import PROVIDER_USAGE_METADATA

    llm, fake = fake_llm

    async def reply(**kwargs):
        return {"content": _FAKE_REPLY, "usage": {
            "prompt_tokens": 100, "completion_tokens": 12, "total_tokens": 112,
            "prompt_tokens_details": {"cached_tokens": 20}, "cost": 0.0012, "cost_currency": "USD",
            "private_data": "must not persist",
        }}

    monkeypatch.setattr(fake, "chat_completion", reply)
    _, usage = await llm.chat_with_usage(message="inspect", session_id="metered", save_session=True)
    stored = await llm.get_session("metered")
    metadata = stored.messages[-1].metadata
    assert metadata[PROVIDER_USAGE_METADATA] == {
        "version": 1, "prompt_tokens": 100, "completion_tokens": 12,
        "cached_tokens": 20, "reported_cost_usd": 0.0012,
    }
    assert usage.completion_tokens == metadata["completion_tokens"] == len(_FAKE_REPLY.split())
    assert usage.provider_usage == metadata[PROVIDER_USAGE_METADATA]
    assert usage.provider_usage is not metadata[PROVIDER_USAGE_METADATA]


@pytest.mark.asyncio
@pytest.mark.parametrize("stream", [False, True], ids=["buffered", "streamed"])
@pytest.mark.parametrize("reported", [False, True], ids=["estimate", "provider-usage"])
async def test_saved_tool_only_completion_has_output_usage(fake_llm, monkeypatch, stream, reported):
    from uuid import uuid4

    from llmcore.tokens import EstimateCounter

    llm, provider = fake_llm
    monkeypatch.setattr(provider, "supports_stream_completion_receipts", True, raising=False)
    name, arguments = "inspect", '{"value":"a fixed string for estimate qualification"}'
    tool = Tool(name=name, description="Inspect a value.", parameters={"type": "object"})
    call = {"id": "fixture-call", "type": "function", "function": {"name": name, "arguments": arguments}}
    wire_usage = {"prompt_tokens": 100, "completion_tokens": 8, "total_tokens": 108}

    async def reply(**kwargs):
        if not kwargs["stream"]:
            choice = {"message": {"role": "assistant", "content": "", "tool_calls": [call]},
                      "finish_reason": "tool_calls"}
            return {"content": "", "choices": [choice], **({"usage": wire_usage} if reported else {})}

        async def frames():
            first = {**call, "index": 0, "function": {"name": name, "arguments": arguments[:12]}}
            tail = {"index": 0, "function": {"arguments": arguments[12:]}}
            yield {"choices": [{"delta": {"tool_calls": [first]}}]}
            yield {"choices": [{"delta": {"tool_calls": [tail]}, "finish_reason": "tool_calls"}]}
            if reported:
                yield {"choices": [], "usage": wire_usage}

        return frames()

    monkeypatch.setattr(provider, "chat_completion", reply)
    pin = await llm.get_session_input_pin("tool-output-usage")
    key = uuid4().hex
    answer = await llm.chat(
        "Inspect the fixture.", session_id=pin.session_id, stream=stream, tools=[tool],
        retain_tool_requests=True, session_input_pin=pin, completion_key=key,
    )
    if stream:
        assert [part async for part in answer] == []
    else:
        assert answer == ""
    saved = await llm.get_saved_chat_completion(pin, key)
    assert saved.assistant.tool_calls == [call]
    counter = EstimateCounter()
    expected = wire_usage["completion_tokens"] if stream and reported else counter.count(name) + counter.count(arguments)
    assert saved.usage.completion_tokens == expected > 0
    assert saved.usage.total_tokens == saved.usage.prompt_tokens + expected
    if reported:
        assert saved.usage.provider_usage["completion_tokens"] == wire_usage["completion_tokens"]
    else:
        assert saved.usage.provider_usage is None


@pytest.mark.asyncio
@pytest.mark.parametrize(("reasons", "expected"), [
    (("length",), "length"), (("stop",), "stop"), ((None,), None),
    (("provider-specific",), None), (("stop", "length"), None),
])
async def test_buffered_usage_reports_unambiguous_terminal_reason(fake_llm, monkeypatch, reasons, expected):
    llm, fake = fake_llm

    async def reply(**kwargs):
        return {"content": "", "choices": [
            {"message": {"role": "assistant", "content": ""}, "finish_reason": reason}
            for reason in reasons
        ]}

    monkeypatch.setattr(fake, "chat_completion", reply)
    text, usage = await llm.chat_with_usage(message="inspect", save_session=False)
    assert text == ""
    assert usage.finish_reason == expected


@pytest.mark.asyncio
async def test_stream_saves_terminal_provider_usage_only_after_drain(fake_llm, monkeypatch):
    from llmcore.sessions.usage_observation import PROVIDER_USAGE_METADATA

    llm, fake = fake_llm

    async def reply(**kwargs):
        async def frames():
            yield {"usage": {"prompt_tokens": 110, "completion_tokens": 0}}
            yield {"content": "text"}
            yield {"usage": {"prompt_tokens": 110, "completion_tokens": 15, "prompt_cache_hit_tokens": 0}}

        return frames()

    monkeypatch.setattr(fake, "chat_completion", reply)
    stream = await llm.chat(message="inspect", session_id="metered", stream=True, save_session=True)
    assert [part async for part in stream] == ["text"]
    metadata = (await llm.get_session("metered")).messages[-1].metadata
    assert metadata[PROVIDER_USAGE_METADATA] == {
        "version": 1, "prompt_tokens": 110, "completion_tokens": 15, "cached_tokens": 0,
    }

    stream = await llm.chat(message="interrupt", session_id="interrupted", stream=True, save_session=True)
    assert await anext(stream) == "text"
    await stream.aclose()
    metadata = (await llm.get_session("interrupted")).messages[-1].metadata
    assert PROVIDER_USAGE_METADATA not in metadata


@pytest.mark.asyncio
@pytest.mark.parametrize("termination", ["length", "opt-out", "duplicate-id", "late-reasoning", "disconnect", "missing"])
async def test_saved_capped_tool_stream_keeps_text_but_discards_the_proposal(fake_llm, monkeypatch, termination):
    from uuid import uuid4

    from llmcore.exceptions import StreamCompletionUnconfirmed
    from llmcore.sessions.completion import TRUNCATED_NATIVE_TOOL_STREAM

    llm, fake = fake_llm
    monkeypatch.setattr(fake, "supports_stream_completion_receipts", True, raising=False)
    monkeypatch.setattr(fake, "assistant_replay_metadata", lambda _: {"reasoning_details": "opaque fixture"})
    secret_fragment = '{"path":"private-fixture'
    tool = Tool(name="read_file", description="Read a file", parameters={"type": "object"})

    async def reply(**kwargs):
        async def frames():
            yield {"content": "Partial explanation", "choices": [{"delta": {"content": "Partial explanation"}}]}
            fragment = {"index": 0, "id": "one", "function": {"name": "read_file", "arguments": secret_fragment}}
            fragments = [fragment, {**fragment, "index": 1}] if termination == "duplicate-id" else [fragment]
            yield {"choices": [{"delta": {"tool_calls": fragments}}]}
            if termination != "missing":
                yield {"choices": [{"delta": {}, "finish_reason": "length"}]}
            if termination == "late-reasoning":
                yield {"choices": [{"delta": {"reasoning": "late"}}]}
            if termination == "disconnect":
                raise ConnectionError("fixture lost transport during drain")
            yield {"usage": {"prompt_tokens": 20, "completion_tokens": 5, "total_tokens": 25}}

        return frames()

    monkeypatch.setattr(fake, "chat_completion", reply)
    pin = await llm.get_session_input_pin("cap")
    key = uuid4().hex
    stream = await llm.chat(
        "inspect", session_id="cap", stream=True, tools=[tool], retain_tool_requests=True,
        completion_key=key, session_input_pin=pin, accept_truncated_tool_stream=termination != "opt-out",
        validate_tool_proposal=lambda _: pytest.fail("A cutoff proposal must never reach tool preflight"),
    )
    if termination != "length":
        expected = ConnectionError if termination == "disconnect" else StreamCompletionUnconfirmed
        with pytest.raises(expected):
            _ = [part async for part in stream]
        assert await llm.get_session_input_pin("cap") == pin
        assert await llm.get_saved_chat_completion(pin, key) is None
        return
    assert [part async for part in stream] == ["Partial explanation"]
    saved = await llm.get_saved_chat_completion(pin, key)
    assert saved.stream_finish_reason == "length" and saved.assistant.tool_calls is None
    assert saved.assistant.metadata[TRUNCATED_NATIVE_TOOL_STREAM] is True
    assert saved.usage.completion_tokens == 5
    assert "reasoning_details" not in saved.assistant.metadata
    assert secret_fragment not in (await llm.get_session("cap")).model_dump_json()


@pytest.mark.asyncio
@pytest.mark.parametrize("preserve_catalog", [False, True], ids=["empty", "cache-stable"])
async def test_tools_disabled_stream_seals_the_unsolicited_proposal_as_rejected(fake_llm, monkeypatch, preserve_catalog):
    from uuid import uuid4

    from llmcore.context.tool_feedback import TOOL_PROPOSAL_ISSUE, TOOL_PROPOSAL_REJECTION
    from llmcore.models import Tool
    from llmcore.sessions.usage_observation import PROVIDER_USAGE_METADATA

    llm, fake = fake_llm
    monkeypatch.setattr(fake, "supports_stream_completion_receipts", True, raising=False)
    monkeypatch.setattr(fake, "assistant_replay_metadata", lambda _: {"reasoning_details": "opaque fixture"})
    secret_fragment = '{"path":"private-fixture'

    async def reply(**kwargs):
        if preserve_catalog:
            assert kwargs["tool_choice"] == "none"
            assert [tool.name for tool in kwargs["tools"]] == ["read_file"]
        else:
            assert not kwargs.get("tools")

        async def frames():
            yield {"content": "Summarizing", "choices": [{"delta": {"content": "Summarizing"}}]}
            pieces = ['{"path": "notes', '/draft', '.md", ', '"mode": "r', 'ead"}']
            for position, piece in enumerate(pieces):
                fragment: dict[str, Any] = {"index": 0, "function": {"arguments": piece}}
                if position == 0:
                    fragment["id"] = "call_unsolicited"
                    fragment["function"]["name"] = "read_file"
                yield {"choices": [{"delta": {"tool_calls": [fragment]}}]}
            yield {"choices": [{"delta": {}, "finish_reason": "tool_calls"}]}
            yield {"usage": {"prompt_tokens": 20, "completion_tokens": 5, "total_tokens": 25}}

        return frames()

    monkeypatch.setattr(fake, "chat_completion", reply)
    pin = await llm.get_session_input_pin("nocatalog")
    key = uuid4().hex
    stream = await llm.chat(
        "summarize", session_id="nocatalog", stream=True, provider_name="fake",
        completion_key=key, session_input_pin=pin,
        accept_tools_disabled_stream_rejection=True,
        **({"tools": [Tool(name="read_file", description="Read from the workspace.", parameters={"type": "object"})],
            "tool_choice": "none"} if preserve_catalog else {}),
    )
    assert [part async for part in stream] == ["Summarizing"]
    saved = await llm.get_saved_chat_completion(pin, key)
    assert saved.stream_finish_reason == "tool_calls" and saved.assistant.tool_calls is None
    metadata = saved.assistant.metadata
    assert metadata[TOOL_PROPOSAL_REJECTION] == "rejected"
    assert metadata[TOOL_PROPOSAL_ISSUE] == {"code": "unadvertised_tool", "call": 1}
    assert set(metadata[TOOL_PROPOSAL_ISSUE]) == {"code", "call"}
    assert saved.usage.provider_usage == metadata[PROVIDER_USAGE_METADATA]
    assert saved.usage.completion_tokens == 5 and saved.usage.total_tokens == 25
    stored = (await llm.get_session("nocatalog")).model_dump_json()
    assert secret_fragment not in stored and "read_file" not in stored


@pytest.mark.asyncio
@pytest.mark.parametrize("control", ["opt-out", "incomplete", "damaged"])
async def test_tools_disabled_stream_controls_stay_unconfirmed(fake_llm, monkeypatch, control):
    from uuid import uuid4

    from llmcore.exceptions import StreamCompletionUnconfirmed

    llm, fake = fake_llm
    monkeypatch.setattr(fake, "supports_stream_completion_receipts", True, raising=False)

    async def reply(**kwargs):
        async def frames():
            yield {"content": "Summarizing", "choices": [{"delta": {"content": "Summarizing"}}]}
            fragment = {"index": 0, "id": "one", "function": {"name": "read_file", "arguments": "{}"}}
            if control == "damaged":
                yield {"choices": [{"delta": {"tool_calls": [
                    fragment, {"index": 0, "id": "two", "function": {"arguments": "{}"}},
                ]}}]}
            else:
                yield {"choices": [{"delta": {"tool_calls": [fragment]}}]}
            if control != "incomplete":
                yield {"choices": [{"delta": {}, "finish_reason": "tool_calls"}]}
                yield {"usage": {"prompt_tokens": 20, "completion_tokens": 5, "total_tokens": 25}}

        return frames()

    monkeypatch.setattr(fake, "chat_completion", reply)
    pin = await llm.get_session_input_pin(f"nocatalog-{control}")
    key = uuid4().hex
    stream = await llm.chat(
        "summarize", session_id=f"nocatalog-{control}", stream=True, provider_name="fake",
        completion_key=key, session_input_pin=pin,
        accept_tools_disabled_stream_rejection=control != "opt-out",
    )
    with pytest.raises(StreamCompletionUnconfirmed):
        _ = [part async for part in stream]
    assert await llm.get_session_input_pin(f"nocatalog-{control}") == pin
    assert await llm.get_saved_chat_completion(pin, key) is None


@pytest.mark.asyncio
@pytest.mark.parametrize("finish,pinned", [("length", True), ("length", False), ("content_filter", True)])
async def test_buffered_native_cutoff_is_a_saved_rejection_only_with_pinned_validation(
    fake_llm, monkeypatch, finish, pinned,
):
    from uuid import uuid4

    from llmcore.context.tool_feedback import TOOL_PROPOSAL_ISSUE, TOOL_PROPOSAL_REJECTION
    from llmcore.exceptions import ProviderError

    llm, fake = fake_llm
    fragment = '{"path":"incomplete-fixture'
    tool = Tool(name="read_file", description="Read a file", parameters={"type": "object"})
    monkeypatch.setattr(fake, "assistant_replay_metadata", lambda _: {"reasoning_details": fragment})

    async def reply(**kwargs):
        return {
            "content": "A shorter patch is needed.",
            "choices": [{
                "message": {
                    "role": "assistant", "content": "A shorter patch is needed.",
                    "tool_calls": [{"id": "partial", "function": {"name": "read_file", "arguments": fragment}}],
                },
                "finish_reason": finish,
            }],
            "usage": {"prompt_tokens": 20, "completion_tokens": 100, "total_tokens": 120},
        }

    monkeypatch.setattr(fake, "chat_completion", reply)
    pin = await llm.get_session_input_pin("buffered-cap")
    key = uuid4().hex
    request = dict(
        message="Inspect the draft.", session_id=pin.session_id, tools=[tool], retain_tool_requests=True,
    )
    if pinned:
        request.update(
            completion_key=key, session_input_pin=pin,
            validate_tool_proposal=lambda _: pytest.fail("An interrupted tool group must never reach preflight"),
        )
    if not pinned or finish == "content_filter":
        with pytest.raises(ProviderError, match=finish) as error:
            await llm.chat(**request)
        assert not error.value.retryable
        assert await llm.get_session_input_pin(pin.session_id) == pin
        assert await llm.get_saved_chat_completion(pin, key) is None
        return

    assert await llm.chat(**request) == "A shorter patch is needed."
    saved = await llm.get_saved_chat_completion(pin, key)
    assert saved.assistant.tool_calls is None
    assert saved.assistant.metadata[TOOL_PROPOSAL_REJECTION] == "rejected"
    assert saved.assistant.metadata[TOOL_PROPOSAL_ISSUE] == {"code": "output_limit", "call": 1}
    assert saved.usage.completion_tokens == 100
    assert fragment not in (await llm.get_session(pin.session_id)).model_dump_json()
    assert "tool_calls" not in llm.get_last_raw_response(pin.session_id)["choices"][0]["message"]


def test_observation_composes_anthropic_events_and_omits_unknown_cost_currency():
    from llmcore.sessions.usage_observation import StreamUsageObservation

    observer = StreamUsageObservation("anthropic")
    observer.observe({"type": "message_start", "usage": {
        "input_tokens": 5, "output_tokens": 1, "cache_read_input_tokens": 80,
        "cache_creation_input_tokens": 9,
    }})
    assert observer.latest is None
    observer.observe({"type": "message_delta", "usage": {"output_tokens": 22, "cost": 0.003}})
    observer.observe({"type": "message_stop"})
    assert observer.latest == {
        "version": 1, "prompt_tokens": 94, "completion_tokens": 22,
        "cached_tokens": 80, "cache_write_tokens": 9, "cache_write_in_prompt": True,
    }


def test_observation_preserves_known_cache_write_semantics_and_rejects_invalid_counts():
    from llmcore.sessions.usage_observation import observed_provider_usage

    usage = {"prompt_tokens": 80, "completion_tokens": 6, "total_tokens": 86,
             "prompt_tokens_details": {"cached_tokens": 20, "cache_write_tokens": 15}}
    kimi = observed_provider_usage({"usage": usage}, "kimi")
    assert kimi["cache_write_in_prompt"] is True
    assert kimi["prompt_tokens"] == 80
    unknown = observed_provider_usage({"usage": usage}, "compatibility-test")
    assert unknown["cache_write_tokens"] == 15
    assert "cache_write_in_prompt" not in unknown
    assert observed_provider_usage({"usage": {**usage, "total_tokens": 500}}, "openai") is None
    assert observed_provider_usage({"usage": {**usage, "prompt_tokens": True}}, "openai") is None


@pytest.mark.parametrize(("adapter", "usage", "expected"), [
    ("openai", {"prompt_tokens": 0}, {"prompt_tokens": 0}),
    ("openai", {"completion_tokens": 9, "total_tokens": 20}, {"completion_tokens": 9, "total_tokens": 20}),
    ("openai", {"completion_tokens": 9, "total_tokens": 2}, None),
    ("openai", {"prompt_tokens": 5, "completion_tokens": 2, "total_tokens": 12}, None),
    ("openai", {"total_tokens": 0}, {"total_tokens": 0}),
    ("openrouter", {"cost": 0.0, "currency": "USD"}, {"reported_cost_usd": 0.0}),
    ("anthropic", {"input_tokens": 2, "cache_read_input_tokens": 9}, {"prompt_tokens": 11, "cached_tokens": 9}),
    ("anthropic", {"input_tokens": 2, "output_tokens": 0, "cache_read_input_tokens": "invalid"},
     {"completion_tokens": 0}),
])
def test_attempt_observation_preserves_partial_usage_without_issuing_complete_proof(adapter, usage, expected):
    from llmcore.sessions.usage_observation import observed_attempt_usage, observed_provider_usage

    observed = observed_attempt_usage({"usage": usage}, adapter)
    assert observed == ({"version": 1, **expected} if expected is not None else None)
    strict = observed_provider_usage({"usage": usage}, adapter)
    if strict is not None:
        # The pre-existing Messages reader accepts an otherwise complete pair
        # and omits unsupported optional counters.
        assert strict == {"version": 1, "prompt_tokens": 2, "completion_tokens": 0}


def test_openrouter_usage_keeps_only_the_serving_provider_on_the_usage_reply():
    from llmcore.sessions.usage_observation import StreamUsageObservation, observed_provider_usage

    reply = {"provider": "Example Compute", "usage": {"prompt_tokens": 100, "completion_tokens": 4}}
    observed = observed_provider_usage(reply, "openrouter")
    assert observed == {"version": 1, "prompt_tokens": 100, "completion_tokens": 4,
                        "upstream_provider": "Example Compute"}
    assert "upstream_provider" not in observed_provider_usage(reply, "openai")
    assert "upstream_provider" not in observed_provider_usage({**reply, "provider": "Fixture\nextra"}, "openrouter")
    observer = StreamUsageObservation("openrouter")
    observer.observe({"provider": "Other Provider", "choices": [{"delta": {"content": "text"}}]})
    observer.observe({**reply, "choices": []})
    assert observer.latest == observed
    observer.observe({"usage": {"prompt_tokens": 200, "completion_tokens": 5}})
    assert "upstream_provider" not in observer.latest
