# tests/api/test_extra_messages.py
"""Tests for the additive ``extra_messages`` parameter on ``LLMCore.chat`` (R-2).

``extra_messages`` lets a tool-calling caller (e.g. wairu) submit an
assistant message carrying ``tool_calls`` plus the matching ``role="tool"``
result messages for the feedback turn, instead of flattening results into
user text. This suite runs fully offline against a fake provider that
records the context payload it receives.
"""

from __future__ import annotations

from typing import Any

import pytest

from llmcore import LLMCore
from llmcore.context import HistoryHandoff, ToolResultProjection, history_handoff_digest
from llmcore.exceptions import ContextError, RequiredContextOverflow
from llmcore.models import Message, Role
from llmcore.providers.base import BaseProvider

_FAKE_REPLY = "It is 72F in NYC."

_TOOL_CALLS = [
    {
        "id": "call_1",
        "type": "function",
        "function": {"name": "get_weather", "arguments": '{"city": "NYC"}'},
    }
]


class RecordingProvider(BaseProvider):
    """Offline provider that records every context payload it receives."""

    def __init__(self, config: dict[str, Any] | None = None, log_raw_payloads: bool = False):
        super().__init__(config or {}, log_raw_payloads)
        self.default_model = "fake-model-1"
        self.received_contexts: list[list[Message]] = []

    def get_name(self) -> str:
        return "fake"

    async def get_models_details(self) -> list[Any]:
        return []

    def get_supported_parameters(self, model: str | None = None) -> dict[str, Any]:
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
        self.received_contexts.append(list(context))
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
    """An :class:`LLMCore` wired to an injected :class:`RecordingProvider`."""
    from llmcore.providers.manager import ProviderManager

    fake = RecordingProvider()

    def configure(manager):
        manager._providers["fake"] = fake
        manager._default_provider_name = "fake"

    monkeypatch.setattr(ProviderManager, "_load_configured_providers", configure)
    llm = await LLMCore.create(
        config_overrides={
            "storage": {
                "vector": {"type": ""},
                "session": {"type": "json", "path": str(tmp_path / "sessions")},
            },
            "embedding": {"enabled": False},
        }
    )
    try:
        yield llm, fake
    finally:
        await llm.close()


def _extra_feedback_messages() -> list[Message]:
    return [
        Message(role=Role.ASSISTANT, content="", tool_calls=_TOOL_CALLS),
        Message(role=Role.TOOL, content='{"temp": 72}', tool_call_id="call_1"),
    ]


async def test_history_handoff_is_call_local_and_preserves_saved_prefix(fake_llm):
    llm, fake = fake_llm
    session_id = "history-handoff"
    await llm.chat("old question", session_id=session_id, system_message="authority")
    await llm.chat("kept question", session_id=session_id)
    before = (await llm.get_session(session_id)).messages
    replaced = before[1:3]
    handoff = HistoryHandoff(tuple(m.id for m in replaced), history_handoff_digest(replaced), "Saved decision")

    assert await llm.chat("continue", session_id=session_id, history_handoff=handoff) == _FAKE_REPLY
    assert [m.content for m in fake.received_contexts[-1]] == [
        "authority", "Saved decision", "kept question", _FAKE_REPLY, "continue",
    ]
    note_id = fake.received_contexts[-1][1].id
    await llm.chat_with_usage("again", session_id=session_id, history_handoff=handoff)
    assert fake.received_contexts[-1][1].id == note_id
    saved = (await llm.get_session(session_id)).messages
    assert saved[:len(before)] == before
    assert all(message.id != note_id for message in saved)
    await llm.chat("unprojected", session_id=session_id, save_session=False)
    assert [m.content for m in fake.received_contexts[-1]][:3] == ["authority", "old question", _FAKE_REPLY]


async def test_history_handoff_cannot_claim_newly_supplied_extras_as_saved_sources(fake_llm):
    llm, fake = fake_llm
    session_id = "handoff-uncommitted"
    await llm.chat("original", session_id=session_id)
    stored = await llm.get_session(session_id)
    extra = Message(role=Role.ASSISTANT, content="unsaved", session_id=session_id)
    fake.received_contexts.clear()
    handoff = HistoryHandoff((extra.id,), history_handoff_digest([extra]), "False handoff")
    with pytest.raises(ContextError, match="absent or ambiguous"):
        await llm.chat_with_usage("current", session_id=session_id, extra_messages=[extra], history_handoff=handoff)
    assert not fake.received_contexts
    assert await llm.get_session(session_id) == stored


async def test_tool_result_projection_is_call_local_and_preserves_native_pairs(fake_llm):
    llm, fake = fake_llm
    session_id = "project-native-feedback"
    await llm.chat("old question", session_id=session_id)
    await llm.chat("observe", session_id=session_id, extra_messages=_extra_feedback_messages())
    original = (await llm.get_session(session_id)).messages
    [saved] = [message for message in original if message.role == Role.TOOL]
    request = original[original.index(saved) - 1]
    projection = ToolResultProjection(saved.id, history_handoff_digest((saved,)), '{"source_changed":true}')

    # Repeated provider call IDs in distinct exchanges must remain independent.
    current_request, sibling = _extra_feedback_messages()
    options = {"session_id": session_id, "tool_result_projections": (projection,)}
    preview = await llm.preview_context_for_chat("verify", local_only=True, **options)
    [preview_result] = [item for item in preview["prepared_messages"] if item["role"] == Role.TOOL]
    assert preview_result["id"] == saved.id and preview_result["content"] == projection.text
    assert ("history_tool_result", "tool_exchange", 1) in preview["preparation_evidence"]["changes"]
    await llm.chat_with_usage(
        "verify", extra_messages=[current_request, sibling], required_tool_result_ids=(sibling.id,), **options,
    )
    [old_pair, current_pair] = [
        (fake.received_contexts[-1][idx - 1], message)
        for idx, message in enumerate(fake.received_contexts[-1]) if message.role == Role.TOOL
    ]
    assert old_pair[0].id == request.id and old_pair[0].tool_calls == request.tool_calls
    assert old_pair[1].id == saved.id and old_pair[1].content == projection.text
    assert current_pair[1].id == sibling.id and current_pair[1].content == sibling.content
    stored = (await llm.get_session(session_id)).messages
    assert next(message for message in stored if message.id == saved.id) == saved
    assert all(message.content != projection.text for message in stored)


async def test_tool_result_projection_refuses_drift_and_unsettled_sources(fake_llm):
    llm, fake = fake_llm
    session_id = "verify-projection"
    await llm.chat("old question", session_id=session_id)
    request, result = _extra_feedback_messages()
    original = await llm.get_session(session_id)
    projection = ToolResultProjection(result.id, history_handoff_digest((result,)), "replacement")
    fake.received_contexts.clear()
    with pytest.raises(ContextError, match="newly supplied"):
        await llm.chat("continue", session_id=session_id, extra_messages=[request, result],
                       tool_result_projections=(projection,))
    assert not fake.received_contexts
    assert await llm.get_session(session_id) == original
    await llm.chat("record", session_id=session_id, extra_messages=[request, result])
    fake.received_contexts.clear()
    original = await llm.get_session(session_id)
    # The inputs used before importing the result lack the assigned session ID.
    with pytest.raises(ContextError, match="source digest changed"):
        await llm.chat("continue", session_id=session_id, tool_result_projections=(projection,))
    assert not fake.received_contexts
    assert await llm.get_session(session_id) == original


async def test_required_staged_projection_preserves_exchange_and_saved_results(fake_llm, monkeypatch):
    llm, fake = fake_llm

    async def narrow(*args):
        return 96

    monkeypatch.setattr(llm._memory_manager, "_get_precise_context_length", narrow)
    session_id = "staged-projection"
    request, result = _extra_feedback_messages()
    result = result.model_copy(update={"content": "old search excerpt " * 200})
    request.tool_calls = [*request.tool_calls, {**request.tool_calls[0], "id": "sibling"}]
    sibling = Message(role=Role.TOOL, content="approved edit result", tool_call_id="sibling")
    normalized = result.model_copy(update={"session_id": session_id})
    projection = ToolResultProjection(result.id, history_handoff_digest((normalized,)), "superseded source")
    options = {
        "session_id": session_id,
        "extra_messages": [request, result, sibling],
        "required_tool_result_ids": (result.id, sibling.id),
        "response_token_reserve": 12,
    }
    # The full original feedback cannot cross this context floor.
    with pytest.raises(RequiredContextOverflow):
        await llm.chat("continue", **options)
    assert not fake.received_contexts
    options["required_staged_tool_result_projections"] = (projection,)
    preview = await llm.preview_context_for_chat("continue", local_only=True, **options)
    assert ("required_staged_tool_result", "tool_exchange", 1) in preview["preparation_evidence"]["changes"]
    expected = [(result.id, projection.text), (sibling.id, sibling.content)]
    assert [(m["id"], m["content"]) for m in preview["prepared_messages"] if m["role"] == Role.TOOL] == expected
    await llm.chat_with_usage("continue", **options)
    prepared = fake.received_contexts[-1]
    assert [(m.id, m.content) for m in prepared if m.role == Role.TOOL] == expected
    assert next(m for m in prepared if m.role == Role.ASSISTANT).tool_calls == request.tool_calls
    saved = (await llm.get_session(session_id)).messages
    assert [(m.id, m.content) for m in saved if m.role == Role.TOOL] == [(result.id, result.content), expected[1]]


@pytest.mark.parametrize("case", ["optional", "digest", "new-assistant", "duplicate", "saved-result"])
async def test_required_staged_projection_rejects_wrong_sources(fake_llm, case):
    llm, fake = fake_llm
    session_id = "invalid-staged-projection"
    request, result = _extra_feedback_messages()
    base = (request if case == "new-assistant" else result).model_copy(update={"session_id": session_id})
    digest = history_handoff_digest((base,)) if case != "digest" else "sha256:" + "0" * 64
    projection = ToolResultProjection(base.id, digest, "replacement")
    if case == "saved-result":
        await llm.chat("observe", session_id=session_id, extra_messages=[request, result])
    else:
        await llm.chat("observe", session_id=session_id)
    fake.received_contexts.clear()
    before = (await llm.get_session(session_id)).messages
    with pytest.raises(ContextError):
        await llm.chat(
            "continue", session_id=session_id, extra_messages=[] if case == "saved-result" else [request, result],
            required_tool_result_ids=() if case == "optional" else (result.id,),
            required_staged_tool_result_projections=(projection,) * (2 if case == "duplicate" else 1),
        )
    assert not fake.received_contexts
    assert (await llm.get_session(session_id)).messages == before


async def test_request_guidance_reaches_only_the_prepared_user_query(fake_llm):
    llm, fake = fake_llm
    await llm.chat("first", session_id="guidance", system_message="authority", request_guidance="older scope")
    assistant, result = _extra_feedback_messages()
    await llm.chat_with_usage(
        "continue", session_id="guidance", extra_messages=[assistant, result],
        required_tool_result_ids=(result.id,), request_guidance="different scope",
    )
    prepared = fake.received_contexts[-1]
    assert prepared[0].content == "authority"
    assert [m.role for m in prepared[-3:]] == ["assistant", "tool", "user"]
    assert prepared[-2].tool_call_id == result.tool_call_id
    assert prepared[-1].content == "different scope\n\ncontinue"
    saved = (await llm.get_session("guidance")).messages
    assert [m.content for m in saved if m.role == Role.USER] == ["first", "continue"]
    assert all(" scope" not in m.content for m in prepared[:-1])
    await llm.chat("without guidance", session_id="guidance")
    assert all(" scope" not in m.content for m in fake.received_contexts[-1])


@pytest.mark.parametrize("guidance", ["", "  ", 23, "\ud800", "é" * 32769])
async def test_invalid_request_guidance_stops_before_dispatch(fake_llm, guidance):
    llm, fake = fake_llm
    with pytest.raises(ContextError, match="Request guidance"):
        await llm.chat("continue", request_guidance=guidance)
    assert not fake.received_contexts


async def test_request_guidance_overflow_observes_no_send(fake_llm, monkeypatch):
    async def narrow(*args):
        return 16

    llm, fake = fake_llm
    monkeypatch.setattr(llm._memory_manager, "_get_precise_context_length", narrow)
    observations = []
    with pytest.raises(RequiredContextOverflow) as caught:
        await llm.chat("continue", request_guidance="mandatory " * 60, attempt_observer=observations.append)
    assert caught.value.source == observations[-1].required_context_source == "request_guidance"
    assert caught.value.request_not_sent
    assert observations[-1].phase == "finished" and not fake.received_contexts


async def test_response_reserve_prepares_and_previews_the_same_budget(fake_llm, monkeypatch):
    llm, fake = fake_llm

    async def window(*args):
        return 100

    monkeypatch.setattr(llm._memory_manager, "_get_precise_context_length", window)
    monkeypatch.setitem(llm._memory_manager._cm_config, "reserved_response_tokens", 10)
    query = "current request"
    session = "response-reserve"
    await llm.chat("optional context " * 20, session_id=session, system_message="authority")
    preview = await llm.preview_context_for_chat(query, session_id=session, response_token_reserve=70)
    assert preview["reserved_response_tokens"] == 70
    assert preview["available_context_tokens"] == 30
    assert [message["content"] for message in preview["prepared_messages"]] == ["authority", _FAKE_REPLY, query]
    await llm.chat_with_usage(query, session_id=session, response_token_reserve=70)
    assert [message.content for message in fake.received_contexts[-1]] == ["authority", _FAKE_REPLY, query]
    status = llm.get_last_interaction_context_info(session)
    assert (status.reserved_response_tokens, status.available_context_tokens) == (70, 30)

    assert llm.default_response_token_reserve == 10
    baseline = await llm.preview_context_for_chat(query, session_id=session)
    assert baseline["reserved_response_tokens"] == 10
    assert baseline["available_context_tokens"] == 90
    override = await llm.preview_context_for_chat(query, session_id=session, response_token_reserve=1)
    assert override["reserved_response_tokens"] == 1


async def test_window_evidence_reuses_the_resolution_for_that_preparation(fake_llm, monkeypatch):
    from llmcore.exceptions import RequiredContextOverflow
    from llmcore.memory import context_catalog
    from llmcore.models import ModelDetails

    llm, provider = fake_llm
    checks = []
    now = 100.0
    monkeypatch.setattr(context_catalog, "monotonic", lambda: now)

    async def discover():
        checks.append(True)
        if len(checks) == 1:
            return [ModelDetails(id=provider.default_model, provider_name="fake", context_length=32)]
        raise ConnectionError("private details")

    monkeypatch.setattr(provider, "get_models_details", discover)
    options = {"include_window_evidence": True, "response_token_reserve": 1}
    query = "mandatory " * 60
    with pytest.raises(RequiredContextOverflow) as caught:
        await llm.preview_context_for_chat(query, **options)
    assert caught.value.context_window_evidence.to_record() == {
        "tokens": 32, "source": "provider_catalog", "discovery": "advertised",
    }
    with pytest.raises(RequiredContextOverflow) as cached:
        await llm.preview_context_for_chat(query, **options)
    assert cached.value.context_window_evidence.to_record() == {
        "tokens": 32, "source": "provider_cache", "discovery": "advertised",
    }
    assert len(checks) == 1
    now += llm._memory_manager._context_catalog._ttl + 1
    fallback = await llm.preview_context_for_chat(query, **options)
    assert fallback["context_window_evidence"] == {
        "tokens": 8192, "source": "adapter_limit", "discovery": "unavailable",
    }
    local = await llm.preview_context_for_chat(query, local_only=True, **options)
    assert local["context_window_evidence"] == {
        "tokens": 8192, "source": "adapter_limit", "discovery": "not_requested",
    }
    assert len(checks) == 2 and not provider.received_contexts


async def test_measured_window_is_used_by_one_direct_deployment(fake_llm, monkeypatch):
    from llmcore.context import RenderedChatTokenCount
    from llmcore.exceptions import RequiredContextOverflow

    llm, provider = fake_llm
    revision = "first"
    lookups = []
    tokenizations = []

    async def discover():
        lookups.append(True)
        raise ConnectionError()

    async def tokenize(messages, model, **_kwargs):
        tokenizations.append((model, messages))
        return RenderedChatTokenCount(input_tokens=61, context_window=128)

    monkeypatch.setattr(provider, "get_models_details", discover)
    monkeypatch.setattr(provider, "get_max_context_length", lambda _model: 32)
    monkeypatch.setattr(provider, "chat_destination_revision", lambda: revision)
    monkeypatch.setattr(provider, "count_rendered_chat_tokens", tokenize, raising=False)
    input_text = "required " * 60
    options = {"provider_name": "fake", "model_name": provider.default_model, "system_message": "role"}
    generation = {"response_token_reserve": 20, "save_session": False}
    with pytest.raises(RequiredContextOverflow):
        await llm.chat_with_usage(input_text, **options, **generation)
    proof = await llm.measure_rendered_chat_window(
        [Message(role=Role.SYSTEM, content="role"), Message(role=Role.USER, content=input_text)],
        provider_name="fake", model_name=provider.default_model, near_limit=True,
    )
    assert proof is not None and proof.measurement.input_tokens == 61
    preview = await llm.preview_context_for_chat(
        input_text, **options, response_token_reserve=20,
        include_window_evidence=True, rendered_context_window=proof,
    )
    assert preview["context_window_evidence"]["source"] == "provider_tokenizer"
    assert preview["max_tokens_for_model"] == 128 and preview["available_context_tokens"] == 108
    await llm.chat_with_usage(input_text, **options, **generation, rendered_context_window=proof)
    assert [row.content for row in provider.received_contexts[-1]] == ["role", input_text]
    with pytest.raises(ValueError, match="different deployment or model"):
        await llm.chat_with_usage(
            input_text, **(options | {"model_name": "different"}), **generation, rendered_context_window=proof,
        )
    other = RecordingProvider()
    monkeypatch.setitem(llm._provider_manager._providers, "other", other)
    with pytest.raises(ValueError, match="different deployment or model"):
        await llm.chat_with_usage(
            input_text, **(options | {"provider_name": "other"}), **generation, rendered_context_window=proof,
        )
    revision = "different"
    with pytest.raises(ValueError, match="different deployment or model"):
        await llm.chat_with_usage(input_text, **options, **generation, rendered_context_window=proof)
    assert len(lookups) == len(tokenizations) == len(provider.received_contexts) == 1
    assert not other.received_contexts


async def test_exact_input_count_requires_the_same_wire_shape_and_bound_output(fake_llm, monkeypatch):
    from contextlib import asynccontextmanager
    from hashlib import sha256

    from llmcore.context import RenderedChatTokenCount

    llm, provider = fake_llm
    template = "original"
    schema = {"type": "json_object"}
    text = "required " * 60
    options = {"provider_name": "fake", "model_name": provider.default_model, "system_message": "role"}

    def identity(messages, model, response_format):
        payload = repr(([(m.role, m.content) for m in messages], model, template, response_format))
        return sha256(payload.encode()).hexdigest()

    async def tokenize(*_args, **_kwargs):
        return RenderedChatTokenCount(input_tokens=16, context_window=48)

    monkeypatch.setattr(provider, "chat_destination_revision", lambda: "stable-destination")
    monkeypatch.setattr(provider, "rendered_chat_input_identity", identity, raising=False)
    monkeypatch.setattr(provider, "count_rendered_chat_tokens", tokenize, raising=False)
    monkeypatch.setattr(provider, "get_supported_parameters",
                        lambda _model: {"response_format": {}, "max_tokens": {}, "extra_body": {}})
    window = await llm.measure_rendered_chat_window(
        [Message(role=Role.SYSTEM, content="role"), Message(role=Role.USER, content=text)],
        provider_name="fake", model_name=provider.default_model, response_format=schema,
    )
    assert window is not None
    preview = {"response_token_reserve": 30, "response_format": schema}
    with pytest.raises(RequiredContextOverflow):
        await llm.preview_context_for_chat(text, **options, **preview, rendered_context_window=window)
    exact = window.for_exact_input()
    assert exact is not None
    prepared = await llm.preview_context_for_chat(text, **options, **preview, rendered_context_window=exact)
    assert prepared["final_token_count"] == 16 and prepared["available_context_tokens"] == 18
    assert prepared["truncation_actions_taken"]["input_token_basis"] == "provider_tokenizer"
    generation = {**options, **preview, "save_session": False, "max_tokens": 30, "rendered_context_window": exact}
    await llm.chat_with_usage(text, **generation)
    assert [row.content for row in provider.received_contexts[-1]] == ["role", text]

    with pytest.raises(ValueError, match="differ from the measured"):
        await llm.chat_with_usage(text + "changed", **generation)
    with pytest.raises(ValueError, match="differ from the measured"):
        await llm.chat_with_usage(text, **(generation | {"response_format": {"type": "text"}}))
    with pytest.raises(ValueError, match="within its reserved"):
        await llm.chat_with_usage(text, **(generation | {"max_tokens": 31}))
    with pytest.raises(ValueError, match="could change the measured input"):
        await llm.chat_with_usage(text, **generation, extra_body={"chat_template": "changed"})

    class Schedule:
        @asynccontextmanager
        async def slot(self, *_args):
            nonlocal template
            template = "changed while queued"
            yield

    with pytest.raises(ValueError, match="differ from the measured"):
        await llm.chat_with_usage(text, **generation, request_schedule=Schedule())
    assert len(provider.received_contexts) == 1


async def test_context_reserves_control_preflight_and_dispatch(fake_llm, monkeypatch):
    from llmcore.context import ContextReserves

    llm, provider = fake_llm
    manager = llm._memory_manager

    async def discover():
        return []

    monkeypatch.setattr(provider, "get_models_details", discover)
    monkeypatch.setattr(provider, "get_max_context_length", lambda _model: 100)
    monkeypatch.setattr(manager, "_config", {"context_management": {
        "reserved_response_tokens": 20, "safety_margin_tokens": 30,
    }})
    monkeypatch.setattr(manager, "_cm_config", manager._load_and_parse_cm_config())
    defaults = llm.default_context_reserves
    assert defaults == ContextReserves(20, 30)

    text = "required " * 45
    with pytest.raises(RequiredContextOverflow) as error:
        await llm.chat_with_usage(text, response_token_reserve=40)
    assert error.value.available_input == 30 and not provider.received_contexts

    pinned = ContextReserves(15, 25)
    monkeypatch.setitem(manager._cm_config, "reserved_response_tokens", 90)
    monkeypatch.setitem(manager._cm_config, "safety_margin_tokens", 80)
    preview = await llm.preview_context_for_chat(text, context_reserves=pinned)
    assert preview["available_context_tokens"] == 60
    assert (preview["reserved_response_tokens"], preview["safety_margin_tokens"]) == (15, 25)
    await llm.chat_with_usage(text, session_id="pinned", context_reserves=pinned, save_session=False)
    assert provider.received_contexts[-1][-1].content == text
    prepared = llm.get_last_interaction_context_info("pinned")
    assert (prepared.reserved_response_tokens, prepared.safety_margin_tokens) == (15, 25)
    assert prepared.available_context_tokens == 60

    await llm.chat_with_usage(text, session_id="zero", context_reserves=ContextReserves(0, 0), save_session=False)
    prepared = llm.get_last_interaction_context_info("zero")
    assert prepared.available_context_tokens == 100
    assert (prepared.reserved_response_tokens, prepared.safety_margin_tokens) == (0, 0)


async def test_response_reserve_refuses_an_oversized_request_before_dispatch(fake_llm, monkeypatch):
    llm, fake = fake_llm

    async def window(*args):
        return 1000

    monkeypatch.setattr(llm._memory_manager, "_get_precise_context_length", window)
    for reserve in (0, -1, True, 2.5):
        with pytest.raises(ValueError, match="positive integer"):
            await llm.chat("query", response_token_reserve=reserve)
    with pytest.raises(ValueError, match="unguarded"):
        await llm.preview_context_for_chat("query", local_only=True, guarded_input_limit=1000, response_token_reserve=999)

    observed = []
    with pytest.raises(RequiredContextOverflow) as caught:
        await llm.chat("retain this entire request", response_token_reserve=999, attempt_observer=observed.append)
    assert (caught.value.required_input, caught.value.available_input) == (4, 1)
    assert caught.value.source == observed[-1].required_context_source == "chat_request"
    assert caught.value.request_not_sent and not fake.received_contexts


class TestExtraMessagesPlumbing:
    async def test_extra_messages_reach_provider_in_order(self, fake_llm):
        llm, fake = fake_llm
        reply = await llm.chat(
            message="Answer using the tool results above.",
            session_id="s-tools",
            extra_messages=_extra_feedback_messages(),
            enable_rag=False,
        )
        assert reply == _FAKE_REPLY

        payload = fake.received_contexts[-1]
        roles = [str(getattr(m.role, "value", m.role)) for m in payload]
        # assistant(tool_calls) then tool result, user query re-anchored last
        assert roles[-3:] == ["assistant", "tool", "user"]
        assert payload[-3].tool_calls == _TOOL_CALLS
        assert payload[-2].tool_call_id == "call_1"
        assert payload[-2].content == '{"temp": 72}'
        assert payload[-1].content == "Answer using the tool results above."

    async def test_extra_messages_get_session_id_stamped(self, fake_llm):
        llm, _ = fake_llm
        await llm.chat(
            message="continue",
            session_id="s-stamp",
            extra_messages=_extra_feedback_messages(),
            enable_rag=False,
        )
        session = await llm.get_session("s-stamp")
        tool_msgs = [m for m in session.messages if m.role == "tool"]
        assert tool_msgs and all(m.session_id == "s-stamp" for m in tool_msgs)

    async def test_extra_messages_persist_across_turns(self, fake_llm):
        """The stored extra messages survive a save/load cycle (JSON storage)."""
        llm, fake = fake_llm
        await llm.chat(
            message="continue",
            session_id="s-persist",
            extra_messages=_extra_feedback_messages(),
            save_session=True,
            enable_rag=False,
        )
        # Second turn reloads the session from storage; the tool-protocol
        # messages must still be in the replayed history.
        await llm.chat(
            message="and in SF?",
            session_id="s-persist",
            save_session=True,
            enable_rag=False,
        )
        payload = fake.received_contexts[-1]
        tool_msgs = [m for m in payload if str(getattr(m.role, "value", m.role)) == "tool"]
        assert tool_msgs and tool_msgs[0].tool_call_id == "call_1"
        assistants = [m for m in payload if m.tool_calls]
        assert assistants and assistants[0].tool_calls == _TOOL_CALLS

    async def test_chat_without_extra_messages_unchanged(self, fake_llm):
        """Omitting the parameter preserves the existing behavior."""
        llm, fake = fake_llm
        reply = await llm.chat(message="Hello", session_id="s-plain", enable_rag=False)
        assert reply == _FAKE_REPLY
        payload = fake.received_contexts[-1]
        assert all(str(getattr(m.role, "value", m.role)) != "tool" for m in payload)

    async def test_chat_with_usage_forwards_extra_messages(self, fake_llm):
        llm, fake = fake_llm
        text, usage = await llm.chat_with_usage(
            message="continue",
            session_id="s-usage",
            extra_messages=_extra_feedback_messages(),
            save_session=False,
            enable_rag=False,
        )
        assert text == _FAKE_REPLY
        payload = fake.received_contexts[-1]
        assert any(str(getattr(m.role, "value", m.role)) == "tool" for m in payload)


@pytest.mark.parametrize(("retain", "results_only"), [(True, False), (True, True), (False, False)])
async def test_native_request_keeps_one_assistant_and_its_original_receipt(
    fake_llm, monkeypatch, retain, results_only
):
    from llmcore.models import Tool

    llm, fake = fake_llm
    ordinary = fake.chat_completion
    native = [
        {
            "id": "call_1",
            "type": "function",
            "function": {"name": "get_weather", "arguments": '{ "city" : "NYC" }'},
        }
    ]

    async def generate(*, context, tools=None, **kwargs):
        if not tools:
            return await ordinary(context, **kwargs)
        fake.received_contexts.append(list(context))
        return {
            "content": "I will check the weather.",
            "choices": [{"message": {"role": "assistant", "tool_calls": native}}],
        }

    monkeypatch.setattr(fake, "chat_completion", generate)
    settings = dict(session_id="s-echo", enable_rag=False, retain_tool_requests=retain)
    await llm.chat_with_usage(
        "Weather?",
        tools=[Tool(name="get_weather", description="Weather", parameters={"type": "object"})],
        **settings,
    )
    initial = (await llm.get_session("s-echo")).messages[-1]
    assert initial.tool_calls == (native if retain else None)
    if retain:
        bad = _extra_feedback_messages()
        bad[0] = bad[0].model_copy(deep=True)
        bad[0].tool_calls[0]["function"]["arguments"] = '{"city":"SF"}'
        for feedback in [bad, _extra_feedback_messages()[:1], _extra_feedback_messages() * 2]:
            with pytest.raises(ValueError, match="Feedback"):
                await llm.chat("Continue", extra_messages=feedback, **settings)
        assert len(fake.received_contexts) == 1
        assert (await llm.get_session("s-echo")).messages[-1] == initial

    extras = _extra_feedback_messages()
    await llm.chat("Continue", extra_messages=extras[1:] if results_only else extras, **settings)
    wire = [m for m in fake.received_contexts[-1] if m.role != "system"]
    if retain:
        assert [m.role for m in wire] == ["user", "assistant", "tool", "user"]
        assert wire[1].id == initial.id and wire[1].timestamp == initial.timestamp
        assert wire[1].content == "I will check the weather."
        assert wire[1].metadata == initial.metadata
        assert wire[1].tool_calls == native
    else:
        assert [m.role for m in wire] == ["user", "assistant", "assistant", "tool", "user"]
    assert wire[-2].tool_call_id == "call_1"
    if results_only:
        with pytest.raises(ValueError, match="no pending"):
            await llm.chat("Continue", extra_messages=extras[1:], **settings)


async def test_feedback_fork_seals_native_results_before_new_user_input(fake_llm):
    llm, _ = fake_llm
    initial = await llm.create_session(name="worker", system_message="review role")
    request, reply = _extra_feedback_messages()
    initial.messages.append(request)
    await llm._session_manager.save_session(initial)
    bad = reply.model_copy(update={"tool_call_id": "wrong"})
    with pytest.raises(ValueError, match="Feedback"):
        await llm.fork_session(initial.id, feedback_messages=[bad])
    assert len(await llm.list_sessions()) == 1
    child_id = await llm.fork_session(initial.id, feedback_messages=[request, reply],
                                      system_message="review role", include_context_items=False)
    child = await llm.get_session(child_id)
    assert [m.role for m in child.messages] == ["system", "assistant", "tool"]
    assert child.messages[1].tool_calls[0]["id"] == child.messages[2].tool_call_id
    assert child.messages[1].id != request.id and child.messages[2].id != reply.id
    assert (await llm.get_session(initial.id)).messages[-1].id == request.id


async def test_feedback_fork_rejects_invalid_or_partial_echo_without_pending_request(fake_llm):
    llm, _ = fake_llm
    session = await llm.create_session(name="worker")
    request, reply = _extra_feedback_messages()
    bad_call = {**request.tool_calls[0], "function": {"name": "", "arguments": "{}"}}
    invalid = request.model_copy(update={"tool_calls": [bad_call]})
    partial = request.model_copy(update={"tool_calls": [
        *request.tool_calls, {**request.tool_calls[0], "id": "missing-reply"}
    ]})
    for echo in (invalid, partial):
        with pytest.raises(ValueError, match="Feedback"):
            await llm.fork_session(session.id, feedback_messages=[echo, reply])
    assert len(await llm.list_sessions()) == 1
    saved_id = await llm.fork_session(session.id, feedback_messages=[request, reply])
    assert (await llm.get_session(saved_id)).messages[-1].tool_call_id == reply.tool_call_id
