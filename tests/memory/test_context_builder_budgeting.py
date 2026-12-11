"""Tests for memory context payload budgeting and pruning."""

from __future__ import annotations

from typing import Any

import pytest

from llmcore.exceptions import ContextError, RequiredFeedbackOverflow
from llmcore.memory.context_builder import build_context_payload
from llmcore.models import ChatSession, ContextItem, Message, Role
from llmcore.routing.context_manifest import AttemptContextPolicy, capture_context


class FixedTokenProvider:
    async def count_message_tokens(
        self,
        messages: list[Message],
        model: str | None = None,
    ) -> int:
        return sum(message.tokens or 10 for message in messages)


@pytest.mark.asyncio
async def test_tool_schema_tokens_reduce_history_budget() -> None:
    session = ChatSession(
        id="session-budget",
        messages=[
            Message(role=Role.USER, content="old user", tokens=20),
            Message(role=Role.ASSISTANT, content="old assistant", tokens=20),
            Message(role=Role.USER, content="final query", tokens=10),
        ],
    )
    config: dict[str, Any] = {
        "reserved_response_tokens": 10,
        "tool_schema_tokens": 40,
        "inclusion_priority_order": ["history_chat", "final_user_query"],
        "truncation_priority_order": ["history_chat"],
    }

    details = await build_context_payload(
        session=session,
        provider=FixedTokenProvider(),  # type: ignore[arg-type]
        target_model="fake",
        max_model_tokens=80,
        config=config,
        final_user_query_content="final query",
    )

    assert details.available_context_tokens == 30
    assert details.tool_schema_tokens == 40
    assert details.final_token_count <= details.available_context_tokens
    assert [message.content for message in details.prepared_messages] == [
        "old assistant",
        "final query",
    ]
    assert details.context_truncation_applied
    assert details.truncation_actions_taken["details"] == ["History selection omitted 1 message(s)."]


@pytest.mark.asyncio
async def test_reserve_overflow_is_not_a_preparation_removal() -> None:
    session = ChatSession(id="no-prune", messages=[Message(role=Role.USER, content="keep me")])
    details = await build_context_payload(
        session=session,
        provider=FixedTokenProvider(),  # type: ignore[arg-type]
        target_model="fake",
        max_model_tokens=4,
        config={
            "reserved_response_tokens": 20,
            "inclusion_priority_order": ["history_chat", "final_user_query"],
        },
        final_user_query_content="keep me",
    )
    assert [message.content for message in details.prepared_messages] == ["keep me"]
    assert not details.context_truncation_applied
    assert "reserves exceed" in details.truncation_actions_taken["details"][0]


@pytest.mark.asyncio
async def test_context_builder_removes_orphan_tool_results_after_pruning() -> None:
    session = ChatSession(
        id="session-tools",
        messages=[
            Message(
                role=Role.ASSISTANT,
                content="",
                tokens=10,
                metadata={"tool_calls": [{"id": "call-1", "function": {"name": "lookup"}}]},
            ),
            Message(role=Role.TOOL, content="ok", tool_call_id="call-1", tokens=10),
            Message(role=Role.TOOL, content="orphan", tool_call_id="call-missing", tokens=10),
            Message(role=Role.USER, content="final query", tokens=10),
        ],
    )
    config: dict[str, Any] = {
        "reserved_response_tokens": 10,
        "inclusion_priority_order": ["history_chat", "final_user_query"],
        "truncation_priority_order": ["history_chat"],
    }

    details = await build_context_payload(
        session=session,
        provider=FixedTokenProvider(),  # type: ignore[arg-type]
        target_model="fake",
        max_model_tokens=100,
        config=config,
        final_user_query_content="final query",
    )

    tool_result_ids = [
        message.tool_call_id
        for message in details.prepared_messages
        if message.role == "tool"
    ]

    assert tool_result_ids == ["call-1"]
    assert details.context_truncation_applied
    assert any("orphan tool result" in item for item in details.truncation_actions_taken["details"])


@pytest.mark.asyncio
@pytest.mark.parametrize("budget, exclude, reasons", [
    (40, False, ()),
    (39, False, (("history_budget", "tool_exchange", 3),)),
    (40, True, (("history_policy", "tool_exchange", 3),)),
])
async def test_budget_and_selection_preserve_native_tool_sets(budget, exclude, reasons) -> None:
    request = Message(role=Role.ASSISTANT, content="Looking.", tokens=10, tool_calls=[
        {"id": call, "type": "function", "function": {"name": "read", "arguments": "{}"}}
        for call in ("first", "second")
    ])
    first, second = (Message(role=Role.TOOL, content="read", tokens=10, tool_call_id=call)
                     for call in ("first", "second"))
    query = Message(role=Role.USER, content="continue")
    details = await build_context_payload(
        session=ChatSession(messages=[request, first, second, query]),
        provider=FixedTokenProvider(),  # type: ignore[arg-type]
        target_model="fixture",
        max_model_tokens=budget,
        config={"reserved_response_tokens": 0, "inclusion_priority_order": ["history_chat", "final_user_query"]},
        message_inclusion_map={first.id: False} if exclude else None,
        final_user_query_content=query.content,
        observe_preparation=True,
    )
    assert details.preparation_evidence is not None
    assert details.preparation_evidence.changes == reasons
    assert details.context_truncation_applied is (budget == 39)
    assert details.prepared_messages[:-1] == ([] if reasons else [request, first, second])


@pytest.mark.asyncio
async def test_capture_binds_sources_to_the_exact_normalized_input() -> None:
    system = Message(role="system", content="instructions", tokens=5)
    staged = Message(role="user", content="large staged input", tokens=20)
    retrieved = ContextItem(type="rag_snippet", content="private document body", source_id="private repo path")
    details = await build_context_payload(
        session=ChatSession(messages=[system, Message(role="user", content="query")]),
        provider=FixedTokenProvider(),  # type: ignore[arg-type]
        target_model="fixture",
        max_model_tokens=25,
        config={
            "reserved_response_tokens": 0,
            "max_chars_per_user_item": 6,
            "inclusion_priority_order": ["system_history", "explicitly_staged", "history_chat", "final_user_query"],
            "truncation_priority_order": ["explicitly_staged"],
        },
        explicitly_staged_items=[staged, retrieved],
        final_user_query_content="retrieval-backed query",
        observe_preparation=True,
        rendered_retrieval=True,
    )
    key = AttemptContextPolicy(b"x" * 32)
    manifest = capture_context(key, details.prepared_messages, None, details)
    assert manifest.preparation is not None
    assert manifest.preparation.positions == ("system", "retrieval", "retrieval_query")
    assert dict(manifest.preparation.source_counts) == {"system": 1, "retrieval": 1, "retrieval_query": 1}
    assert manifest.preparation.changes == (("item_clipped", "retrieval", 1), ("late_budget", "staged", 1))
    assert "private" not in repr(manifest) and "_message_objects" not in details.model_dump()["preparation_evidence"]
    details.prepared_messages.reverse()
    assert capture_context(key, details.prepared_messages, None, details).preparation is None


@pytest.mark.asyncio
async def test_same_length_native_repair_retains_source_and_records_pruning() -> None:
    request = Message(role="assistant", content="keep the text", tool_calls=[
        {"id": "unmatched", "type": "function", "function": {"name": "read", "arguments": "{}"}},
    ])
    details = await build_context_payload(
        session=ChatSession(messages=[request, Message(role="user", content="query")]),
        provider=FixedTokenProvider(),  # type: ignore[arg-type]
        target_model="fixture",
        max_model_tokens=80,
        config={"reserved_response_tokens": 0, "inclusion_priority_order": ["history_chat", "final_user_query"]},
        final_user_query_content="query",
        observe_preparation=True,
    )
    assert details.context_truncation_applied
    assert details.prepared_messages[0].content == "keep the text"
    assert details.prepared_messages[0].tool_calls is None
    assert details.preparation_evidence is not None
    assert details.preparation_evidence.sources == ("tool_exchange", "query")
    assert details.preparation_evidence.changes == (("request_repaired", "tool_exchange", 1),)


@pytest.mark.asyncio
@pytest.mark.parametrize("separator_role", ["user", "system"])
async def test_filtering_a_separator_cannot_attach_an_orphan_to_an_older_request(separator_role) -> None:
    request = Message(role="assistant", content="old text", tool_calls=[
        {"id": "reused", "type": "function", "function": {"name": "read", "arguments": "{}"}},
    ])
    separator = Message(role=separator_role, content="ends the old exchange")
    orphan = Message(role="tool", content="unpaired result", tool_call_id="reused")
    query = Message(role="user", content="current")
    details = await build_context_payload(
        session=ChatSession(messages=[request, separator, orphan, query]),
        provider=FixedTokenProvider(),  # type: ignore[arg-type]
        target_model="fixture",
        max_model_tokens=80,
        config={
            "reserved_response_tokens": 0,
            "inclusion_priority_order": ["system_history", "history_chat", "final_user_query"],
        },
        message_inclusion_map={separator.id: False},
        final_user_query_content=query.content,
        observe_preparation=True,
    )
    assistant, current = details.prepared_messages[-2:]
    assert assistant.content == "old text" and assistant.tool_calls is None
    assert current.content == "current"
    assert all(message.role != Role.TOOL for message in details.prepared_messages)
    assert details.preparation_evidence is not None
    assert details.preparation_evidence.changes[-2:] == (
        ("orphan_result", "tool_exchange", 1), ("request_repaired", "tool_exchange", 1),
    )


@pytest.mark.asyncio
async def test_required_feedback_reserves_mandatory_input_before_optional_components() -> None:
    def exchange(label):
        return [
            Message(role="assistant", content=label, tokens=10, tool_calls=[
                {"id": "same", "type": "function", "function": {"name": "read", "arguments": "{}"}},
            ]),
            Message(role="tool", content=label, tokens=10, tool_call_id="same"),
        ]
    old, current = exchange("old"), exchange("current")
    system = Message(role="system", content="authority", tokens=10)
    session = ChatSession(messages=[system, *old, *current, Message(role="user", content="continue")])
    config = {
        "inclusion_priority_order": ["system_history", "explicitly_staged", "history_chat", "final_user_query"],
        "truncation_priority_order": ["system_history"],
        "reserved_response_tokens": 5,
    }
    options = {
        "session": session, "provider": FixedTokenProvider(), "target_model": "fixture", "config": config,
        "final_user_query_content": "continue",
        "explicitly_staged_items": [Message(role="user", content="optional", tokens=20)],
        "required_tool_result_ids": (current[1].id,),
    }
    fit = await build_context_payload(max_model_tokens=45, **options)
    assert [message.content for message in fit.prepared_messages] == ["authority", "current", "current", "continue"]
    assert fit.context_truncation_applied and fit.final_token_count == 40
    with pytest.raises(RequiredFeedbackOverflow) as denied:
        await build_context_payload(max_model_tokens=44, **options)
    assert denied.value.required_input == 40 and denied.value.available_input == 39
    assert denied.value.actual == 45
    with pytest.raises(ContextError, match="absent or ambiguous"):
        await build_context_payload(max_model_tokens=45, **{**options, "required_tool_result_ids": ("same",)})


@pytest.mark.asyncio
async def test_aggregate_overflow_keeps_the_mandatory_payload_and_its_sources() -> None:
    class AggregateTokenProvider(FixedTokenProvider):
        async def count_message_tokens(self, messages, model=None):
            isolated_total = await super().count_message_tokens(messages, model)
            overhead = 12 if len(messages) > 1 and any(msg.content == "optional" for msg in messages) else 0
            return isolated_total + overhead

    system = Message(role="system", content="instructions")
    proposal = Message(role="assistant", content="Read the file.", tool_calls=[
        {"id": "read", "type": "function", "function": {"name": "read", "arguments": "{}"}},
    ])
    result = Message(role="tool", content="verified source", tool_call_id="read")
    query = Message(role="user", content="continue")
    prepared = await build_context_payload(
        session=ChatSession(messages=[system, proposal, result, query]),
        provider=AggregateTokenProvider(),
        target_model="fixture",
        max_model_tokens=55,
        config={"inclusion_priority_order": ["system_history", "explicitly_staged", "history_chat", "final_user_query"]},
        explicitly_staged_items=[Message(role="user", content="optional")],
        final_user_query_content=query.content,
        required_tool_result_ids=(result.id,),
        response_token_reserve=5,
        observe_preparation=True,
    )
    assert prepared.prepared_messages[:3] == [system, proposal, result]
    assert len(prepared.prepared_messages) == 4
    assert prepared.prepared_messages[-1].content == query.content
    assert prepared.final_token_count == 40
    assert prepared.context_truncation_applied
    assert prepared.truncation_actions_taken["details"] == ["Kept mandatory input after counting the complete context."]
    evidence = prepared.preparation_evidence
    assert evidence is not None
    assert evidence.sources == ("system", "tool_exchange", "tool_exchange", "query")
    assert evidence.changes == (("late_budget", "staged", 1),)
    assert all(a is b for a, b in zip(evidence._message_objects, prepared.prepared_messages, strict=True))
