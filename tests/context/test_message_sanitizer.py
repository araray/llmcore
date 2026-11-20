"""Tests for provider-safe tool-call history sanitization."""

from __future__ import annotations

from llmcore.context import sanitize_tool_message_pairs
from llmcore.models import Message, Role


def test_sanitizer_drops_orphan_tool_result_dicts() -> None:
    messages = [
        {
            "role": "assistant",
            "metadata": {
                "tool_calls": [{"id": "call-ok", "function": {"name": "read_file"}}]
            },
        },
        {"role": "tool", "tool_call_id": "call-ok", "content": "ok"},
        {"role": "tool", "tool_call_id": "call-missing", "content": "orphan"},
    ]

    sanitized = sanitize_tool_message_pairs(messages)

    assert len(sanitized) == 2
    assert sanitized[-1]["tool_call_id"] == "call-ok"


def test_sanitizer_strips_dangling_assistant_tool_calls() -> None:
    messages = [
        {
            "role": "assistant",
            "content": "I will inspect that.",
            "tool_calls": [{"id": "call-missing", "function": {"name": "inspect"}}],
        },
        {"role": "user", "content": "continue"},
    ]

    sanitized = sanitize_tool_message_pairs(messages)

    assert sanitized[0]["content"] == "I will inspect that."
    assert "tool_calls" not in sanitized[0]
    assert len(sanitized) == 2


def test_sanitizer_filters_unmatched_calls_from_multi_call_message() -> None:
    messages = [
        {
            "role": "assistant",
            "tool_calls": [
                {"id": "call-kept", "function": {"name": "search"}},
                {"id": "call-dropped", "function": {"name": "read_file"}},
            ],
        },
        {"role": "tool", "tool_call_id": "call-kept", "content": "result"},
    ]

    sanitized = sanitize_tool_message_pairs(messages)

    assert sanitized[0]["tool_calls"] == [
        {"id": "call-kept", "function": {"name": "search"}}
    ]
    assert sanitized[1]["tool_call_id"] == "call-kept"


def test_sanitizer_handles_llmcore_message_models() -> None:
    assistant = Message(
        role=Role.ASSISTANT,
        content="",
        metadata={"tool_calls": [{"id": "call-1", "function": {"name": "lookup"}}]},
    )
    tool_result = Message(role=Role.TOOL, content="ok", tool_call_id="call-1")
    orphan = Message(role=Role.TOOL, content="orphan", tool_call_id="call-missing")

    sanitized = sanitize_tool_message_pairs([assistant, tool_result, orphan])

    assert len(sanitized) == 2
    assert isinstance(sanitized[0], Message)
    assert sanitized[0].metadata["tool_calls"][0]["id"] == "call-1"
    assert sanitized[1].tool_call_id == "call-1"


def test_sanitizer_handles_first_class_tool_calls_field() -> None:
    assistant = Message(
        role=Role.ASSISTANT,
        content="",
        tool_calls=[
            {"id": "call-kept", "function": {"name": "search"}},
            {"id": "call-dropped", "function": {"name": "read_file"}},
        ],
    )
    tool_result = Message(role=Role.TOOL, content="ok", tool_call_id="call-kept")

    sanitized = sanitize_tool_message_pairs([assistant, tool_result])

    assert len(sanitized) == 2
    assert isinstance(sanitized[0], Message)
    assert sanitized[0].tool_calls == [{"id": "call-kept", "function": {"name": "search"}}]
    assert sanitized[1].tool_call_id == "call-kept"


def test_sanitizer_clears_dangling_first_class_tool_calls() -> None:
    assistant = Message(
        role=Role.ASSISTANT,
        content="I will inspect that.",
        tool_calls=[{"id": "call-missing", "function": {"name": "inspect"}}],
    )
    follow_up = Message(role=Role.USER, content="continue")

    sanitized = sanitize_tool_message_pairs([assistant, follow_up])

    assert len(sanitized) == 2
    assert sanitized[0].tool_calls is None
    assert sanitized[0].content == "I will inspect that."


def test_reused_wire_id_is_local_to_its_assistant_and_contiguous_replies():
    def call(name, *ids):
        return {
            "role": "assistant",
            "content": name,
            "tool_calls": [{"id": identifier, "function": {"name": name}} for identifier in ids],
        }

    def reply(identifier, value):
        return {"role": "tool", "tool_call_id": identifier, "content": value}

    # Context pruning removed the first result. A later result with that ID
    # belongs to its own request. Each complete exchange keeps its original ID.
    missing = call("first", "read")
    next_turn = {"role": "user", "content": "inspect again"}
    second = call("second", "read", "b", "missing")
    reply_b, reply_a = reply("b", "B"), reply("read", "A")
    third, reply_c = call("third", "read"), reply("read", "C")
    observed = sanitize_tool_message_pairs(
        [
            missing,
            next_turn,
            reply("read", "orphan"),
            second,
            reply_b,
            reply_a,
            reply("read", "duplicate"),
            third,
            reply_c,
        ]
    )
    assert observed == [
        {"role": "assistant", "content": "first"},
        next_turn,
        {**second, "tool_calls": second["tool_calls"][:2]},
        reply_b,
        reply_a,
        third,
        reply_c,
    ]
    assert len(missing["tool_calls"]) == 1 and len(second["tool_calls"]) == 3
    assert sanitize_tool_message_pairs(observed) == observed


def test_ambiguous_ids_inside_one_request_cannot_claim_a_result():
    request = Message(
        role=Role.ASSISTANT,
        content="parallel",
        tool_calls=[
            {"id": "same", "function": {"name": "read_a"}},
            {"id": "same", "function": {"name": "read_b"}},
            {"id": "ok", "function": {"name": "read_c"}},
        ],
    )
    ambiguous = Message(role=Role.TOOL, tool_call_id="same", content="ambiguous")
    certain = Message(role=Role.TOOL, tool_call_id="ok", content="C")
    cleaned, result = sanitize_tool_message_pairs([request, ambiguous, certain])
    assert cleaned.tool_calls == [request.tool_calls[2]]
    assert result == certain and len(request.tool_calls) == 3


def test_pruning_does_not_modify_object_based_source_history():
    from types import SimpleNamespace

    request = SimpleNamespace(role="assistant", tool_calls=[{"id": "a"}, {"id": "b"}])
    result = SimpleNamespace(role="tool", tool_call_id="b")
    kept, _ = sanitize_tool_message_pairs([request, result])
    assert kept.tool_calls == [{"id": "b"}]
    assert request.tool_calls == [{"id": "a"}, {"id": "b"}]
    (cleared,) = sanitize_tool_message_pairs([request])
    assert cleared.tool_calls is None and len(request.tool_calls) == 2


def test_user_message_with_tool_metadata_cannot_supply_an_assistant_request():
    user = {"role": "user", "content": "review", "metadata": {"tool_calls": [{"id": "x"}]}}
    reply = {"role": "tool", "tool_call_id": "x", "content": "orphan"}
    assert sanitize_tool_message_pairs([user, reply]) == [
        {"role": "user", "content": "review", "metadata": {}}
    ]
    assert user["metadata"]["tool_calls"]
