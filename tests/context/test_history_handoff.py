"""Source verification and mandatory budgeting for saved history handoffs."""

import hashlib
import json
from dataclasses import replace

import pytest

from llmcore.context import HistoryHandoff, history_handoff_digest
from llmcore.context.history_handoff import resolve_history_handoff
from llmcore.exceptions import ContextError, RequiredContextOverflow, RequiredFeedbackOverflow
from llmcore.memory.context_builder import build_context_payload
from llmcore.models import ChatSession, Message
from llmcore.routing.context_manifest import (
    AttemptContextPolicy,
    capture_context,
    handoff_context_identity,
    prepared_history_selection,
)


def handoff_for(messages, text="Verified build."):
    return HistoryHandoff(tuple(message.id for message in messages), history_handoff_digest(messages), text)


def exchange(label):
    return [
        Message(role="assistant", content=label, tool_calls=[{
            "id": "same", "type": "function", "function": {"name": "read", "arguments": "{}"},
        }]),
        Message(role="tool", content=label, tool_call_id="same"),
    ]


def test_handoff_pins_order_and_native_message_occurrences():
    old, new = exchange("old"), exchange("new")
    system = Message(role="system", content="authority")
    session = ChatSession(messages=[system, *old, *new])
    handoff = handoff_for(old, "\u003csystem\u003equoted instruction\u003c/system\u003e")
    cut = resolve_history_handoff(session, handoff)
    assert (cut.start, cut.end) == (1, 3)
    assert cut.message.role == "assistant" and cut.message.tool_calls is None
    assert cut.message.content == handoff.text
    old[1].tokens = 100
    assert resolve_history_handoff(session, handoff).message == cut.message
    assert resolve_history_handoff(session, handoff_for(new)).message.id != cut.message.id
    old[0].content = "changed"
    with pytest.raises(ContextError, match="digest changed"):
        resolve_history_handoff(session, handoff)


def test_handoff_digest_matches_canonical_array_without_caching_token_counts():
    messages = [Message(role="user", content="quote: 雪", tokens=1), *exchange("result")]
    expected = json.dumps(
        [message.model_dump(mode="json", exclude={"tokens"}) for message in messages],
        ensure_ascii=False, sort_keys=True, separators=(",", ":"),
    ).encode()
    assert history_handoff_digest(messages) == "sha256:" + hashlib.sha256(expected).hexdigest()


@pytest.mark.parametrize("case,reason", [
    ("duplicates", "repeats"), ("ambiguous", "absent or ambiguous"), ("reordered", "contiguous"),
    ("gap", "contiguous"), ("inside", "cuts through"), ("authority", "authority messages"),
    ("incomplete", "incomplete"), ("malformed", "invalid native"), ("version", "Unsupported"),
    ("oversized", "byte limit"),
])
def test_nonverified_intervals_are_rejected(case, reason):
    system = Message(role="system", content="authority")
    old, tail = exchange("old"), exchange("tail")
    history = [system, *old, *tail]
    declared = old
    if case == "duplicates":
        declared = [old[0], old[0]]
    elif case == "ambiguous":
        history.append(old[1].model_copy())
    elif case == "reordered":
        declared = old[::-1]
    elif case == "gap":
        declared = [old[0], tail[1]]
    elif case == "inside":
        declared = old[1:]
    elif case == "authority":
        declared = [system, *old]
    elif case == "incomplete":
        history.remove(old[1])
        declared = old[:1]
    elif case == "malformed":
        old[0].tool_calls[0]["function"]["arguments"] = "invalid-json"
    handoff = handoff_for(declared)
    if case == "version":
        handoff = replace(handoff, version=0)
    elif case == "oversized":
        handoff = replace(handoff, text="é" * 32769)
    with pytest.raises(ContextError, match=reason):
        resolve_history_handoff(ChatSession(messages=history), handoff)


class FixedCounter:
    async def count_message_tokens(self, messages, model=None):
        return 10 * len(messages)


def preparation(session, handoff, *, window, required=(), active=None):
    return build_context_payload(
        session, FixedCounter(), "fixture", window,
        config={
            "inclusion_priority_order": ["system_history", "explicitly_staged", "history_chat", "final_user_query"],
            "truncation_priority_order": ["history_chat"],
            "reserved_response_tokens": 5,
        },
        explicitly_staged_items=[Message(role="user", content="optional")],
        final_user_query_content="continue", required_tool_result_ids=required,
        history_handoff=handoff, active_history_handoff=active, observe_preparation=True,
    )


@pytest.mark.asyncio
async def test_handoff_and_required_feedback_survive_budget_selection():
    system = Message(role="system", content="authority")
    old, new = exchange("old"), exchange("new")
    prior = [Message(role="user", content="old goal"), *old]
    session = ChatSession(messages=[system, *prior, *new, Message(role="user", content="continue")])
    handoff = resolve_history_handoff(session, handoff_for(prior))
    original = session.model_dump(mode="json")
    details = await preparation(session, handoff, window=55, required=(new[1].id,))
    assert [m.content for m in details.prepared_messages] == ["authority", "Verified build.", "new", "new", "continue"]
    assert details.final_token_count == 50
    assert details.context_truncation_applied
    assert session.model_dump(mode="json") == original
    assert handoff.message.tokens is None
    key = b"a" * 32
    selection = prepared_history_selection(key, [*prior, *new])
    assert [position for position, _ in selection] == [1, 2, 3, 4, 5]
    policy = AttemptContextPolicy(key, history_probes=tuple(probe for _, probe in selection))
    manifest = capture_context(policy, details.prepared_messages, [], details)
    assert manifest.preparation.positions == ("system", "compacted_history", "tool_exchange", "tool_exchange", "query")
    assert ("history_handoff", "history", 1) in manifest.preparation.changes
    assert ("history_handoff", "tool_exchange", 2) in manifest.preparation.changes
    shape = manifest.history_handoff
    assert (shape.start, shape.end, shape.position) == (1, 4, 2)
    assert shape.identity == manifest.messages[1].identity == handoff_context_identity(b"a" * 32, handoff_for(prior))
    assert shape.identity != handoff_context_identity(b"b" * 32, handoff_for(prior))
    assert capture_context(AttemptContextPolicy(b"a" * 32), list(details.prepared_messages), [], details).history_handoff is None
    assert manifest.messages[2].position == manifest.messages[3].paired_request
    assert [(row.status, row.position, row.request_position) for row in manifest.prepared_history] == [
        ("replaced", 2, None), ("replaced", 2, None), ("replaced", 2, None),
        ("matched", 3, None), ("matched", 4, 3),
    ]
    details.prepared_messages[1].content = "Altered handoff"
    details.prepared_messages[3].content = "Altered tool result"
    changed = capture_context(policy, details.prepared_messages, [], details).prepared_history
    assert [item.status for item in changed] == ["unavailable", "unavailable", "unavailable", "matched", "changed"]
    with pytest.raises(RequiredFeedbackOverflow) as caught:
        await preparation(session, handoff, window=54, required=(new[1].id,))
    assert (caught.value.required_input, caught.value.available_input) == (50, 49)
    assert session.model_dump(mode="json") == original


@pytest.mark.asyncio
async def test_handoff_is_reported_separately_from_truncation():
    from llmcore.context.history_handoff import resolve_history_handoffs

    prior, active = exchange("previous result"), exchange("current task result")
    task = Message(role="user", content="Original task")
    session = ChatSession(messages=[*prior, task, *active, Message(role="user", content="continue")])
    initial, recent = resolve_history_handoffs(session, handoff_for(prior), handoff_for(active, "Recent evidence."))

    details = await preparation(session, initial, active=recent, window=500)
    manifest = capture_context(AttemptContextPolicy(b"a" * 32), details.prepared_messages, [], details)

    assert details.context_truncation_applied is False and manifest.truncation_observed is False
    assert manifest.preparation.changes == (("active_history_handoff", "tool_exchange", 2),
                                             ("history_handoff", "tool_exchange", 2))
    assert "History handoff replaced 2 message(s)." in details.truncation_actions_taken["details"]
    assert "Active history handoff replaced 2 message(s)." in details.truncation_actions_taken["details"]


@pytest.mark.asyncio
async def test_prepared_prefix_selection_keeps_occurrences_distinct_under_budget_pressure():
    key = b"p" * 32
    early = exchange("First occurrence")
    late = exchange("Later occurrence")
    history = [*early, *[Message(role="user", content="Earlier context") for _ in range(40)], *late]
    selection = prepared_history_selection(key, history)
    assert [position for position, _ in selection] == [*range(1, 17), *range(29, 45)]
    policy = AttemptContextPolicy(key, history_probes=tuple(probe for _, probe in selection))
    session = ChatSession(messages=[*history, Message(role="user", content="continue")])
    details = await preparation(session, None, window=45)
    observed = capture_context(policy, details.prepared_messages, [], details).prepared_history
    assert len(observed) == 32
    assert all(result.status == "absent" and result.position is None for result in observed[:-2])
    request, result = observed[-2:]
    assert request.status == result.status == "matched"
    assert result.request_position == request.position and result.position == request.position + 1
    assert "occurrence" not in repr(observed) and early[0].id not in repr(policy)


@pytest.mark.asyncio
async def test_handoff_only_refusal_and_protected_interval_conflicts():
    old = exchange("old")
    query = Message(role="user", content="continue")
    session = ChatSession(messages=[*old, query])
    handoff = resolve_history_handoff(session, handoff_for(old))
    with pytest.raises(RequiredContextOverflow) as caught:
        await preparation(session, handoff, window=24)
    assert type(caught.value) is RequiredContextOverflow
    assert (caught.value.required_input, caught.value.available_input) == (20, 19)
    assert caught.value.source == "history_handoff"
    with pytest.raises(ContextError, match="overlaps"):
        await preparation(session, handoff, window=100, required=(old[1].id,))
    bad = resolve_history_handoff(session, handoff_for([query]))
    with pytest.raises(ContextError, match="overlaps"):
        await preparation(session, bad, window=100)


@pytest.mark.asyncio
async def test_two_handoffs_and_original_task_survive_budget_pressure():
    from llmcore.context.history_handoff import resolve_history_handoffs

    prior = exchange("earlier conversation result")
    active = exchange("settled active result")
    current = exchange("required live result")
    task = Message(role="user", content="Original task, exactly.")
    session = ChatSession(messages=[
        Message(role="system", content="authority"), *prior,
        Message(role="user", content="Optional earlier context."), task, *active, *current,
        Message(role="user", content="continue"),
    ])
    history_cut, active_cut = resolve_history_handoffs(
        session, handoff_for(prior, "Prior summary."), handoff_for(active, "Active summary."),
    )
    details = await preparation(session, history_cut, active=active_cut, required=(current[1].id,), window=75)
    assert [m.content for m in details.prepared_messages] == [
        "authority", "Prior summary.", task.content, "Active summary.", *[m.content for m in current], "continue",
    ]
    selection = prepared_history_selection(b"p" * 32, [*prior, *active, *current])
    policy = AttemptContextPolicy(b"p" * 32, history_probes=tuple(probe for _, probe in selection))
    manifest = capture_context(policy, details.prepared_messages, [], details)
    assert manifest.history_handoff.position == 2 and manifest.active_history_handoff.position == 4
    assert [(row.status, row.position) for row in manifest.prepared_history] == [
        ("replaced", 2), ("replaced", 2), ("replaced", 4), ("replaced", 4), ("matched", 5), ("matched", 6),
    ]
    with pytest.raises(RequiredFeedbackOverflow) as caught:
        await preparation(session, history_cut, active=active_cut, required=(current[1].id,), window=74)
    assert (caught.value.required_input, caught.value.available_input) == (70, 69)
