"""Capture bounded, keyed comparisons of admitted messages and tool declarations."""

import pytest

from llmcore.models import ContextPreparationDetails, ContextPreparationEvidence, Message, Tool
from llmcore.routing.context_manifest import (
    MAX_PREPARED_TEXT_BYTES,
    AttemptContextPolicy,
    PreparedFeedbackProbe,
    PreparedTextProbe,
    capture_context,
    prepared_text_identity,
)
from llmcore.routing.observations import ObservationRequest


def test_private_equality_identity_and_tool_schema_changes():
    input_message = Message(role="user", content="private input", id="sensitive input id")
    tool = Tool(name="private tool", description="secret description", parameters={"type": "object"})
    known = Tool(name="read_file", description="read", parameters={"type": "object"})
    policy = AttemptContextPolicy(b"x" * 32, frozenset({"read_file"}))
    different_scope = AttemptContextPolicy(b"y" * 32)
    first = capture_context(policy, [input_message], [tool, known], None)
    after = capture_context(
        policy, [input_message.model_copy(update={"content": "revised private input"})],
        [tool.model_copy(update={"parameters": {"type": "object", "required": ["path"]}}), known],
        None,
    )
    across = capture_context(different_scope, [input_message], [tool, known], None)
    assert first.messages[0].identity == after.messages[0].identity
    assert first.messages[0].fingerprint != after.messages[0].fingerprint
    assert first.messages[0].fingerprint != across.messages[0].fingerprint
    assert first.tools[0].identity == after.tools[0].identity
    assert first.tools[0].fingerprint != after.tools[0].fingerprint
    assert first.tools[0].label is None and first.tools[1].label == "read_file"
    assert first.tools[1].fingerprint == after.tools[1].fingerprint
    assert "private" not in repr(first) and "secret" not in repr(first)
    assert "x" * 32 not in repr(policy)
    with pytest.raises(ValueError, match="32-byte"):
        AttemptContextPolicy(b"short")


def test_bounded_head_tail_selection_and_unknown_fingerprints():
    opening = Message(role="system", content="large" * 100_000)
    history = [opening] + [Message(role="assistant", content="history") for _ in range(100)]
    tool = Tool(name="x", description="summary", parameters={})
    manifest = capture_context(AttemptContextPolicy(b"z" * 32), history, [tool] * 40, None)
    assert (manifest.messages_total, len(manifest.messages), manifest.messages_omitted) == (101, 32, (17, 85))
    assert manifest.messages[0].fingerprint is None
    assert manifest.messages[-1].position == 101 and manifest.messages[-1].fingerprint
    assert (manifest.tools_total, len(manifest.tools), manifest.tools_omitted) == (40, 16, (9, 32))
    assert manifest.estimated_budget == () and manifest.truncation_observed is None


def test_block_bound_accounts_for_canonical_string_escaping():
    contents = [
        "review evidence " * 400,
        '"\\\n\t' * 1800,
        "学" * 5_600,
        "😀" * 3_000,
        "x" * 34_000,
    ]
    messages = [Message(role="user", content=content) for content in contents]
    manifest = capture_context(AttemptContextPolicy(b"z" * 32), messages, None, None)
    assert [case.fingerprint is not None for case in manifest.messages] == [True, True, False, False, False]


def test_pair_evidence_uses_the_contiguous_request_when_wire_ids_repeat():
    native = {"id": "private wire id", "type": "function", "function": {"name": "inspect", "arguments": "{}"}}
    pair = [
        Message(role="assistant", content="", tool_calls=[native]),
        Message(role="tool", content="private output", tool_call_id=native["id"]),
    ]
    messages = pair + [Message(role="user", content="again")] + [m.model_copy(deep=True) for m in pair]
    details = ContextPreparationDetails(
        final_token_count=64, reserved_response_tokens=12, truncation_actions_taken={"details": ["secret trim"]},
    )
    manifest = capture_context(AttemptContextPolicy(b"z" * 32), messages, None, details)
    assert [(m.position, m.paired_request) for m in manifest.messages if m.role == "tool"] == [(2, 1), (5, 4)]
    assert dict(manifest.estimated_budget) == {"final_token_count": 64, "reserved_response_tokens": 12}
    assert manifest.truncation_observed and "secret trim" not in repr(manifest)


def test_manifest_prefers_an_explicit_false_preparation_marker_to_diagnostics():
    details = ContextPreparationDetails(
        context_truncation_applied=False, truncation_actions_taken={"details": ["Reserve warning"]},
    )
    result = capture_context(AttemptContextPolicy(b"z" * 32), [], None, details)
    assert result.truncation_observed is False


def test_feedback_probe_reports_exact_occurrences_beyond_manifest_window():
    key = b"r" * 32
    reused = {"id": "wire-private", "type": "function", "function": {"name": "inspect", "arguments": "{}"}}
    fill = [Message(role="user", content="private filler") for _ in range(20)]
    first = Message(role="assistant", content="", id="private-first", tool_calls=[reused])
    second = Message(role="assistant", content="", id="private-next", tool_calls=[reused])
    old = Message(role="tool", content="private old", id="private-old", tool_call_id=reused["id"])
    new = Message(role="tool", content="private new", id="private-new", tool_call_id=reused["id"])
    policy = AttemptContextPolicy(key, feedback_probes=(
        PreparedFeedbackProbe(new.id, second.id, reused["id"], prepared_text_identity(key, new.content)),
        PreparedFeedbackProbe(old.id, first.id, reused["id"], prepared_text_identity(key, old.content)),
    ))

    def match(messages):
        details = ContextPreparationDetails(prepared_messages=messages)
        context = details.prepared_messages
        evidence = ContextPreparationEvidence(sources=tuple("history" for _ in context), changes=())
        evidence._message_objects = tuple(context)
        details.preparation_evidence = evidence
        report = capture_context(policy, context, None, details)
        assert "private" not in repr(report) and "private" not in repr(policy)
        return [(row.status, row.position, row.request_position) for row in report.prepared_feedback]

    assert match([*fill, first, old, second, new, *fill]) == [("matched", 24, 23), ("matched", 22, 21)]
    assert match([second, old, first, new]) == [("changed", 4, 3), ("changed", 2, 1)]
    assert match([first, old.model_copy(update={"content": "shorter"})]) == [("absent", None, None), ("changed", 2, 1)]
    assert match([first, old, second, old]) == [("absent", None, None), ("unavailable", None, None)]

    with pytest.raises(ValueError, match="Invalid prepared feedback selection"):
        AttemptContextPolicy(key, feedback_probes=(policy.feedback_probes[0],) * 2)


def test_request_text_uses_verified_source_slots_and_a_separate_bounded_budget():
    key = b"x" * 32
    system = "Private role\r\n"
    query = "Vérifier la quittance. " * 3000
    probe = PreparedTextProbe(prepared_text_identity(key, system), prepared_text_identity(key, query))
    selected, events = [], []
    policy = AttemptContextPolicy(key, text_probe=probe, prepared_query_observer=lambda *args: selected.append(args))
    request = ObservationRequest(events.append, None, policy)
    messages = [
        Message(role="system", content=system), Message(role="user", content=query),
        Message(role="user", content=query + "!"),
    ]
    details = ContextPreparationDetails(prepared_messages=messages)
    context = details.prepared_messages

    def observe(sources=("system", "history", "query")):
        evidence = ContextPreparationEvidence(sources=sources, changes=())
        evidence._message_objects = tuple(context)
        details.preparation_evidence = evidence
        result = capture_context(policy, context, None, details)
        assert not any(value in repr(result) for value in ("Private role", "quittance", probe.system, probe.query))
        assert result.messages[-1].fingerprint is None
        before = len(selected)
        attempt = request.begin("provider", "instance", "model", streaming=False)
        attempt.enter_adapter(context, None, details)
        match = result.prepared_text[-1]
        expected = [(attempt.id, context[match.position - 1].content)] if match.status in ("matched", "changed") else []
        assert selected[before:] == expected
        assert events[-1].phase == "adapter_entered" and "quittance" not in repr(events[-1])
        return [(row.source, row.status, row.position) for row in result.prepared_text]

    assert observe() == [("system", "matched", 1), ("query", "changed", 3)]
    context[-1].content = query
    assert observe()[-1] == ("query", "matched", 3)
    assert observe(("system", "history", "retrieval_query"))[-1] == ("query", "matched", 3)
    assert observe(("system", "query", "retrieval_query"))[-1] == ("query", "unavailable", None)
    assert observe(("system", "history", "history"))[-1] == ("query", "absent", None)
    context[-1].content = "é" * MAX_PREPARED_TEXT_BYTES
    assert observe()[-1] == ("query", "unavailable", 3)
    assert not capture_context(policy, list(context), None, details).prepared_text
    assert prepared_text_identity(key, "é" * MAX_PREPARED_TEXT_BYTES) is None
    assert prepared_text_identity(key, "\ud800") is None
    with pytest.raises(ValueError, match="keyed"):
        PreparedTextProbe(None, "private text")
