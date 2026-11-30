"""Bounded equality evidence for one normalized adapter input."""

from __future__ import annotations

import hmac
import json
import re
from collections import Counter
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from llmcore.context.history_handoff import HistoryHandoff, history_handoff_identity
from llmcore.models import ContextPreparationDetails, Message, Tool

if TYPE_CHECKING:
    from llmcore.routing.http_observation import HttpBodyObserver, HttpObserver, HttpProgressObserver
    from llmcore.routing.observations import PreparedQueryObserver, StreamActivityObserver

MAX_MESSAGES = 32
MAX_TOOLS = 16
MAX_BLOCK_BYTES = 32_768
MAX_FINGERPRINT_BYTES = 131_072
MAX_PREPARED_TEXT_BYTES = 262_144
MAX_PREPARED_FEEDBACK = 16
MAX_PREPARED_HISTORY = 32
_ROLES = frozenset({"system", "developer", "user", "assistant", "tool"})
_IDENTITY = re.compile(r"[0-9a-f]{32}")
_BUDGET_FIELDS = (
    "max_tokens_for_model", "final_token_count", "reserved_response_tokens",
    "available_context_tokens", "tool_schema_tokens", "safety_margin_tokens",
)


@dataclass(frozen=True, slots=True)
class PreparedTextProbe:
    """Keyed identities of the caller's assembled system and query text."""

    system: str | None = field(repr=False)
    query: str | None = field(repr=False)

    def __post_init__(self):
        if any(identity is not None and (
            not isinstance(identity, str) or not _IDENTITY.fullmatch(identity)
        ) for identity in (self.system, self.query)):
            raise ValueError("Expected keyed prepared text identities")


@dataclass(frozen=True, slots=True)
class PreparedFeedbackProbe:
    """The caller's expected tool-result occurrence and exact text identity."""

    message_id: str = field(repr=False)
    request_id: str = field(repr=False)
    call_id: str = field(repr=False)
    identity: str | None = field(repr=False)

    def __post_init__(self):
        if any(not isinstance(value, str) or not 0 < len(value) <= 256
               for value in (self.message_id, self.request_id, self.call_id)):
            raise ValueError("Expected bounded prepared feedback occurrence IDs")
        if self.identity is not None and (not isinstance(self.identity, str) or not _IDENTITY.fullmatch(self.identity)):
            raise ValueError("Expected a keyed prepared feedback identity")


@dataclass(frozen=True, slots=True)
class PreparedHistoryProbe:
    """A saved history occurrence, its adapter shape and optional tool parent."""

    message_id: str = field(repr=False)
    fingerprint: str | None = field(repr=False)
    request_id: str | None = field(default=None, repr=False)

    def __post_init__(self):
        ids = (self.message_id,) if self.request_id is None else (self.message_id, self.request_id)
        if any(not isinstance(value, str) or not 0 < len(value) <= 256 for value in ids):
            raise ValueError("Expected bounded prepared history occurrence IDs")
        if self.fingerprint is not None and (
            not isinstance(self.fingerprint, str) or not _IDENTITY.fullmatch(self.fingerprint)
        ):
            raise ValueError("Expected a keyed prepared history fingerprint")


@dataclass(frozen=True, slots=True)
class AttemptContextPolicy:
    """The capture owner keeps this key private and shares it only within a capture."""

    key: bytes = field(repr=False)
    public_tool_names: frozenset[str] = frozenset()
    text_probe: PreparedTextProbe | None = None
    capture_manifest: bool = True
    http_observer: HttpObserver | None = field(default=None, repr=False)
    http_body_observer: HttpBodyObserver | None = field(default=None, repr=False)
    feedback_probes: tuple[PreparedFeedbackProbe, ...] = field(default=(), repr=False)
    history_probes: tuple[PreparedHistoryProbe, ...] = field(default=(), repr=False)
    capture_preparation: bool = False
    http_progress_observer: HttpProgressObserver | None = field(default=None, repr=False)
    stream_activity_observer: StreamActivityObserver | None = field(default=None, repr=False)
    prepared_query_observer: PreparedQueryObserver | None = field(default=None, repr=False)
    capture_native_input: bool = False

    def __post_init__(self):
        if type(self.key) is not bytes or len(self.key) != 32:
            raise ValueError("Attempt context capture requires a 32-byte key")
        if not isinstance(self.public_tool_names, frozenset):
            raise ValueError("Public tool names must be a frozen set")
        if self.text_probe is not None and not isinstance(self.text_probe, PreparedTextProbe):
            raise ValueError("Expected a prepared text probe")
        if (type(self.capture_manifest) is not bool or type(self.capture_preparation) is not bool
                or type(self.capture_native_input) is not bool
                or (self.http_observer is not None and not callable(self.http_observer))):
            raise ValueError("Invalid attempt capture policy")
        if self.http_body_observer is not None and (self.http_observer is None or not callable(self.http_body_observer)):
            raise ValueError("HTTP body capture requires an HTTP observer and a body sink")
        if self.http_progress_observer is not None and (
            self.http_observer is None or not callable(self.http_progress_observer)
        ):
            raise ValueError("HTTP live progress requires an HTTP observer and a progress sink")
        if self.stream_activity_observer is not None and not callable(self.stream_activity_observer):
            raise ValueError("Stream activity requires an observation sink")
        if self.prepared_query_observer is not None and (
            not callable(self.prepared_query_observer) or self.text_probe is None or not self.capture_manifest
        ):
            raise ValueError("Prepared query inspection requires a text probe and context manifest")
        probes = self.feedback_probes
        if (
            not isinstance(probes, tuple) or len(probes) > MAX_PREPARED_FEEDBACK
            or any(not isinstance(probe, PreparedFeedbackProbe) for probe in probes)
            or len({probe.message_id for probe in probes}) != len(probes)
        ):
            raise ValueError("Invalid prepared feedback selection")
        probes = self.history_probes
        if (
            not isinstance(probes, tuple) or len(probes) > MAX_PREPARED_HISTORY
            or any(not isinstance(probe, PreparedHistoryProbe) for probe in probes)
            or len({probe.message_id for probe in probes}) != len(probes)
        ):
            raise ValueError("Invalid prepared history selection")


@dataclass(frozen=True, slots=True)
class MessageShape:
    position: int
    role: str
    identity: str | None
    fingerprint: str | None
    paired_request: int | None


@dataclass(frozen=True, slots=True)
class ToolShape:
    position: int
    label: str | None
    identity: str | None
    fingerprint: str | None


@dataclass(frozen=True, slots=True)
class PreparationShape:
    source_counts: tuple[tuple[str, int], ...]
    positions: tuple[str, ...]
    changes: tuple[tuple[str, str, int], ...]


@dataclass(frozen=True, slots=True)
class ContextPacking:
    """Estimated budget and preparation counts for the input at adapter entry."""

    estimated_budget: tuple[tuple[str, int], ...]
    truncation_observed: bool | None
    source_counts: tuple[tuple[str, int], ...] | None = None
    changes: tuple[tuple[str, str, int], ...] = ()


@dataclass(frozen=True, slots=True)
class HandoffShape:
    """Zero-based source range and one-based normalized replacement position."""

    start: int
    end: int
    position: int
    identity: str


@dataclass(frozen=True, slots=True)
class PreparedTextMatch:
    source: str
    status: str
    position: int | None = None


@dataclass(frozen=True, slots=True)
class PreparedFeedbackMatch:
    status: str
    position: int | None = None
    request_position: int | None = None


@dataclass(frozen=True, slots=True)
class PreparedHistoryMatch:
    status: str
    position: int | None = None
    request_position: int | None = None


@dataclass(frozen=True, slots=True)
class ContextManifest:
    messages_total: int | None
    tools_total: int | None
    messages: tuple[MessageShape, ...]
    tools: tuple[ToolShape, ...]
    messages_omitted: tuple[int, int] | None
    tools_omitted: tuple[int, int] | None
    estimated_budget: tuple[tuple[str, int], ...]
    truncation_observed: bool | None
    preparation: PreparationShape | None = None
    history_handoff: HandoffShape | None = None
    prepared_text: tuple[PreparedTextMatch, ...] = ()
    prepared_feedback: tuple[PreparedFeedbackMatch, ...] = ()
    prepared_history: tuple[PreparedHistoryMatch, ...] = ()
    active_history_handoff: HandoffShape | None = None


def _selection(items, cap):
    if not isinstance(items, (list, tuple)):
        return None, (), None
    total = len(items)
    if total <= cap:
        return total, range(total), None
    head = cap // 2
    tail = total - (cap - head)
    return total, (*range(head), *range(tail, total)), (head + 1, tail)


def _escaped_string_weight(value, remaining):
    """Count ASCII JSON bytes without allocating an escaped copy."""
    size = len(value) + 2
    if size > remaining:
        return size
    for char in value:
        code = ord(char)
        if code >= 127:
            size += 11 if code > 0xFFFF else 5
        elif code < 32:
            size += 1 if char in "\b\f\n\r\t" else 5
        elif char in '"\\':
            size += 1
        if size > remaining:
            break
    return size


def _weight(value, remaining, depth=0):
    """Bound both nesting and the allocation that canonical JSON can require."""
    if remaining < 0 or depth > 16:
        raise ValueError("Context fingerprint limit")
    if isinstance(value, str):
        weight = len(value) * 12 + 2
        if weight > remaining:
            weight = _escaped_string_weight(value, remaining)
    elif value is None or type(value) in (bool, int, float):
        if type(value) is int and value.bit_length() > 256:
            raise ValueError("Context fingerprint limit")
        weight = 88
    elif type(value) in (dict, list, tuple):
        weight = len(value) * 2 + 2
        if weight > remaining:
            raise ValueError("Context fingerprint limit")
        if type(value) is dict:
            if not all(isinstance(key, str) for key in value):
                raise ValueError("Context value is not canonical JSON")
            children = (item for pair in value.items() for item in pair)
        else:
            children = iter(value)
        for child in children:
            weight += _weight(child, remaining - weight, depth + 1)
    else:
        raise ValueError("Context value is not canonical JSON")
    if weight > remaining:
        raise ValueError("Context fingerprint limit")
    return weight


def _digest(key, domain, data):
    return hmac.digest(key, domain + b"\0" + data, "sha256").hex()[:32]


def _identity(key, domain, value):
    if isinstance(value, str) and 0 < len(value) <= 256:
        return _digest(key, domain, value.encode("utf-8", errors="surrogatepass"))
    return None


def handoff_context_identity(key: bytes, handoff: HistoryHandoff) -> str | None:
    """Return the replacement's per-capture identity, suitable for a host-side join."""
    return _identity(key, b"message-id", history_handoff_identity(handoff))


def prepared_text_identity(key: bytes, text: str) -> str | None:
    """Fingerprint exact UTF-8 input within a separate, fixed two-message budget."""
    if not isinstance(text, str) or len(text) > MAX_PREPARED_TEXT_BYTES:
        return None
    try:
        encoded = text.encode("utf-8")
    except UnicodeEncodeError:
        return None
    if len(encoded) > MAX_PREPARED_TEXT_BYTES:
        return None
    return _digest(key, b"prepared-text", encoded)


def _match_prepared_text(policy, context, sources):
    rows = []
    for source, role in (("system", "system"), ("query", "user")):
        expected = getattr(policy.text_probe, source)
        # A RAG-wrapped query still occupies the query slot. Compare its actual
        # content so that a wrapper or substitution is visible as a change.
        positions = [index for index, label in enumerate(sources) if label == source or (
            source == "query" and label == "retrieval_query"
        )]
        if not positions:
            rows.append(PreparedTextMatch(source, "absent"))
        elif len(positions) != 1:
            rows.append(PreparedTextMatch(source, "unavailable"))
        else:
            index = positions[0]
            message = context[index]
            actual = prepared_text_identity(policy.key, message.content) if message.role == role else None
            status = "unavailable" if actual is None or expected is None else (
                "matched" if hmac.compare_digest(actual, expected) else "changed"
            )
            rows.append(PreparedTextMatch(source, status, index + 1))
    return tuple(rows)


class _Fingerprints:
    def __init__(self, key):
        self.key = key
        self.remaining = MAX_FINGERPRINT_BYTES

    def capture(self, domain, payload):
        try:
            limit = min(MAX_BLOCK_BYTES, self.remaining)
            _weight(payload, limit)
            data = json.dumps(payload, sort_keys=True, ensure_ascii=True, allow_nan=False,
                              separators=(",", ":")).encode("ascii")
            if len(data) > limit:
                return None
        except (TypeError, ValueError, OverflowError):
            return None
        self.remaining -= len(data)
        return _digest(self.key, domain, data)


def _value(item, field):
    if isinstance(item, dict):
        return item.get(field)
    if isinstance(item, (Message, Tool)):
        return getattr(item, field, None)
    return None


def _safe_role(item):
    role = _value(item, "role")
    return role if isinstance(role, str) and role in _ROLES else "other"


def _call_ids(calls):
    if not isinstance(calls, (list, tuple)) or len(calls) > 32:
        return Counter()
    values = (_value(call, "id") for call in calls)
    return Counter(value for value in values if isinstance(value, str) and 0 < len(value) <= 256)


def _message_calls(item):
    calls = _value(item, "tool_calls")
    metadata = _value(item, "metadata")
    if calls is None and isinstance(metadata, dict):
        return metadata.get("tool_calls")
    return calls


def _tool_pairs(context, indices):
    request = previous = 0
    expected = Counter()
    pairs = {}
    for index in indices:
        position = index + 1
        item = context[index]
        role = _safe_role(item)
        if position != previous + 1 or role != "tool":
            expected.clear()
        if role == "assistant":
            request = position
            expected = _call_ids(_message_calls(item))
        elif role == "tool":
            call_id = _value(item, "tool_call_id")
            if isinstance(call_id, str) and len(call_id) <= 256 and expected[call_id] == 1:
                pairs[position] = request
                del expected[call_id]
        previous = position
    return pairs


def _match_prepared_feedback(policy, context):
    pairs = _tool_pairs(context, range(len(context)))
    selected = {probe.message_id: [] for probe in policy.feedback_probes}
    for position, message in enumerate(context, 1):
        if message.id in selected:
            selected[message.id].append(position)
    matches = []
    for probe in policy.feedback_probes:
        locations = selected[probe.message_id]
        if not locations:
            matches.append(PreparedFeedbackMatch("absent"))
        elif len(locations) != 1 or locations[0] not in pairs:
            matches.append(PreparedFeedbackMatch("unavailable"))
        else:
            position = locations[0]
            request = pairs[position]
            item = context[position - 1]
            actual = prepared_text_identity(policy.key, item.content)
            if actual is None or probe.identity is None:
                status = "unavailable"
            elif (context[request - 1].id, item.tool_call_id) != (probe.request_id, probe.call_id):
                status = "changed"
            else:
                status = "matched" if hmac.compare_digest(actual, probe.identity) else "changed"
            matches.append(PreparedFeedbackMatch(status, position, request))
    return tuple(matches)


def _message_fingerprint(hashes, item, role, domain):
    if not isinstance(item, (Message, dict)) or role == "other":
        return None
    payload = {
        "role": role, "content": _value(item, "content"), "tool_calls": _message_calls(item),
        "tool_call_id": _value(item, "tool_call_id"),
    }
    metadata = _value(item, "metadata")
    if role == "assistant" and isinstance(metadata, dict):
        for name in ("reasoning_content", "reasoning_items"):
            if name in metadata:
                payload[name] = metadata[name]
    return hashes.capture(domain, payload)


def prepared_history_selection(key: bytes, messages) -> tuple[tuple[int, PreparedHistoryProbe], ...]:
    """Select keyed, one-based occurrences from a caller-verified saved prefix."""
    _, indices, _ = _selection(messages, MAX_PREPARED_HISTORY)
    pairs = _tool_pairs(messages, range(len(messages)))
    hashes = _Fingerprints(key)
    selection = tuple(
        (index + 1, PreparedHistoryProbe(
            messages[index].id,
            _message_fingerprint(hashes, messages[index], _safe_role(messages[index]), b"prepared-history"),
            messages[request - 1].id if (request := pairs.get(index + 1)) else None,
        ))
        for index in indices
    )
    if len({probe.message_id for _, probe in selection}) != len(selection):
        raise ValueError("Ambiguous prepared history selection")
    return selection


def _history_occurrences(messages, selected):
    positions = {}
    for position, message in enumerate(messages, 1):
        if message.id in selected:
            positions[message.id] = 0 if message.id in positions else position
    return positions


def _history_match(probe, position, messages, pairs, hashes):
    message = messages[position - 1]
    role = _safe_role(message)
    request = pairs.get(position)
    actual = _message_fingerprint(hashes, message, role, b"prepared-history")
    if actual is None or probe.fingerprint is None or (role == "tool" and request is None):
        status = "unavailable"
    elif ((messages[request - 1].id if request is not None else None) != probe.request_id
          or not hmac.compare_digest(actual, probe.fingerprint)):
        status = "changed"
    else:
        status = "matched"
    return PreparedHistoryMatch(status, position, request)


def _match_prepared_history(policy, context, evidence, handoffs):
    selected = {probe.message_id for probe in policy.history_probes}
    retained = _history_occurrences(context, selected)
    pairs = _tool_pairs(context, range(len(context)))
    hashes = _Fingerprints(policy.key)
    replaced = {}
    for key, (_, _, _, sources) in evidence._handoffs.items():
        handoff = handoffs.get(key)
        source_pairs = _tool_pairs(sources, range(len(sources)))
        for message_id, position in _history_occurrences(sources, selected).items():
            replaced[message_id] = ((position, sources, source_pairs, handoff.position)
                                    if handoff and position and message_id not in replaced else None)
    rows = []
    for probe in policy.history_probes:
        current = retained.get(probe.message_id)
        covered = probe.message_id in replaced
        if current == 0 or (current is not None and covered):
            rows.append(PreparedHistoryMatch("unavailable"))
        elif current is not None and evidence.sources[current - 1] in ("history", "tool_exchange"):
            rows.append(_history_match(probe, current, context, pairs, hashes))
        elif current is not None:
            rows.append(PreparedHistoryMatch("unavailable"))
        elif source := replaced.get(probe.message_id):
            position, sources, source_pairs, replacement = source
            match = _history_match(probe, position, sources, source_pairs, hashes)
            rows.append(PreparedHistoryMatch("replaced", replacement) if match.status == "matched"
                        else PreparedHistoryMatch("unavailable"))
        elif covered:
            rows.append(PreparedHistoryMatch("unavailable"))
        else:
            rows.append(PreparedHistoryMatch("absent"))
    return tuple(rows)


def _messages(context, indices, hashes):
    pairs = _tool_pairs(context, indices)
    result = []
    for index in indices:
        position = index + 1
        item = context[index]
        role = _safe_role(item)
        result.append(MessageShape(
            position, role, _identity(hashes.key, b"message-id", _value(item, "id")),
            _message_fingerprint(hashes, item, role, b"message"), pairs.get(position),
        ))
    return tuple(result)


def _tools(tools, indices, hashes, public_names):
    rows = []
    for index in indices:
        item = tools[index]
        declaration: Any = item
        if isinstance(item, Tool):
            declaration = {"name": item.name, "description": item.description, "parameters": item.parameters}
        function = _value(declaration, "function")
        name = _value(function if isinstance(function, dict) else declaration, "name")
        label = name if isinstance(name, str) and len(name) <= 100 and name in public_names else None
        rows.append(ToolShape(
            index + 1, label, _identity(hashes.key, b"tool-id", name),
            hashes.capture(b"tool", declaration) if isinstance(declaration, dict) else None,
        ))
    return tuple(rows)


def _packing_evidence(context, details):
    if not isinstance(details, ContextPreparationDetails):
        return (), None, None
    budget = tuple(
        (name, value) for name in _BUDGET_FIELDS if name in details.model_fields_set
        and type(value := getattr(details, name)) is int and 0 <= value <= 2**63 - 1
    )
    truncation = None
    if "context_truncation_applied" in details.model_fields_set:
        truncation = details.context_truncation_applied
    elif "truncation_actions_taken" in details.model_fields_set:
        truncation = bool(details.truncation_actions_taken.get("details"))
    evidence = details.preparation_evidence
    if (
        evidence is not None and context is details.prepared_messages
        and len(evidence.sources) == len(evidence._message_objects) == len(context)
        and all(original is current for original, current in zip(evidence._message_objects, context, strict=True))
    ):
        return budget, truncation, evidence
    return budget, truncation, None


def capture_context_packing(context, details, *, manifest=None) -> ContextPacking | None:
    if manifest is not None:
        budget, truncation, preparation = manifest.estimated_budget, manifest.truncation_observed, manifest.preparation
        if preparation is not None:
            return ContextPacking(budget, truncation, preparation.source_counts, preparation.changes)
    else:
        budget, truncation, evidence = _packing_evidence(context, details)
        if evidence is not None:
            return ContextPacking(budget, truncation, tuple(sorted(Counter(evidence.sources).items())), evidence.changes)
    if budget or truncation is not None:
        return ContextPacking(budget, truncation)
    return None


def capture_context(policy: AttemptContextPolicy, context, tools, details) -> ContextManifest:
    hashes = _Fingerprints(policy.key)
    message_count, message_indices, omitted_messages = _selection(context, MAX_MESSAGES)
    if tools is None:
        tools = ()
    tool_count, tool_indices, omitted_tools = _selection(tools, MAX_TOOLS)
    budget, truncation, evidence = _packing_evidence(context, details)
    preparation = None
    handoffs = {}
    prepared_text = ()
    prepared_feedback = ()
    prepared_history = ()
    if evidence is not None:
        preparation = PreparationShape(
            tuple(sorted(Counter(evidence.sources).items())),
            tuple(evidence.sources[index] for index in message_indices),
            evidence.changes,
        )
        if policy.text_probe is not None:
            prepared_text = _match_prepared_text(policy, context, evidence.sources)
        if policy.feedback_probes:
            prepared_feedback = _match_prepared_feedback(policy, context)
        for key, label in (("history_handoff", "compacted_history"),
                           ("active_history_handoff", "compacted_active_history")):
            if key not in evidence._handoffs or evidence.sources.count(label) != 1:
                continue
            start, end, note, _ = evidence._handoffs[key]
            index = evidence.sources.index(label)
            actual = context[index]
            if (actual.id, actual.role, actual.content) != (note.id, note.role, note.content) or _message_calls(actual):
                continue
            if identity := _identity(hashes.key, b"message-id", note.id):
                handoffs[key] = HandoffShape(start, end, index + 1, identity)
        if policy.history_probes:
            prepared_history = _match_prepared_history(policy, context, evidence, handoffs)
    return ContextManifest(
        message_count, tool_count, _messages(context, message_indices, hashes),
        _tools(tools, tool_indices, hashes, policy.public_tool_names),
        omitted_messages, omitted_tools, budget, truncation, preparation, handoffs.get("history_handoff"),
        prepared_text, prepared_feedback, prepared_history, active_history_handoff=handoffs.get("active_history_handoff"),
    )
