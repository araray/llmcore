"""Verified, preparation-only replacement of an interval of saved messages."""

from __future__ import annotations

import hashlib
import json
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass, field

from llmcore.context.messages import sanitize_tool_message_pairs, tool_exchange_spans
from llmcore.context.tool_feedback import response_tool_calls
from llmcore.exceptions import ContextError
from llmcore.models import ChatSession, Message, Role

MAX_HANDOFF_BYTES = 65_536


@dataclass(frozen=True, slots=True)
class HistoryHandoff:
    """Literal handoff text and the saved message occurrences it replaces."""

    source_message_ids: tuple[str, ...]
    source_digest: str
    text: str = field(repr=False)
    version: int = 1


@dataclass(frozen=True, slots=True)
class ToolResultProjection:
    """Replace the text of one verified native result for this request."""

    message_id: str
    source_digest: str
    text: str = field(repr=False)


def history_handoff_digest(messages: Sequence[Message]) -> str:
    """Hash the ordered v1 JSON projection, excluding cached token counts."""
    digest = hashlib.sha256(b"[")
    for index, message in enumerate(messages):
        if index:
            digest.update(b",")
        digest.update(_canonical_bytes(message.model_dump(mode="json", exclude={"tokens"})))
    digest.update(b"]")
    return "sha256:" + digest.hexdigest()


def _canonical_bytes(value: object) -> bytes:
    encoded = json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return encoded.encode("utf-8")


def history_handoff_identity(handoff: HistoryHandoff) -> str:
    """Identify the exact replacement within a verified local preparation."""
    return "history_handoff_" + hashlib.sha256(
        _canonical_bytes([handoff.version, handoff.source_digest, handoff.text])
    ).hexdigest()


@dataclass(frozen=True, slots=True)
class ResolvedHistoryHandoff:
    """Call-local positions resolved against the session before admitting new input."""

    start: int
    end: int
    message: Message = field(repr=False)


def resolve_history_handoff(session: ChatSession, handoff: HistoryHandoff) -> ResolvedHistoryHandoff:
    """Resolve the source on the original transcript before adding any new messages."""
    if not isinstance(handoff, HistoryHandoff) or type(handoff.version) is not int or handoff.version != 1:
        raise ContextError("Unsupported history handoff contract")
    ids = handoff.source_message_ids
    if not isinstance(ids, tuple) or not ids or any(not isinstance(key, str) or not key for key in ids):
        raise ContextError("History handoff needs a tuple of source message IDs")
    if len(set(ids)) != len(ids):
        raise ContextError("History handoff repeats source message IDs")
    content = handoff.text
    if not isinstance(content, str) or not content.strip() or len(content) > MAX_HANDOFF_BYTES:
        raise ContextError("History handoff needs bounded, nonempty text")
    try:
        size = len(content.encode("utf-8"))
    except UnicodeError:
        raise ContextError("History handoff text must be valid UTF-8") from None
    if size > MAX_HANDOFF_BYTES:
        raise ContextError("History handoff text exceeds its byte limit")

    messages = session.messages
    counts = Counter(message.id for message in messages)
    start = next((index for index, message in enumerate(messages) if message.id == ids[0]), None)
    if start is None or any(counts[key] != 1 for key in ids):
        raise ContextError("History handoff sources are absent or ambiguous")
    end = start + len(ids)
    covered = messages[start:end]
    if tuple(message.id for message in covered) != ids:
        raise ContextError("History handoff sources must be contiguous and ordered")
    if any(message.role not in (Role.USER, Role.ASSISTANT, Role.TOOL) for message in covered):
        raise ContextError("History handoff cannot replace authority messages")
    for first, last in tool_exchange_spans(messages):
        if first < start < last or first < end < last:
            raise ContextError("History handoff cuts through a native tool exchange")
        if first >= end:
            break
    _verify_covered_exchanges(covered)
    try:
        source_digest = history_handoff_digest(covered)
    except (TypeError, ValueError):
        raise ContextError("History handoff source is not serializable") from None
    if handoff.source_digest != source_digest:
        raise ContextError("History handoff source digest changed")
    message_id = history_handoff_identity(handoff)
    if message_id in counts:
        raise ContextError("History handoff message identity already exists in the transcript")
    return ResolvedHistoryHandoff(start, end, Message(
        id=message_id, session_id=session.id, role=Role.ASSISTANT, content=content,
        timestamp=covered[0].timestamp,
    ))


def resolve_history_handoffs(
    session: ChatSession, history: HistoryHandoff | None, active: HistoryHandoff | None,
) -> tuple[ResolvedHistoryHandoff | None, ResolvedHistoryHandoff | None]:
    """Verify both intervals against the same saved transcript."""
    prior = resolve_history_handoff(session, history) if history is not None else None
    current = resolve_history_handoff(session, active) if active is not None else None
    if current is not None:
        if prior is not None and prior.end >= current.start:
            raise ContextError("History handoffs overlap, are out of order, or cover the active task")
        if not current.start or session.messages[current.start - 1].role != Role.USER:
            raise ContextError("The active history handoff must start immediately after its saved user task")
    return prior, current


def project_tool_result_history(
    messages: list[Message], projections: tuple[ToolResultProjection, ...], *, protected_ids: set[str],
    required_projections: tuple[ToolResultProjection, ...] = (), required_result_ids: tuple[str, ...] = (),
) -> list[Message]:
    """Verify occurrence and native pairing, then copy the history for request preparation."""
    if not isinstance(projections, tuple) or not isinstance(required_projections, tuple) or any(
        not isinstance(item, ToolResultProjection) or not isinstance(item.message_id, str) or not item.message_id
        or not isinstance(item.text, str)
        for item in (*projections, *required_projections)
    ):
        raise ContextError("Tool result projections need a tuple of identified text replacements")
    pending = {item.message_id: item for item in (*projections, *required_projections)}
    if len(pending) != len(projections) + len(required_projections):
        raise ContextError("Tool result projections repeat an occurrence")
    if any(item.message_id in required_result_ids for item in projections) or pending.keys() & protected_ids:
        raise ContextError("Tool result projections overlap mandatory feedback or a history handoff")
    if any(item.message_id not in required_result_ids for item in required_projections):
        raise ContextError("Required staged projections need mandatory result occurrences")
    if not pending:
        return messages

    counts = Counter(message.id for message in messages)
    if any(counts[key] != 1 for key in pending):
        raise ContextError("Tool result projection sources are absent or ambiguous")
    prepared = [message.model_copy(deep=True) for message in messages]
    for start, end in tool_exchange_spans(messages):
        if end - start < 2:
            continue
        positions = [index for index in range(start + 1, end) if messages[index].id in pending]
        if not positions:
            continue
        _verify_covered_exchanges(messages[start:end], purpose="Tool result projection")
        for index in positions:
            result = messages[index]
            replacement = pending.pop(result.id)
            try:
                if replacement.source_digest != history_handoff_digest((result,)):
                    raise ContextError("Tool result projection source digest changed")
                replacement.text.encode("utf-8")
            except (TypeError, ValueError):
                raise ContextError("Tool result projection text or source is not valid UTF-8") from None
            prepared[index].content = replacement.text
            prepared[index].tokens = None
        if not pending:
            return prepared
    raise ContextError("Tool result projections require complete saved native exchanges")


def _verify_covered_exchanges(messages: list[Message], *, purpose: str = "History handoff") -> None:
    def reject_repair(*_):
        raise ContextError(f"{purpose} includes an incomplete native tool exchange")

    sanitize_tool_message_pairs(messages, on_repair=reject_repair)
    for message in messages:
        calls = message.tool_calls if message.tool_calls is not None else message.metadata.get("tool_calls")
        if calls and response_tool_calls({"message": {"tool_calls": calls}}) is None:
            raise ContextError(f"{purpose} includes an invalid native tool request")
