"""Message-list utilities for provider-safe context pruning."""

from __future__ import annotations

from collections import Counter
from collections.abc import Callable, Iterator, Sequence
from copy import copy
from typing import Any, Literal, TypeVar

T = TypeVar("T")
ToolPairRepair = Literal["orphan_result", "request_repaired"]


def sanitize_tool_message_pairs(
    messages: Sequence[T],
    *,
    on_repair: Callable[[int, ToolPairRepair], None] | None = None,
) -> list[T]:
    """Remove or repair invalid tool-call history after context pruning.

    Provider-native tool calling generally requires each retained assistant
    ``tool_calls`` entry to be followed by exactly one retained ``tool`` result
    with a matching ``tool_call_id``. Compression and truncation can drop one
    side of that pair. This helper removes orphan tool results and strips
    dangling assistant tool calls while preserving normal message content.
    """
    sanitized: list[T] = []
    index = 0
    while index < len(messages):
        request_index = index
        request = messages[index]
        index += 1
        if _is_tool_result_message(request):
            if on_repair is not None:
                on_repair(request_index, "orphan_result")
            continue
        calls = _tool_calls_from_message(request)
        if not calls:
            sanitized.append(request)
            continue
        if _normalized_role(request) not in (None, "assistant"):
            sanitized.append(_without_tool_calls(request))
            if on_repair is not None:
                on_repair(request_index, "request_repaired")
            continue

        # A wire ID belongs to this assistant's immediately following result group.
        # The next user or assistant message ends it, even if pruning lost a reply.
        ids = [_string_field(call, "id", "tool_call_id", "call_id") for call in calls]
        expected = Counter(ids)
        replies = []
        matched = set()
        while index < len(messages) and _is_tool_result_message(messages[index]):
            reply = messages[index]
            call_id = _string_field(reply, "tool_call_id", "call_id", "id")
            if call_id and expected[call_id] == 1 and call_id not in matched:
                matched.add(call_id)
                replies.append(reply)
            elif on_repair is not None:
                on_repair(index, "orphan_result")
            index += 1

        retained = [call for call, call_id in zip(calls, ids, strict=True) if call_id in matched]
        if len(retained) == len(calls):
            sanitized.append(request)
        elif retained:
            sanitized.append(_with_tool_calls(request, retained))
        else:
            sanitized.append(_without_tool_calls(request))
        if len(retained) < len(calls) and on_repair is not None:
            on_repair(request_index, "request_repaired")
        sanitized.extend(replies)

    return sanitized


def tool_exchange_spans(messages: Sequence[Any]) -> Iterator[tuple[int, int]]:
    """Yield budget units in transcript order, including complete native groups."""
    start = 0
    while start < len(messages):
        end = start + 1
        request = messages[start]
        if _normalized_role(request) in (None, "assistant") and _tool_calls_from_message(request):
            while end < len(messages) and _is_tool_result_message(messages[end]):
                end += 1
        yield start, end
        start = end


def is_native_tool_message(message: Any) -> bool:
    return _is_tool_result_message(message) or bool(_tool_calls_from_message(message))


def _with_tool_calls(message: T, tool_calls: list[Any]) -> T:
    if isinstance(message, dict):
        copied = dict(message)
        if "tool_calls" in copied:
            copied["tool_calls"] = tool_calls
        else:
            metadata = dict(copied.get("metadata") or {})
            metadata["tool_calls"] = tool_calls
            copied["metadata"] = metadata
        return copied  # type: ignore[return-value]

    # First-class ``tool_calls`` field (e.g. llmcore Message) takes precedence
    # over the legacy ``metadata["tool_calls"]`` channel.
    if getattr(message, "tool_calls", None) is not None:
        if hasattr(message, "model_copy"):
            return message.model_copy(update={"tool_calls": tool_calls})  # type: ignore[return-value]
        message = copy(message)
        message.tool_calls = tool_calls  # type: ignore[attr-defined]
        return message

    metadata = getattr(message, "metadata", None)
    if isinstance(metadata, dict):
        new_metadata = dict(metadata)
        new_metadata["tool_calls"] = tool_calls
        if hasattr(message, "model_copy"):
            return message.model_copy(update={"metadata": new_metadata})  # type: ignore[return-value]
        message = copy(message)
        message.metadata = new_metadata  # type: ignore[attr-defined]
    return message


def _without_tool_calls(message: T) -> T:
    if isinstance(message, dict):
        copied = dict(message)
        copied.pop("tool_calls", None)
        if isinstance(copied.get("metadata"), dict):
            metadata = dict(copied["metadata"])
            metadata.pop("tool_calls", None)
            copied["metadata"] = metadata
        return copied  # type: ignore[return-value]

    updates: dict[str, Any] = {}
    if getattr(message, "tool_calls", None) is not None:
        updates["tool_calls"] = None
    metadata = getattr(message, "metadata", None)
    if isinstance(metadata, dict) and "tool_calls" in metadata:
        new_metadata = dict(metadata)
        new_metadata.pop("tool_calls", None)
        updates["metadata"] = new_metadata
    if updates:
        if hasattr(message, "model_copy"):
            return message.model_copy(update=updates)  # type: ignore[return-value]
        message = copy(message)
        for name, value in updates.items():
            setattr(message, name, value)
    return message


def _tool_calls_from_message(message: Any) -> list[Any]:
    tool_calls = _field(message, "tool_calls")
    if tool_calls is None:
        metadata = _field(message, "metadata", default={})
        if isinstance(metadata, dict):
            tool_calls = metadata.get("tool_calls")
    if not isinstance(tool_calls, list | tuple):
        return []
    return [call for call in tool_calls if isinstance(call, dict)]


def _is_tool_result_message(message: Any) -> bool:
    role = _normalized_role(message)
    if role == "tool":
        return True
    item_type = _string_field(message, "type", "kind")
    return item_type in {"tool_result", "activity_result"}


def _normalized_role(message: Any) -> str | None:
    role = _field(message, "role")
    if role is None:
        return None
    value = getattr(role, "value", role)
    return str(value).lower()


def _string_field(value: Any, *names: str) -> str | None:
    result = _field(value, *names)
    if result is None:
        return None
    text = str(result).strip()
    return text or None


def _field(value: Any, *names: str, default: Any = None) -> Any:
    for name in names:
        if isinstance(value, dict) and name in value:
            return value[name]
        if hasattr(value, name):
            return getattr(value, name)
    metadata = None
    if isinstance(value, dict):
        metadata = value.get("metadata")
    elif hasattr(value, "metadata"):
        metadata = value.metadata
    if isinstance(metadata, dict):
        for name in names:
            if name in metadata:
                return metadata[name]
    return default


__all__ = ["sanitize_tool_message_pairs"]
