"""Reconcile a native feedback turn with the assistant request saved before execution."""

from __future__ import annotations

import json
from copy import deepcopy
from typing import Any

from llmcore.models import Message


def _unique_fields(pairs: list[tuple[str, Any]]) -> dict:
    fields = dict(pairs)
    if len(fields) != len(pairs):
        raise ValueError("Repeated tool argument field")
    return fields


def _canonical_calls(raw: Any) -> list[dict] | None:
    """Recognize complete native function groups with provider-issued IDs."""
    if not isinstance(raw, list) or not raw:
        return None
    seen = set()
    calls = []
    for call in raw:
        if not isinstance(call, dict) or call.get("type", "function") != "function":
            return None
        call_id, function = call.get("id"), call.get("function")
        if not isinstance(call_id, str) or not call_id.strip() or call_id in seen:
            return None
        if not isinstance(function, dict):
            return None
        name, arguments = function.get("name"), function.get("arguments")
        if not isinstance(name, str) or not name.strip():
            return None
        try:
            if isinstance(arguments, str):
                arguments = json.loads(arguments, object_pairs_hook=_unique_fields)
            if not isinstance(arguments, dict):
                return None
            encoded = json.dumps(arguments, sort_keys=True, separators=(",", ":"), allow_nan=False)
        except (TypeError, ValueError, RecursionError):
            return None
        calls.append(
            {"id": call_id, "type": "function", "function": {"name": name, "arguments": encoded}}
        )
        seen.add(call_id)
    return calls


def response_tool_calls(response: Any) -> list[dict] | None:
    """Read the ordinary function envelope. Other response formats use caller-built feedback."""
    if not isinstance(response, dict):
        return None
    message = response.get("message")
    if not message:
        choices = response.get("choices")
        if isinstance(choices, list) and choices and isinstance(choices[0], dict):
            message = choices[0].get("message")
    if not isinstance(message, dict) or message.get("role", "assistant") != "assistant":
        return None
    raw = message.get("tool_calls")
    normalized = _canonical_calls(raw)
    if normalized is None:
        return None
    # Keep the provider's argument bytes and any native function annotations.
    # Adapters that return a parsed argument object need the wire string.
    saved = deepcopy(raw)
    for call, canonical in zip(saved, normalized, strict=True):
        call.setdefault("type", "function")
        if not isinstance(call["function"]["arguments"], str):
            call["function"]["arguments"] = canonical["function"]["arguments"]
    return saved


def reconcile_feedback(history: list[Message], extras: list[Message]) -> list[Message]:
    """Acknowledge a persisted request exactly once, preserving its text, identity and usage."""
    if not extras:
        return extras
    first = extras[0]
    request = history[-1] if history else None
    if not request or request.role != "assistant" or not request.tool_calls:
        if first.role == "tool":
            raise ValueError("Feedback has no pending native tool request")
        return extras
    if first.role != "tool" and not (first.role == "assistant" and first.tool_calls):
        return extras
    calls = _canonical_calls(request.tool_calls)
    if calls is None:
        raise ValueError("Feedback references an invalid saved native tool request")
    replies = extras
    if first.role == "assistant":
        if calls != _canonical_calls(first.tool_calls):
            raise ValueError("Feedback differs from the saved native tool request")
        if (first.content and first.content != request.content) or first.metadata:
            raise ValueError("Feedback echo must preserve the saved assistant message")
        replies = extras[1:]
    expected = {call["id"] for call in calls}
    received = {reply.tool_call_id for reply in replies if reply.role == "tool"}
    if len(replies) != len(expected) or received != expected:
        raise ValueError("Feedback requires one result for each saved native tool call")
    return replies
