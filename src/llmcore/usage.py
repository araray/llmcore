"""Per-call token-usage reporting for :meth:`llmcore.LLMCore.chat_with_usage`.

This module defines :class:`ChatUsage`, the small, immutable value object
returned alongside the assistant text by :meth:`LLMCore.chat_with_usage`.
It exposes the token counts that ``llmcore`` already computes internally
during a non-streaming ``chat()`` call (see
:class:`llmcore.models.ContextPreparationDetails`) so that *callers* can
meter usage without enabling session persistence.

Design notes:
    * **Additive / opt-in.** ``ChatUsage`` is a brand-new public type; the
      existing ``chat() -> str`` contract is untouched. Nothing in
      ``llmcore`` depends on this module, so the framework stays a clean,
      general-purpose library (no inversion of dependencies, no coupling
      to any downstream consumer).
    * **Dual naming.** Convergence's metering bridge (and other callers)
      prefer ``tokens_in`` / ``tokens_out``; ``llmcore``'s own
      introspection model uses ``prompt_tokens`` / ``completion_tokens``.
      ``ChatUsage`` carries the latter as fields and exposes the former as
      read-only aliases, so it is a drop-in for either convention.
    * **Graceful degradation.** When usage is unavailable (e.g. the
      per-call introspection details were never cached), every count is
      ``None``; downstream meters treat that as a no-op rather than
      recording a zero-token event.

References:
    Convergence v0.9 Spec — Part 3 §3.2 (the llmcore token-usage
    dependency; "Option A — usage-returning call"), §3.2.3 (the
    ``Usage(tokens_in, tokens_out)`` shape the bridge consumes).
"""

from __future__ import annotations

import hashlib
import json
from collections import Counter
from dataclasses import dataclass
from itertools import pairwise, takewhile

from .models import ContextPreparationDetails

__all__ = ["ChatUsage", "ObservedToolResult"]


def reported_reasoning_tokens(usage: dict, completion_tokens: int) -> int | None:
    """Read a measured reasoning subset of a provider completion total."""
    details = usage.get("completion_tokens_details")
    reasoning = details.get("reasoning_tokens") if isinstance(details, dict) else None
    return reasoning if type(reasoning) is int and 0 <= reasoning <= min(completion_tokens, 2**63 - 1) else None


def reported_cache_read_tokens(usage: dict) -> int | None:
    """Read a provider's reported prompt cache-hit count, including zero."""
    details = usage.get("prompt_tokens_details")
    cached = details.get("cached_tokens") if isinstance(details, dict) else None
    if cached is None:
        cached = usage.get("prompt_cache_hit_tokens", usage.get("cache_read_input_tokens"))
    return cached if type(cached) is int and 0 <= cached <= 2**63 - 1 else None


@dataclass(frozen=True, slots=True)
class ObservedToolResult:
    """One requested text result observed on the completing adapter's request path."""

    message_id: str
    request_id: str
    call_id: str
    content_sha256: str


def tool_result_ids(ids: tuple[str, ...]) -> frozenset[str]:
    if not isinstance(ids, (list, tuple)) or any(not isinstance(key, str) or not key for key in ids):
        raise ValueError("observe_tool_results requires a sequence of message IDs")
    return frozenset(ids)


@dataclass(slots=True)
class NativeToolResultCapture:
    """Compare prepared identities with one native SDK request body."""

    details: ContextPreparationDetails
    requested: frozenset[str]
    results: tuple[ObservedToolResult, ...] | None = None

    def observe(self, wire_messages: list[dict]) -> None:
        self.results = observed_tool_results(self.details, self.requested, wire_messages=wire_messages)

    def observe_openai_responses(self, body: dict) -> None:
        """Verify the stateless Responses projection, including opaque reasoning items."""
        from .providers.openai_responses import messages_to_input

        instructions, items = messages_to_input(self.details.prepared_messages)
        if (body.get("instructions") == instructions
                and json.dumps(body["input"], sort_keys=True) == json.dumps(items, sort_keys=True)):
            self.results = observed_tool_results(self.details, self.requested)
        else:
            self.results = ()

    def observe_anthropic_messages(self, wire_messages: list[dict]) -> None:
        """Match local text results to unique, adjacent native Messages pairs."""
        uses = Counter()
        results = Counter()
        blocks = []
        for message in wire_messages:
            content = message.get("content")
            content = content if isinstance(content, list) and all(isinstance(block, dict) for block in content) else []
            role = message.get("role")
            blocks.append((role, content))
            if role == "assistant":
                uses.update(block["id"] for block in content
                            if block.get("type") == "tool_use" and isinstance(block.get("id"), str))
            elif role == "user":
                results.update(block["tool_use_id"] for block in content
                               if block.get("type") == "tool_result" and isinstance(block.get("tool_use_id"), str))

        paired = {}
        for (role, calls), (next_role, feedback) in pairwise(blocks):
            if (role, next_role) != ("assistant", "user"):
                continue
            by_call = {block["id"]: block for block in calls
                       if block.get("type") == "tool_use" and isinstance(block.get("id"), str)}
            for block in takewhile(lambda part: part.get("type") == "tool_result", feedback):
                call_id = block.get("tool_use_id")
                if isinstance(call_id, str) and uses[call_id] == results[call_id] == 1 and call_id in by_call:
                    paired[call_id] = (calls, by_call[call_id], block)

        original = {message.id: message for message in self.details.prepared_messages}
        verified = []
        for result in observed_tool_results(self.details, self.requested):
            if result.call_id not in paired:
                continue
            calls, call, feedback = paired[result.call_id]
            source = original[result.message_id]
            if (feedback.get("content") == source.content
                    and feedback.get("is_error", False) is bool(source.metadata.get("is_error"))
                    and _matches_anthropic_call(original[result.request_id], calls, call)):
                verified.append(result)
        self.results = tuple(verified)


def _matches_anthropic_call(original, blocks, call):
    if native := original.metadata.get("anthropic_content"):
        return json.dumps(native, sort_keys=True) == json.dumps(blocks, sort_keys=True)
    tool = next((item for item in original.tool_calls if item.get("id") == call["id"]), {})
    function = tool.get("function") or {}
    arguments = function.get("arguments", "{}")
    try:
        expected = json.loads(arguments) if isinstance(arguments, str) else arguments
    except (ValueError, RecursionError):
        return False
    return (function.get("name") == call.get("name")
            and json.dumps(expected, sort_keys=True) == json.dumps(call.get("input"), sort_keys=True))


def observed_tool_results(
    details: ContextPreparationDetails | None, message_ids: frozenset[str], *,
    wire_messages: list[dict] | None = None,
) -> tuple[ObservedToolResult, ...]:
    """Fingerprint only unambiguous IDs from the selected completion."""
    if not message_ids or details is None:
        return ()
    prepared = details.prepared_messages
    if wire_messages is not None and (
        len(wire_messages) != len(prepared)
        or any(
            wire.get("role") != message.role
            or (message.role == "tool" and wire.get("tool_call_id") != message.tool_call_id)
            for wire, message in zip(wire_messages, prepared)
        )
    ):
        return ()
    found: dict[str, ObservedToolResult | None] = {}
    request_id = None
    calls: set[str] = set()
    for position, message in enumerate(prepared):
        wire = wire_messages[position] if wire_messages is not None else None
        if message.role != "tool":
            request_id = None
            calls.clear()
            if (
                message.role == "assistant" and message.tool_calls
                and (wire is None or wire.get("tool_calls") == message.tool_calls)
            ):
                ids = [call.get("id") for call in message.tool_calls]
                if all(isinstance(key, str) and key for key in ids) and len(set(ids)) == len(ids):
                    request_id = message.id
                    calls.update(ids)
        call_id = message.tool_call_id
        paired = message.role == "tool" and call_id in calls
        if paired:
            calls.remove(call_id)
        if message.id not in message_ids:
            continue
        if (
            message.id in found or not paired or not isinstance(message.content, str)
            or (wire is not None and wire.get("content") != message.content)
        ):
            found[message.id] = None
        else:
            found[message.id] = ObservedToolResult(
                message.id, request_id, call_id, hashlib.sha256(message.content.encode()).hexdigest()
            )
    return tuple(result for result in found.values() if result is not None)


def _as_int_or_none(value: object) -> int | None:
    """Coerce a token count to ``int`` or ``None``.

    ``llmcore`` reports token counts as ``int`` (including a legitimate
    ``0`` for an empty completion). Anything that is ``None`` or not
    int-coercible degrades to ``None`` so a single malformed field maps to
    "no usage reported" rather than raising.

    Args:
        value: A candidate token count (``int``, ``None``, or other).

    Returns:
        The value as an ``int``, or ``None`` if it is ``None`` /
        non-coercible.
    """
    if value is None:
        return None
    if isinstance(value, int):  # also normalises bool -> 0/1
        return int(value)
    if isinstance(value, (str, float)):
        try:
            return int(value)
        except (TypeError, ValueError):
            return None
    return None


@dataclass(frozen=True)
class ChatUsage:
    """Token usage for a single buffered or metered streaming completion.

    All counts are post-fallback / as-served: they describe the model that
    actually produced the response, not any requested-but-unavailable one.

    Attributes:
        prompt_tokens: Tokens in the prepared prompt/context, or ``None``
            when usage is unavailable.
        completion_tokens: Tokens in the assistant response, or ``None``.
        total_tokens: ``prompt_tokens + completion_tokens`` as computed by
            ``llmcore``, or ``None``.
        provider: The provider name that served the call (e.g.
            ``"openai"``), or ``None``.
        model: The selected model identifier, or ``None``.
        reported_model: Model string from this response payload when supplied by the adapter.
        configured_instance: Configured dispatch name of the serving adapter, when addressable.
        assistant_message_id: ID of the assistant message saved by this particular call.
        tool_results: Fingerprints for explicitly requested results present in this call.
        adapter_provider: Native model namespace of the serving adapter when reported.
        pool: Explicit guarded pool that admitted the serving route, when used.
        spend_attempt_id: Reservation ID for a guarded pool member or a managed OpenRouter completion.
        destination_revision: Opaque revision verified at the native guarded send boundary.
        provider_usage: Call-local normalized wire usage, independent of local context counts.
        openrouter_spend: Verified OpenRouter generation fingerprint and ledger charge.
        finish_reason: Terminal stop or length reason from a single buffered choice or a verified
            managed OpenRouter text reply, when available.
    """

    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    total_tokens: int | None = None
    provider: str | None = None
    model: str | None = None
    reported_model: str | None = None
    configured_instance: str | None = None
    assistant_message_id: str | None = None
    tool_results: tuple[ObservedToolResult, ...] = ()
    adapter_provider: str | None = None
    pool: str | None = None
    spend_attempt_id: str | None = None
    destination_revision: str | None = None
    provider_usage: dict[str, int | bool | float] | None = None
    openrouter_spend: dict[str, str] | None = None
    finish_reason: str | None = None

    @property
    def tokens_in(self) -> int | None:
        """Alias for :attr:`prompt_tokens` (caller-side naming)."""
        return self.prompt_tokens

    @property
    def tokens_out(self) -> int | None:
        """Alias for :attr:`completion_tokens` (caller-side naming)."""
        return self.completion_tokens

    @property
    def is_available(self) -> bool:
        """``True`` when at least one of the token counts is present.

        Meters can branch on this to decide whether to record an event;
        when ``False`` the call should be treated as un-metered.
        """
        return self.prompt_tokens is not None or self.completion_tokens is not None

    @classmethod
    def from_context_details(
        cls, details: ContextPreparationDetails | None, *, reported_model: str | None = None,
        configured_instance: str | None = None, assistant_message_id: str | None = None,
        adapter_provider: str | None = None,
    ) -> "ChatUsage":
        """Build a :class:`ChatUsage` from per-call introspection details.

        Args:
            details: The :class:`~llmcore.models.ContextPreparationDetails`
                cached by a non-streaming ``chat()`` call, or ``None`` when
                no such record exists.

        Returns:
            A populated :class:`ChatUsage` when ``details`` is present, or
            an all-``None`` instance (graceful no-op) when it is ``None``.
        """
        if details is None:
            return cls(reported_model=reported_model, configured_instance=configured_instance,
                       assistant_message_id=assistant_message_id, adapter_provider=adapter_provider)
        provider = getattr(details, "provider", None)
        model = getattr(details, "model", None)
        return cls(
            prompt_tokens=_as_int_or_none(getattr(details, "prompt_tokens", None)),
            completion_tokens=_as_int_or_none(
                getattr(details, "completion_tokens", None)
            ),
            total_tokens=_as_int_or_none(getattr(details, "total_tokens", None)),
            provider=provider or None,
            model=model or None,
            reported_model=reported_model,
            configured_instance=configured_instance,
            assistant_message_id=assistant_message_id,
            adapter_provider=adapter_provider,
        )
