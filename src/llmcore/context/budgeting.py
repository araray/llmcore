"""Prompt budget helpers for provider context assembly.

The helpers in this module intentionally live in LLMCore because provider
context windows, output reserves, and tool schema payloads are LLM-facing
concerns. Configuration packages should only supply values.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING, Any, Literal, Sequence

from llmcore.tokens import TokenCounter, get_counter

if TYPE_CHECKING:
    from llmcore.models import Message
    from llmcore.providers.base import BaseProvider


@dataclass(frozen=True, slots=True)
class ContextReserves:
    """Default output reserve and safety margin for one chat preparation."""

    reserved_response_tokens: int
    safety_margin_tokens: int

    def __post_init__(self) -> None:
        if any(type(value) is not int or not 0 <= value < 2**53 for value in self.to_record().values()):
            raise ValueError("Context reserves must be bounded nonnegative integers")

    def to_record(self) -> dict[str, int]:
        return {
            "reserved_response_tokens": self.reserved_response_tokens,
            "safety_margin_tokens": self.safety_margin_tokens,
        }


@dataclass(frozen=True)
class ContextBudget:
    """Token budget split between prompt payload and non-message reserves."""

    context_window_tokens: int
    reserved_output_tokens: int = 0
    tool_schema_tokens: int = 0
    safety_margin_tokens: int = 0

    @property
    def reserved_non_prompt_tokens(self) -> int:
        """Tokens reserved for output, tool schemas, and safety margin."""
        return (
            self.reserved_output_tokens
            + self.tool_schema_tokens
            + self.safety_margin_tokens
        )

    @property
    def prompt_tokens_available(self) -> int:
        """Tokens available for chat messages or synthesized prompt context."""
        return max(0, self.context_window_tokens - self.reserved_non_prompt_tokens)

    @property
    def reserve_overflow_tokens(self) -> int:
        """How many reserve tokens exceed the model context window."""
        return max(0, self.reserved_non_prompt_tokens - self.context_window_tokens)

    @property
    def reserve_overflows_context(self) -> bool:
        """Whether reserves alone exceed the model context window."""
        return self.reserve_overflow_tokens > 0

    def to_dict(self) -> dict[str, int | bool]:
        """Return a JSON-safe diagnostic representation."""
        return {
            "context_window_tokens": self.context_window_tokens,
            "reserved_output_tokens": self.reserved_output_tokens,
            "tool_schema_tokens": self.tool_schema_tokens,
            "safety_margin_tokens": self.safety_margin_tokens,
            "reserved_non_prompt_tokens": self.reserved_non_prompt_tokens,
            "prompt_tokens_available": self.prompt_tokens_available,
            "reserve_overflow_tokens": self.reserve_overflow_tokens,
            "reserve_overflows_context": self.reserve_overflows_context,
        }


@dataclass(frozen=True, slots=True)
class ContextWindowEvidence:
    """The window selected for one preparation and its source."""

    tokens: int
    source: Literal[
        "provider_catalog", "provider_cache", "configured_fallback", "model_card",
        "default_fallback", "adapter_limit", "guarded_input", "provider_tokenizer",
    ]
    discovery: Literal["advertised", "unavailable", "missing_model", "missing_window", "not_requested"] = "not_requested"

    def to_record(self) -> dict[str, int | str]:
        return {"tokens": self.tokens, "source": self.source, "discovery": self.discovery}


@dataclass(frozen=True, slots=True)
class RenderedChatTokenCount:
    """The serving backend's prompt token count and total context window."""

    input_tokens: int
    context_window: int


@dataclass(frozen=True, slots=True)
class RenderedChatWindow:
    """Serving measurements bound to a particular in-process adapter and model."""

    measurement: RenderedChatTokenCount
    model: str
    instance: str
    _provider: BaseProvider = field(repr=False)
    _destination_revision: str = field(repr=False)
    _input_revision: str | None = field(default=None, repr=False)
    uses_measured_input: bool = False

    def for_exact_input(self) -> RenderedChatWindow | None:
        """Require the measured payload, including its serving template and schema."""
        return replace(self, uses_measured_input=True) if self._input_revision is not None else None

    def require_input(self, messages: list[Message], *, response_format: dict[str, Any] | None) -> int:
        identity = getattr(self._provider, "rendered_chat_input_identity", None)
        if (not self.uses_measured_input or not self._input_revision or not callable(identity)
                or identity(messages, self.model, response_format) != self._input_revision):
            raise ValueError("Prepared messages or response schema differ from the measured chat input")
        count = self.measurement.input_tokens
        if type(count) is not int or count < 0:
            raise ValueError("The rendered input count must be a nonnegative integer")
        return count

    @staticmethod
    def require_bounded_generation(options: dict[str, Any], reserved: int) -> None:
        allowed = {
            "response_format", "max_tokens", "max_completion_tokens", "thinking_token_budget",
            "temperature", "top_p", "top_k", "min_p", "seed", "stop",
            "frequency_penalty", "presence_penalty", "repetition_penalty",
        }
        if options.keys() - allowed:
            raise ValueError("Chat options could change the measured input")
        caps = [options[name] for name in ("max_tokens", "max_completion_tokens") if name in options]
        if len(caps) != 1 or type(caps[0]) is not int or not 0 < caps[0] <= reserved:
            raise ValueError("Measured input requires one output cap within its reserved generation budget")

    def require(self, provider: BaseProvider, model: str, instance: str | None) -> int:
        if (provider is not self._provider or model != self.model or instance != self.instance
                or provider.chat_destination_revision() != self._destination_revision):
            raise ValueError("The rendered context window belongs to a different deployment or model")
        limit = self.measurement.context_window
        if type(limit) is not int or limit <= 0:
            raise ValueError("The rendered context window must be a positive integer")
        return limit


def build_context_budget(
    *,
    context_window_tokens: int,
    reserved_output_tokens: int = 0,
    tool_schema_tokens: int = 0,
    safety_margin_tokens: int = 0,
) -> ContextBudget:
    """Build a normalized context budget from possibly untrusted inputs."""
    return ContextBudget(
        context_window_tokens=_nonnegative_int(context_window_tokens),
        reserved_output_tokens=_nonnegative_int(reserved_output_tokens),
        tool_schema_tokens=_nonnegative_int(tool_schema_tokens),
        safety_margin_tokens=_nonnegative_int(safety_margin_tokens),
    )


def validate_response_token_reserve(value: int | None) -> None:
    """Reject malformed explicit reserves before preparing a request."""
    if value is not None and (type(value) is not int or value <= 0):
        raise ValueError("response_token_reserve must be a positive integer")


def estimate_tool_schema_tokens(
    tools: Sequence[Any] | None,
    *,
    model: str | None = None,
    counter: TokenCounter | None = None,
) -> int:
    """Estimate the token footprint of active provider tool schemas."""
    if not tools:
        return 0

    token_counter = counter or get_counter(model)
    payload = [_tool_schema_payload(tool) for tool in tools]
    encoded = json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return token_counter.count(encoded)


def should_compress_prompt(
    *,
    prompt_tokens: int,
    prompt_budget_tokens: int,
    threshold: float,
) -> bool:
    """Return whether prompt/input tokens exceed the compression threshold."""
    budget = _nonnegative_int(prompt_budget_tokens)
    if budget <= 0:
        return _nonnegative_int(prompt_tokens) > 0
    normalized_threshold = max(0.0, min(float(threshold), 1.0))
    return _nonnegative_int(prompt_tokens) > budget * normalized_threshold


def _tool_schema_payload(tool: Any) -> Any:
    """Normalize supported tool shapes to the provider-visible schema payload."""
    if hasattr(tool, "model_dump"):
        tool = tool.model_dump()
    elif hasattr(tool, "dict"):
        tool = tool.dict()

    if isinstance(tool, dict):
        if tool.get("type") == "function" and isinstance(tool.get("function"), dict):
            return tool
        if {"name", "description", "parameters"} <= set(tool):
            return {"type": "function", "function": tool}
        return tool

    return {"type": type(tool).__name__, "repr": repr(tool)}


def _nonnegative_int(value: Any) -> int:
    try:
        return max(0, int(value or 0))
    except (TypeError, ValueError):
        return 0


__all__ = [
    "ContextReserves",
    "ContextWindowEvidence",
    "ContextBudget",
    "RenderedChatTokenCount",
    "RenderedChatWindow",
    "build_context_budget",
    "estimate_tool_schema_tokens",
    "should_compress_prompt",
]
