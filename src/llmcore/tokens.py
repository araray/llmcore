"""Token-counting utilities for LLMCore.

LLMCore owns model-aware token accounting because providers, model names,
context windows, and agent budgeting all live in this package. The public
``count_tokens`` helper uses cached tiktoken encodings where available and
otherwise falls back to a deterministic character-ratio estimate.
"""

from __future__ import annotations

import importlib
import logging
from typing import TYPE_CHECKING, Any, Protocol

from ._tiktoken_cache import cached_encoding

if TYPE_CHECKING:
    from llmcore.models import Message

from ._tiktoken_cache import cached_encoding

logger = logging.getLogger(__name__)

_CHARS_PER_TOKEN = 4
_DEFAULT_ENCODING = "cl100k_base"
_FRONTIER_ENCODING = "o200k_base"
_O200K_MODEL_SUBSTRINGS = ("gpt-5", "gpt-6", "gpt-7", "gpt-4.1", "4o", "o1", "o3", "o4")
_warned_keys: set[str] = set()


class TokenCounter(Protocol):
    """Protocol implemented by token counters."""

    def count(self, text: str | None) -> int:
        """Return the estimated or exact token count for ``text``."""


class EstimateCounter:
    """Character-ratio token estimator used when tiktoken is unavailable."""

    def __init__(self, chars_per_token: int = _CHARS_PER_TOKEN) -> None:
        if chars_per_token <= 0:
            raise ValueError("chars_per_token must be greater than zero")
        self.chars_per_token = chars_per_token

    def count(self, text: str | None) -> int:
        """Estimate token count using ceiling division over character length."""
        if not text:
            return 0
        return (len(text) + self.chars_per_token - 1) // self.chars_per_token


def estimate_generated_tool_tokens(calls: object) -> int:
    """Estimate emitted function names and arguments without counting transport IDs."""
    if not isinstance(calls, list):
        return 0
    counter = EstimateCounter()
    total = 0
    for call in calls:
        function = call.get("function") if isinstance(call, dict) else None
        if isinstance(function, dict):
            total += sum(counter.count(value) for key in ("name", "arguments")
                         if isinstance(value := function.get(key), str))
    return total


class MessageTokenCounter(Protocol):
    async def count_message_tokens(self, messages: list[Message], model: str | None = None) -> int: ...


class LocalMessageCounter:
    """Size context without submitting conversation data to a provider tokenizer."""

    async def count_message_tokens(self, messages: list[Message], model: str | None = None) -> int:
        counter = EstimateCounter()
        return sum(
            counter.count(message.model_dump_json(
                include={"role", "content", "tool_calls", "tool_call_id", "reasoning_content"},
                exclude_none=True,
            ))
            for message in messages
        )


class TiktokenCounter:
    """Token counter backed by a tiktoken encoding."""

    def __init__(self, model: str | None = None) -> None:
        encoding = cached_model_encoding(model)
        if encoding is None:
            raise RuntimeError("tiktoken is not available with a cached vocabulary; use EstimateCounter instead")
        self.model = model
        self._encoding = encoding

    def count(self, text: str | None) -> int:
        """Count tokens with the selected tiktoken encoding."""
        if not text:
            return 0
        return len(self._encoding.encode(text))


def count_tokens(text: str | None, model: str | None = None) -> int:
    """Count tokens for ``text`` with precise and approximate fallbacks."""

    return get_counter(model).count(text) if text else 0


def get_counter(model: str | None = None) -> TokenCounter:
    """Return the best available counter for ``model``."""

    encoding = cached_model_encoding(model)
    if encoding is None:
        return EstimateCounter()

    counter = object.__new__(TiktokenCounter)
    counter.model = model
    counter._encoding = encoding
    return counter


def cached_model_encoding(model: str | None) -> Any | None:
    tiktoken = _load_tiktoken()
    if tiktoken is None:
        _warn_once(
            "tiktoken-missing",
            "tiktoken is not available; using character-based token estimation",
        )
        return None

    name = _DEFAULT_ENCODING
    if model:
        try:
            name = tiktoken.encoding_name_for_model(model)
        except KeyError:
            name = _fallback_encoding_name(model)
            _warn_once(
                f"unknown-model:{model}:{name}",
                "No tiktoken encoding for model %r; using %s",
                model,
                name,
            )
        except Exception as exc:  # pragma: no cover - defensive around third-party code
            _warn_once(
                f"model-load-failed:{model}",
                "Failed to load tiktoken encoding for model %r (%s); using estimate",
                model,
                exc,
            )
            return None

    encoding = cached_encoding(name)
    if encoding is None:
        _warn_once(
            f"encoding-cache-miss:{name}",
            "No cached tiktoken vocabulary for %r; using character-based token estimation",
            name,
        )
    return encoding


def _load_tiktoken() -> Any | None:
    try:
        return importlib.import_module("tiktoken")
    except Exception:
        return None


def _fallback_encoding_name(model: str | None) -> str:
    if model:
        lowered = model.lower()
        if any(marker in lowered for marker in _O200K_MODEL_SUBSTRINGS):
            return _FRONTIER_ENCODING
    return _DEFAULT_ENCODING


def _warn_once(key: str, message: str, *args: Any) -> None:
    if key in _warned_keys:
        return
    _warned_keys.add(key)
    logger.warning(message, *args)


__all__ = [
    "EstimateCounter",
    "TiktokenCounter",
    "TokenCounter",
    "count_tokens",
    "get_counter",
]
