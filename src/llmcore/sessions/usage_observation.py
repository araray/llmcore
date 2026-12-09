"""Normalize provider-reported chat usage for durable session inspection."""

from __future__ import annotations

import math
import re

from ..routing.reservations import reported_token_counts

PROVIDER_USAGE_METADATA = "llmcore_provider_usage"
_UPSTREAM_PROVIDER = re.compile(r"[A-Za-z0-9][A-Za-z0-9 ._+()/-]{0,79}")


def _count(value):
    return value if type(value) is int and value >= 0 else None


def observed_usd(value):
    """Accept a finite, nonnegative numeric amount reported in USD."""
    if type(value) in (int, float) and value >= 0:
        try:
            return float(value) if math.isfinite(value) else None
        except OverflowError:
            pass
    return None


def observed_provider_usage(response, adapter: str, *, default_currency: str | None = None) -> dict | None:
    """Return complete measured counts and optional fields with known semantics.

    Input includes cache reads and writes when the provider contract confirms
    their relationship to input. An opaque positive cache-write count has no
    ``cache_write_in_prompt`` flag because pricing it would require guessing.
    """
    usage = response.get("usage") if isinstance(response, dict) else None
    if not isinstance(usage, dict):
        return None
    details = usage.get("prompt_tokens_details")
    details = details if isinstance(details, dict) else {}
    messages_usage = adapter == "anthropic" or any(
        key in usage for key in ("cache_read_input_tokens", "cache_creation_input_tokens")
    )
    if messages_usage:
        fresh, output = _count(usage.get("input_tokens")), _count(usage.get("output_tokens"))
        if fresh is None or output is None:
            return None
        cached = _count(usage.get("cache_read_input_tokens"))
        written = _count(usage.get("cache_creation_input_tokens"))
        prompt = fresh + (cached or 0) + (written or 0)
    else:
        counts = reported_token_counts(response)
        if counts is None:
            return None
        prompt, output = counts["prompt_tokens"], counts["completion_tokens"]
        cached = _count(details.get("cached_tokens", usage.get("cached_tokens", usage.get("prompt_cache_hit_tokens"))))
        written = _count(details.get("cache_write_tokens", usage.get("cache_write_tokens")))
    result = {"version": 1, "prompt_tokens": prompt, "completion_tokens": output}
    if cached is not None and cached <= prompt:
        result["cached_tokens"] = cached
    if written is not None:
        result["cache_write_tokens"] = written
        # Messages usage is normalized above. Kimi and normalized Responses
        # report writes as a subset of the prompt.
        writes_included = messages_usage or adapter == "kimi" or details.get("cache_write_in_prompt") is True
        if writes_included and written + (cached or 0) <= prompt:
            result["cache_write_in_prompt"] = True
            extended = _count(details.get("cache_write_12h_tokens"))
            if extended is not None and extended <= written:
                result["cache_write_12h_tokens"] = extended
    output_details = usage.get("completion_tokens_details")
    output_details = output_details if isinstance(output_details, dict) else {}
    reasoning = _count(output_details.get("reasoning_tokens", usage.get("reasoning_tokens")))
    if reasoning is not None and reasoning <= output:
        result["reasoning_tokens"] = reasoning
    if usage.get("cost_currency", usage.get("currency", default_currency)) == "USD":
        if (fee := observed_usd(usage.get("cost"))) is not None:
            result["reported_cost_usd"] = fee
    if adapter == "openrouter":
        upstream = response.get("provider")
        if isinstance(upstream, str) and _UPSTREAM_PROVIDER.fullmatch(upstream):
            result["upstream_provider"] = upstream
    return result


class StreamUsageObservation:
    """Track the complete observation of the finishing provider stream."""

    def __init__(self, adapter: str, *, default_currency: str | None = None):
        self._adapter = adapter
        self._default_currency = default_currency
        self._message_usage: dict = {}
        self.latest: dict | None = None

    def observe(self, frame) -> None:
        if not isinstance(frame, dict):
            return
        usage = frame.get("usage")
        # Anthropic supplies input and caching at message_start and the
        # cumulative final output at message_delta. Initial output isn't final.
        if frame.get("type") in ("message_start", "message_delta"):
            if frame["type"] == "message_start":
                self._message_usage.clear()
                self.latest = None
            if isinstance(usage, dict):
                self._message_usage.update(usage)
            if frame["type"] == "message_delta" and isinstance(usage, dict) and "output_tokens" in usage:
                self.latest = observed_provider_usage({"usage": self._message_usage}, "anthropic")
            return
        if observed := observed_provider_usage(frame, self._adapter, default_currency=self._default_currency):
            self.latest = observed
