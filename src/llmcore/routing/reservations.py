"""Price a bounded text completion and admit each paid dispatch against a caller-owned ledger."""

from __future__ import annotations

import hashlib
import json
import uuid
from dataclasses import dataclass
from decimal import ROUND_CEILING, Decimal
from typing import Any, Protocol

from llmcore.model_cards.schema import ModelCard
from llmcore.routing.observations import ResolvedObservation


class SpendError(ValueError):
    """The request cannot proceed under the caller's spending contract."""


class SpendUnconfirmed(SpendError):
    """A dispatched attempt cannot supply a confirmed receipt or exact-route answer."""


@dataclass(frozen=True)
class SpendQuote:
    provider: str
    model: str
    price_revision: str
    input_limit: int
    output_limit: int
    input_nusd: int  # Upper tariff per token in billionths of a US dollar.
    output_nusd: int

    @property
    def ceiling_nusd(self) -> int:
        return self.input_limit * self.input_nusd + self.output_limit * self.output_nusd

    @classmethod
    def from_card(
        cls, provider: str, model: str, card: ModelCard | None, output_limit: int
    ) -> SpendQuote:
        pricing = card.pricing if card else None
        if (
            not pricing
            or card.provider != provider
            or model not in (card.model_id, *(card.aliases or ()))
            or pricing.currency != "USD"
            or not pricing.per_million_tokens
            or pricing.per_unit
        ):
            raise SpendError(f"No supported USD text tariff for {provider}:{model}")
        context = card.context
        if (
            not context
            or context.max_input_tokens <= 0
            or (context.max_output_tokens is not None and context.max_output_tokens <= 0)
            or type(output_limit) is not int
            or output_limit <= 0
        ):
            raise SpendError("Shared spending requires finite model input and output ceilings")

        # Use the largest applicable tariff across every context bracket. A local
        # token estimate can omit serialized tool schemas and provider framing.
        rates = [pricing.per_million_tokens]
        rates.extend(pricing.rates_for(t.threshold_tokens) for t in pricing.context_tiers or [])

        def ceiling(fields: tuple[str, ...]) -> int:
            values = [
                Decimal(str(v))
                for rate in rates
                for field in fields
                if (v := getattr(rate, field)) is not None
            ]
            if any(not v.is_finite() or v < 0 for v in values):
                raise SpendError("Invalid model tariff")
            return int((max(values) * 1000).to_integral_value(rounding=ROUND_CEILING))

        revision = json.dumps(
            {
                "context": context.model_dump(mode="json"),
                "pricing": pricing.model_dump(mode="json"),
            },
            sort_keys=True,
            separators=(",", ":"),
        )
        return cls(
            provider,
            model,
            hashlib.sha256(revision.encode()).hexdigest(),
            context.max_input_tokens,
            min(context.max_output_tokens or output_limit, output_limit),
            ceiling(("input", "cached_input", "cache_write")),
            ceiling(("output", "reasoning_output")),
        )


class SpendGuard(Protocol):
    """A successful admit authorizes one send. Reused attempt IDs must refuse dispatch."""

    output_limit: int

    async def admit(self, attempt: str, quote: SpendQuote) -> None: ...
    async def finish(
        self, attempt: str, *, usage: dict[str, int] | None, model: str | None
    ) -> None: ...


def reported_token_counts(response: dict[str, Any]) -> dict[str, int] | None:
    """Return complete provider counts that agree with any supplied total."""
    counts = response.get("usage")
    fields = ("prompt_tokens", "completion_tokens")
    if not isinstance(counts, dict) or any(
        type(counts.get(k)) is not int or counts[k] < 0 for k in fields
    ):
        return None
    result = {key: counts[key] for key in fields}
    total = counts.get("total_tokens", sum(result.values()))
    if type(total) is not int or total != sum(result.values()):
        return None
    return result


@dataclass(frozen=True)
class GuardedAttempt:
    guard: SpendGuard
    quote: SpendQuote
    observation: ResolvedObservation | None = None

    async def create(
        self, client: Any, messages: list[dict], params: dict, *, output_key: str
    ) -> Any:
        # Qualify the actual serialized shape at the SDK call site. Gate built-in
        # paid tools, media, extra completions and wire overrides before admission.
        if any(
            m.get("content") is not None and not isinstance(m["content"], str) for m in messages
        ):
            raise SpendError("Shared spending requires text-only messages")
        if any(t.get("type") != "function" for t in params.get("tools", [])):
            raise SpendError("Shared spending supports local function tools")
        if params.get("n", 1) != 1 or set(params.get("extra_body", {})) - {
            "thinking",
            "reasoning_effort",
        }:
            raise SpendError("Unpriced provider options in guarded request")
        allowed = {
            output_key,
            "extra_body",
            "tools",
            "tool_choice",
            "n",
            "temperature",
            "top_p",
            "presence_penalty",
            "frequency_penalty",
            "stop",
            "seed",
            "response_format",
            "parallel_tool_calls",
            "logprobs",
            "top_logprobs",
            "logit_bias",
        }
        if set(params) - allowed:
            raise SpendError("Unpriced transport options in guarded request")
        limit = params.get(output_key, self.quote.output_limit)
        if type(limit) is not int or limit <= 0:
            raise SpendError("Invalid output limit")
        params = {**params, output_key: min(limit, self.quote.output_limit)}
        from openai.types.chat import ChatCompletion

        # The generated create method inherits the HTTP client's redirect policy.
        # Use the SDK's typed request API to prohibit transparent 307/308 replays
        # for just this dispatch without mutating the shared client's settings.
        send = client.with_options(max_retries=0).post
        extensions = params.pop("extra_body", {})
        body = {
            "model": self.quote.model,
            "messages": messages,
            "stream": False,
            **params,
            **extensions,
        }
        attempt = uuid.uuid4().hex
        try:
            await self.guard.admit(attempt, self.quote)
        except Exception as exc:
            if self.observation is not None:
                self.observation.reserve(attempt, denied=True)
            raise SpendError(f"Shared budget admission failed: {exc}") from exc
        if self.observation is not None:
            self.observation.reserve(attempt)
        try:
            response = await send(
                "/chat/completions",
                cast_to=ChatCompletion,
                body=body,
                options={"follow_redirects": False},
            )
            raw = response.model_dump(exclude_none=True)
            if self.observation is not None:
                self.observation.received(raw, sdk=True)
            model = raw.get("model")
            usage = reported_token_counts(raw) if model == self.quote.model else None
        except BaseException:
            try:
                await self.guard.finish(attempt, usage=None, model=None)
            except Exception as exc:
                raise SpendUnconfirmed("Dispatched attempt has unconfirmed settlement") from exc
            raise
        try:
            await self.guard.finish(
                attempt, usage=usage, model=model if isinstance(model, str) else None
            )
        except Exception as exc:
            raise SpendUnconfirmed("Dispatched attempt could not be settled") from exc
        if model != self.quote.model:
            raise SpendUnconfirmed("Provider response did not confirm the selected model")
        return response
