"""Normalize private generation accounting, without returning logged content."""

from dataclasses import dataclass
from decimal import Decimal
import re
from typing import Literal

from .openrouter_endpoint_prices import exact_model_slug
from .openrouter_key_usage import _amount

_GENERATION = re.compile(r"gen-[A-Za-z0-9][A-Za-z0-9_-]{0,155}")


@dataclass(frozen=True, slots=True)
class OpenRouterAccountingLookup:
    """Metadata for one generation lookup without its ID or response contents."""

    elapsed_ns: int
    outcome: Literal["received", "refused", "unavailable", "timed_out", "interrupted"]
    status_code: int | None = None


@dataclass(frozen=True)
class OpenRouterGenerationUsage:
    """Accounting evidence indexed by a generation known to the caller."""

    generation_id: str
    model: str
    provider_name: str | None
    total_cost_usd: Decimal
    native_prompt_tokens: int | None
    native_completion_tokens: int | None
    is_byok: bool
    cancelled: bool


def generation_identifier(value: str) -> str:
    if not isinstance(value, str) or not _GENERATION.fullmatch(value):
        raise ValueError("Use an exact OpenRouter generation ID")
    return value


def generation_usage(payload: object, identifier: str) -> OpenRouterGenerationUsage:
    data = payload.get("data") if isinstance(payload, dict) else None
    if not isinstance(data, dict) or data.get("id") != identifier:
        raise ValueError("OpenRouter did not confirm the selected generation")
    model = exact_model_slug(data.get("model"))
    amount = _amount(data.get("total_cost"))
    if amount is None:
        raise ValueError("OpenRouter did not report a valid generation charge")
    provider, byok, cancelled = (data.get(key) for key in ("provider_name", "is_byok", "cancelled"))
    if (type(byok) is not bool or type(cancelled) is not bool
            or (provider is not None and (not isinstance(provider, str)
                or not 1 <= len(provider) <= 160 or not provider.isprintable()))):
        raise ValueError("OpenRouter generation billing metadata is incomplete")
    counts = [data.get(key) for key in ("native_tokens_prompt", "native_tokens_completion")]
    if any(count is not None and (type(count) is not int or not 0 <= count < 2**63) for count in counts):
        raise ValueError("OpenRouter generation token counts are invalid")
    return OpenRouterGenerationUsage(identifier, model, provider, Decimal(amount), *counts, byok, cancelled)
