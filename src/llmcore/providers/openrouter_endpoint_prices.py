"""Typed observations of the public OpenRouter endpoint catalog."""

import asyncio
import json
import re
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation

from ..exceptions import ProviderError

OPENROUTER_MODELS_URL = "https://openrouter.ai/api/v1/models"
OPENROUTER_REASONING_EFFORTS = ("none", "minimal", "low", "medium", "high", "xhigh", "max")
_MODEL_URL = "https://openrouter.ai/api/v1/model"
_TIMEOUT_SECONDS = 8
_MAX_BYTES = 512 * 1024
_SLUG = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]*/[A-Za-z0-9][A-Za-z0-9_.-]*")
_ENDPOINT = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]*(/[A-Za-z0-9][A-Za-z0-9_.-]*)*")
_FIELD = re.compile(r"[a-z][a-z0-9_]*")


@dataclass(frozen=True)
class OpenRouterEndpointPrice:
    """Published metadata for one endpoint, with exact decimal price fields."""

    model: str
    tag: str
    provider_name: str
    context_length: int
    max_completion_tokens: int | None
    supported_parameters: tuple[str, ...]
    pricing: tuple[tuple[str, Decimal], ...]


def exact_model_slug(model: str) -> str:
    if not isinstance(model, str) or len(model) > 160 or not _SLUG.fullmatch(model):
        raise ValueError("Use an exact OpenRouter author/model slug")
    return model


def canonical_model_slug(model: str, canonical: str) -> str:
    """Validate the canonical ID from an exact model's published metadata."""
    selected = exact_model_slug(canonical)
    if selected.partition("/")[0] != model.partition("/")[0]:
        raise ValueError("The OpenRouter canonical model has a different author")
    return selected


def _parse_price(value: object) -> Decimal:
    if type(value) not in (str, int, Decimal) or len(str(value)) > 64:
        raise ValueError("OpenRouter endpoint price is not a decimal")
    try:
        amount = Decimal(str(value))
    except InvalidOperation as exc:
        raise ValueError("OpenRouter endpoint price is not a decimal") from exc
    if (not amount.is_finite() or amount < 0 or amount >= Decimal("1e24")
            or amount.as_tuple().exponent < -24):
        raise ValueError("OpenRouter endpoint price is outside supported bounds")
    return amount


def endpoint_matches_tag(tag: str, selector: str) -> bool:
    candidate, selected = tag.casefold(), selector.casefold()
    return candidate == selected or candidate.startswith(selected + "/")


def parse_endpoint_prices(
    payload: object, model: str, *, endpoint: str | None = None,
) -> tuple[OpenRouterEndpointPrice, ...]:
    """Retain every matching tag, validating tariffs only within the requested scope."""
    if endpoint is not None and (
        not isinstance(endpoint, str) or len(endpoint) > 160 or not _ENDPOINT.fullmatch(endpoint)
    ):
        raise ValueError("Select an exact OpenRouter endpoint tag")
    data = payload.get("data") if isinstance(payload, dict) else None
    if not isinstance(data, dict) or data.get("id") != model:
        raise ValueError("OpenRouter endpoint catalog did not confirm the selected model")
    endpoints = data.get("endpoints")
    if not isinstance(endpoints, list):
        raise ValueError("OpenRouter endpoint catalog has no endpoint list")
    observed = []
    for row in endpoints:
        if not isinstance(row, dict) or row.get("model_id") != model:
            raise ValueError("OpenRouter endpoint did not confirm the selected model")
        tag = row.get("tag")
        if not isinstance(tag, str) or len(tag) > 160 or not _ENDPOINT.fullmatch(tag):
            raise ValueError("OpenRouter endpoint is missing its tag")
        if endpoint is not None and not endpoint_matches_tag(tag, endpoint):
            continue
        provider = row.get("provider_name")
        if not isinstance(provider, str) or not 1 <= len(provider) <= 160 or not provider.isprintable():
            raise ValueError("OpenRouter endpoint is missing its identity")
        context, output = row.get("context_length"), row.get("max_completion_tokens")
        if (type(context) is not int or not 0 < context <= 2**31 - 1
                or (output is not None and (type(output) is not int or not 0 < output <= context))):
            raise ValueError("OpenRouter endpoint token limits are invalid")
        parameters, pricing = row.get("supported_parameters"), row.get("pricing")
        if (not isinstance(parameters, list) or not isinstance(pricing, dict)
                or any(not isinstance(p, str) or not _FIELD.fullmatch(p) for p in parameters)
                or any(not isinstance(key, str) or not _FIELD.fullmatch(key) for key in pricing)
                or not {"prompt", "completion"}.issubset(pricing)):
            raise ValueError("OpenRouter endpoint lacks supported text pricing metadata")
        observed.append(OpenRouterEndpointPrice(
            model, tag, provider, context, output, tuple(sorted(set(parameters))),
            tuple(sorted((key, _parse_price(value)) for key, value in pricing.items())),
        ))
    return tuple(observed)


async def read_endpoint_prices(model: str, *, endpoint: str | None = None) -> tuple[OpenRouterEndpointPrice, ...]:
    """Read public model endpoints without constructing a provider or loading credentials."""
    selected = exact_model_slug(model)
    url = f"{OPENROUTER_MODELS_URL}/{selected}/endpoints"
    message = "Could not verify the public OpenRouter endpoint catalog"
    payload = await _read_public_json(url, message)
    try:
        return parse_endpoint_prices(payload, selected, endpoint=endpoint)
    except ValueError:
        raise ProviderError("openrouter", message) from None


async def read_canonical_model(model: str, *, reasoning_effort: str | None = None) -> str:
    """Read the exact canonical ID and verify an explicitly requested effort."""
    selected = exact_model_slug(model)
    message = "Could not verify the public OpenRouter canonical model"
    payload = await _read_public_json(f"{_MODEL_URL}/{selected}", message)
    data = payload.get("data") if isinstance(payload, dict) else None
    if not isinstance(data, dict) or data.get("id") != selected:
        raise ProviderError("openrouter", message)
    if reasoning_effort is not None:
        reasoning = data.get("reasoning")
        if not isinstance(reasoning, dict) or "supported_efforts" not in reasoning:
            raise ProviderError("openrouter", "OpenRouter did not publish reasoning efforts for this model")
        levels = reasoning["supported_efforts"]
        mandatory = reasoning.get("mandatory", False)
        if (reasoning_effort not in OPENROUTER_REASONING_EFFORTS or type(mandatory) is not bool
                or (mandatory and reasoning_effort == "none")
                or (levels is not None and (not isinstance(levels, list) or reasoning_effort not in levels))):
            raise ProviderError("openrouter", "The requested reasoning effort is unavailable for this OpenRouter model")
    try:
        return canonical_model_slug(selected, data.get("canonical_slug"))
    except ValueError:
        raise ProviderError("openrouter", message) from None


async def _read_public_json(url: str, message: str) -> object:
    try:
        import httpx
    except ImportError:
        raise ProviderError("openrouter", "OpenRouter endpoint lookup requires httpx") from None
    try:
        async with asyncio.timeout(_TIMEOUT_SECONDS):
            async with httpx.AsyncClient(timeout=_TIMEOUT_SECONDS, follow_redirects=False, trust_env=False) as client:
                async with client.stream("GET", url) as response:
                    if response.status_code != 200:
                        raise ProviderError("openrouter", message, status_code=response.status_code)
                    wire = bytearray()
                    async for chunk in response.aiter_bytes(16_384):
                        if len(wire) + len(chunk) > _MAX_BYTES:
                            raise ValueError("OpenRouter endpoint catalog exceeded its byte limit")
                        wire.extend(chunk)
        return json.loads(wire, parse_float=Decimal)
    except (TimeoutError, ValueError, httpx.HTTPError, RecursionError):
        raise ProviderError("openrouter", message) from None
