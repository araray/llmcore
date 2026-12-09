"""Price a text-only OpenRouter endpoint and validate managed billing evidence."""

from __future__ import annotations

import asyncio
import hashlib
import inspect
import json
import re
from collections.abc import Iterable
from dataclasses import asdict, dataclass, field
from decimal import Decimal

from ..context.tool_feedback import response_tool_calls
from ..models import Tool
from ..routing.reservations import SpendError, SpendQuote, SpendUnconfirmed
from .openrouter_endpoint_prices import (
    OPENROUTER_REASONING_EFFORTS,
    OpenRouterEndpointPrice,
    canonical_model_slug,
    exact_model_slug,
)
from .openrouter_generation import OpenRouterGenerationUsage, generation_identifier

OPENROUTER_MANAGED_BILLING = "openrouter_managed_v1"
OPENROUTER_CHARGE_METADATA = "_llmcore_openrouter_charge"
OPENROUTER_FINISH_REASON_METADATA = "_llmcore_openrouter_finish_reason"
_SPEND_PROOF_FIELDS = ("attempt", "openrouter_generation_sha256", "reported_fee_usd", "charge_basis", "billed_model")
_MAX_NUSD = 2**63 - 1
_INPUT_RATES = frozenset({"prompt", "input_cache_read", "input_cache_write", "input_cache_write_1h"})
_OTHER_FIELDS = frozenset({"request", "discount", "web_search", "internal_reasoning"})


class OpenRouterAccountingPending(SpendUnconfirmed):
    """A verified completion was retained while its accounting record was unavailable."""


def openrouter_lookup_options(guard, attempt: str) -> dict:
    """Bind optional lookup telemetry to the guard's exact reservation."""
    try:
        factory = getattr(guard, "openrouter_lookup_observer", None)
        observer = factory(attempt) if callable(factory) else None
        if inspect.iscoroutine(observer):
            observer.close()
    except (Exception, asyncio.CancelledError):
        return {}
    return {"lookup_observer": observer} if callable(observer) else {}


def _valid_amount(amount: Decimal) -> bool:
    return (isinstance(amount, Decimal) and amount.is_finite() and 0 <= amount < Decimal("1e24")
            and amount.as_tuple().exponent >= -24)


def _ceil_nusd(amount: Decimal) -> int:
    numerator, denominator = amount.as_integer_ratio()
    return -(-(numerator * 10**9) // denominator)


def _validate_response_format(response_format: dict) -> None:
    if (not isinstance(response_format, dict) or response_format.keys() != {"type", "json_schema"}
            or response_format["type"] != "json_schema"):
        raise SpendError("Managed OpenRouter response_format must contain a native JSON Schema")
    spec = response_format["json_schema"]
    if (not isinstance(spec, dict) or not {"name", "schema"} <= spec.keys()
            or spec.keys() - {"name", "schema", "strict", "description"}
            or not isinstance(spec["name"], str) or not re.fullmatch(r"[A-Za-z0-9_-]{1,64}", spec["name"])
            or not isinstance(spec["schema"], dict)
            or ("description" in spec and not isinstance(spec["description"], str))
            or ("strict" in spec and type(spec["strict"]) is not bool)):
        raise SpendError("Invalid managed OpenRouter JSON Schema envelope")
    try:
        json.dumps(response_format, ensure_ascii=False, allow_nan=False).encode()
    except (TypeError, ValueError, RecursionError):
        raise SpendError("Managed OpenRouter JSON Schema must be serializable") from None


@dataclass(frozen=True, kw_only=True)
class OpenRouterTextQuote(SpendQuote):
    """One public catalog tariff for a single text endpoint."""

    endpoint: str
    serving_provider: str
    canonical_model: str | None = None
    local_tools: bool = False
    reasoning_effort: str | None = None
    structured_outputs: bool = False
    charge_basis: str = field(default=OPENROUTER_MANAGED_BILLING, init=False)

    def __post_init__(self) -> None:
        if self.reasoning_effort is not None and (
            self.reasoning_effort not in OPENROUTER_REASONING_EFFORTS or self.canonical_model is None
        ):
            raise SpendError("Managed reasoning effort requires a canonical OpenRouter quote")
        if type(self.structured_outputs) is not bool or (self.structured_outputs and self.local_tools):
            raise SpendError("Managed structured outputs require a transient text quote")

    def record(self) -> dict:
        record = asdict(self)
        if self.canonical_model is None:
            record.pop("canonical_model")
        if not self.local_tools:
            record.pop("local_tools")
        if self.reasoning_effort is None:
            record.pop("reasoning_effort")
        if not self.structured_outputs:
            record.pop("structured_outputs")
        return record

    @classmethod
    def from_record(cls, record: dict) -> OpenRouterTextQuote:
        if not isinstance(record, dict) or record.get("charge_basis") != OPENROUTER_MANAGED_BILLING:
            raise SpendError("Invalid recorded OpenRouter quote")
        try:
            quote = cls(**{key: value for key, value in record.items() if key != "charge_basis"})
        except TypeError:
            raise SpendError("Invalid recorded OpenRouter quote") from None
        if (quote.provider != "openrouter" or not isinstance(quote.configured_instance, str)
                or not quote.configured_instance or not isinstance(quote.endpoint, str) or not quote.endpoint
                or not isinstance(quote.serving_provider, str) or not quote.serving_provider
                or ("local_tools" in record and quote.local_tools is not True)
                or ("reasoning_effort" in record and quote.reasoning_effort is None)
                or ("structured_outputs" in record and not quote.structured_outputs)
                or not isinstance(quote.price_revision, str) or not re.fullmatch(r"[0-9a-f]{64}", quote.price_revision)
                or any(type(value) is not int or not 0 <= value <= _MAX_NUSD for value in (
                    quote.input_limit, quote.output_limit, quote.input_nusd, quote.output_nusd,
                )) or not 0 < quote.output_limit <= quote.input_limit or quote.ceiling_nusd > _MAX_NUSD):
            raise SpendError("Invalid recorded OpenRouter quote")
        exact_model_slug(quote.model)
        if "canonical_model" in record:
            canonical_model_slug(quote.model, quote.canonical_model)
        return quote

    def body(
        self, messages: list[dict], *, stream: bool = False, tools: list[Tool] | None = None,
        response_format: dict | None = None,
    ) -> dict:
        if tools and not (self.local_tools and stream and all(isinstance(tool, Tool) for tool in tools)):
            raise SpendError("Managed OpenRouter requires a tool-enabled stream quote for local functions")
        if not messages or not all(self._valid_message(row) for row in messages):
            raise SpendError("Managed OpenRouter requests require plain text messages")
        if response_format is not None:
            if not self.structured_outputs:
                raise SpendError("The OpenRouter quote does not admit native JSON Schema")
            _validate_response_format(response_format)

        def per_million(nusd: int) -> str:
            whole, fraction = divmod(nusd, 1000)
            return f"{whole}.{fraction:03d}"

        return {
            "model": self.model, "messages": messages, "stream": stream, "max_tokens": self.output_limit,
            **({"reasoning": {"effort": self.reasoning_effort}} if self.reasoning_effort is not None else {}),
            **({"stream_options": {"include_usage": True}} if stream else {}),
            **({"tools": [{"type": "function", "function": tool.model_dump()} for tool in tools]} if tools else {}),
            "provider": {"only": [self.endpoint], "allow_fallbacks": False, "require_parameters": True,
                         "max_price": {"prompt": per_million(self.input_nusd), "completion": per_million(self.output_nusd),
                                       "request": "0"}},
            **({"response_format": response_format} if response_format is not None else {}),
            "transforms": [], "plugins": [],
        }

    def _valid_message(self, row: dict) -> bool:
        role, content = row.get("role"), row.get("content")
        if row.keys() == {"role", "content"}:
            return role in {"system", "user", "assistant"} and isinstance(content, str)
        if not self.local_tools:
            return False
        if role == "tool":
            return (row.keys() == {"role", "content", "tool_call_id"}
                    and isinstance(content, str) and isinstance(row["tool_call_id"], str) and bool(row["tool_call_id"]))
        if role != "assistant" or row.keys() - {"role", "content", "tool_calls", "reasoning", "reasoning_details"}:
            return False
        if ("reasoning" in row and not isinstance(row["reasoning"], str)) or (
            "reasoning_details" in row and not isinstance(row["reasoning_details"], list)
        ):
            return False
        if "tool_calls" in row:
            return (content is None or isinstance(content, str)) and bool(response_tool_calls({"message": row}))
        return isinstance(content, str)

    @classmethod
    def from_catalog(
        cls, catalog: Iterable[OpenRouterEndpointPrice], model: str, endpoint: str, output_limit: int,
        *, configured_instance: str | None = None, canonical_model: str | None = None, local_tools: bool = False,
        reasoning_effort: str | None = None, advertise_structured_outputs: bool = False,
    ) -> OpenRouterTextQuote:
        model = exact_model_slug(model)
        if canonical_model is not None:
            canonical_model = canonical_model_slug(model, canonical_model)
        catalog = tuple(catalog)
        if any(row.model != model for row in catalog):
            raise SpendError("The endpoint catalog differs from the requested OpenRouter model")
        if not isinstance(endpoint, str) or not 1 <= len(endpoint) <= 160:
            raise SpendError("Select an exact OpenRouter endpoint tag")
        endpoint_key = endpoint.casefold()
        # A provider prefix can select descendants. Treat even a catalog tag
        # with a published row as ambiguous if it could match another row.
        matches = [row for row in catalog if row.tag.casefold() == endpoint_key
                   or row.tag.casefold().startswith(endpoint_key + "/")]
        if len(matches) != 1 or matches[0].tag != endpoint:
            raise SpendError("The OpenRouter endpoint tag must select one exact catalog row")
        row = matches[0]
        if (type(row.context_length) is not int or row.context_length <= 0
                or type(row.max_completion_tokens) is not int or not 0 < row.max_completion_tokens <= row.context_length
                or "max_tokens" not in row.supported_parameters):
            raise SpendError("The OpenRouter endpoint has no verified context and output limits")
        if type(output_limit) is not int or not 0 < output_limit <= row.max_completion_tokens:
            raise SpendError("The output-token limit must fit the selected OpenRouter endpoint")
        if type(local_tools) is not bool or (local_tools and "tools" not in row.supported_parameters):
            raise SpendError("The OpenRouter endpoint does not advertise local function tools")
        if reasoning_effort is not None and "reasoning" not in row.supported_parameters:
            raise SpendError("The exact OpenRouter endpoint does not advertise reasoning controls")
        if type(advertise_structured_outputs) is not bool or (advertise_structured_outputs and local_tools):
            raise SpendError("Managed structured outputs require a transient text quote")
        structured_outputs = advertise_structured_outputs and "structured_outputs" in row.supported_parameters
        prices = dict(row.pricing)
        if (len(prices) != len(row.pricing) or not {"prompt", "completion"} <= prices.keys()
                or any(not _valid_amount(value) for value in prices.values())
                or prices.keys() - _INPUT_RATES - _OTHER_FIELDS - {"completion"}):
            raise SpendError("The OpenRouter endpoint has an unsupported price field")
        if prices.get("request") or prices.get("internal_reasoning"):
            raise SpendError("The OpenRouter endpoint charges an unsupported request or reasoning fee")
        input_rate = max(prices[field] for field in _INPUT_RATES if field in prices)
        revision = json.dumps(
            {"basis": OPENROUTER_MANAGED_BILLING, "model": model, "endpoint": row.tag, "serving_provider": row.provider_name,
             **({"canonical_model": canonical_model} if canonical_model is not None else {}),
             **({"local_tools": True} if local_tools else {}),
             **({"structured_outputs": True} if structured_outputs else {}),
             "context": row.context_length, "output": row.max_completion_tokens, "parameters": sorted(row.supported_parameters),
             "pricing": {name: rate.as_integer_ratio() for name, rate in prices.items()}},
            sort_keys=True, separators=(",", ":"),
        )
        quote = cls(
            provider="openrouter", model=model, price_revision=hashlib.sha256(revision.encode()).hexdigest(),
            input_limit=row.context_length, output_limit=output_limit, input_nusd=_ceil_nusd(input_rate),
            output_nusd=_ceil_nusd(prices["completion"]), configured_instance=configured_instance,
            endpoint=row.tag, serving_provider=row.provider_name, canonical_model=canonical_model, local_tools=local_tools,
            reasoning_effort=reasoning_effort, structured_outputs=structured_outputs,
        )
        if quote.ceiling_nusd > _MAX_NUSD:
            raise SpendError("The OpenRouter reservation exceeds the ledger's range")
        return quote


def generation_fingerprint(identifier: str) -> str:
    return hashlib.sha256(generation_identifier(identifier).encode()).hexdigest()


def managed_spend_proof(record: dict) -> dict[str, str]:
    return {key: record[key] for key in _SPEND_PROOF_FIELDS if key in record}


def managed_charge_receipt(
    quote: dict, generation: str, charge: OpenRouterGenerationUsage, *, allow_cancelled=False,
) -> tuple[dict, int]:
    """Verify a generation lookup against its pinned charge target and return the conservative debit."""
    canonical = quote.get("canonical_model")
    if (not isinstance(charge, OpenRouterGenerationUsage) or charge.is_byok is not False
            or (charge.cancelled is not False and not (allow_cancelled and charge.cancelled is True))
            or quote.get("charge_basis") != OPENROUTER_MANAGED_BILLING or quote.get("provider") != "openrouter"
            or charge.model != (canonical or quote["model"]) or charge.provider_name != quote["serving_provider"]
            or generation_fingerprint(charge.generation_id) != generation or not _valid_amount(charge.total_cost_usd)):
        raise SpendError("OpenRouter did not confirm the pinned managed generation charge")
    usage = {"prompt_tokens": charge.native_prompt_tokens, "completion_tokens": charge.native_completion_tokens}
    if any(type(count) is not int or not 0 <= count <= _MAX_NUSD for count in usage.values()):
        raise SpendError("OpenRouter did not confirm the generation's native token counts")
    amount = _ceil_nusd(charge.total_cost_usd)
    if amount > _MAX_NUSD:
        raise SpendError("The OpenRouter charge exceeds the ledger's range")
    fee = format(charge.total_cost_usd, "f")
    if "." in fee:
        fee = fee.rstrip("0").rstrip(".")
    record = {"usage": usage, "model": quote["model"], "openrouter_generation_sha256": generation,
              **({"billed_model": charge.model} if canonical is not None else {}),
              "reported_fee_usd": fee if amount else "0", "charge_basis": OPENROUTER_MANAGED_BILLING}
    if charge.cancelled:
        record["openrouter_cancelled"] = True
    return record, amount
