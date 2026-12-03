"""Price a text-only OpenRouter endpoint and validate managed billing evidence."""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Iterable
from dataclasses import asdict, dataclass, field
from decimal import Decimal

from ..routing.reservations import SpendError, SpendQuote, SpendUnconfirmed
from .openrouter_endpoint_prices import (
    OpenRouterEndpointPrice,
    canonical_model_slug,
    exact_model_slug,
)
from .openrouter_generation import OpenRouterGenerationUsage, generation_identifier

OPENROUTER_MANAGED_BILLING = "openrouter_managed_v1"
OPENROUTER_CHARGE_METADATA = "_llmcore_openrouter_charge"
_MAX_NUSD = 2**63 - 1
_INPUT_RATES = frozenset({"prompt", "input_cache_read", "input_cache_write", "input_cache_write_1h"})
_OTHER_FIELDS = frozenset({"request", "discount", "web_search", "internal_reasoning"})


class OpenRouterAccountingPending(SpendUnconfirmed):
    """A verified completion was retained while its accounting record was unavailable."""


def _valid_amount(amount: Decimal) -> bool:
    return (isinstance(amount, Decimal) and amount.is_finite() and 0 <= amount < Decimal("1e24")
            and amount.as_tuple().exponent >= -24)


def _ceil_nusd(amount: Decimal) -> int:
    numerator, denominator = amount.as_integer_ratio()
    return -(-(numerator * 10**9) // denominator)


@dataclass(frozen=True, kw_only=True)
class OpenRouterTextQuote(SpendQuote):
    """One public catalog tariff for a single text endpoint."""

    endpoint: str
    serving_provider: str
    canonical_model: str | None = None
    charge_basis: str = field(default=OPENROUTER_MANAGED_BILLING, init=False)

    def record(self) -> dict:
        record = asdict(self)
        if self.canonical_model is None:
            record.pop("canonical_model")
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
                or not isinstance(quote.price_revision, str) or not re.fullmatch(r"[0-9a-f]{64}", quote.price_revision)
                or any(type(value) is not int or not 0 <= value <= _MAX_NUSD for value in (
                    quote.input_limit, quote.output_limit, quote.input_nusd, quote.output_nusd,
                )) or not 0 < quote.output_limit <= quote.input_limit or quote.ceiling_nusd > _MAX_NUSD):
            raise SpendError("Invalid recorded OpenRouter quote")
        exact_model_slug(quote.model)
        if "canonical_model" in record:
            canonical_model_slug(quote.model, quote.canonical_model)
        return quote

    def body(self, messages: list[dict], *, stream: bool = False) -> dict:
        if not messages or any(set(row) != {"role", "content"}
                               or row["role"] not in {"system", "user", "assistant"}
                               or not isinstance(row["content"], str) for row in messages):
            raise SpendError("Managed OpenRouter requests require plain text messages")

        def per_million(nusd: int) -> str:
            whole, fraction = divmod(nusd, 1000)
            return f"{whole}.{fraction:03d}"

        return {
            "model": self.model, "messages": messages, "stream": stream, "max_tokens": self.output_limit,
            **({"stream_options": {"include_usage": True}} if stream else {}),
            "provider": {"only": [self.endpoint], "allow_fallbacks": False, "require_parameters": True,
                         "max_price": {"prompt": per_million(self.input_nusd), "completion": per_million(self.output_nusd),
                                       "request": "0"}},
            "transforms": [], "plugins": [],
        }

    @classmethod
    def from_catalog(
        cls, catalog: Iterable[OpenRouterEndpointPrice], model: str, endpoint: str, output_limit: int,
        *, configured_instance: str | None = None, canonical_model: str | None = None,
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
             "context": row.context_length, "output": row.max_completion_tokens, "parameters": sorted(row.supported_parameters),
             "pricing": {name: rate.as_integer_ratio() for name, rate in prices.items()}},
            sort_keys=True, separators=(",", ":"),
        )
        quote = cls(
            provider="openrouter", model=model, price_revision=hashlib.sha256(revision.encode()).hexdigest(),
            input_limit=row.context_length, output_limit=output_limit, input_nusd=_ceil_nusd(input_rate),
            output_nusd=_ceil_nusd(prices["completion"]), configured_instance=configured_instance,
            endpoint=row.tag, serving_provider=row.provider_name, canonical_model=canonical_model,
        )
        if quote.ceiling_nusd > _MAX_NUSD:
            raise SpendError("The OpenRouter reservation exceeds the ledger's range")
        return quote


def generation_fingerprint(identifier: str) -> str:
    return hashlib.sha256(generation_identifier(identifier).encode()).hexdigest()


def managed_charge_receipt(quote: dict, generation: str, charge: OpenRouterGenerationUsage) -> tuple[dict, int]:
    """Verify a generation lookup against its pinned charge target and return the conservative debit."""
    canonical = quote.get("canonical_model")
    if (not isinstance(charge, OpenRouterGenerationUsage) or charge.is_byok is not False or charge.cancelled is not False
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
    return record, amount
