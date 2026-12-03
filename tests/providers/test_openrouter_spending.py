"""Verify qualified text catalog arithmetic and refuse ambiguous spending routes."""

from dataclasses import replace
from decimal import Decimal

import pytest

from llmcore.providers.openrouter_endpoint_prices import OpenRouterEndpointPrice
from llmcore.providers.openrouter_spending import OpenRouterTextQuote
from llmcore.routing.reservations import SpendError


@pytest.fixture
def endpoint():
    return OpenRouterEndpointPrice(
        model="vendor/model", tag="vendor/fp4", provider_name="Vendor", context_length=1_048_576,
        max_completion_tokens=8192, supported_parameters=("max_tokens",),
        pricing=(("prompt", Decimal("0.0000000356")), ("completion", Decimal("0.0000000815")),
                 ("input_cache_write", Decimal("0.0000000375")), ("web_search", Decimal("0.01"))),
    )


def test_openrouter_quote_rounds_tariffs_up_and_pins_economic_identity(endpoint):
    quote = OpenRouterTextQuote.from_catalog([endpoint], endpoint.model, endpoint.tag, 512)
    assert (quote.input_nusd, quote.output_nusd, quote.ceiling_nusd) == (38, 82, 39_887_872)
    same = replace(endpoint, pricing=tuple(reversed(endpoint.pricing)))
    revised_rate = replace(endpoint, pricing=(*endpoint.pricing[:-1], ("web_search", Decimal("0.02"))))
    assert quote.price_revision == OpenRouterTextQuote.from_catalog([same], endpoint.model, endpoint.tag, 256).price_revision
    assert quote.price_revision != OpenRouterTextQuote.from_catalog([revised_rate], endpoint.model, endpoint.tag, 512).price_revision


@pytest.mark.parametrize(("tag", "suffix"), [("vendor/fp4", ""), ("vendor/fp4", "/east"), ("vendor", "")])
def test_openrouter_quotes_require_an_exact_unique_endpoint(endpoint, tag, suffix):
    peer = replace(endpoint, tag=endpoint.tag + suffix)
    with pytest.raises(SpendError, match="one exact catalog row"):
        OpenRouterTextQuote.from_catalog([endpoint, peer], endpoint.model, tag, 512)


@pytest.mark.parametrize(("field", "amount"), [("unknown_fee", "0"), ("request", "0.01"), ("internal_reasoning", "0.01")])
def test_openrouter_quote_rejects_unpriced_charge_dimensions(endpoint, field, amount):
    endpoint = replace(endpoint, pricing=(*endpoint.pricing, (field, Decimal(amount))))
    with pytest.raises(SpendError, match=r"unsupported price field|unsupported request or reasoning fee"):
        OpenRouterTextQuote.from_catalog([endpoint], endpoint.model, endpoint.tag, 512)


def test_openrouter_quote_requires_a_published_output_cap_and_parameter(endpoint):
    for unpriced in (replace(endpoint, max_completion_tokens=None), replace(endpoint, supported_parameters=())):
        with pytest.raises(SpendError, match="no verified context and output limits"):
            OpenRouterTextQuote.from_catalog([unpriced], endpoint.model, endpoint.tag, 512)
    with pytest.raises(SpendError, match="must fit"):
        OpenRouterTextQuote.from_catalog([endpoint], endpoint.model, endpoint.tag, 8193)


def test_openrouter_quote_pins_canonical_identity_and_preserves_legacy_records(endpoint):
    args = ([endpoint], endpoint.model, endpoint.tag, 512)
    legacy = OpenRouterTextQuote.from_catalog(*args, configured_instance="openrouter")
    pinned = OpenRouterTextQuote.from_catalog(
        *args, configured_instance="openrouter", canonical_model=f"{endpoint.model}-20260826",
    )
    revised = OpenRouterTextQuote.from_catalog(
        *args, configured_instance="openrouter", canonical_model=f"{endpoint.model}-20261002",
    )
    assert "canonical_model" not in legacy.record()
    assert OpenRouterTextQuote.from_record(legacy.record()) == legacy
    assert OpenRouterTextQuote.from_record(pinned.record()) == pinned
    assert pinned.ceiling_nusd == revised.ceiling_nusd == legacy.ceiling_nusd
    assert len({legacy.price_revision, pinned.price_revision, revised.price_revision}) == 3
