"""Qualify the exact anonymous endpoint catalog request and price observations."""

import asyncio
from decimal import Decimal

import httpx
import pytest

pytest.importorskip("openai")

from llmcore.exceptions import ProviderError
from llmcore.providers import openrouter_endpoint_prices
from llmcore.providers.openrouter_provider import OpenRouterProvider


MODEL = "vendor/model"


def catalog():
    return {"data": {"id": MODEL, "endpoints": [
        {"model_id": MODEL, "tag": "vendor/eu", "provider_name": "Vendor",
         "context_length": 131072, "max_completion_tokens": 4096,
         "supported_parameters": ["max_tokens", "reasoning", "max_tokens"],
         "pricing": {"prompt": "0.0000000356", "completion": "0.0000000815",
                     "input_cache_write": "0.000000087", "future_fee": "0.005"}},
        {"model_id": MODEL, "tag": "vendor/flex", "provider_name": "Vendor",
         "context_length": 32768, "max_completion_tokens": None,
         "supported_parameters": ["max_tokens"],
         "pricing": {"prompt": "0.00000004", "completion": "0.00000007", "discount": 0.125}},
    ]}}


@pytest.fixture
def routed_catalog(monkeypatch):
    provider = OpenRouterProvider({"api_key": "private-fixture",
                                   "base_url": "https://private-gateway.invalid/api/v1"})
    original = httpx.AsyncClient

    def install(handler):
        def client(*args, **kwargs):
            return original(*args, **kwargs, transport=httpx.MockTransport(handler))
        monkeypatch.setattr(httpx, "AsyncClient", client)

    return provider, install


@pytest.mark.asyncio
async def test_endpoint_catalog_has_exact_anonymous_routes_and_prices(routed_catalog):
    provider, install = routed_catalog
    requests = []

    def answer(request):
        requests.append(request)
        assert request.method == "GET" and not request.content
        assert str(request.url) == f"https://openrouter.ai/api/v1/models/{MODEL}/endpoints"
        assert "authorization" not in request.headers
        return httpx.Response(200, json=catalog())

    install(answer)
    fixed, flex = await provider.get_model_endpoint_prices(MODEL)
    assert len(requests) == 1
    assert (fixed.model, fixed.tag, fixed.context_length, fixed.max_completion_tokens) == (
        MODEL, "vendor/eu", 131072, 4096,
    )
    assert fixed.supported_parameters == ("max_tokens", "reasoning")
    assert dict(fixed.pricing) == {
        "prompt": Decimal("0.0000000356"), "completion": Decimal("0.0000000815"),
        "input_cache_write": Decimal("0.000000087"), "future_fee": Decimal("0.005"),
    }
    assert flex.tag == "vendor/flex" and flex.max_completion_tokens is None
    assert dict(flex.pricing)["discount"] == Decimal("0.125")
    await provider.close()


@pytest.mark.asyncio
async def test_pinned_endpoint_scope_ignores_another_tariff_without_hiding_ambiguous_tags(routed_catalog):
    from llmcore.providers.openrouter_spending import OpenRouterTextQuote
    from llmcore.routing.reservations import SpendError

    provider, install = routed_catalog
    payload = catalog()
    rows = payload["data"]["endpoints"]
    rows[0]["pricing"]["overrides"] = [{"utc_start": 0, "utc_end": 1400, "prompt": "0.00000001"}]
    rows[1]["max_completion_tokens"] = 1024
    install(lambda _: httpx.Response(200, json=payload))
    try:
        with pytest.raises(ProviderError, match="Could not verify"):
            await provider.get_model_endpoint_prices(MODEL)
        exact = await provider.get_model_endpoint_prices(MODEL, endpoint="vendor/flex")
        quote = OpenRouterTextQuote.from_catalog(exact, MODEL, "vendor/flex", 256)
        assert quote.endpoint == "vendor/flex" and quote.input_nusd == 40
        with pytest.raises(ProviderError, match="Could not verify"):
            await provider.get_model_endpoint_prices(MODEL, endpoint="vendor/eu")

        rows.append({**rows[1], "tag": "VENDOR/FLEX/replica"})
        ambiguous = await provider.get_model_endpoint_prices(MODEL, endpoint="vendor/flex")
        assert len(ambiguous) == 2
        with pytest.raises(SpendError, match="one exact catalog row"):
            OpenRouterTextQuote.from_catalog(ambiguous, MODEL, "vendor/flex", 256)
    finally:
        await provider.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("fault", ["redirect", "not_found", "oversize", "wrong_model", "bad_price", "bad_limit"])
async def test_endpoint_catalog_refuses_unconfirmed_observations(routed_catalog, fault):
    provider, install = routed_catalog
    requests = []

    def answer(request):
        requests.append(request.url.host)
        if fault == "redirect":
            return httpx.Response(302, headers={"location": "https://outside.invalid/"})
        if fault == "not_found":
            return httpx.Response(404, text="private response diagnostic")
        if fault == "oversize":
            return httpx.Response(200, content=b" " * (512 * 1024 + 1))
        payload = catalog()
        endpoint = payload["data"]["endpoints"][0]
        if fault == "wrong_model":
            endpoint["model_id"] = "vendor/other"
        if fault == "bad_price":
            endpoint["pricing"]["prompt"] = "NaN"
        if fault == "bad_limit":
            endpoint["max_completion_tokens"] = True
        return httpx.Response(200, json=payload)

    install(answer)
    with pytest.raises(ProviderError, match="Could not verify the public OpenRouter endpoint catalog") as error:
        await provider.get_model_endpoint_prices(MODEL)
    assert requests == ["openrouter.ai"]
    if fault == "not_found":
        assert error.value.status_code == 404 and "private response diagnostic" not in str(error.value)
    with pytest.raises(ValueError, match="exact OpenRouter author/model slug"):
        await provider.get_model_endpoint_prices("vendor/..")
    assert requests == ["openrouter.ai"]
    await provider.close()


@pytest.mark.asyncio
async def test_public_endpoint_reader_cancels_a_stalled_response(routed_catalog, monkeypatch):
    provider, install = routed_catalog
    streamed = []

    class StalledCatalog(httpx.AsyncByteStream):
        async def __aiter__(self):
            yield b'{"data":'
            await asyncio.Event().wait()

        async def aclose(self):
            streamed.append("closed")

    monkeypatch.setattr(openrouter_endpoint_prices, "_TIMEOUT_SECONDS", 0.05)
    install(lambda _: httpx.Response(200, stream=StalledCatalog()))
    with pytest.raises(ProviderError, match="Could not verify the public OpenRouter endpoint catalog"):
        await openrouter_endpoint_prices.read_endpoint_prices(MODEL)
    assert streamed == ["closed"]
    await provider.close()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("published_id", "canonical"),
    [(MODEL, "vendor/model-20260826"), ("vendor/different", "vendor/model-20260826"),
     (MODEL, "unrelated/model"), (MODEL, None)],
)
async def test_canonical_model_comes_from_the_exact_anonymous_model_record(routed_catalog, published_id, canonical):
    provider, install = routed_catalog

    def answer(request):
        assert request.method == "GET" and str(request.url) == f"https://openrouter.ai/api/v1/model/{MODEL}"
        assert "Authorization" not in request.headers
        return httpx.Response(200, json={"data": {"id": published_id, "canonical_slug": canonical}})

    install(answer)
    if published_id == MODEL and canonical == "vendor/model-20260826":
        assert await openrouter_endpoint_prices.read_canonical_model(MODEL) == canonical
    else:
        with pytest.raises(ProviderError, match="Could not verify the public OpenRouter canonical model"):
            await openrouter_endpoint_prices.read_canonical_model(MODEL)
    await provider.close()
