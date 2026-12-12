"""Verify qualified text catalog arithmetic and refuse ambiguous spending routes."""

import json
from dataclasses import replace
from decimal import Decimal
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from llmcore.providers.openrouter_endpoint_prices import OpenRouterEndpointPrice
from llmcore.providers.openrouter_spending import OpenRouterTextQuote
from llmcore.routing.reservations import GuardedAttempt, SpendError
from llmcore.routing.verified_chat import VerifiedChatCapture


@pytest.fixture
def endpoint():
    return OpenRouterEndpointPrice(
        model="vendor/model", tag="vendor/fp4", provider_name="Vendor", context_length=1_048_576,
        max_completion_tokens=8192, supported_parameters=("max_tokens",),
        pricing=(("prompt", Decimal("0.0000000356")), ("completion", Decimal("0.0000000815")),
                 ("input_cache_write", Decimal("0.0000000375")), ("web_search", Decimal("0.01"))),
    )


def test_native_reply_capture_refuses_managed_generation_accounting(endpoint):
    quote = OpenRouterTextQuote.from_catalog([endpoint], endpoint.model, endpoint.tag, 64)
    with pytest.raises(SpendError, match="card-priced native transport"):
        GuardedAttempt(AsyncMock(), quote, verified_chat_capture=VerifiedChatCapture(4096, AsyncMock()))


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


def test_structured_quote_binds_the_exact_endpoint_and_preserves_text_quotes(endpoint):
    compatible = replace(endpoint, supported_parameters=("max_tokens", "response_format", "structured_outputs"))
    other = replace(compatible, tag="other/fp4")
    quote_options = {"configured_instance": "openrouter"}
    base = OpenRouterTextQuote.from_catalog([compatible], endpoint.model, endpoint.tag, 64, **quote_options)
    structured = OpenRouterTextQuote.from_catalog(
        [compatible], endpoint.model, endpoint.tag, 64, advertise_structured_outputs=True, **quote_options,
    )
    unsupported = OpenRouterTextQuote.from_catalog(
        [endpoint, other], endpoint.model, endpoint.tag, 64, advertise_structured_outputs=True, **quote_options,
    )
    assert structured.structured_outputs and OpenRouterTextQuote.from_record(structured.record()) == structured
    assert not base.structured_outputs and OpenRouterTextQuote.from_record(base.record()) == base
    assert not unsupported.structured_outputs
    assert structured.price_revision != base.price_revision
    assert structured.output_limit == base.output_limit and structured.ceiling_nusd == base.ceiling_nusd
    messages = [{"role": "user", "content": "Return a ballot."}]
    schema = {"type": "json_schema", "json_schema": {"name": "ballot", "schema": {"type": "object"}, "strict": True}}
    body = structured.body(messages, stream=True, response_format=schema)
    assert body["response_format"] == schema
    assert {key: val for key, val in body.items() if key != "response_format"} == base.body(messages, stream=True)
    with pytest.raises(SpendError, match="does not admit"):
        base.body(messages, response_format=schema)
    with pytest.raises(SpendError, match="native JSON Schema"):
        structured.body(messages, response_format={"type": "json_object"})
    with pytest.raises(SpendError, match="serializable"):
        malformed = dict(schema, json_schema=dict(schema["json_schema"], schema={"const": float("inf")}))
        structured.body(messages, response_format=malformed)


async def test_managed_stream_opens_on_pull_and_closes_an_unconfirmed_attempt(endpoint, monkeypatch):
    pytest.importorskip("openai")
    from llmcore.providers.openrouter_provider import OpenRouterProvider

    provider = OpenRouterProvider.__new__(OpenRouterProvider)
    quote = OpenRouterTextQuote.from_catalog([endpoint], endpoint.model, endpoint.tag, 64,
                                             configured_instance="router-fixture")
    guard = SimpleNamespace(admit=AsyncMock(), finish=AsyncMock(), bind_openrouter_generation=AsyncMock())
    attempt = GuardedAttempt(guard, quote, completion_key="original")

    async def lines():
        frame = {"id": "gen-fixture", "model": quote.model, "provider": quote.serving_provider,
                 "choices": [{"index": 0, "delta": {"content": "An unconfirmed prefix."}}]}
        yield "data: " + json.dumps(frame)
        yield ""
        pytest.fail("Closing a stream must not drain any remaining provider data")

    closed = AsyncMock()
    response = SimpleNamespace(headers={"content-type": "text/event-stream"}, iter_lines=lines, close=closed)
    send = AsyncMock(return_value=response)
    prepare = AsyncMock(return_value=({}, send))
    settle = AsyncMock()
    monkeypatch.setattr(provider, "_prepare_managed_text", prepare)
    monkeypatch.setattr(provider, "_settle_managed_text", settle)
    unused = await provider.chat_completion([], quote.model, stream=True, guarded_attempt=attempt)
    await unused.aclose()
    prepare.assert_not_awaited()
    guard.admit.assert_not_awaited()
    send.assert_not_awaited()

    live = await provider.chat_completion([], quote.model, stream=True, guarded_attempt=attempt)
    prefix = await anext(live)
    assert prefix["choices"][0]["delta"]["content"] == "An unconfirmed prefix."
    guard.admit.assert_awaited_once_with("original", quote)
    guard.bind_openrouter_generation.assert_awaited_once_with("original", "gen-fixture")
    await live.aclose()
    closed.assert_awaited_once()
    guard.finish.assert_awaited_once_with("original", usage=None, model=None)
    settle.assert_not_awaited()


@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize(("status", "headers", "request_path", "expected"), [
    (429, [("X-Generation-Id", "gen-rejected")], "/api/v1/chat/completions", True),
    (400, [("X-Generation-Id", "gen-rejected")], "/api/v1/chat/completions", True),
    (503, [("X-Generation-Id", "gen-rejected")], "/api/v1/chat/completions", True),
    (302, [("X-Generation-Id", "gen-rejected")], "/api/v1/chat/completions", False),
    (429, [], "/api/v1/chat/completions", False),
    (429, [("X-Generation-Id", "gen-one"), ("X-Generation-Id", "gen-two")], "/api/v1/chat/completions", False),
    (429, [("X-Generation-Id", "gen-one, gen-two")], "/api/v1/chat/completions", False),
    (429, [("X-Generation-Id", "gen-rejected")], "/api/v1/generation", False),
])
async def test_managed_http_rejection_binds_only_one_official_post_id(
    endpoint, monkeypatch, stream, status, headers, request_path, expected,
):
    openai = pytest.importorskip("openai")
    import httpx

    from llmcore.providers.openrouter_provider import OpenRouterProvider
    from llmcore.routing.reservations import SpendUnconfirmed

    provider = OpenRouterProvider.__new__(OpenRouterProvider)
    provider._provider_instance_name = "router-fixture"
    quote = OpenRouterTextQuote.from_catalog([endpoint], endpoint.model, endpoint.tag, 64)
    guard = SimpleNamespace(admit=AsyncMock(), finish=AsyncMock(), bind_openrouter_rejection=AsyncMock())
    attempt = GuardedAttempt(guard, quote, completion_key="original")
    request = httpx.Request("POST", "https://openrouter.ai" + request_path)
    response = httpx.Response(status, headers=headers, request=request)
    send = AsyncMock(side_effect=openai.APIStatusError("fixture rejection", response=response, body={}))
    monkeypatch.setattr(provider, "_prepare_managed_text", AsyncMock(return_value=({}, send)))
    settle = AsyncMock()
    monkeypatch.setattr(provider, "_settle_managed_text", settle)

    with pytest.raises(SpendUnconfirmed) as failure:
        result = await provider.chat_completion([], quote.model, stream=stream, guarded_attempt=attempt)
        if stream:
            await anext(result)
    assert "gen-rejected" not in str(failure.value)
    assert failure.value.rejected_before_response == (stream and status == 429)
    if expected:
        guard.bind_openrouter_rejection.assert_awaited_once_with("original", "gen-rejected", status)
    else:
        guard.bind_openrouter_rejection.assert_not_awaited()
    guard.finish.assert_awaited_once_with("original", usage=None, model=None)
    send.assert_awaited_once()
    settle.assert_not_awaited()



@pytest.mark.parametrize(("local_tools", "error_frame", "status"), [
    (False, {"error": {"code": 502, "message": "private error body"}}, 502),
    (True, {"error": {"code": 429, "message": "private error body"}}, 429),
    (True, {"choices": [{"finish_reason": "error", "error": {"code": 503, "message": "private error body"}}]}, 503),
    (False, {"error": {"code": 200, "message": "private error body"}}, None),
])
async def test_managed_stream_retains_error_status_without_confirming_receipt(
    endpoint, monkeypatch, local_tools, error_frame, status,
):
    pytest.importorskip("openai")
    from llmcore.providers.openrouter_provider import OpenRouterProvider
    from llmcore.routing.reservations import SpendUnconfirmed, pooled_fallback_error

    provider = OpenRouterProvider.__new__(OpenRouterProvider)
    provider._provider_instance_name = "router-fixture"
    provider._native_openai = False
    provider._vendor = None
    endpoint = replace(endpoint, supported_parameters=(*endpoint.supported_parameters, "tools"))
    quote = OpenRouterTextQuote.from_catalog([endpoint], endpoint.model, endpoint.tag, 64, local_tools=local_tools)
    guard = SimpleNamespace(admit=AsyncMock(), finish=AsyncMock(), bind_openrouter_generation=AsyncMock())
    attempt = GuardedAttempt(guard, quote, completion_key="original")
    prefix = {"id": "gen-fixture", "model": quote.model, "provider": quote.serving_provider,
              "choices": [{"index": 0, "delta": {"content": "A partial reply."}, "finish_reason": None}]}

    async def lines():
        for frame in (prefix, error_frame):
            yield "data: " + json.dumps(frame)
            yield ""
        pytest.fail("The managed stream must stop at the error event")

    response = SimpleNamespace(headers={"content-type": "text/event-stream"}, iter_lines=lines, close=AsyncMock())
    send = AsyncMock(return_value=response)
    settle = AsyncMock()
    monkeypatch.setattr(provider, "_prepare_managed_text", AsyncMock(return_value=({}, send)))
    monkeypatch.setattr(provider, "_settle_managed_text", settle)
    stream = await provider.chat_completion([], quote.model, stream=True, guarded_attempt=attempt)
    assert (await anext(stream))["choices"][0]["delta"]["content"] == "A partial reply."
    with pytest.raises(SpendUnconfirmed) as result:
        await anext(stream)
    error = result.value
    assert error.in_band and error.provider_error.status_code == status
    assert "private error body" not in str(error.provider_error)
    assert not error.rejected_before_response and pooled_fallback_error(error) is None
    send.assert_awaited_once()
    response.close.assert_awaited_once()
    guard.bind_openrouter_generation.assert_awaited_once_with("original", "gen-fixture")
    guard.finish.assert_awaited_once_with("original", usage=None, model=None)
    settle.assert_not_awaited()
