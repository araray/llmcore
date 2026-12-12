from unittest.mock import AsyncMock, MagicMock

import pytest

from llmcore.model_cards.schema import ModelCard
from llmcore.routing.observations import ObservationRequest, TransportFailure
from llmcore.routing.reservations import GuardedAttempt, SpendError, SpendQuote, SpendUnconfirmed, VerifiedTextReply
from llmcore.routing.scheduling import call_provider


def card():
    return ModelCard(
        provider="deepseek",
        model_id="review",
        model_type="chat",
        context={"max_input_tokens": 10, "max_output_tokens": 4},
        pricing={
            "per_million_tokens": {"input": 0.0011, "output": 0.0022, "reasoning_output": 0.0091},
            "context_tiers": [
                {"threshold_tokens": 5, "input_price": 0.0041, "output_price": 0.005}
            ],
        },
    )


def quote():
    return SpendQuote.from_card("deepseek", "review", card(), 2)


@pytest.mark.asyncio
@pytest.mark.parametrize("sdk", [False, True], ids=["httpx", "sdk"])
@pytest.mark.parametrize("outcome", ["confirmed", "settlement_failure", "missing_usage", "over_limit", "oversized"])
async def test_pinned_streamed_text_reply_is_staged_before_settlement(outcome, sdk):
    from contextlib import asynccontextmanager

    guard = MagicMock()
    guard.admit = AsyncMock()
    guard.verified_text_reply_limit = 3 if outcome == "oversized" else 16
    guard.stage_verified_text_reply = AsyncMock()
    guard.finish = AsyncMock(side_effect=OSError if outcome == "settlement_failure" else None)
    dispatch = GuardedAttempt(guard, quote(), expected_destination_revision="test-destination")
    tok = 3 if outcome == "over_limit" else 2
    envelope = {"id": "response", "model": "review"}

    async def frames():
        yield {**envelope, "choices": [{"delta": {"content": "a€"}, "finish_reason": None}]}
        yield {**envelope, "choices": [{"delta": {}, "finish_reason": "stop"}]}
        if outcome != "missing_usage":
            yield {**envelope, "choices": [], "usage": {
                "prompt_tokens": 1, "completion_tokens": tok, "completion_tokens_details": {"reasoning_tokens": 1},
                "prompt_tokens_details": {"cached_tokens": 0},
            }}

    @asynccontextmanager
    async def prepared():
        yield frames()

    async def invoke():
        stream = dispatch._verified_stream(
            {"messages": [], "max_tokens": 2, "thinking_token_budget": 0}, prepared, sdk=sdk,
            extract_text=lambda chunk: (chunk["choices"][0]["delta"].get("content", "") if chunk["choices"] else ""),
        )
        return [chunk async for chunk in stream]

    if outcome in ("missing_usage", "settlement_failure"):
        with pytest.raises(SpendUnconfirmed):
            await invoke()
    else:
        await invoke()
    attempt = guard.admit.await_args.args[0]
    if outcome in ("confirmed", "settlement_failure"):
        guard.stage_verified_text_reply.assert_awaited_once_with(
            attempt, VerifiedTextReply("a€", "stop", "review", "test-destination", 1, 2,
                                       output_limit=2, reasoning_limit=0, reasoning_tokens=1, cached_prompt_tokens=0),
        )
        guard.finish.assert_awaited_once_with(attempt, usage={"prompt_tokens": 1, "completion_tokens": 2}, model="review")
        calls = [call[0] for call in guard.mock_calls]
        assert calls.index("stage_verified_text_reply") < calls.index("finish")
    else:
        guard.stage_verified_text_reply.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize("sdk", [False, True], ids=["httpx", "sdk"])
@pytest.mark.parametrize("terminal", [True, False])
@pytest.mark.parametrize(("cache_usage", "expected_cached"), [
    ({"prompt_cache_hit_tokens": 2}, 2),
    ({"cache_read_input_tokens": 1}, 1),
    ({"prompt_tokens_details": {"cached_tokens": 0}}, 0),
    ({"prompt_tokens_details": {"cached_tokens": 3}}, None),
    ({"prompt_cache_hit_tokens": True}, None),
    ({}, None),
], ids=["cache-hit", "cache-read", "zero", "excessive", "invalid", "missing"])
async def test_pinned_buffered_text_reply_only_stages_terminal_text(terminal, cache_usage, expected_cached, sdk):
    import httpx

    from llmcore.routing.destination import native_chat_request_revision

    base_url = "http://127.0.0.1:9100/v1/"
    revision = native_chat_request_revision(base_url + "chat/completions")
    guard = MagicMock()
    guard.admit = AsyncMock()
    guard.verified_text_reply_limit = 128
    guard.stage_verified_text_reply = AsyncMock()
    guard.finish = AsyncMock()
    usage = {"prompt_tokens": 2, "completion_tokens": 1}

    def request(req):
        reply = {"role": "assistant", "content": "a", "reasoning_content": "private reasoning"}
        return httpx.Response(200, json={
            "id": "response", "object": "chat.completion", "created": 0, "model": "review",
            "usage": {"total_tokens": 3, **usage, **cache_usage},
            "choices": [{"index": 0, "message": reply, "finish_reason": "stop" if terminal else "tool_calls"}],
        })

    async with httpx.AsyncClient(base_url=base_url, transport=httpx.MockTransport(request)) as client:
        dispatch = GuardedAttempt(guard, quote(), expected_destination_revision=revision)
        if sdk:
            openai = pytest.importorskip("openai")
            sdk_client = openai.AsyncOpenAI(api_key="fixture", base_url=base_url, http_client=client)
            await dispatch.create(sdk_client, [], {}, output_key="max_tokens")
        else:
            await dispatch.create_httpx(client, [], {}, output_key="max_tokens", check_response=MagicMock())
    attempt = guard.admit.await_args.args[0]
    guard.finish.assert_awaited_once_with(attempt, usage=usage, model="review")
    if terminal:
        guard.stage_verified_text_reply.assert_awaited_once_with(
            attempt, VerifiedTextReply("a", "stop", "review", revision, 2, 1, output_limit=2,
                                       cached_prompt_tokens=expected_cached),
        )
    else:
        guard.stage_verified_text_reply.assert_not_awaited()


def test_quotes_use_upper_tariff_and_pin_card_contents():
    q = quote()
    assert (q.input_nusd, q.output_nusd, q.ceiling_nusd) == (5, 10, 70)
    c = card()
    c.pricing.per_million_tokens.output = 3
    newer = SpendQuote.from_card("deepseek", "review", c, 20)
    assert newer.price_revision != q.price_revision and newer.output_limit == 4
    for provider, model, candidate in [
        ("kimi", "review", c),
        ("deepseek", "unknown", c),
        ("deepseek", "review", None),
    ]:
        with pytest.raises(SpendError):
            SpendQuote.from_card(provider, model, candidate, 2)


@pytest.mark.asyncio
@pytest.mark.parametrize("outcome", ["success", "timeout", "incomplete", "wrong-model", "denied"])
async def test_admission_and_usage_around_wire_send(outcome):
    pytest.importorskip("openai")
    guard, sdk, response = AsyncMock(), MagicMock(), MagicMock()
    send = sdk.with_options.return_value.post = AsyncMock(return_value=response)
    counts = {"prompt_tokens": 2, "completion_tokens": 1}
    response.model_dump.return_value = {
        "model": "alternate" if outcome == "wrong-model" else "review",
        "usage": {} if outcome == "incomplete" else counts,
    }
    dispatch = GuardedAttempt(guard, quote())
    observations = []

    class Adapter:
        model_card_provider = "deepseek"

        async def chat_completion(self, *, model, guarded_attempt, context, **params):
            return await guarded_attempt.create(sdk, context, params, output_key="max_tokens")

    async def invoke(**params):
        return await call_provider(
            Adapter(), schedule=None, model="review", instance="review-seat",
            context=[], guarded_attempt=dispatch,
            observations=ObservationRequest(observations.append, None),
            **params,
        )

    if outcome == "denied":
        guard.admit.side_effect = ValueError("insufficient")
        with pytest.raises(SpendError):
            await invoke()
        send.assert_not_awaited()
        guard.finish.assert_not_awaited()
        assert [event.phase for event in observations] == ["resolved", "adapter_entered", "budget_denied", "finished"]
        assert observations[-1].outcome == "budget_denied"
        assert observations[-1].reservation_id == guard.admit.await_args.args[0]
        return
    if outcome == "timeout":
        send.side_effect = TimeoutError
        with pytest.raises(TimeoutError):
            await invoke()
    elif outcome == "wrong-model":
        with pytest.raises(SpendError, match="selected model"):
            await invoke()
    else:
        await invoke(max_tokens=8)
    sdk.with_options.assert_called_once_with(max_retries=0)
    assert send.await_args.kwargs["body"]["max_tokens"] == 2
    assert send.await_args.kwargs["options"]["follow_redirects"] is False
    attempt, received_quote = guard.admit.await_args.args
    assert received_quote == quote()
    guard.finish.assert_awaited_once_with(
        attempt,
        usage=counts if outcome == "success" else None,
        model=None if outcome == "timeout" else response.model_dump.return_value["model"],
    )
    assert observations[2].phase == "sdk_entered" and observations[2].reservation_id == attempt
    assert observations[-1].configured_instance == "review-seat" and observations[-1].provider == "deepseek"
    assert observations[-1].outcome == ("unconfirmed" if outcome in {"timeout", "wrong-model"} else "returned")
    assert observations[-1].transport_failure == (TransportFailure("timeout") if outcome == "timeout" else None)
    assert (observations[-1].prompt_tokens, observations[-1].completion_tokens) == (
        (None, None) if outcome in {"timeout", "incomplete"} else (2, 1)
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "params", [{"made_up": 1}, {"tools": [{"type": "hosted_search"}]}, {"n": 2}]
)
async def test_unpriced_wire_option_denied_before_admission(params):
    guard = AsyncMock()
    with pytest.raises(SpendError):
        await GuardedAttempt(guard, quote()).create(
            MagicMock(), [], params, output_key="max_tokens"
        )
    guard.admit.assert_not_awaited()


@pytest.mark.parametrize("invalid", [True, 1.0, 2, None])
def test_invalid_reported_total_is_uncertain(invalid):
    from llmcore.routing.reservations import reported_token_counts

    assert (
        reported_token_counts(
            {"usage": {"prompt_tokens": 1, "completion_tokens": 0, "total_tokens": invalid}}
        )
        is None
    )


def test_named_native_deployment_prefers_its_own_card_and_preserves_instance_identity(monkeypatch):
    pytest.importorskip("openai")
    from llmcore.api import LLMCore
    from llmcore.model_cards.schema import ModelCardSummary
    from llmcore.providers.base import adapter_name
    from llmcore.providers.deepseek_provider import DeepSeekProvider

    llm = object.__new__(LLMCore)
    deployment = DeepSeekProvider({"_instance_name": "private", "api_key": "offline"})
    standard = card()
    override = standard.model_copy(update={"provider": "private"}, deep=True)
    override.pricing.per_million_tokens.input = 5
    cards = {"deepseek": {standard.model_id: standard}, "private": {}}
    monkeypatch.setattr(llm, "get_model_card", lambda name, model: cards[name].get(model))
    monkeypatch.setattr(llm, "list_model_cards", lambda provider_name: [
        ModelCardSummary.from_card(c) for c in cards[provider_name].values()
    ])
    assert deployment.get_name() == "private" and adapter_name(deployment) == "deepseek"
    baseline = llm._quote_chat_request(deployment, "review", 2)
    assert baseline.provider == "deepseek"
    cards["private"]["review"] = override
    custom = llm._quote_chat_request(deployment, "review", 2)
    assert custom.provider == "private" and custom.ceiling_nusd > baseline.ceiling_nusd
    assert custom.price_revision != baseline.price_revision
    assert [(c.provider, c.model_id) for c in llm.list_chat_model_cards(deployment)] == [("private", "review")]
    override.pricing.currency = "EUR"
    with pytest.raises(SpendError, match="No supported USD"):
        llm._quote_chat_request(deployment, "review", 2)
