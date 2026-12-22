import hashlib
import json
from contextlib import asynccontextmanager, nullcontext
from unittest.mock import AsyncMock, MagicMock

import pytest

from llmcore.model_cards.schema import ModelCard
from llmcore.routing.context_manifest import AttemptContextPolicy
from llmcore.routing.observations import ObservationRequest, TransportFailure
from llmcore.routing.reservations import (
    CardStreamTerminal,
    GuardedAttempt,
    SpendError,
    SpendQuote,
    SpendUnconfirmed,
    VerifiedTextReply,
)
from llmcore.routing.scheduling import call_provider
from llmcore.routing.verified_chat import VerifiedChatCapture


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


@pytest.mark.parametrize("options", [
    {"tools": [{"type": "function", "name": "read"}]},
    {"tool_choice": "required"},
    {"input": [{"type": "function_call_output", "call_id": "call", "output": "fixture"}]},
])
def test_guarded_responses_requires_a_completion_key_for_native_tools(options):
    guard, sdk = AsyncMock(), MagicMock()
    dispatch = GuardedAttempt(guard, quote(), expected_destination_revision="destination")
    body = {"model": "review", "stream": True, "store": False,
            "input": [{"type": "message", "role": "user", "content": "Review."}], **options}
    with pytest.raises(SpendError, match="require a pinned completion"):
        dispatch.stream_responses(sdk, body, chunks=MagicMock(), extract_text=MagicMock(), map_error=MagicMock())
    guard.admit.assert_not_awaited()
    sdk.with_options.assert_not_called()


@pytest.mark.asyncio
@pytest.mark.parametrize("destination,key", [(None, "0" * 32), ("pinned", None), ("pinned", "invalid")])
async def test_native_chat_capture_requires_exact_attempt_and_destination(destination, key):
    guard, sdk, save = AsyncMock(), MagicMock(), AsyncMock()
    dispatch = GuardedAttempt(guard, quote(), completion_key=key, expected_destination_revision=destination,
                              verified_chat_capture=VerifiedChatCapture(4096, save))
    with pytest.raises(SpendError, match="pinned destination and charge ID|encoded for recovery"):
        await dispatch.create(sdk, [], {}, output_key="max_tokens")
    sdk.with_options.assert_not_called()
    guard.admit.assert_not_awaited()
    save.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize("stream", [False, True], ids=["buffered", "streamed"])
@pytest.mark.parametrize("sdk", [False, True], ids=["httpx", "sdk"])
@pytest.mark.parametrize("outcome", ["confirmed", "save-failure", "settlement-failure", "oversized", "wrong-tool",
                                     "missing-usage", "over-limit", "wrong-destination"])
async def test_native_chat_reply_handoff_is_bound_to_wire_before_settlement(stream, sdk, outcome):
    import httpx

    from llmcore.routing.destination import native_chat_request_revision
    from llmcore.routing.reservations import DestinationChanged

    guard = MagicMock()
    guard.admit = AsyncMock()
    guard.finish = AsyncMock(side_effect=OSError if outcome == "settlement-failure" else None)
    guard.stage_native = AsyncMock(side_effect=OSError if outcome == "save-failure" else None)
    base_url = "http://127.0.0.1:9100/v1/"
    destination = native_chat_request_revision(base_url + "chat/completions")
    pinned = "wrong" if outcome == "wrong-destination" else destination
    capture = VerifiedChatCapture(32 if outcome == "oversized" else 4096, guard.stage_native)
    key = "0" * 32
    envelope = {"id": "response", "model": "review", "created": 0}
    overrun = outcome == "over-limit"
    counts = {"prompt_tokens": 5, "completion_tokens": 2 if overrun else 1}
    usage = {**counts, "total_tokens": sum(counts.values()),
             "completion_tokens_details": {"reasoning_tokens": 1},
             "prompt_tokens_details": {"cached_tokens": 3}}
    arguments = '{ "path": "café.txt" }'
    tool_call = {"id": "a", "type": "function", "function": {
        "name": "other" if outcome == "wrong-tool" else "read", "arguments": arguments,
    }}
    observed = []

    def request(req):
        observed.append(json.loads(req.content))
        if stream:
            chunks = [
                {"choices": [{"index": 0, "delta": {"role": "assistant", "reasoning_content": "do not retain",
                 "tool_calls": [{"index": 0, **tool_call, "function": {**tool_call["function"],
                                "arguments": arguments[:10]}}]}, "finish_reason": None}]},
                {"choices": [{"index": 0, "delta": {"tool_calls": [{"index": 0, "function": {
                    "arguments": arguments[10:],
                }}]}, "finish_reason": None}]},
                {"choices": [{"index": 0, "delta": {}, "finish_reason": "tool_calls"}]},
            ]
            if outcome != "missing-usage":
                chunks.append({"choices": [], "usage": usage})
            frames = ["data: " + json.dumps({**envelope, "object": "chat.completion.chunk", **chunk}) + "\n\n"
                      for chunk in chunks]
            return httpx.Response(200, headers={"content-type": "text/event-stream"},
                                  content="".join(frames) + "data: [DONE]\n\n")
        reply = {**envelope, "object": "chat.completion", "choices": [{"index": 0, "finish_reason": "tool_calls",
                 "message": {"role": "assistant", "reasoning_content": "do not retain", "tool_calls": [tool_call]}}]}
        if outcome != "missing-usage":
            reply["usage"] = usage
        return httpx.Response(200, json=reply)

    async def sdk_chunks(source, model):
        async for chunk in source:
            yield chunk.model_dump(exclude_none=True)

    async def httpx_chunks(response):
        async for line in response.aiter_lines():
            if line.startswith("data: {"):
                yield json.loads(line[6:])

    async def invoke(client):
        dispatch = GuardedAttempt(guard, quote(), completion_key=key, expected_destination_revision=pinned,
                                  verified_chat_capture=capture)
        messages = [{"role": "user", "content": "Read the file"}]
        params = {"tools": [{"type": "function", "function": {"name": "read"}}], "max_tokens": 1}
        if sdk:
            openai = pytest.importorskip("openai")
            transport = openai.AsyncOpenAI(api_key="fixture", base_url=base_url, http_client=client)
            if not stream:
                return await dispatch.create(transport, messages, params, output_key="max_tokens")
            reply = dispatch.stream(transport, messages, params, output_key="max_tokens", chunks=sdk_chunks,
                                    extract_text=lambda _: "", map_error=lambda exc, _: exc)
        elif not stream:
            return await dispatch.create_httpx(client, messages, params, output_key="max_tokens", check_response=MagicMock())
        else:
            reply = dispatch.stream_httpx(client, messages, params, output_key="max_tokens", chunks=httpx_chunks,
                                          extract_text=lambda _: "", check_response=MagicMock())
        return [chunk async for chunk in reply]

    async with httpx.AsyncClient(base_url=base_url, transport=httpx.MockTransport(request)) as client:
        if outcome == "confirmed":
            await invoke(client)
        else:
            with pytest.raises(DestinationChanged if pinned != destination else SpendUnconfirmed):
                await invoke(client)
    if outcome == "wrong-destination":
        assert observed == []
        guard.admit.assert_not_awaited()
        return

    guard.admit.assert_awaited_once_with(key, quote())
    guard.finish.assert_awaited_once_with(key, usage=None if outcome == "missing-usage" else counts,
                                          model=None if stream and outcome == "missing-usage" else "review")
    if outcome not in {"confirmed", "settlement-failure", "save-failure"}:
        guard.stage_native.assert_not_awaited()
        return
    saved_key, proof = guard.stage_native.await_args.args
    assert saved_key == key and len(observed) == 1
    assert proof.destination_revision == destination
    actual = json.dumps(observed[0], sort_keys=True, separators=(",", ":"))
    assert proof.request_sha256 == hashlib.sha256(actual.encode()).hexdigest()
    assert proof.response()["choices"][0]["message"]["tool_calls"] == [tool_call]
    assert proof.response()["usage"] == usage
    assert "do not retain" not in proof.response_json
    calls = [call[0] for call in guard.mock_calls]
    assert calls.index("stage_native") < calls.index("finish")


@pytest.mark.asyncio
@pytest.mark.parametrize("opted_in, tokens", [(False, 2), (True, 2), (True, 3)])
async def test_card_native_stage_boundary_does_not_publish_unverified_usage(opted_in, tokens):
    guard = AsyncMock()
    guard.verified_text_reply_limit = 0
    key = "0" * 32
    samples = []
    context = AttemptContextPolicy(b"x" * 32, capture_manifest=False, stream_activity_observer=samples.append)
    observation = ObservationRequest(lambda _: None, None, context).begin(
        "deepseek", "deepseek", "review", streaming=True,
    )
    dispatch = GuardedAttempt(
        guard, quote(), observation=observation, completion_key=key,
        expected_destination_revision="destination", stage_native_card=opted_in,
    )
    usage = {"prompt_tokens": 1, "completion_tokens": tokens}
    frame = {"id": "response", "model": "review", "usage": usage,
             "choices": [{"delta": {"content": "reviewed"}, "finish_reason": "stop"}]}

    async def frames():
        yield frame

    @asynccontextmanager
    async def prepare():
        yield frames()

    stream = dispatch._verified_stream({"messages": []}, prepare, extract_text=lambda _: "reviewed")
    assert await anext(stream) == frame
    assert not samples
    if opted_in and tokens == 2:
        assert await anext(stream) == CardStreamTerminal(key, dispatch.quote, usage)
        assert [sample.drained for sample in samples] == [True]
        guard.finish.assert_not_awaited()
        # If the consumer stops at the boundary the verified usage is still owed.
        await stream.aclose()
    else:
        with pytest.raises(StopAsyncIteration):
            await anext(stream)
    assert [sample.drained for sample in samples] == [True]
    guard.finish.assert_awaited_once_with(key, usage=usage, model="review")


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
@pytest.mark.parametrize("mode", ["terminal", "tool", "staging-error"])
@pytest.mark.parametrize(("cache_usage", "expected_cached"), [
    ({"prompt_cache_hit_tokens": 2}, 2),
    ({"cache_read_input_tokens": 1}, 1),
    ({"prompt_tokens_details": {"cached_tokens": 0}}, 0),
    ({"prompt_tokens_details": {"cached_tokens": 3}}, None),
    ({"prompt_cache_hit_tokens": True}, None),
    ({}, None),
], ids=["cache-hit", "cache-read", "zero", "excessive", "invalid", "missing"])
async def test_pinned_buffered_text_reply_only_stages_terminal_text(mode, cache_usage, expected_cached, sdk):
    import httpx

    from llmcore.routing.destination import native_chat_request_revision

    base_url = "http://127.0.0.1:9100/v1/"
    revision = native_chat_request_revision(base_url + "chat/completions")
    guard = MagicMock()
    guard.admit = AsyncMock()
    guard.verified_text_reply_limit = 128
    guard.stage_verified_text_reply = AsyncMock()
    if mode == "staging-error":
        guard.stage_verified_text_reply.side_effect = OSError("Journal unavailable")
    guard.finish = AsyncMock()
    usage = {"prompt_tokens": 2, "completion_tokens": 1}

    def request(req):
        reply = {"role": "assistant", "content": "a", "reasoning_content": "private reasoning"}
        return httpx.Response(200, json={
            "id": "response", "object": "chat.completion", "created": 0, "model": "review",
            "usage": {"total_tokens": 3, **usage, **cache_usage},
            "choices": [{"index": 0, "message": reply, "finish_reason": "tool_calls" if mode == "tool" else "stop"}],
        })

    outcome = pytest.raises(SpendUnconfirmed, match="could not be saved") if mode == "staging-error" else nullcontext()
    with outcome:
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
    if mode != "tool":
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
async def test_admission_and_usage_around_wire_send(outcome, monkeypatch):
    pytest.importorskip("openai")
    admission_clock = iter((10, 23))
    monkeypatch.setattr("llmcore.routing.reservations.monotonic_ns", lambda: next(admission_clock))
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
        assert [event.budget_admission_ns for event in observations] == [None, None, 13, None]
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
    assert [event.budget_admission_ns for event in observations if event.budget_admission_ns is not None] == [13]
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
