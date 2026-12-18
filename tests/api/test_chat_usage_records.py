"""``chat()`` records what each call used, so a session can be costed.

``get_session_token_stats`` and ``estimate_session_cost`` read the session's
interaction log. Only ``record_agent_usage`` wrote to it, so after any number
of plain ``chat()`` calls the statistics showed a few dozen tokens and the cost
was zero at the rates of a model called "unknown".
"""

from __future__ import annotations

import socket
from collections.abc import AsyncGenerator
from dataclasses import asdict
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock, Mock

import pytest

from llmcore import LLMCore
from llmcore.models import Role
from llmcore.providers.openrouter_spending import OpenRouterTextQuote, generation_fingerprint
from llmcore.routing.reservations import SpendQuote, SpendUnconfirmed
from llmcore.sessions.completion import seal_completion
from llmcore.sessions.input_pin import SessionInputPin
from llmcore.sessions.openrouter_pending import OpenRouterStreamTerminal, stage_payload
from llmcore.sessions.pending_reply import session_delta

MINI = "gpt-5.4-mini"
FULL = "gpt-5.4"
UNPRICED = "a-model-with-no-card"

USAGE: dict[str, dict[str, Any]] = {
    MINI: {
        "prompt_tokens": 12000,
        "completion_tokens": 800,
        "total_tokens": 12800,
        "prompt_tokens_details": {"cached_tokens": 10000},
    },
    FULL: {"prompt_tokens": 30000, "completion_tokens": 2000, "total_tokens": 32000},
    UNPRICED: {"prompt_tokens": 500, "completion_tokens": 50, "total_tokens": 550},
}


def _reply(model: str, usage: dict[str, Any] | None) -> dict[str, Any]:
    body: dict[str, Any] = {
        "model": model,
        "choices": [
            {"message": {"role": "assistant", "content": "Paris."}, "finish_reason": "stop"}
        ],
    }
    if usage is not None:
        body["usage"] = usage
    return body


async def _stream(model: str, usage: dict[str, Any] | None) -> AsyncGenerator[dict[str, Any], None]:
    for piece in ("Par", "is."):
        yield {"model": model, "choices": [{"index": 0, "delta": {"content": piece}}]}
    if usage is not None:
        yield {"model": model, "choices": [], "usage": usage}


@pytest.fixture
async def llm(tmp_path, monkeypatch):
    for name in ("OPENAI_API_KEY", "ANTHROPIC_API_KEY", "GOOGLE_API_KEY", "GEMINI_API_KEY"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.chdir(tmp_path)

    def refuse(_self: socket.socket, address: Any, *_args: Any) -> None:
        raise AssertionError(f"a test tried to open a connection to {address!r}")

    monkeypatch.setattr(socket.socket, "connect", refuse)

    instance = await LLMCore.create(
        config_overrides={
            "llmcore": {"default_provider": "openai"},
            "providers": {"openai": {"api_key": "sk-test"}},
            "storage": {
                "vector": {"type": ""},
                "session": {"type": "json", "path": str(tmp_path / "sessions")},
            },
        },
        load_dotenv_file=False,
    )
    provider = instance.get_provider("openai")
    instance.reported = dict(USAGE)  # what the vendor "reports"; a test may change it

    async def chat_completion(
        context: Any, model: str | None = None, stream: bool = False, **_: Any
    ):
        usage = instance.reported.get(model)
        return _stream(model, usage) if stream else _reply(model, usage)

    async def no_listing(*_args: Any, **_kwargs: Any) -> list[Any]:
        return []

    monkeypatch.setattr(provider, "chat_completion", chat_completion)
    monkeypatch.setattr(provider, "get_models_details", no_listing)
    try:
        yield instance
    finally:
        await instance.close()


async def _ask(llm: LLMCore, model: str, *, session_id: str = "s", stream: bool = False) -> str:
    result = await llm.chat(
        "Capital of France?",
        provider_name="openai",
        model_name=model,
        session_id=session_id,
        stream=stream,
    )
    if stream:
        return "".join([piece async for piece in result])
    return result


async def _records(llm: LLMCore, session_id: str = "s") -> list[dict[str, Any]]:
    return (await llm.get_session(session_id)).metadata.get("interactions", [])


@pytest.mark.parametrize("already_settled", [False, True])
async def test_declined_card_reply_preserves_the_draft_and_charge(llm, already_settled):
    prior = await llm.create_session(session_id="s", name="Offline recovery")
    pin = SessionInputPin.from_session("s", prior)
    key, destination = "1" * 32, "2" * 64
    quote = SpendQuote("openai", MINI, "3" * 64, 64, 12, 20, 30, configured_instance="openai")
    usage = {"prompt_tokens": 4, "completion_tokens": 2}
    draft = prior.model_copy(deep=True)
    draft.add_message("Review the migration.", Role.USER)
    draft.add_message("Use the verified migration.", Role.ASSISTANT, metadata={
        "provider": "openai", "configured_instance": "openai", "model": MINI, "reported_model": MINI,
        "destination_revision": destination, **usage, "total_tokens": 6, "token_usage_source": "provider",
    })
    seal_completion(draft, pin, key, "openai", stream_finish_reason="stop", guarded=True)
    retained = {"version": 1, "pin": asdict(pin), "key": key, "attempt": key, "quote": asdict(quote),
                "destination": destination, "usage": usage, "delta": session_delta(draft, prior.model_dump(mode="json"))}
    guard = SimpleNamespace(
        read_card_native_completion=AsyncMock(return_value=(retained, already_settled)),
        finish=AsyncMock(), require_settled=AsyncMock(), discard_card_native_completion=AsyncMock(),
    )
    verify = Mock()
    assert await llm.recover_card_native_completion(
        pin, key, spend_guard=guard, attempts=[key], verify_reply=verify, adopt_if=lambda reply: False,
    ) is None
    verify.assert_not_called()
    guard.finish.assert_not_awaited()
    guard.require_settled.assert_not_awaited()
    guard.discard_card_native_completion.assert_not_awaited()
    assert await llm.get_session_input_pin("s") == pin

    if not already_settled:
        assert await llm.recover_card_native_completion(
            pin, key, spend_guard=guard, attempts=[key], verify_reply=verify, settled_only=True,
        ) is None
        verify.assert_not_called()
        guard.finish.assert_not_awaited()
        guard.require_settled.assert_not_awaited()
        guard.discard_card_native_completion.assert_not_awaited()
        assert await llm.get_session_input_pin("s") == pin
    reply = await llm.recover_card_native_completion(
        pin, key, spend_guard=guard, attempts=[key], verify_reply=verify, settled_only=already_settled,
    )
    assert reply.assistant.content == "Use the verified migration."
    verify.assert_called_once_with(reply)
    if already_settled:
        guard.finish.assert_not_awaited()
    else:
        guard.finish.assert_awaited_once_with(key, usage=usage, model=MINI)
    guard.discard_card_native_completion.assert_awaited_once_with(key)


@pytest.mark.parametrize("settled_only", [False, True], ids=["active-provider", "offline"])
async def test_adopted_openrouter_reply_accounts_for_the_same_call_once(llm, monkeypatch, settled_only):
    await _ask(llm, MINI)
    prior = await llm.get_session("s")
    pin = SessionInputPin.from_session("s", prior)
    key = "1" * 32
    destination = "2" * 64
    quote = OpenRouterTextQuote(
        provider="openrouter", configured_instance="router-fixture", model="vendor/model",
        endpoint="vendor/fixture", serving_provider="Fixture Inference", price_revision="3" * 64,
        input_limit=8192, output_limit=128, input_nusd=20, output_nusd=30, local_tools=True,
    )
    class FixtureProvider:
        model_card_provider = "openrouter"

        def get_name(self):
            return quote.configured_instance

        def chat_destination_revision(self):
            return destination

    provider = FixtureProvider()
    def get_provider(name):
        assert not settled_only, "Offline recovery tried to open the configured provider"
        assert name == quote.configured_instance
        return provider

    monkeypatch.setattr(llm, "get_provider", get_provider)
    draft = prior.model_copy(deep=True)
    draft.add_message("Review the migration.", Role.USER)
    draft.add_message("Use the verified migration.", Role.ASSISTANT, metadata={
        "provider": quote.configured_instance, "configured_instance": quote.configured_instance,
        "model": quote.model, "reported_model": quote.model, "destination_revision": destination,
    })
    terminal = OpenRouterStreamTerminal("gen-recovered-fixture")
    pending = stage_payload(draft, prior.model_dump(mode="json"), pin, key, quote, terminal, "stop", ())
    receipt = {
        "usage": {"prompt_tokens": 500, "completion_tokens": 32}, "model": quote.model,
        "openrouter_generation_sha256": generation_fingerprint(terminal.generation_id),
        "reported_fee_usd": "0.0000003564", "charge_basis": quote.charge_basis,
    }
    guard = SimpleNamespace(
        read_openrouter_native_completion=AsyncMock(return_value=(pending, terminal.generation_id, receipt)),
        require_settled=AsyncMock(), finish=AsyncMock(), discard_openrouter_native_completion=AsyncMock(),
    )

    async def recover(*, destination_revision=destination, adopt_if=None):
        return await llm.recover_openrouter_native_completion(
            pin, key, quote=quote, destination_revision=destination_revision, spend_guard=guard,
            settled_only=settled_only, adopt_if=adopt_if,
        )

    if settled_only:
        guard.read_openrouter_native_completion.return_value = (pending, terminal.generation_id, None)
        assert await recover() is None
        guard.require_settled.assert_not_awaited()
        guard.read_openrouter_native_completion.return_value = (pending, None, receipt)
        with pytest.raises(SpendUnconfirmed, match="admitted route or input"):
            await recover(destination_revision="4" * 64)
        assert await recover(adopt_if=lambda reply: False) is None
        assert await llm.get_session_input_pin("s") == pin
        guard.discard_openrouter_native_completion.assert_not_awaited()
        guard.read_openrouter_native_completion.reset_mock()
        guard.require_settled.reset_mock()

    first = await recover()
    assert first.usage.provider_usage == {
        "version": 1, "prompt_tokens": 500, "completion_tokens": 32, "upstream_provider": "Fixture Inference",
    }
    assert await recover() == first
    guard.read_openrouter_native_completion.assert_awaited_once_with(key)
    guard.require_settled.assert_awaited_once_with(
        attempt=key, model=quote.model, quote=quote.record(),
        generation_sha256=receipt["openrouter_generation_sha256"], reported_fee_usd=receipt["reported_fee_usd"],
        **receipt["usage"],
    )
    guard.finish.assert_not_awaited()
    guard.discard_openrouter_native_completion.assert_awaited_once_with(key)
    before, adopted = await _records(llm)
    assert before["prompt_tokens"] == 12000
    assert (adopted["provider"], adopted["model"], adopted["usage_source"]) == (
        quote.configured_instance, quote.model, "provider",
    )
    assert adopted["upstream_provider"] == "Fixture Inference"
    assert adopted["timestamp"] == first.assistant.timestamp.isoformat()
    stats = await llm.get_session_token_stats("s")
    assert (stats.interaction_count, stats.total_prompt_tokens, stats.total_completion_tokens) == (2, 12500, 832)


class TestOneRecordForEachCall:
    async def test_the_vendors_numbers_are_recorded(self, llm):
        assert await _ask(llm, MINI) == "Paris."

        (record,) = await _records(llm)

        assert record["source"] == "chat"
        assert record["usage_source"] == "provider"
        assert (record["provider"], record["model"]) == ("openai", MINI)
        assert (record["prompt_tokens"], record["completion_tokens"]) == (12000, 800)
        assert record["total_tokens"] == 12800
        assert record["cached_tokens"] == 10000
        expected = llm.estimate_cost("openai", MINI, 12000, 800, cached_tokens=10000).total_cost
        assert record["cost"] == pytest.approx(expected)
        assert record["cost"] > 0
        assert record["timestamp"]

    async def test_a_response_without_usage_is_counted_by_llmcore_and_marked(self, llm):
        llm.reported[MINI] = None
        await _ask(llm, MINI)

        (record,) = await _records(llm)
        details = llm.get_last_interaction_context_info("s")

        assert record["usage_source"] == "estimated"
        assert record["prompt_tokens"] == details.prompt_tokens > 0
        assert record["completion_tokens"] == details.completion_tokens > 0
        assert record["cached_tokens"] == 0

    async def test_a_stream_is_recorded_from_its_usage_chunk(self, llm):
        assert await _ask(llm, FULL, stream=True) == "Paris."

        (record,) = await _records(llm)

        assert record["usage_source"] == "provider"
        assert (record["prompt_tokens"], record["completion_tokens"]) == (30000, 2000)

    async def test_stream_usage_preserves_cache_details(self, llm):
        llm.reported[MINI] = {
            **USAGE[MINI], "completion_tokens_details": {"reasoning_tokens": 600},
        }
        assert await _ask(llm, MINI, stream=True) == "Paris."
        (record,) = await _records(llm)
        stats = await llm.get_session_token_stats("s")
        cost = await llm.estimate_session_cost("s")
        assert (record["cached_tokens"], record["reasoning_tokens"]) == (10000, 600)
        assert stats.total_cached_tokens == 10000
        assert (cost.reasoning_tokens, cost.total_cost) == (600, pytest.approx(record["cost"]))

    async def test_a_stream_without_usage_is_estimated(self, llm):
        llm.reported[FULL] = None
        await _ask(llm, FULL, stream=True)

        (record,) = await _records(llm)

        assert record["usage_source"] == "estimated"
        assert record["prompt_tokens"] > 0 and record["completion_tokens"] > 0

    async def test_the_log_is_saved_with_the_session(self, llm):
        await _ask(llm, MINI)
        await _ask(llm, FULL)
        llm._transient_sessions_cache.clear()

        stored = await llm._session_manager.load_or_create_session("s")

        assert [r["model"] for r in stored.metadata["interactions"]] == [MINI, FULL]

    async def test_bookkeeping_never_fails_the_call(self, llm, monkeypatch):
        def broken(*_args: Any, **_kwargs: Any) -> None:
            raise RuntimeError("pricing table is unreadable")

        monkeypatch.setattr(llm, "estimate_cost", broken)

        assert await _ask(llm, MINI) == "Paris."
        (record,) = await _records(llm)
        assert (record["prompt_tokens"], record["completion_tokens"], record["cost"]) == (12000, 800, None)

    async def test_agent_records_and_chat_records_share_the_log(self, llm):
        await _ask(llm, MINI)
        await llm.record_agent_usage(
            "s",
            [{"provider": "openai", "model": FULL, "prompt_tokens": 100, "completion_tokens": 10}],
        )

        assert [r["source"] for r in await _records(llm)] == ["chat", "darwin"]


class TestTheSessionAddsUp:
    async def test_statistics_come_from_the_recorded_calls(self, llm):
        await _ask(llm, MINI)
        await _ask(llm, FULL)

        stats = await llm.get_session_token_stats("s")

        assert stats.interaction_count == 2
        assert (stats.total_prompt_tokens, stats.total_completion_tokens) == (42000, 2800)
        assert stats.total_cached_tokens == 10000
        assert stats.by_model == {
            MINI: {"prompt": 12000, "completion": 800, "count": 1},
            FULL: {"prompt": 30000, "completion": 2000, "count": 1},
        }
        assert stats.estimated_interactions == 0
        assert stats.total_cost == pytest.approx(sum(r["cost"] for r in await _records(llm)))

    async def test_estimates_are_counted_as_estimates(self, llm):
        await _ask(llm, MINI)
        llm.reported[FULL] = None
        await _ask(llm, FULL)

        stats = await llm.get_session_token_stats("s")

        assert (stats.interaction_count, stats.estimated_interactions) == (2, 1)

    async def test_each_call_is_priced_with_the_model_that_answered(self, llm):
        await _ask(llm, MINI)
        await _ask(llm, FULL)

        cost = await llm.estimate_session_cost("s")

        mini = llm.estimate_cost("openai", MINI, 12000, 800, cached_tokens=10000)
        full = llm.estimate_cost("openai", FULL, 30000, 2000)
        assert mini.total_cost > 0 and full.total_cost > 0
        assert cost.total_cost == pytest.approx(mini.total_cost + full.total_cost)
        assert cost.input_cost == pytest.approx(mini.input_cost + full.input_cost)
        assert cost.output_cost == pytest.approx(mini.output_cost + full.output_cost)
        assert cost.cached_discount == pytest.approx(mini.cached_discount)
        assert (cost.prompt_tokens, cost.completion_tokens, cost.cached_tokens) == (
            42000,
            2800,
            10000,
        )
        assert cost.pricing_source == "model_card"
        # The model that used the most tokens names the total; with two models
        # no single rate describes it.
        assert (cost.provider, cost.model_id) == ("openai", FULL)
        assert cost.input_price_per_million is None

    async def test_one_model_keeps_its_rates_on_the_total(self, llm):
        await _ask(llm, FULL)
        await _ask(llm, FULL)

        cost = await llm.estimate_session_cost("s")

        single = llm.estimate_cost("openai", FULL, 30000, 2000)
        assert cost.total_cost == pytest.approx(2 * single.total_cost)
        assert cost.input_price_per_million == single.input_price_per_million
        assert cost.output_price_per_million == single.output_price_per_million

    async def test_a_call_with_no_price_makes_the_total_partial(self, llm):
        await _ask(llm, FULL)
        await _ask(llm, UNPRICED)

        cost = await llm.estimate_session_cost("s")
        stats = await llm.get_session_token_stats("s")

        assert cost.pricing_source == "partial"
        assert cost.total_cost == pytest.approx(
            llm.estimate_cost("openai", FULL, 30000, 2000).total_cost
        )
        assert cost.prompt_tokens == 30500
        assert (await _records(llm))[1]["cost"] is None
        assert stats.total_cost == pytest.approx(cost.total_cost)

    async def test_no_priced_call_at_all(self, llm):
        await _ask(llm, UNPRICED)

        cost = await llm.estimate_session_cost("s")
        stats = await llm.get_session_token_stats("s")

        assert (cost.pricing_source, cost.total_cost) == ("unavailable", 0.0)
        assert stats.total_cost is None

    async def test_a_session_with_no_records_is_estimated_as_before(self, llm):
        session = await llm._session_manager.load_or_create_session("old")
        session.add_message("hello", "user")
        await llm._session_manager.save_session(session)

        stats = await llm.get_session_token_stats("old")
        cost = await llm.estimate_session_cost("old")

        assert (stats.total_cost, stats.estimated_interactions) == (None, 0)
        # This path read an attribute the facade does not have and raised
        # AttributeError for any session not chatted with in this process.
        assert cost.model_id == "unknown"
        assert cost.provider == llm.config.get("llmcore.default_provider")
