"""A context window comes with the place it was read from.

``get_model_context_length`` returned 4096 for a model nothing described and
swallowed the reason. Every provider has a default of its own for the same
case (4,096, 8,192, 32,768, 128,000, 131,072 ...), so a caller sizing a prompt
could not tell an assumed number from a stated limit.
"""

from __future__ import annotations

import logging
import socket
from typing import Any

import pytest

from llmcore import ContextLengthInfo, LLMCore
from llmcore.model_cards import get_model_card_registry
from llmcore.providers.base import BaseProvider

UNDESCRIBED = "a-model-nobody-described"

VENDOR_VARIABLES = (
    "OPENAI_API_KEY",
    "ANTHROPIC_API_KEY",
    "GOOGLE_API_KEY",
    "GEMINI_API_KEY",
    "MISTRAL_API_KEY",
    "OPENROUTER_API_KEY",
    "DEEPSEEK_API_KEY",
)


class TableProvider:
    """A stand-in that answers for one model and fails for the rest."""

    default_model = "served"

    def get_name(self) -> str:
        return "local"

    def get_max_context_length(self, model: str | None = None) -> int:
        if model == "served":
            return 32768
        raise RuntimeError(f"model {model!r} is not served")


@pytest.fixture
async def llm(tmp_path, monkeypatch):
    for name in VENDOR_VARIABLES:
        monkeypatch.delenv(name, raising=False)
    monkeypatch.chdir(tmp_path)

    def refuse(_self: socket.socket, address: Any, *_args: Any) -> None:
        raise AssertionError(f"a test tried to open a connection to {address!r}")

    monkeypatch.setattr(socket.socket, "connect", refuse)

    overrides: dict[str, Any] = {
        "llmcore": {"default_provider": "openai"},
        "providers": {
            "openai": {"api_key": "sk-test"},
            "mistral": {"api_key": "test"},
            "openrouter": {"api_key": "test"},
        },
        "storage": {
            "vector": {"type": ""},
            "session": {"type": "json", "path": str(tmp_path / "sessions")},
        },
    }
    instance = await LLMCore.create(
        config_overrides=overrides, env_prefix=None, load_dotenv_file=False,
    )
    instance._provider_manager._providers["local"] = TableProvider()
    try:
        yield instance
    finally:
        await instance.close()


class TestTheLookup:
    async def test_a_model_card_is_the_first_source(self, llm):
        card = llm.get_model_card("openai", "gpt-4o-mini")
        assert card is not None

        info = llm.get_model_context_length_info("openai", "gpt-4o-mini")

        assert isinstance(info, ContextLengthInfo)
        assert (info.source, info.is_known, info.detail) == ("model_card", True, None)
        assert info.tokens == card.get_context_length()
        assert llm.get_model_context_length("openai", "gpt-4o-mini") == info.tokens

    async def test_a_card_can_say_there_is_no_window(self, llm):
        """Image, audio and video models have no token window. That is a
        statement by the card, not a missing number."""
        registry = get_model_card_registry()
        windowless = next(
            (
                s
                for s in registry.list_cards()
                if registry.get(s.provider, s.model_id).get_context_length() is None
            ),
            None,
        )
        if windowless is None:
            pytest.skip("no packaged card without a token window")

        info = llm.get_model_context_length_info(windowless.provider, windowless.model_id)

        assert (info.tokens, info.source, info.is_known) == (None, "model_card", True)
        assert llm.get_model_context_length(windowless.provider, windowless.model_id) is None

    async def test_the_provider_is_the_second(self, llm):
        info = llm.get_model_context_length_info("local", "served")
        assert (info.tokens, info.source, info.is_known) == (32768, "provider", True)

    @pytest.mark.parametrize(
        ("provider", "assumed"),
        [("openai", 4096), ("mistral", 32768), ("openrouter", 128000)],
    )
    async def test_a_providers_own_default_is_reported_as_a_default(self, llm, provider, assumed):
        """The provider returns a number for any model. For one it does not
        know that number is its default, and calling it a limit was the bug."""
        info = llm.get_model_context_length_info(provider, UNDESCRIBED)

        assert (info.tokens, info.source, info.is_known) == (assumed, "default", False)
        assert f"provider '{provider}' does not know the model" in info.detail
        assert llm.get_model_context_length(provider, UNDESCRIBED) == assumed

    async def test_a_provider_that_fails_leaves_4096_and_the_reason(self, llm):
        info = llm.get_model_context_length_info("local", "not-served")

        assert (info.tokens, info.source, info.is_known) == (4096, "default", False)
        assert "no model card" in info.detail
        assert "not served" in info.detail  # the reason is no longer swallowed

    async def test_an_unknown_provider_too(self, llm):
        info = llm.get_model_context_length_info("no-such-provider", "m")
        assert (info.tokens, info.source) == (4096, "default")
        assert "no-such-provider" in info.detail

    async def test_the_provider_is_not_asked_when_told_not_to(self, llm):
        info = llm.get_model_context_length_info("local", "served", fallback_to_provider=False)
        assert (info.tokens, info.source, info.detail) == (4096, "default", "no model card")

    async def test_the_assumption_is_logged_once_for_each_model(self, llm, caplog):
        with caplog.at_level(logging.WARNING, logger="llmcore.api"):
            for _ in range(3):
                llm.get_model_context_length("mistral", UNDESCRIBED)
            llm.get_model_context_length("openrouter", UNDESCRIBED)
            llm.get_model_context_length("local", "served")

        warnings = [r.getMessage() for r in caplog.records if "is not known" in r.getMessage()]
        assert len(warnings) == 2
        assert f"mistral:{UNDESCRIBED}" in warnings[0]
        assert "Assuming 32768 tokens" in warnings[0]
        assert f"openrouter:{UNDESCRIBED}" in warnings[1]


class TestTheProviderSaysWhenItAssumes:
    async def test_known_and_assumed(self, llm):
        provider = llm.get_provider("mistral")
        known_model = next(iter(llm.get_models_for_provider("mistral")), None)

        assert provider.describe_max_context_length(UNDESCRIBED) == (32768, False)
        if known_model:
            tokens, known = provider.describe_max_context_length(known_model)
            assert known is True and tokens > 0

    async def test_one_answer_does_not_leak_into_the_next(self, llm):
        provider = llm.get_provider("openai")
        assert provider.describe_max_context_length(UNDESCRIBED) == (4096, False)
        tokens, known = provider.describe_max_context_length("gpt-4o-mini")
        assert known is True and tokens > 4096
        assert provider._context_length_assumed is False

    def test_the_plain_method_keeps_its_contract(self):
        """``get_max_context_length`` still returns a bare int."""
        assert BaseProvider.describe_max_context_length.__doc__
        assert BaseProvider._context_length_assumed is False


class TestChatRecordsWhatItSizedAgainst:
    async def _chat(self, llm, monkeypatch, model: str) -> Any:
        provider = llm.get_provider("openai")

        async def fake_completion(*_args: Any, **_kwargs: Any) -> dict[str, Any]:
            return {
                "choices": [{"message": {"role": "assistant", "content": "ok"}}],
                "usage": {"prompt_tokens": 3, "completion_tokens": 1, "total_tokens": 4},
            }

        async def no_listing(*_args: Any, **_kwargs: Any) -> list[Any]:
            return []

        monkeypatch.setattr(provider, "chat_completion", fake_completion)
        monkeypatch.setattr(provider, "get_models_details", no_listing)
        await llm.chat(
            "hi", provider_name="openai", model_name=model, session_id="s", save_session=False
        )
        return llm.get_last_interaction_context_info("s")

    async def test_a_described_model(self, llm, monkeypatch):
        details = await self._chat(llm, monkeypatch, "gpt-4o-mini")
        assert details.max_context_length_source == "model_card"
        assert details.max_context_length == llm.get_model_context_length("openai", "gpt-4o-mini")

    async def test_an_undescribed_model_is_flagged_and_logged_once(self, llm, monkeypatch, caplog):
        with caplog.at_level(logging.WARNING, logger="llmcore.api"):
            first = await self._chat(llm, monkeypatch, UNDESCRIBED)
            second = await self._chat(llm, monkeypatch, UNDESCRIBED)

        assert (first.max_context_length, first.max_context_length_source) == (4096, "default")
        assert second.max_context_length_source == "default"
        warnings = [r.getMessage() for r in caplog.records if "is not known" in r.getMessage()]
        assert len(warnings) == 1
        assert f"openai:{UNDESCRIBED}" in warnings[0]
