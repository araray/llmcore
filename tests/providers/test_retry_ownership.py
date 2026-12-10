"""One layer retries a failed request, not three.

The vendor SDK retries (two retries by default), ``chat_completion_with_retry``
retries (``[llmcore] provider_retry_*``) and the router retries the same target
once. Stacked, a target that kept answering 503 received six requests from a
pool before its peer was tried, and the agent system sent six where its policy
said two.

These tests count requests with the real SDK clients on a mock transport. The
SDKs speak httpx2, which respx does not intercept, so each client is given an
``httpx2.MockTransport``; a fixture also refuses every socket connection, so a
client that was missed fails the test and reaches no vendor.
"""

from __future__ import annotations

import asyncio
import socket
from typing import Any
from unittest.mock import MagicMock

import httpx
import pytest
import respx

from llmcore import LLMCore
from llmcore.exceptions import NoTargetAvailableError, ProviderError
from llmcore.models import Message, Role
from llmcore.providers.anthropic_provider import AnthropicProvider
from llmcore.providers.manager import ProviderManager
from llmcore.providers.openai_provider import OpenAIProvider
from llmcore.providers.retry_scope import (
    caller_owns_retries,
    owns_retries,
    retry_aware,
    sdk_retries_suspended,
)

httpx2 = pytest.importorskip("httpx2")

CTX = [Message(role=Role.USER, content="hello")]
UNAVAILABLE = (503, {"error": {"message": "overloaded", "type": "server_error"}})
OVERLOADED = (529, {"type": "error", "error": {"type": "overloaded_error", "message": "x"}})
REJECTED = (401, {"error": {"message": "bad key", "type": "invalid_request_error"}})

VENDOR_VARIABLES = (
    "OPENAI_API_KEY",
    "ANTHROPIC_API_KEY",
    "GOOGLE_API_KEY",
    "GEMINI_API_KEY",
    "DEEPSEEK_API_KEY",
    "MISTRAL_API_KEY",
    "XAI_API_KEY",
    "GROQ_API_KEY",
    "TOGETHER_API_KEY",
)


@pytest.fixture(autouse=True)
def isolated(monkeypatch, tmp_path):
    for name in VENDOR_VARIABLES:
        monkeypatch.delenv(name, raising=False)
    # LLMCore.create() reads a .env file from the working directory upward.
    monkeypatch.chdir(tmp_path)

    async def instantly(_seconds: float) -> None:
        return None

    # The SDKs back off with anyio.sleep between their own retries.
    monkeypatch.setattr("anyio.sleep", instantly)

    def refuse(_self: socket.socket, address: Any, *_args: Any) -> None:
        raise AssertionError(f"a test tried to open a connection to {address!r}")

    monkeypatch.setattr(socket.socket, "connect", refuse)
    monkeypatch.setattr(socket.socket, "connect_ex", refuse)


def _completion(content: str = "pong", model: str = "gpt-4o-mini") -> tuple[int, dict[str, Any]]:
    return 200, {
        "id": "chatcmpl-1",
        "object": "chat.completion",
        "created": 1,
        "model": model,
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "content": content},
                "finish_reason": "stop",
            }
        ],
        "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
    }


class Wire:
    """Answers chat requests from a script and counts them. The last answer repeats."""

    def __init__(self, *answers: tuple[int, dict[str, Any]]) -> None:
        self.answers = list(answers)
        self.chat_requests = 0

    def handler(self, request: Any) -> Any:
        if request.method == "POST" and request.url.path.endswith(
            ("/chat/completions", "/messages")
        ):
            self.chat_requests += 1
            status, body = self.answers[min(self.chat_requests, len(self.answers)) - 1]
            return httpx2.Response(status, json=body)
        return httpx2.Response(404, json={"error": {"message": "not part of this test"}})

    def openai_client(self, base_url: str = "https://api.openai.com/v1", retries: int = 2) -> Any:
        from openai import AsyncOpenAI

        return retry_aware(AsyncOpenAI)(
            api_key="k",
            base_url=base_url,
            max_retries=retries,
            http_client=httpx2.AsyncClient(transport=httpx2.MockTransport(self.handler)),
        )

    def anthropic_client(self, retries: int = 2) -> Any:
        from anthropic import AsyncAnthropic

        return retry_aware(AsyncAnthropic)(
            api_key="k",
            max_retries=retries,
            http_client=httpx2.AsyncClient(transport=httpx2.MockTransport(self.handler)),
        )


def _openai(wire: Wire, **overrides: Any) -> OpenAIProvider:
    provider = OpenAIProvider(
        {"api_key": "k", "_instance_name": "openai", "default_model": "gpt-4o-mini", **overrides}
    )
    provider._client = wire.openai_client()
    return provider


def _policy(**llmcore: Any) -> Any:
    store = {
        "llmcore.default_provider": "openai",
        "providers": {"openai": {"api_key": "k"}},
        "llmcore.provider_retry_base_delay_seconds": 0,
        **{f"llmcore.{key}": value for key, value in llmcore.items()},
    }
    config = MagicMock()
    config.get = lambda key, default=None: store.get(key, default)
    return config


# ------------------------------------------------------------------------- the scope


class TestTheScope:
    def test_it_is_off_by_default_and_restored_afterwards(self):
        assert sdk_retries_suspended() is False
        with caller_owns_retries():
            assert sdk_retries_suspended() is True
            with caller_owns_retries():
                assert sdk_retries_suspended() is True
            assert sdk_retries_suspended() is True
        assert sdk_retries_suspended() is False

    def test_it_is_restored_when_the_block_raises(self):
        with pytest.raises(RuntimeError):
            with caller_owns_retries():
                raise RuntimeError("boom")
        assert sdk_retries_suspended() is False

    @pytest.mark.asyncio
    async def test_another_task_does_not_see_it(self):
        seen: list[bool] = []
        inside = asyncio.Event()
        release = asyncio.Event()

        async def owner() -> None:
            with caller_owns_retries():
                inside.set()
                await release.wait()

        async def bystander() -> None:
            await inside.wait()
            seen.append(sdk_retries_suspended())
            release.set()

        await asyncio.gather(owner(), bystander())
        assert seen == [False]

    @pytest.mark.asyncio
    async def test_the_decorator_covers_the_whole_call(self):
        @owns_retries
        async def call() -> bool:
            await asyncio.sleep(0)
            return sdk_retries_suspended()

        assert await call() is True
        assert sdk_retries_suspended() is False
        assert call.__name__ == "call"


class TestRetryAwareClients:
    def test_openai_and_anthropic_clients_stand_down(self):
        from anthropic import AsyncAnthropic
        from openai import AsyncOpenAI

        for sdk_class in (AsyncOpenAI, AsyncAnthropic):
            client = retry_aware(sdk_class)(api_key="k", max_retries=4)
            assert isinstance(client, sdk_class)
            assert client.max_retries == 4
            with caller_owns_retries():
                assert client.max_retries == 0
                assert client.with_options(timeout=5).max_retries == 0
            assert client.max_retries == 4
            copy = client.with_options(max_retries=7)
            assert copy.max_retries == 7
            with caller_owns_retries():
                assert copy.max_retries == 0

    def test_the_subclass_is_built_once_and_keeps_the_name(self):
        from openai import AsyncOpenAI

        aware = retry_aware(AsyncOpenAI)
        assert retry_aware(AsyncOpenAI) is aware
        assert aware.__name__ == "AsyncOpenAI"
        assert issubclass(aware, AsyncOpenAI)

    def test_a_stand_in_is_left_alone(self):
        double = MagicMock()
        assert retry_aware(double) is double

        class Fake:
            def __init__(self, **kwargs: Any) -> None:
                self.kwargs = kwargs

        assert retry_aware(Fake) is Fake


# -------------------------------------------------------------------- request counts


class TestRequestsSentByTheSdk:
    @pytest.mark.asyncio
    async def test_nobody_owns_the_retries_so_the_sdk_retries(self):
        """A host that calls the provider object directly is not changed."""
        wire = Wire(UNAVAILABLE)
        with pytest.raises(ProviderError):
            await _openai(wire).chat_completion(CTX)
        assert wire.chat_requests == 3

    @pytest.mark.asyncio
    async def test_an_owner_gets_one_request_per_attempt(self):
        wire = Wire(UNAVAILABLE)
        with pytest.raises(ProviderError):
            with caller_owns_retries():
                await _openai(wire).chat_completion(CTX)
        assert wire.chat_requests == 1

    @pytest.mark.asyncio
    async def test_anthropic_too(self):
        wire = Wire(OVERLOADED)
        provider = AnthropicProvider({"api_key": "k", "default_model": "claude-haiku-5-5"})
        provider._client = wire.anthropic_client()
        with pytest.raises(ProviderError):
            await provider.chat_completion(CTX)
        assert wire.chat_requests == 3
        with pytest.raises(ProviderError):
            with caller_owns_retries():
                await provider.chat_completion(CTX)
        assert wire.chat_requests == 4

    def test_the_providers_build_aware_clients(self):
        for client in (
            OpenAIProvider({"api_key": "k"})._client,
            AnthropicProvider({"api_key": "k"})._client,
        ):
            assert client.max_retries >= 1
            with caller_owns_retries():
                assert client.max_retries == 0


class TestThePolicyIsTheNumberOfRequests:
    @pytest.mark.asyncio
    async def test_three_attempts_are_three_requests_by_default(self):
        wire = Wire(UNAVAILABLE)
        manager = ProviderManager(_policy())
        with pytest.raises(ProviderError):
            await manager.chat_completion_with_retry(_openai(wire), context=CTX)
        assert wire.chat_requests == 3

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ("settings", "expected"),
        [
            ({"provider_retry_max_attempts": 1}, 1),
            ({"provider_retry_max_attempts": 5}, 5),
            ({"provider_retry_enabled": False}, 1),
        ],
    )
    async def test_the_settings_decide(self, settings, expected):
        wire = Wire(UNAVAILABLE)
        manager = ProviderManager(_policy(**settings))
        with pytest.raises(ProviderError):
            await manager.chat_completion_with_retry(_openai(wire), context=CTX)
        assert wire.chat_requests == expected

    @pytest.mark.asyncio
    async def test_it_stops_at_the_first_success(self):
        wire = Wire(UNAVAILABLE, _completion())
        provider = _openai(wire)
        response = await ProviderManager(_policy()).chat_completion_with_retry(
            provider, context=CTX
        )
        assert provider.extract_response_content(response) == "pong"
        assert wire.chat_requests == 2

    @pytest.mark.asyncio
    async def test_a_rejected_key_is_not_retried(self):
        wire = Wire(REJECTED)
        with pytest.raises(ProviderError) as caught:
            await ProviderManager(_policy()).chat_completion_with_retry(_openai(wire), context=CTX)
        assert caught.value.status_code == 401
        assert wire.chat_requests == 1

    @pytest.mark.asyncio
    async def test_other_exceptions_are_wrapped_unless_asked_not_to_be(self):
        provider = MagicMock()
        provider.get_name.return_value = "fake"
        provider.default_model = "m"

        async def refuse(**_kwargs: Any) -> None:
            raise ValueError("Unsupported parameter 'top_z' for fake provider.")

        provider.chat_completion = refuse
        manager = ProviderManager(_policy())

        with pytest.raises(ProviderError):
            await manager.chat_completion_with_retry(provider, context=CTX)
        with pytest.raises(ValueError, match="top_z"):
            await manager.chat_completion_with_retry(provider, context=CTX, raise_unexpected=True)

    @pytest.mark.asyncio
    async def test_the_scope_ends_with_the_call(self):
        seen: list[bool] = []
        provider = MagicMock()
        provider.get_name.return_value = "fake"
        provider.default_model = "m"

        async def answer(**_kwargs: Any) -> dict[str, Any]:
            seen.append(sdk_retries_suspended())
            return {"content": "ok"}

        provider.chat_completion = answer
        await ProviderManager(_policy()).chat_completion_with_retry(provider, context=CTX)
        assert seen == [True]
        assert sdk_retries_suspended() is False


# ------------------------------------------------------------------------ the facade


async def _llm(
    tmp_path,
    wires: dict[str, Wire],
    *,
    llmcore: dict[str, Any] | None = None,
    pools: dict[str, Any] | None = None,
    openai: dict[str, Any] | None = None,
) -> LLMCore:
    """An ``LLMCore`` whose providers answer from *wires* and from nowhere else."""
    config: dict[str, Any] = {
        "llmcore": {
            "default_provider": "openai",
            "provider_retry_base_delay_seconds": 0,
            **(llmcore or {}),
        },
        "providers": {
            "openai": {"api_key": "k", "default_model": "gpt-4o-mini", **(openai or {})},
            "deepseek": {"api_key": "k", "default_model": "deepseek-chat"},
        },
        "storage": {
            "vector": {"type": ""},
            "session": {"type": "json", "path": str(tmp_path / "sessions")},
        },
    }
    if pools:
        config["routing"] = {"pools": pools}
    llm = await LLMCore.create(config_overrides=config)
    silent = Wire((404, {"error": {"message": "not part of this test"}}))
    openai_provider = llm.get_provider("openai")
    openai_provider._client = wires.get("openai", silent).openai_client()
    deepseek = llm.get_provider("deepseek")
    deepseek._client = wires.get("deepseek", silent).openai_client("https://api.deepseek.com")
    deepseek._beta_client = wires.get("deepseek", silent).openai_client(
        "https://api.deepseek.com/beta"
    )
    return llm


class TestTheFacade:
    @pytest.mark.asyncio
    async def test_chat_follows_the_retry_policy(self, tmp_path):
        """``[llmcore] provider_retry_*`` used to do nothing for ``llm.chat()``."""
        wire = Wire(UNAVAILABLE)
        async with await _llm(tmp_path, {"openai": wire}) as llm:
            with pytest.raises(ProviderError):
                await llm.chat("hi", save_session=False)
        assert wire.chat_requests == 3

    @pytest.mark.asyncio
    @pytest.mark.parametrize(("attempts", "expected"), [(1, 1), (2, 2), (4, 4)])
    async def test_the_setting_changes_the_number_of_requests(self, tmp_path, attempts, expected):
        wire = Wire(UNAVAILABLE)
        settings = {"provider_retry_max_attempts": attempts}
        async with await _llm(tmp_path, {"openai": wire}, llmcore=settings) as llm:
            with pytest.raises(ProviderError):
                await llm.chat("hi", save_session=False)
        assert wire.chat_requests == expected

    @pytest.mark.asyncio
    async def test_chat_recovers_from_one_bad_answer(self, tmp_path):
        wire = Wire(UNAVAILABLE, _completion())
        async with await _llm(tmp_path, {"openai": wire}) as llm:
            assert await llm.chat("hi", save_session=False) == "pong"
        assert wire.chat_requests == 2

    @pytest.mark.asyncio
    @respx.mock
    async def test_the_direct_transport_is_retried_like_the_sdk(self, tmp_path):
        """It had no retry at all: one 503 failed the call."""
        status, body = _completion()
        route = respx.post("https://api.openai.com/v1/chat/completions").mock(
            side_effect=[
                httpx.Response(UNAVAILABLE[0], json=UNAVAILABLE[1]),
                httpx.Response(status, json=body),
            ]
        )
        async with await _llm(tmp_path, {}, openai={"transport": "httpx"}) as llm:
            assert await llm.chat("hi", save_session=False) == "pong"
        assert route.call_count == 2

    @pytest.mark.asyncio
    async def test_chat_keeps_its_own_exception_types(self, tmp_path):
        wire = Wire(_completion())
        async with await _llm(tmp_path, {"openai": wire}) as llm:
            with pytest.raises(ValueError, match="Unsupported parameter"):
                await llm.chat("hi", save_session=False, no_such_parameter=1)
        assert wire.chat_requests == 0

    @pytest.mark.asyncio
    async def test_a_pool_sends_two_requests_to_a_failing_target_not_six(self, tmp_path):
        wire = Wire(UNAVAILABLE)
        pools = {"one": {"targets": ["openai:gpt-4o-mini"], "strategy": "priority"}}
        async with await _llm(tmp_path, {"openai": wire}, pools=pools) as llm:
            with pytest.raises(NoTargetAvailableError):
                await llm.chat("hi", save_session=False, pool="one")
        assert wire.chat_requests == 2

    @pytest.mark.asyncio
    async def test_a_pool_moves_on_after_those_two(self, tmp_path):
        failing = Wire(UNAVAILABLE)
        healthy = Wire(_completion("from the peer", model="deepseek-chat"))
        pools = {
            "two": {
                "targets": ["openai:gpt-4o-mini", "deepseek:deepseek-chat"],
                "strategy": "priority",
            }
        }
        wires = {"openai": failing, "deepseek": healthy}
        async with await _llm(tmp_path, wires, pools=pools) as llm:
            assert await llm.chat("hi", save_session=False, pool="two") == "from the peer"
        assert (failing.chat_requests, healthy.chat_requests) == (2, 1)
