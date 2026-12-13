# tests/providers/test_vllm_provider.py
"""
Unit tests for the VLLMProvider.

Validates:
- Subclass relationship to OpenAIProvider
- Required base_url validation
- API key resolution (explicit, env var, "EMPTY" fallback)
- Provider name / multi-instance naming
- Model discovery via /v1/models (httpx, not SDK) with max_model_len
- Context length resolution chain (cache → config → registry → 4096)
- get_supported_parameters filtering (OpenAI-only out, vLLM-specific in, extra_body declared)
- chat_completion repackages vLLM-specific kwargs into extra_body
- count_tokens / count_message_tokens use approximation (no tiktoken)
- Tool / vision heuristics against known model families
- Registration in ProviderManager's PROVIDER_MAP

All tests use mocking — no live API calls.
"""

from __future__ import annotations

import asyncio
import json
from typing import Any
from unittest.mock import AsyncMock, MagicMock, call, patch

import pytest

# Note on test isolation:
#
# Earlier iterations of this file used ``patch.dict(sys.modules, ...)`` at
# module-import time to stub out ``openai`` and ``tiktoken`` for
# environments where those packages weren't installed. That pattern causes
# import-time sibling modules (notably ``llmcore.exceptions``) to be
# re-imported, producing *two distinct* ``ConfigError`` classes at two
# different ``id()``s. Exceptions raised from code loaded under the patch
# could then not be caught by ``except ConfigError`` in tests importing
# ``ConfigError`` outside the patch.
#
# We rely on ``openai`` being installed in the test environment (it's a
# core ``namandu-llmcore[openai]`` dependency) and avoid the patching dance
# entirely. ``tiktoken`` is likewise a hard dependency of
# ``OpenAIProvider`` in this repo. If either becomes optional again, a
# cleaner approach is a conftest fixture that runs before collection.
from llmcore.exceptions import ConfigError, ContextLengthError, ProviderError
from llmcore.models import Message, Tool
from llmcore.models import Role as LLMCoreRole
from llmcore.providers.vllm_provider import (
    _OPENAI_ONLY_KEYS,
    _VLLM_EXTRA_BODY_KEYS,
    DEFAULT_VLLM_MODEL,
    VLLMProvider,
)
from llmcore.routing.reservations import DestinationChanged, GuardedAttempt, SpendError, SpendQuote, SpendUnconfirmed

# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

VLLM_BASE_URL = "http://localhost:8000/v1"


@pytest.mark.asyncio
@pytest.mark.parametrize("stream", [False, True])
async def test_vllm_read_timeout_is_local_to_one_native_request(stream):
    import httpx

    sent = []

    def receive(request):
        sent.append((request.extensions["timeout"], json.loads(request.content)))
        if stream:
            frame = {"model": "reviewer", "choices": [{"index": 0, "delta": {"content": "ok"}, "finish_reason": "stop"}]}
            return httpx.Response(200, text=f"data: {json.dumps(frame)}\n\ndata: [DONE]\n\n",
                                  headers={"content-type": "text/event-stream"})
        return httpx.Response(200, json={"choices": [{"message": {"role": "assistant", "content": "ok"}}]})

    provider = VLLMProvider({"base_url": VLLM_BASE_URL, "transport": "httpx", "default_model": "reviewer"})
    original = {"connect": 7, "read": 3, "write": 5, "pool": 2}
    try:
        async with httpx.AsyncClient(
            base_url=VLLM_BASE_URL, transport=httpx.MockTransport(receive), timeout=httpx.Timeout(**original),
        ) as client:
            provider._http = client
            context = [Message(role=LLMCoreRole.USER, content="review")]
            for options in ({"http_read_timeout": 75}, {}):
                reply = await provider.chat_completion(context, stream=stream, **options)
                if stream:
                    assert [frame async for frame in reply]
                else:
                    assert reply["choices"]
    finally:
        await provider.close()
    assert [timeout for timeout, _ in sent] == [{**original, "read": 75}, original]
    assert sent[0][1] == sent[1][1]
    assert "http_read_timeout" not in sent[0][1]


@pytest.mark.asyncio
async def test_chat_read_timeout_disables_automatic_retries_for_that_request(tmp_path):
    import httpx

    from llmcore import LLMCore

    requests = []

    def receive(request):
        if request.url.path.endswith("/models"):
            return httpx.Response(200, json={"data": [{"id": "reviewer", "max_model_len": 32768}]})
        assert request.url.path.endswith("/chat/completions")
        requests.append(request.extensions["timeout"]["read"])
        if len(requests) < 3:
            raise httpx.ReadTimeout("Fixture did not answer", request=request)
        return httpx.Response(200, json={
            "model": "reviewer", "choices": [{"message": {"role": "assistant", "content": "ok"}}],
        })

    core = await LLMCore.create(config_overrides={
        "llmcore": {"default_provider": "vllm", "provider_retry_enabled": True,
                    "provider_retry_max_attempts": 3, "provider_retry_base_delay_seconds": 0},
        "providers": {"vllm": {"base_url": VLLM_BASE_URL, "transport": "httpx",
                               "default_model": "reviewer", "timeout": 3}},
        "storage": {"session": {"type": "json", "path": str(tmp_path)}, "vector": {"type": ""}},
        "embedding": {"enabled": False},
    })
    provider = core.get_provider("vllm")
    try:
        async with httpx.AsyncClient(
            base_url=VLLM_BASE_URL, transport=httpx.MockTransport(receive), timeout=3,
        ) as client:
            provider._http = client
            options = {"target": "vllm:reviewer#vllm", "save_session": False, "enable_rag": False}
            with pytest.raises(ProviderError, match="Timeout"):
                await core.chat_with_usage("Review the patch", http_read_timeout=8, **options)
            assert requests == [8]
            reply = await core.chat("Review the patch", **options)
            assert reply == "ok"
            assert requests == [8, 3, 3]
    finally:
        await core.close()


@pytest.mark.asyncio
async def test_rendered_tokenizer_uses_chat_template_and_proxy_prefix():
    import httpx

    sent = []
    provider = VLLMProvider({
        "base_url": "https://fixture.test/deployment/v1",
        "api_key": "fixture-token",
        "default_model": "qwen",
        "rendered_chat_tokenizer": True,
        "chat_template_kwargs": {"enable_thinking": False},
    })

    def respond(request):
        sent.append((request.url.path, request.headers.get("authorization"), json.loads(request.content)))
        return httpx.Response(200, json={"count": 36, "max_model_len": 32768, "tokens": [1, 2]})

    messages = [Message(role=LLMCoreRole.USER, content="Inspect the fixture")]
    tool = Tool(name="read_file", description="Read the fixture", parameters={})
    output = {"type": "json_object"}
    async with httpx.AsyncClient(transport=httpx.MockTransport(respond),
                                 headers={"Authorization": "Bearer fixture-token"}) as client:
        provider._http = client
        assert await provider.count_rendered_chat_tokens(messages, reasoning_effort="high") is None
        assert sent == []
        measured = await provider.count_rendered_chat_tokens(messages, tools=[tool], response_format=output)
    assert (measured.input_tokens, measured.context_window) == (36, 32768)
    assert sent == [("/deployment/tokenize", "Bearer fixture-token", {
        "model": "qwen", "messages": [{"role": "user", "content": "Inspect the fixture"}],
        "return_token_strs": False, "chat_template_kwargs": {"enable_thinking": False},
        "tools": [{"type": "function", "function": tool.model_dump()}], "response_format": output,
    })]


@pytest.mark.asyncio
@pytest.mark.parametrize(("enabled", "status", "body", "error"), [
    (False, 200, {}, None),
    (True, 404, {}, None),
    (True, 307, {}, "HTTP 307"),
    (True, 200, {"count": True, "max_model_len": 100}, "Invalid vLLM chat tokenizer counts"),
])
async def test_rendered_tokenizer_fallback_and_bad_results(enabled, status, body, error):
    import httpx

    sent = []
    provider = VLLMProvider({"base_url": VLLM_BASE_URL, "rendered_chat_tokenizer": enabled})

    def respond(request):
        sent.append(str(request.url))
        return httpx.Response(status, headers={"Location": "https://unrelated.test"}, json=body)

    async with httpx.AsyncClient(transport=httpx.MockTransport(respond), follow_redirects=True) as client:
        provider._http = client
        messages = [Message(role=LLMCoreRole.USER, content="fixture")]
        if error:
            with pytest.raises(ProviderError, match=error):
                await provider.count_rendered_chat_tokens(messages)
        else:
            assert await provider.count_rendered_chat_tokens(messages) is None
    assert sent == (["http://localhost:8000/tokenize"] if enabled else [])


@pytest.mark.asyncio
@pytest.mark.parametrize(("mode", "tight_context", "expected"), [
    (None, False, False), (None, True, True), ("auto", True, True),
    (True, False, True), (False, True, False),
])
async def test_rendered_tokenizer_policy_for_tight_context(mode, tight_context, expected):
    import httpx

    config = {"base_url": VLLM_BASE_URL}
    if mode is not None:
        config["rendered_chat_tokenizer"] = mode
    provider = VLLMProvider(config)
    paths = []

    def respond(request):
        paths.append(request.url.path)
        return httpx.Response(200, json={"count": 42, "max_model_len": 8192})

    try:
        async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as client:
            provider._http = client
            messages = [Message(role=LLMCoreRole.USER, content="Fixture")]
            measurement = await provider.count_rendered_chat_tokens(messages, near_limit=tight_context)
    finally:
        await provider.close()
    assert paths == (["/tokenize"] if expected else [])
    assert (measurement.input_tokens if measurement else None) == (42 if expected else None)


@pytest.fixture
def minimal_config() -> dict[str, Any]:
    """The smallest config that should construct a VLLMProvider."""
    return {"base_url": VLLM_BASE_URL}


@pytest.mark.asyncio
@pytest.mark.parametrize("kind", ["vllm", "llama_cpp"])
async def test_rendered_tokenizer_deadline_cancels_the_measurement(kind):
    import httpx

    provider = VLLMProvider({
        "base_url": VLLM_BASE_URL, "chat_tokenizer": kind,
        "rendered_chat_tokenizer": True, "rendered_chat_tokenizer_timeout_ms": 100,
    })
    paths = []
    cancelled = asyncio.Event()

    async def respond(request):
        paths.append(request.url.path)
        if request.url.path == "/apply-template":
            return httpx.Response(200, json={"prompt": "Rendered fixture"})
        try:
            await asyncio.Event().wait()
        finally:
            cancelled.set()

    try:
        async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as client:
            provider._http = client
            messages = [Message(role=LLMCoreRole.USER, content="Fixture")]
            with pytest.raises(ProviderError, match="Serving chat tokenizer measurement timed out"):
                await asyncio.wait_for(provider.count_rendered_chat_tokens(messages), timeout=2)
        assert paths == (["/apply-template", "/tokenize"] if kind == "llama_cpp" else ["/tokenize"])
        assert cancelled.is_set()
    finally:
        await provider.close()


@pytest.mark.asyncio
async def test_external_cancellation_of_the_rendered_tokenizer_propagates():
    import httpx

    provider = VLLMProvider({"base_url": VLLM_BASE_URL, "rendered_chat_tokenizer": True})
    entered = asyncio.Event()

    async def respond(request):
        entered.set()
        await asyncio.Event().wait()

    try:
        async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as client:
            provider._http = client
            task = asyncio.create_task(provider.count_rendered_chat_tokens([Message(role=LLMCoreRole.USER, content="Fixture")]))
            await asyncio.wait_for(entered.wait(), timeout=2)
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task
    finally:
        await provider.close()


@pytest.mark.parametrize("timeout", [True, 0, -1, "5000", 2**31])
def test_invalid_rendered_tokenizer_deadline_is_refused(timeout):
    with pytest.raises(ConfigError, match="rendered_chat_tokenizer_timeout_ms"):
        VLLMProvider({"base_url": VLLM_BASE_URL, "rendered_chat_tokenizer_timeout_ms": timeout})


def test_chat_response_schema_capability_distinguishes_json_only_and_instance_overrides(provider_no_init):
    from types import SimpleNamespace

    from llmcore.model_cards.schema import ModelCapabilities
    from llmcore.providers.deepseek_provider import DeepSeekProvider

    def card(**capabilities):
        return SimpleNamespace(capabilities=ModelCapabilities(**capabilities))

    deployment = provider_no_init
    deployment._provider_instance_name = "private-ready"
    cards = {("vllm", "custom-model"): card(vision=True)}
    deployment._model_card_lookup = lambda provider, model: cards.get((provider, model))
    assert deployment.supports_chat_response_schema("custom-model") is True
    cards[("private-ready", "custom-model")] = card(structured_output=False)
    assert deployment.supports_chat_response_schema("custom-model") is False

    json_only = DeepSeekProvider.__new__(DeepSeekProvider)
    json_only._provider_instance_name = "json-only"
    json_only._model_card_lookup = deployment._model_card_lookup
    cards[("json-only", "custom-model")] = card(json_mode=True)
    assert "response_format" in json_only.get_supported_parameters("custom-model")
    assert json_only.supports_chat_response_schema("custom-model") is False
    cards[("json-only", "custom-model")] = card(structured_output=True)
    assert json_only.supports_chat_response_schema("custom-model") is True


@pytest.fixture
def full_config() -> dict[str, Any]:
    """A config exercising every honoured field."""
    return {
        "base_url": VLLM_BASE_URL,
        "api_key": "sk-vllm-secret",
        "default_model": "Qwen/Qwen2.5-7B-Instruct",
        "timeout": 180,
        "fallback_context_length": 16384,
    }


@pytest.fixture
def provider_no_init(minimal_config):
    """Construct a VLLMProvider without invoking its (or its parent's) __init__.

    Mirrors the pattern in test_openrouter_provider.py: we set just the
    attributes each test needs, then call the methods directly. This
    keeps the tests isolated from AsyncOpenAI construction details.
    """
    p = VLLMProvider.__new__(VLLMProvider)
    # BaseProvider attrs
    p.log_raw_payloads_enabled = False
    p._provider_instance_name = None
    # OpenAIProvider attrs consulted by the methods under test
    p._client = MagicMock()
    p._encoding = None
    p.api_key = "EMPTY"
    p.base_url = VLLM_BASE_URL
    p.default_model = DEFAULT_VLLM_MODEL
    p.timeout = 240.0
    p.max_retries = 2
    # VLLMProvider-specific
    p._vllm_model_cache = {}
    p._fallback_context_length = None
    p._chat_tokenizer = "vllm"
    p._supports_thinking_token_budget = True
    return p


@pytest.mark.asyncio
@pytest.mark.parametrize("outcome", [
    "reply", "denied", "destination", "redirect", "wrong_model", "extra",
    "thinking-default", "thinking-override", "thinking-string", "thinking-extra",
    "context-limit", "context-fit", "context-rejected",
])
async def test_guarded_buffered_vllm_admits_the_exact_request_once(outcome):
    import httpx
    from llmcore.context.recovery import ContextRecovery, ContextRecoveryDispatch, ContextRequestRejected

    config = {"base_url": VLLM_BASE_URL, "transport": "httpx", "default_model": "reviewer"}
    if outcome.startswith("thinking-"):
        config["chat_template_kwargs"] = {"enable_thinking": False}
    provider = VLLMProvider(config)
    usage = {"prompt_tokens": 4, "completion_tokens": 7}
    traffic = []
    guard = AsyncMock()
    if outcome == "denied":
        guard.admit.side_effect = ValueError("ceiling reached")

    def receive(request):
        traffic.append(request)
        guard.admit.assert_awaited_once()
        if outcome == "redirect":
            return httpx.Response(307, headers={"location": "http://unapproved.invalid/v1/chat/completions"})
        if outcome == "context-rejected":
            return httpx.Response(400, json={"error": {"code": "context_length_exceeded"}})
        return httpx.Response(200, json={"model": "other" if outcome == "wrong_model" else "reviewer",
                                         "choices": [{"message": {"role": "assistant", "content": "ok"}}],
                                         "usage": usage})

    try:
        async with httpx.AsyncClient(base_url=VLLM_BASE_URL, transport=httpx.MockTransport(receive),
                                     follow_redirects=True) as http:
            provider._http = http
            pin = provider.chat_destination_revision()
            assert pin
            if outcome == "destination":
                http.base_url = "http://localhost:8001/other/v1"
            quote = SpendQuote("vllm", "reviewer", "cost", 2048, 30, 1, 1)
            attempt = GuardedAttempt(guard, quote, expected_destination_revision=pin, completion_key="test-attempt")
            params = {"thinking_token_budget": 12, "response_format": {"type": "json_object"}}
            if outcome == "extra":
                params["chat_template"] = "unpriced"
            if outcome == "thinking-override":
                params["chat_template_kwargs"] = {"enable_thinking": True}
            elif outcome == "thinking-string":
                params["chat_template_kwargs"] = {"enable_thinking": "false"}
            elif outcome == "thinking-extra":
                params["chat_template_kwargs"] = {"enable_thinking": False, "clear_thinking": True}
            if outcome.startswith("context-"):
                policy = ContextRecovery(max_input_tokens=1 if outcome == "context-limit" else 2048)
                params["context_recovery"] = ContextRecoveryDispatch(
                    policy, "vllm", "vllm", "reviewer", 2048, quote.output_limit,
                )

            async def request():
                return await provider.chat_completion([Message(role=LLMCoreRole.USER, content="hi")],
                                                       guarded_attempt=attempt, max_tokens=100, **params)

            preflight = {"denied": SpendError, "destination": DestinationChanged, "extra": SpendError,
                         "thinking-string": SpendError, "thinking-extra": SpendError,
                         "context-limit": ContextRequestRejected}
            errors = {**preflight, "redirect": ProviderError, "wrong_model": SpendUnconfirmed,
                      "context-rejected": ContextRequestRejected}
            if outcome in errors:
                with pytest.raises(errors[outcome]) as refused:
                    await request()
                if outcome.startswith("context-"):
                    assert refused.value.request_not_sent is (outcome == "context-limit")
                    assert refused.value.receipt.model == "reviewer"
            else:
                assert (await request())["usage"] == usage
            if outcome in preflight:
                assert not traffic
                guard.finish.assert_not_called()
                if outcome != "denied":
                    guard.admit.assert_not_called()
                return
            [sent] = traffic
            assert str(sent.url) == VLLM_BASE_URL + "/chat/completions"
            body = json.loads(sent.content)
            assert body["model"] == "reviewer" and body["stream"] is False
            assert body["max_tokens"] == 30 and body["thinking_token_budget"] == 12
            assert body["response_format"] == {"type": "json_object"}
            if outcome.startswith("thinking-"):
                assert body["chat_template_kwargs"] == {"enable_thinking": outcome == "thinking-override"}
            model = None if outcome in ("redirect", "context-rejected") else "other" if outcome == "wrong_model" else "reviewer"
            guard.finish.assert_awaited_once_with("test-attempt", usage=usage if outcome not in errors else None, model=model)
    finally:
        await provider.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("outcome", [
    "text", "tools", "named-stop", "denied", "destination", "redirect", "wrong-model", "extra", "thinking-off",
    "no-usage", "no-done", "invalid-event", "late-frame", "disconnect", "close",
])
async def test_guarded_vllm_stream_admits_once_and_verifies_usage(outcome):
    import httpx

    provider = VLLMProvider({"base_url": VLLM_BASE_URL, "transport": "httpx", "default_model": "reviewer"})
    sent = []
    guard = AsyncMock()
    if outcome == "denied":
        guard.admit.side_effect = ValueError("consumer withdrew approval")
    counts = {"prompt_tokens": 11, "completion_tokens": 7}
    tool_stream = outcome in {"tools", "named-stop"}
    tools = [Tool(name="read_file", description="Read a file", parameters={})] if tool_stream else None
    first = {"role": "assistant", "reasoning_content": "Check the source."}
    finish = "tool_calls" if outcome == "tools" else "stop"
    if tool_stream:
        first["tool_calls"] = [{
            "index": 0, "id": "call-1", "type": "function",
            "function": {"name": "read_file", "arguments": '{"path":"item.txt"}'},
        }]
    else:
        first["content"] = "Check complete."
    frames = [
        {"choices": [{"index": 0, "delta": first, "finish_reason": None}], "usage": None},
        {"choices": [{"index": 0, "delta": {}, "finish_reason": finish}]},
    ]
    if outcome != "no-usage":
        frames.append({"choices": [], "usage": dict(counts, total_tokens=18)})
    if outcome == "late-frame":
        frames.append({"choices": [{"index": 0, "delta": {"content": "Unexpected text"}}]})
    for frame in frames:
        frame.update(id="chatcmpl-local", model="wrong" if outcome == "wrong-model" else "reviewer")

    class WireStream(httpx.AsyncByteStream):
        closed = False

        async def __aiter__(self):
            for index, frame in enumerate(frames):
                if index == 1 and outcome == "disconnect":
                    raise httpx.ReadError("fixture disconnected")
                yield f"data: {json.dumps(frame)}\n\n".encode()
            if outcome == "invalid-event":
                yield b"data: broken JSON\n\n"
            if outcome != "no-done":
                yield b"data: [DONE]\n\n"

        async def aclose(self):
            self.closed = True

    wire = WireStream()

    def receive(request):
        sent.append(request)
        guard.admit.assert_awaited_once()
        if outcome == "redirect":
            return httpx.Response(307, headers={"location": "http://unapproved.invalid/v1/chat/completions"})
        return httpx.Response(200, stream=wire, headers={"content-type": "text/event-stream"})

    try:
        async with httpx.AsyncClient(base_url=VLLM_BASE_URL, transport=httpx.MockTransport(receive),
                                     follow_redirects=True) as http:
            provider._http = http
            pin = provider.chat_destination_revision()
            assert pin and provider.supports_guarded_chat_stream
            quote = SpendQuote("vllm", "reviewer", "cost", 2048, 30, 1, 1)
            attempt = GuardedAttempt(guard, quote, expected_destination_revision=pin, completion_key="native-turn")
            options = {"thinking_token_budget": 12}
            if outcome == "extra":
                options["chat_template"] = "unpriced"
            if outcome == "thinking-off":
                options["chat_template_kwargs"] = {"enable_thinking": False}
            if outcome == "named-stop":
                options["tool_choice"] = {"type": "function", "function": {"name": "read_file"}}

            async def collect():
                result = await provider.chat_completion(
                    [Message(role=LLMCoreRole.USER, content="Review")], stream=True,
                    guarded_attempt=attempt, tools=tools, max_tokens=100, **options,
                )
                assert not sent
                if outcome == "destination":
                    http.base_url = "http://localhost:8000/elsewhere/v1"
                if outcome == "close":
                    await anext(result)
                    await result.aclose()
                    return []
                return [frame async for frame in result]

            preflight = {"denied": SpendError, "destination": DestinationChanged, "extra": SpendError}
            if outcome in preflight:
                with pytest.raises(preflight[outcome]):
                    await collect()
                assert not sent
                guard.finish.assert_not_awaited()
                if outcome != "denied":
                    guard.admit.assert_not_awaited()
                return
            success = outcome in {"text", "tools", "named-stop", "thinking-off"}
            if success or outcome == "close":
                replies = await collect()
                if success:
                    assert replies[-1]["choices"] == [] and replies[-1]["usage"]["total_tokens"] == 18
                    assert replies[-2]["choices"][0]["delta"]["replay_reasoning_content"] == "Check the source."
            else:
                with pytest.raises(SpendUnconfirmed):
                    await collect()

            [request] = sent
            assert str(request.url) == VLLM_BASE_URL + "/chat/completions"
            body = json.loads(request.content)
            assert body["model"] == "reviewer" and body["stream"] is True
            assert body["max_tokens"] == 30 and body["thinking_token_budget"] == 12
            assert body["stream_options"] == {"include_usage": True}
            if outcome == "thinking-off":
                assert body["chat_template_kwargs"] == {"enable_thinking": False}
            assert bool(body.get("tools")) is tool_stream
            guard.finish.assert_awaited_once_with(
                "native-turn", usage=counts if success else None, model="reviewer" if success else None,
            )
            if outcome != "redirect":
                assert wire.closed
    finally:
        await provider.close()


# ---------------------------------------------------------------------------
# Inheritance
# ---------------------------------------------------------------------------


class TestInheritance:
    def test_subclasses_openai_provider(self):
        """VLLMProvider must inherit from OpenAIProvider.

        Note: we compare by qualname rather than ``issubclass()`` because
        the test module patches ``sys.modules`` at import time, which can
        produce a distinct module object for ``openai_provider`` relative
        to a fresh import in the test body. The subclass relationship is
        verified at runtime by exercising parent-class behaviour in the
        other test classes below."""
        base = VLLMProvider.__bases__[0]
        assert base.__qualname__ == "OpenAIProvider"
        assert base.__module__ == "llmcore.providers.openai_provider"

    def test_default_model_is_llama3(self):
        assert DEFAULT_VLLM_MODEL == "meta-llama/Llama-3.1-8B-Instruct"


# ---------------------------------------------------------------------------
# __init__ validation
# ---------------------------------------------------------------------------


class TestInit:
    @pytest.fixture(autouse=True)
    def _pretend_openai_installed(self, monkeypatch):
        """Patch module-level ``openai_available`` so __init__'s
        ImportError gate does not fire. In production this flag is set
        by the real ``import openai`` at module load; under test we
        mocked ``openai`` in ``sys.modules`` which leaves the flag False."""
        import llmcore.providers.vllm_provider as vp

        monkeypatch.setattr(vp, "openai_available", True)

    def test_init_requires_base_url(self):
        """Constructing without base_url raises ConfigError."""
        with pytest.raises(ConfigError, match="base_url"):
            VLLMProvider({})

    def test_init_empty_base_url_raises(self):
        with pytest.raises(ConfigError, match="base_url"):
            VLLMProvider({"base_url": ""})

    def test_thinking_budget_capability_requires_a_boolean(self, minimal_config):
        with pytest.raises(ConfigError, match="supports_thinking_token_budget"):
            VLLMProvider({**minimal_config, "supports_thinking_token_budget": "false"})

    def test_non_reasoning_deployment_hides_thinking_budget(self, minimal_config):
        with patch("llmcore.providers.vllm_provider.OpenAIProvider.__init__", return_value=None):
            provider = VLLMProvider({**minimal_config, "supports_thinking_token_budget": False})
        provider.default_model = DEFAULT_VLLM_MODEL
        params = provider.get_supported_parameters()
        assert "thinking_token_budget" not in params
        assert "response_format" in params

    def test_init_happy_path_calls_parent(self, minimal_config):
        """Constructor should delegate to OpenAIProvider.__init__ with
        the correctly-shaped config.

        We patch the *parent* class to observe what it receives."""
        with patch(
            "llmcore.providers.vllm_provider.OpenAIProvider.__init__",
            return_value=None,
        ) as mock_parent_init:
            p = VLLMProvider(minimal_config)

            assert mock_parent_init.called
            call_args, call_kwargs = mock_parent_init.call_args
            # First positional is the config dict
            parent_config = call_args[0]
            assert parent_config["base_url"] == VLLM_BASE_URL
            assert parent_config["api_key"] == "EMPTY"
            assert parent_config["default_model"] == DEFAULT_VLLM_MODEL
            assert parent_config["timeout"] == 240.0
            assert call_kwargs.get("log_raw_payloads") is False

        assert p._vllm_model_cache == {}
        assert p._fallback_context_length is None

    def test_init_respects_explicit_api_key(self, full_config):
        with patch(
            "llmcore.providers.vllm_provider.OpenAIProvider.__init__",
            return_value=None,
        ) as mock_parent_init:
            VLLMProvider(full_config)
            parent_config = mock_parent_init.call_args[0][0]
            assert parent_config["api_key"] == "sk-vllm-secret"
            assert parent_config["default_model"] == "Qwen/Qwen2.5-7B-Instruct"

    def test_init_reads_api_key_from_env_var(self, monkeypatch):
        monkeypatch.setenv("MY_VLLM_TOKEN", "envkey-abc")
        cfg = {"base_url": VLLM_BASE_URL, "api_key_env_var": "MY_VLLM_TOKEN"}
        with patch(
            "llmcore.providers.vllm_provider.OpenAIProvider.__init__",
            return_value=None,
        ) as mock_parent_init:
            VLLMProvider(cfg)
            parent_config = mock_parent_init.call_args[0][0]
            assert parent_config["api_key"] == "envkey-abc"

    def test_init_env_var_unset_falls_back_to_empty(self, monkeypatch):
        monkeypatch.delenv("MY_VLLM_TOKEN", raising=False)
        cfg = {"base_url": VLLM_BASE_URL, "api_key_env_var": "MY_VLLM_TOKEN"}
        with patch(
            "llmcore.providers.vllm_provider.OpenAIProvider.__init__",
            return_value=None,
        ) as mock_parent_init:
            VLLMProvider(cfg)
            parent_config = mock_parent_init.call_args[0][0]
            assert parent_config["api_key"] == "EMPTY"

    def test_init_clears_encoding(self, minimal_config):
        """After parent __init__ loads a tiktoken encoding, our override
        must clear it so count_tokens falls back to approximation."""
        with patch(
            "llmcore.providers.vllm_provider.OpenAIProvider.__init__",
            return_value=None,
        ):
            p = VLLMProvider(minimal_config)
            assert p._encoding is None

    def test_init_accepts_fallback_context_length(self, full_config):
        with patch(
            "llmcore.providers.vllm_provider.OpenAIProvider.__init__",
            return_value=None,
        ):
            p = VLLMProvider(full_config)
            assert p._fallback_context_length == 16384

    def test_init_ignores_invalid_fallback_context_length(self, caplog):
        cfg = {"base_url": VLLM_BASE_URL, "fallback_context_length": "not-an-int"}
        with patch(
            "llmcore.providers.vllm_provider.OpenAIProvider.__init__",
            return_value=None,
        ):
            with caplog.at_level("WARNING"):
                p = VLLMProvider(cfg)
        assert p._fallback_context_length is None
        assert any("fallback_context_length" in r.message for r in caplog.records)


# ---------------------------------------------------------------------------
# Identity
# ---------------------------------------------------------------------------


class TestIdentity:
    def test_get_name_default(self, provider_no_init):
        assert provider_no_init.get_name() == "vllm"

    def test_get_name_with_instance_name(self, provider_no_init):
        provider_no_init._provider_instance_name = "vllm_prod"
        assert provider_no_init.get_name() == "vllm_prod"

    def test_get_name_empty_instance_name_falls_back(self, provider_no_init):
        provider_no_init._provider_instance_name = ""
        # Empty string is falsy → default name
        assert provider_no_init.get_name() == "vllm"


# ---------------------------------------------------------------------------
# Heuristics
# ---------------------------------------------------------------------------


class TestHeuristics:
    @pytest.mark.parametrize(
        "model_id",
        [
            "meta-llama/Llama-3.1-8B-Instruct",
            "meta-llama/Llama-3.3-70B-Instruct",
            "Qwen/Qwen2.5-7B-Instruct",
            "Qwen/Qwen3-32B",
            "mistralai/Mistral-7B-Instruct-v0.3",
            "mistralai/Mixtral-8x7B-Instruct-v0.1",
            "NousResearch/Hermes-3-Llama-3.1-8B",
            "cohere/command-r-plus",
            "deepseek-ai/DeepSeek-V3",
        ],
    )
    def test_tool_capable_models(self, model_id):
        assert VLLMProvider._heuristic_supports_tools(model_id) is True

    @pytest.mark.parametrize(
        "model_id",
        [
            "gpt2",
            "bigscience/bloom",
            "microsoft/phi-2",
            "some-random/model-name",
        ],
    )
    def test_non_tool_capable_models(self, model_id):
        assert VLLMProvider._heuristic_supports_tools(model_id) is False

    @pytest.mark.parametrize(
        "model_id",
        [
            "Qwen/Qwen2-VL-7B-Instruct",
            "llava-hf/llava-1.5-7b-hf",
            "mistralai/Pixtral-12B-2409",
            "allenai/Molmo-7B-D",
            "OpenGVLab/InternVL2-8B",
        ],
    )
    def test_vision_capable_models(self, model_id):
        assert VLLMProvider._heuristic_supports_vision(model_id) is True

    @pytest.mark.parametrize(
        "model_id",
        [
            "meta-llama/Llama-3.1-8B-Instruct",
            "mistralai/Mistral-7B-Instruct-v0.3",
            "microsoft/phi-4",
        ],
    )
    def test_non_vision_models(self, model_id):
        assert VLLMProvider._heuristic_supports_vision(model_id) is False


# ---------------------------------------------------------------------------
# Model discovery — /v1/models via httpx
# ---------------------------------------------------------------------------


def _mock_httpx_response(payload: dict[str, Any], status_code: int = 200):
    """Build a MagicMock Response suitable for `resp.raise_for_status()`
    / `resp.json()` in the module under test."""
    resp = MagicMock()
    resp.status_code = status_code
    resp.json.return_value = payload
    if status_code >= 400:
        import httpx

        err = httpx.HTTPStatusError(
            "boom",
            request=MagicMock(),
            response=MagicMock(status_code=status_code),
        )
        resp.raise_for_status.side_effect = err
    else:
        resp.raise_for_status.return_value = None
    return resp


class _AsyncClientCM:
    """Async context manager wrapper around a MagicMock-backed client."""

    def __init__(self, client_mock: MagicMock):
        self._client = client_mock

    async def __aenter__(self):
        return self._client

    async def __aexit__(self, *exc_info):
        return False


def _patch_httpx_client(async_client_mock: MagicMock):
    """Return a patch context that makes ``httpx.AsyncClient(...)`` yield
    ``async_client_mock`` when used with ``async with``.

    We need a callable that accepts ``timeout=...`` and returns the CM.
    ``MagicMock`` by default does this, but its ``return_value`` would
    need to be the CM. Using a small factory keeps the intent explicit.
    """
    # Discovery goes through the provider's shared direct client now (so it
    # carries default_headers, e.g. a tunnel's Basic auth).
    from llmcore.providers.vllm_provider import VLLMProvider

    return patch.object(VLLMProvider, "_get_http", return_value=async_client_mock)


class TestGetModelsDetails:
    @pytest.mark.asyncio
    async def test_preparation_shares_one_refresh_and_expires_the_snapshot(self, provider_no_init):
        import asyncio

        model = "shared/qwen"
        started = asyncio.Event()
        release = asyncio.Event()

        async def respond(*_args):
            started.set()
            await release.wait()
            return _mock_httpx_response({"data": [{"id": model, "max_model_len": 32768}]})

        mock_client = MagicMock()
        mock_client.get = AsyncMock(side_effect=respond)
        with _patch_httpx_client(mock_client):
            requests = [asyncio.create_task(provider_no_init.discover_context_window(model)) for _ in range(60)]
            await started.wait()
            requests[0].cancel()
            with pytest.raises(asyncio.CancelledError):
                await requests[0]
            assert mock_client.get.await_count == 1
            release.set()
            evidence = await asyncio.gather(*requests[1:])
            assert {(row.tokens, row.source, row.discovery) for row in evidence} == {
                (32768, "provider_catalog", "advertised"),
            }
            cached = await provider_no_init.discover_context_window(model)
            assert (cached.tokens, cached.source) == (32768, "provider_cache")
            assert mock_client.get.await_count == 1

            provider_no_init._catalog_checked_at -= 16
            mock_client.get.side_effect = None
            mock_client.get.return_value = _mock_httpx_response({"data": [{"id": model, "max_model_len": 8192}]})
            assert (await provider_no_init.discover_context_window(model)).tokens == 8192
            assert mock_client.get.await_count == 2

            mock_client.get.return_value = _mock_httpx_response({"data": [{"id": model}]})
            await provider_no_init.get_models_details()
            assert mock_client.get.await_count == 3
            provider_no_init._fallback_context_length = 4096
            missing = await provider_no_init.discover_context_window(model)
            assert (missing.tokens, missing.source, missing.discovery) == (4096, "configured_fallback", "missing_window")
            assert mock_client.get.await_count == 3

    @pytest.mark.asyncio
    async def test_model_catalog_timeout_keeps_last_success_and_allows_new_refresh(self, provider_no_init):
        import asyncio

        cancelled = asyncio.Event()

        async def stall(*_args):
            try:
                await asyncio.Event().wait()
            finally:
                cancelled.set()

        model = "shared/qwen"
        provider_no_init._catalog_timeout_ms = 25
        provider_no_init._vllm_model_cache[model] = 8192
        mock_client = MagicMock()
        mock_client.get = AsyncMock(side_effect=stall)
        with _patch_httpx_client(mock_client):
            with pytest.raises(ProviderError, match="Timed out listing vLLM models"):
                await provider_no_init.discover_context_window(model)
            assert cancelled.is_set()
            assert provider_no_init.get_max_context_length(model) == 8192
            mock_client.get.side_effect = None
            mock_client.get.return_value = _mock_httpx_response({"data": [{"id": model, "max_model_len": 16384}]})
            assert (await provider_no_init.discover_context_window(model)).tokens == 16384
            assert mock_client.get.await_count == 2

    @pytest.mark.asyncio
    async def test_parses_max_model_len(self, provider_no_init):
        payload = {
            "object": "list",
            "data": [
                {
                    "id": "meta-llama/Llama-3.1-8B-Instruct",
                    "object": "model",
                    "owned_by": "vllm",
                    "created": 1712000000,
                    "max_model_len": 131072,
                    "root": "meta-llama/Llama-3.1-8B-Instruct",
                    "parent": None,
                }
            ],
        }
        mock_client = MagicMock()
        mock_client.get = AsyncMock(return_value=_mock_httpx_response(payload))

        with _patch_httpx_client(mock_client):
            result = await provider_no_init.get_models_details()

        assert len(result) == 1
        md = result[0]
        assert md.id == "meta-llama/Llama-3.1-8B-Instruct"
        assert md.context_length == 131072
        assert md.provider_name == "vllm"
        assert md.supports_tools is True
        assert md.supports_vision is False
        assert md.model_type == "chat"
        assert md.metadata["max_model_len"] == 131072
        # Cache side-effect
        assert provider_no_init._vllm_model_cache["meta-llama/Llama-3.1-8B-Instruct"] == 131072

    @pytest.mark.asyncio
    async def test_missing_max_model_len_falls_back(self, provider_no_init):
        from llmcore.memory.manager import MemoryManager

        provider_no_init._fallback_context_length = 16384
        payload = {
            "object": "list",
            "data": [
                {
                    "id": "some/ancient-vllm-model",
                    "object": "model",
                    "owned_by": "vllm",
                    "created": 0,
                    # No max_model_len — older vLLM builds
                }
            ],
        }
        mock_client = MagicMock()
        mock_client.get = AsyncMock(return_value=_mock_httpx_response(payload))

        with _patch_httpx_client(mock_client):
            result = await provider_no_init.get_models_details()
            # The method reads the manager's own model catalogue, so it needs
            # a manager; it used to be callable with no instance.
            manager = MemoryManager({}, None, None, None)
            prepared_window = await manager._get_precise_context_length(
                provider_no_init, "some/ancient-vllm-model"
            )

        assert result[0].context_length is None
        assert prepared_window == 16384
        assert "some/ancient-vllm-model" not in provider_no_init._vllm_model_cache

    @pytest.mark.asyncio
    async def test_string_max_model_len_is_coerced(self, provider_no_init):
        """Custom proxies sometimes emit max_model_len as a string."""
        payload = {
            "data": [
                {"id": "proxied/model", "max_model_len": "32768"},
            ]
        }
        mock_client = MagicMock()
        mock_client.get = AsyncMock(return_value=_mock_httpx_response(payload))

        with _patch_httpx_client(mock_client):
            result = await provider_no_init.get_models_details()

        assert result[0].context_length == 32768
        assert provider_no_init._vllm_model_cache["proxied/model"] == 32768

    @pytest.mark.asyncio
    async def test_http_status_error_wraps_as_provider_error(self, provider_no_init):

        mock_client = MagicMock()
        mock_client.get = AsyncMock(return_value=_mock_httpx_response({}, status_code=500))

        with _patch_httpx_client(mock_client):
            with pytest.raises(ProviderError, match="HTTP 500"):
                await provider_no_init.get_models_details()

    @pytest.mark.asyncio
    async def test_transport_error_wraps_as_provider_error(self, provider_no_init):
        import httpx


        mock_client = MagicMock()
        mock_client.get = AsyncMock(side_effect=httpx.ConnectError("connection refused"))

        with _patch_httpx_client(mock_client):
            with pytest.raises(ProviderError, match="Transport error"):
                await provider_no_init.get_models_details()

    @pytest.mark.asyncio
    async def test_discovery_uses_the_shared_client(self, provider_no_init):
        # Headers live on the provider's direct client (bearer token and any
        # default_headers such as a tunnel's Basic auth), not per call.
        payload = {"data": []}
        mock_client = MagicMock()
        mock_client.get = AsyncMock(return_value=_mock_httpx_response(payload))

        with _patch_httpx_client(mock_client):
            await provider_no_init.get_models_details()

        assert mock_client.get.await_args.args == ("/models",)

    def test_default_headers_reach_discovery(self):
        from llmcore.providers.vllm_provider import VLLMProvider

        p = VLLMProvider({"base_url": "http://tunnel:8000/v1", "api_key": "sk-real",
                          "default_headers": {"Authorization": "Basic dXNlcjpwdw=="}})
        headers = p._get_http().headers
        assert headers["Authorization"] == "Basic dXNlcjpwdw=="

    @pytest.mark.asyncio
    async def test_empty_data_list(self, provider_no_init):
        mock_client = MagicMock()
        mock_client.get = AsyncMock(return_value=_mock_httpx_response({"data": []}))

        with _patch_httpx_client(mock_client):
            result = await provider_no_init.get_models_details()
        assert result == []

    @pytest.mark.asyncio
    async def test_malformed_entries_skipped(self, provider_no_init):
        payload = {
            "data": [
                "not-a-dict",
                {},  # no id
                {"id": 12345},  # id is not a string
                {"id": "good/model", "max_model_len": 8192},
            ]
        }
        mock_client = MagicMock()
        mock_client.get = AsyncMock(return_value=_mock_httpx_response(payload))

        with _patch_httpx_client(mock_client):
            result = await provider_no_init.get_models_details()

        assert [m.id for m in result] == ["good/model"]


# ---------------------------------------------------------------------------
# Context length resolution
# ---------------------------------------------------------------------------


class TestGetMaxContextLength:
    def test_uses_cache_when_populated(self, provider_no_init):
        provider_no_init._vllm_model_cache["my/model"] = 262144
        assert provider_no_init.get_max_context_length("my/model") == 262144

    def test_default_model_uses_cache(self, provider_no_init):
        provider_no_init.default_model = "cached/model"
        provider_no_init._vllm_model_cache["cached/model"] = 65536
        assert provider_no_init.get_max_context_length() == 65536

    def test_uses_fallback_config_value(self, provider_no_init):
        provider_no_init._fallback_context_length = 16384
        assert provider_no_init.get_max_context_length("uncached/model") == 16384

    def test_cache_wins_over_fallback(self, provider_no_init):
        provider_no_init._fallback_context_length = 16384
        provider_no_init._vllm_model_cache["x/y"] = 999
        assert provider_no_init.get_max_context_length("x/y") == 999

    def test_last_resort_4096_with_warning(self, provider_no_init, caplog):
        with caplog.at_level("WARNING"):
            result = provider_no_init.get_max_context_length("unknown/model")
        assert result == 4096
        assert any(
            "unknown/model" in rec.message and "4096" in rec.message for rec in caplog.records
        )


# ---------------------------------------------------------------------------
# Supported parameters
# ---------------------------------------------------------------------------


class TestGetSupportedParameters:
    def test_adds_vllm_specific_keys(self, provider_no_init):
        params = provider_no_init.get_supported_parameters()
        for key in (
            "structured_outputs",
            "guided_json",
            "guided_regex",
            "guided_choice",
            "guided_grammar",
            "prompt_logprobs",
            "min_p",
            "top_k",
            "repetition_penalty",
            "kv_transfer_params",
            "thinking_token_budget",
        ):
            assert key in params, f"{key} missing from supported parameters"

    def test_declares_extra_body(self, provider_no_init):
        params = provider_no_init.get_supported_parameters()
        assert "extra_body" in params
        assert params["extra_body"].get("type") == "object"

    def test_removes_openai_only_keys(self, provider_no_init):
        params = provider_no_init.get_supported_parameters()
        for key in _OPENAI_ONLY_KEYS:
            assert key not in params, (
                f"{key} should be stripped — it is OpenAI-only and vLLM ignores or rejects it"
            )

    def test_preserves_standard_openai_keys(self, provider_no_init):
        params = provider_no_init.get_supported_parameters()
        for key in (
            "temperature",
            "top_p",
            "max_tokens",
            "stop",
            "seed",
            "response_format",
            "logprobs",
            "top_logprobs",
            "tools",  # -- not in parent schema but accepted via signature
        ):
            # tools is part of the signature, not get_supported_parameters
            if key == "tools":
                continue
            assert key in params, f"{key} should still be supported"


# ---------------------------------------------------------------------------
# chat_completion — extra_body repackaging
# ---------------------------------------------------------------------------


class TestChatCompletionRepackaging:
    def test_llama_cpp_context_rejection_preserves_serving_counts(self, provider_no_init):
        import httpx

        response = httpx.Response(400, json={"error": {
            "code": 400, "type": "exceed_context_size_error",
            "n_prompt_tokens": 17617, "n_ctx": 16384,
        }})
        with pytest.raises(ContextLengthError) as error:
            provider_no_init._raise_http_error(response, "qwen")
        assert (error.value.actual, error.value.limit) == (17617, 16384)

    def test_vllm_prompt_rejection_preserves_serving_counts(self, provider_no_init):
        import httpx

        response = httpx.Response(400, json={"error": {
            "message": "This model's maximum context length is 32768 tokens. However, your prompt contains 35974 "
                       "input tokens, which exceeds this limit even without any output tokens. Please reduce the "
                       "length of the input prompt.",
            "type": "BadRequestError", "param": "input_tokens", "code": 400,
        }})
        with pytest.raises(ContextLengthError) as error:
            provider_no_init._raise_http_error(response, "qwen")
        assert (error.value.actual, error.value.limit) == (35974, 32768)

    @pytest.mark.parametrize("change", [
        {"type": "invalid_request_error"}, {"n_prompt_tokens": True}, {"n_prompt_tokens": 16384},
    ])
    def test_other_http_rejections_keep_the_provider_error(self, provider_no_init, change):
        import httpx

        response = httpx.Response(400, json={"error": {
            "type": "exceed_context_size_error", "n_prompt_tokens": 17617, "n_ctx": 16384, **change,
        }})
        with pytest.raises(ProviderError) as error:
            provider_no_init._raise_http_error(response, "qwen")
        assert error.value.status_code == 400

    @pytest.mark.asyncio
    async def test_tokenizer_counts_the_rendered_chat_and_tools(self, provider_no_init, monkeypatch):
        import httpx

        response = httpx.Response(200, json={"count": 174, "max_model_len": 16384, "tokens": []})
        client = MagicMock(post=AsyncMock(return_value=response))
        monkeypatch.setattr(provider_no_init, "_get_http", lambda: client)
        messages = [Message(role=LLMCoreRole.USER, content="Decide the release gate.")]
        tool = Tool(name="read", description="Read evidence", parameters={"type": "object"})

        count = await provider_no_init.count_rendered_chat_tokens(
            messages, "qwen", tools=[tool], chat_template_kwargs={"enable_thinking": False}, near_limit=True,
        )

        assert (count.input_tokens, count.context_window) == (174, 16384)
        client.post.assert_awaited_once_with(
            "http://localhost:8000/tokenize", json={"model": "qwen", "messages": [
                {"role": "user", "content": "Decide the release gate."},
            ], "tools": [{"type": "function", "function": tool.model_dump()}],
                "chat_template_kwargs": {"enable_thinking": False}, "return_token_strs": False},
            follow_redirects=False,
        )
        client.post.return_value = httpx.Response(404)
        assert await provider_no_init.count_rendered_chat_tokens(messages, "qwen", near_limit=True) is None

    @pytest.mark.asyncio
    async def test_llama_cpp_counts_the_template_on_the_same_server(self, provider_no_init, monkeypatch):
        import httpx

        provider_no_init._chat_tokenizer = "llama_cpp"
        provider_no_init._fallback_context_length = 32768
        client = MagicMock(post=AsyncMock(side_effect=[
            httpx.Response(200, json={"prompt": "<|start|> text and tool schema"}),
            httpx.Response(200, json={"tokens": list(range(179))}),
        ]))
        monkeypatch.setattr(provider_no_init, "_get_http", lambda: client)
        messages = [Message(role=LLMCoreRole.USER, content="Read evidence.")]
        tool = Tool(name="read", description="Read evidence", parameters={"type": "object"})
        kwargs = {"enable_thinking": False}
        tokens = await provider_no_init.count_rendered_chat_tokens(
            messages, "qwen", tools=[tool], chat_template_kwargs=kwargs, near_limit=True,
        )
        assert (tokens.input_tokens, tokens.context_window) == (179, 32768)
        assert client.post.await_args_list == [
            call("http://localhost:8000/apply-template", json={
                "model": "qwen", "messages": [{"role": "user", "content": "Read evidence."}],
                "tools": [{"type": "function", "function": tool.model_dump()}],
                "chat_template_kwargs": kwargs, "tool_choice": "auto", "add_generation_prompt": True,
            }, follow_redirects=False),
            call("http://localhost:8000/tokenize", json={
                "content": "<|start|> text and tool schema", "add_special": True, "parse_special": True,
            }, follow_redirects=False),
        ]

    @pytest.mark.asyncio
    async def test_instance_template_defaults_are_overridden_per_request(self):
        provider = VLLMProvider({
            "base_url": VLLM_BASE_URL,
            "chat_template_kwargs": {"enable_thinking": False, "clear_thinking": True},
        })
        messages = [Message(role=LLMCoreRole.USER, content="hi")]
        parent = AsyncMock()
        with patch("llmcore.providers.vllm_provider.OpenAIProvider.chat_completion", parent):
            await provider.chat_completion(messages, chat_template_kwargs={"enable_thinking": True})
            await provider.chat_completion(messages, extra_body={"chat_template_kwargs": {"clear_thinking": False}})
            await provider.chat_completion(messages, chat_template_kwargs=None)
            await provider.chat_completion(messages)
        observed = [call.kwargs["extra_body"]["chat_template_kwargs"] for call in parent.await_args_list]
        assert observed == [
            {"enable_thinking": True, "clear_thinking": True},
            {"enable_thinking": False, "clear_thinking": False},
            None,
            {"enable_thinking": False, "clear_thinking": True},
        ]

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ("stream", "configured", "options", "expected"),
        [
            (True, None, None, {"include_usage": True}),
            (True, False, None, None),
            (True, True, {"include_usage": False}, {"include_usage": False}),
            (True, False, {"include_usage": True}, {"include_usage": True}),
            (False, True, None, None),
        ],
    )
    async def test_stream_usage_request_overrides(self, stream, configured, options, expected):
        config = {"base_url": VLLM_BASE_URL}
        if configured is not None:
            config["stream_include_usage"] = configured
        provider = VLLMProvider(config)
        explicit = {"stream_options": options} if options is not None else {}
        parent = AsyncMock()
        with patch("llmcore.providers.vllm_provider.OpenAIProvider.chat_completion", parent):
            await provider.chat_completion(
                [Message(role=LLMCoreRole.USER, content="hi")], stream=stream, **explicit,
            )
        assert parent.await_args.kwargs.get("stream_options") == expected

    @pytest.mark.asyncio
    async def test_vllm_keys_moved_to_extra_body(self, provider_no_init):
        """vLLM-specific kwargs should land inside extra_body, not at top level."""
        parent_mock = AsyncMock(return_value={"choices": []})
        messages = [Message(role=LLMCoreRole.USER, content="hi")]

        with patch(
            "llmcore.providers.vllm_provider.OpenAIProvider.chat_completion",
            new=parent_mock,
        ):
            await provider_no_init.chat_completion(
                messages,
                temperature=0.5,
                structured_outputs={"json": {"type": "object"}},
                prompt_logprobs=3,
                min_p=0.05,
                top_k=40,
            )

        call_kwargs = parent_mock.await_args.kwargs
        assert call_kwargs["temperature"] == 0.5
        # vLLM-specific keys should NOT remain at top level
        assert "structured_outputs" not in call_kwargs
        assert "prompt_logprobs" not in call_kwargs
        assert "min_p" not in call_kwargs
        assert "top_k" not in call_kwargs
        # They should be nested under extra_body
        extra = call_kwargs["extra_body"]
        assert extra["structured_outputs"] == {"json": {"type": "object"}}
        assert extra["prompt_logprobs"] == 3
        assert extra["min_p"] == 0.05
        assert extra["top_k"] == 40

    @pytest.mark.asyncio
    async def test_caller_supplied_extra_body_preserved_and_merged(self, provider_no_init):
        parent_mock = AsyncMock(return_value={"choices": []})
        messages = [Message(role=LLMCoreRole.USER, content="hi")]

        with patch(
            "llmcore.providers.vllm_provider.OpenAIProvider.chat_completion",
            new=parent_mock,
        ):
            await provider_no_init.chat_completion(
                messages,
                extra_body={"my_custom_field": "preserve-me"},
                structured_outputs={"json_object": True},
            )

        extra = parent_mock.await_args.kwargs["extra_body"]
        assert extra["my_custom_field"] == "preserve-me"
        assert extra["structured_outputs"] == {"json_object": True}

    @pytest.mark.asyncio
    async def test_no_vllm_keys_means_no_extra_body_added(self, provider_no_init):
        parent_mock = AsyncMock(return_value={"choices": []})
        messages = [Message(role=LLMCoreRole.USER, content="hi")]

        with patch(
            "llmcore.providers.vllm_provider.OpenAIProvider.chat_completion",
            new=parent_mock,
        ):
            await provider_no_init.chat_completion(messages, temperature=0.7)

        assert "extra_body" not in parent_mock.await_args.kwargs

    @pytest.mark.asyncio
    async def test_tools_and_tool_choice_pass_through_cleanly(self, provider_no_init):

        parent_mock = AsyncMock(return_value={"choices": []})
        messages = [Message(role=LLMCoreRole.USER, content="hi")]
        tool = Tool(name="get_weather", description="x", parameters={})

        with patch(
            "llmcore.providers.vllm_provider.OpenAIProvider.chat_completion",
            new=parent_mock,
        ):
            await provider_no_init.chat_completion(messages, tools=[tool], tool_choice="auto")

        positional, kwargs = parent_mock.await_args.args, parent_mock.await_args.kwargs
        assert positional[0] == messages
        assert kwargs["tools"] == [tool]
        assert kwargs["tool_choice"] == "auto"

    @pytest.mark.asyncio
    async def test_all_vllm_extra_body_keys_are_recognised(self, provider_no_init):
        """Every key in _VLLM_EXTRA_BODY_KEYS must be moved into extra_body."""
        parent_mock = AsyncMock(return_value={"choices": []})
        messages = [Message(role=LLMCoreRole.USER, content="hi")]
        kwargs = {key: "dummy" for key in _VLLM_EXTRA_BODY_KEYS}

        with patch(
            "llmcore.providers.vllm_provider.OpenAIProvider.chat_completion",
            new=parent_mock,
        ):
            await provider_no_init.chat_completion(messages, **kwargs)

        call_kwargs = parent_mock.await_args.kwargs
        for key in _VLLM_EXTRA_BODY_KEYS:
            assert key not in call_kwargs, f"{key} leaked to top level"
        assert set(call_kwargs["extra_body"].keys()) == set(_VLLM_EXTRA_BODY_KEYS)


# ---------------------------------------------------------------------------
# Token counting
# ---------------------------------------------------------------------------


class TestTokenCounting:
    @pytest.mark.asyncio
    async def test_count_tokens_empty(self, provider_no_init):
        assert await provider_no_init.count_tokens("") == 0

    @pytest.mark.asyncio
    async def test_count_tokens_short(self, provider_no_init):
        # Character approximation: ceil(len/4)
        n = await provider_no_init.count_tokens("hello")
        assert n == 2  # (5 + 3) // 4 == 2

    @pytest.mark.asyncio
    async def test_count_tokens_does_not_use_encoding(self, provider_no_init):
        """count_tokens must not call self._encoding (it is None for vLLM)."""
        fake_enc = MagicMock()
        provider_no_init._encoding = fake_enc
        # Even if the parent would use it, our override doesn't consult _encoding
        n = await provider_no_init.count_tokens("abcdefgh")
        assert n == 2  # (8 + 3) // 4 == 2
        fake_enc.encode.assert_not_called()

    @pytest.mark.asyncio
    async def test_count_message_tokens_empty_list(self, provider_no_init):
        assert await provider_no_init.count_message_tokens([]) == 0

    @pytest.mark.asyncio
    async def test_count_message_tokens_rough_scale(self, provider_no_init):
        """Counts should grow monotonically with input size."""
        short = [Message(role=LLMCoreRole.USER, content="hi")]
        long = [Message(role=LLMCoreRole.USER, content="hi" * 100)]
        assert await provider_no_init.count_message_tokens(
            long
        ) > await provider_no_init.count_message_tokens(short)


# ---------------------------------------------------------------------------
# Manager registration
# ---------------------------------------------------------------------------


class TestManagerRegistration:
    def test_provider_in_provider_map(self):
        from llmcore.providers.manager import PROVIDER_MAP

        assert PROVIDER_MAP.get("vllm") is VLLMProvider

    def test_provider_not_in_openai_compatible_defaults(self):
        """vLLM has no canonical URL, so it must NOT be in the defaults table.
        If it were, ProviderManager would inject a wrong base_url."""
        from llmcore.providers.manager import _OPENAI_COMPATIBLE_DEFAULTS

        assert "vllm" not in _OPENAI_COMPATIBLE_DEFAULTS


class TestGuidedTranslation:
    """vLLM removed guided_* in v0.12; sent as-is they were ignored (200)."""

    @pytest.mark.asyncio
    async def test_guided_fields_become_structured_outputs(self, provider_no_init):
        parent_mock = AsyncMock(return_value={"choices": []})
        with patch("llmcore.providers.vllm_provider.OpenAIProvider.chat_completion", new=parent_mock):
            await provider_no_init.chat_completion(
                [Message(role=LLMCoreRole.USER, content="pick")],
                guided_choice=["a", "b"], guided_decoding_backend="xgrammar",
            )
        extra = parent_mock.await_args.kwargs["extra_body"]
        assert extra == {"structured_outputs": {"choice": ["a", "b"]}}

    @pytest.mark.asyncio
    async def test_embeddings_default_to_the_served_model(self, provider_no_init):
        provider_no_init.config = {}
        provider_no_init.default_model = "Qwen/Qwen3-Embedding-0.6B"
        with patch("llmcore.providers.vllm_provider.OpenAIProvider.create_embeddings",
                   new=AsyncMock(return_value={"data": []})) as parent:
            await provider_no_init.create_embeddings(["x"])
        assert parent.await_args.kwargs["model"] == "Qwen/Qwen3-Embedding-0.6B"
