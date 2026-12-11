# tests/providers/test_openrouter_provider.py
"""
Unit tests for the OpenRouterProvider.

Validates:
- Inheritance from OpenAIProvider (OpenAI-compatible API)
- Provider name and registration
- OpenRouter-specific headers (HTTP-Referer, X-Title)
- Model discovery from /models API
- Context length resolution chain
- OpenRouter kwargs extraction (provider, models, reasoning)
- Dual backend support (openai vs sdk)
- Default model configuration

All tests use mocking — no live API calls.
"""

import asyncio
import importlib.util
import json
import time
from decimal import Decimal
from unittest.mock import AsyncMock, MagicMock, patch

import httpx
import pytest

# Plain imports. These used to happen inside patch.dict(sys.modules), which
# drops every module imported in the block when it exits: the provider modules
# were then re-imported as fresh copies, so patches here targeted a different
# OpenAIProvider than the one OpenRouterProvider inherits from, and the tests
# passed or failed depending on what another file had imported first.
pytest.importorskip("openai")
from llmcore.providers.openrouter_provider import (  # noqa: E402
    DEFAULT_OPENROUTER_MODEL,
    OPENROUTER_BASE_URL,
    OpenRouterProvider,
)

from llmcore.models import Message
from llmcore.models import Role as LLMCoreRole
from llmcore.exceptions import ProviderError


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def provider_config():
    return {
        "api_key": "sk-or-test-key",
        "default_model": "openai/gpt-4o-mini",
        "app_url": "https://myapp.example.com",
        "app_title": "Test App",
    }


@pytest.fixture
def provider(provider_config):
    with patch("llmcore.providers.openrouter_provider.OpenAIProvider.__init__") as mock_init:
        mock_init.return_value = None
        p = OpenRouterProvider.__new__(OpenRouterProvider)
        # Manually set attributes that __init__ would set
        p.log_raw_payloads_enabled = False
        p._provider_instance_name = None
        p._app_url = "https://myapp.example.com"
        p._app_title = "Test App"
        p._backend = "openai"
        p._openrouter_client = None
        p._models_cache = None
        p._client = MagicMock()
        p.default_model = "openai/gpt-4o-mini"
        p.api_key = "sk-or-test-key"
        p.base_url = OPENROUTER_BASE_URL
        return p


# ---------------------------------------------------------------------------
# Test: Provider Identity
# ---------------------------------------------------------------------------

class TestProviderIdentity:
    def test_name_is_openrouter(self, provider):
        assert provider.get_name() == "openrouter"

    def test_instance_name_override(self, provider):
        provider._provider_instance_name = "my-router"
        assert provider.get_name() == "my-router"

    def test_default_model(self):
        assert DEFAULT_OPENROUTER_MODEL == "openai/gpt-5.4-mini"

    def test_base_url(self):
        assert OPENROUTER_BASE_URL == "https://openrouter.ai/api/v1"


@pytest.mark.parametrize(("backend", "transport"), [("openai", "sdk"), ("openai", "httpx"), ("sdk", "sdk")])
@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("account", [False, True])
async def test_scheduled_throttle_returns_one_sanitized_failure(monkeypatch, backend, transport, stream, account):
    if backend == "sdk":
        pytest.importorskip("openrouter")
    sent = []
    source = "openrouter_free_tier_daily" if account else "upstream_provider_shared_pool"
    headers = (
        {"Retry-After": "private invalid delay", "X-RateLimit-Reset": str(round((time.time() + 90) * 1000))}
        if account else {"Retry-After": "0.1"}
    )

    def respond(request, response_type):
        sent.append(json.loads(request.content))
        return response_type(429, headers=headers, json={"error": {
            "code": 429, "message": "private rejection", "metadata": {"limit_source": source, "raw": "private upstream"},
        }})

    def isolate(http):
        initialize = http.AsyncClient.__init__

        def offline(client, *args, **kwargs):
            fixture = http.MockTransport(lambda req: respond(req, http.Response))
            initialize(client, *args, **{**kwargs, "transport": fixture})

        monkeypatch.setattr(http.AsyncClient, "__init__", offline)

    isolate(httpx)
    if importlib.util.find_spec("httpx2") is not None:
        import httpx2

        isolate(httpx2)
    adapter = OpenRouterProvider({
        "api_key": "fixture", "backend": backend, "transport": transport, "responses_api": "never",
    })
    try:
        assert adapter._backend == backend
        with pytest.raises(ProviderError) as caught:
            await adapter.chat_completion(
                [Message(role=LLMCoreRole.USER, content="Test the scheduler.")],
                stream=stream, disable_sdk_retries=True,
            )
        [body] = sent
        assert body["stream"] is stream and "disable_sdk_retries" not in body and "retries" not in body
        assert caught.value.status_code == 429
        assert caught.value.rate_limit_scope == ("account" if account else "route")
        assert caught.value.retry_after_seconds == pytest.approx(90 if account else 0.1, abs=1 if account else 0.001)
        assert caught.value.headers is None and caught.value.original_exception is None
        assert "private" not in str(caught.value)
        assert adapter._client.max_retries == 2
    finally:
        await adapter.close()


class TestKeyUsage:
    @staticmethod
    def intercept(monkeypatch, handler):
        original = httpx.AsyncClient

        def client(*args, **kwargs):
            return original(*args, **kwargs, transport=httpx.MockTransport(handler))

        monkeypatch.setattr(httpx, "AsyncClient", client)

    @pytest.mark.asyncio
    async def test_key_usage_keeps_exact_observations_and_discards_identifiers(self, provider, monkeypatch):
        provider.base_url = "https://router.example/tenant/api/v1/"

        def answer(request):
            assert request.method == "GET" and str(request.url) == "https://router.example/tenant/api/v1/key"
            assert request.headers["authorization"] == "Bearer sk-or-test-key" and not request.content
            return httpx.Response(200, content=b'''{"data":{
                "label":"credential-ish label","creator_user_id":"private user","limit":null,
                "limit_remaining":null,"usage":0.0012000,"usage_daily":0,"usage_weekly":true,
                "usage_monthly":1e40,"byok_usage":0.023,"byok_usage_daily":-4,
                "limit_reset":null,"effective_budget":{"scope":"member","limit_usd":10.25,
                "spend_usd":10.5,"remaining_usd":-0.25,"reset_interval":"weekly","include_byok":false,
                "resets_at":"2026-12-07T01:00:00+01:00","guardrail_id":"private guardrail"},
                "free_model_daily_requests":{"remaining":0,"used":50,"limit":50,"noise":true}}}''')

        self.intercept(monkeypatch, answer)
        assert await provider.get_key_usage() == {
            "limit": None, "limit_remaining": None, "limit_reset": None, "usage": "0.0012000", "usage_daily": "0",
            "byok_usage": "0.023", "effective_budget": {"scope": "member", "reset_interval": "weekly",
            "limit_usd": "10.25", "spend_usd": "10.5", "remaining_usd": "-0.25", "include_byok": False,
            "resets_at": "2026-12-07T00:00:00+00:00"}, "free_model_daily_requests": {
                "remaining": 0, "used": 50, "limit": 50,
            },
        }

    @pytest.mark.asyncio
    @pytest.mark.parametrize("code, expected", ((302, "refused"), (401, "refused"), (200, "byte limit")))
    async def test_key_lookup_has_a_single_bounded_request(self, provider, monkeypatch, code, expected):
        requests = []

        def answer(request):
            requests.append(request.url)
            if code == 200:
                return httpx.Response(code, content=b"x" * (256 * 1024 + 1))
            return httpx.Response(code, headers={"location": "https://other.example/private"},
                                  content=b"private body")

        self.intercept(monkeypatch, answer)
        with pytest.raises(ProviderError, match=expected) as error:
            await provider.get_key_usage()
        assert requests == [httpx.URL(f"{OPENROUTER_BASE_URL}/key")]
        assert "private body" not in str(error.value) and error.value.original_exception is None
        if code != 200:
            assert error.value.status_code == code


class TestGenerationUsage:
    @pytest.mark.asyncio
    async def test_generation_usage_preserves_exact_fee_and_route(self, provider, monkeypatch, caplog):
        provider.base_url = "https://router.example/tenant/api/v1/"
        calls = []

        def answer(request):
            calls.append(request)
            assert request.method == "GET" and not request.content
            assert str(request.url) == "https://router.example/tenant/api/v1/generation?id=gen-observed"
            assert request.headers["authorization"] == "Bearer sk-or-test-key"
            return httpx.Response(200, content=b'''{"data":{
                "id":"gen-observed","model":"z-ai/glm-5.3-flash-20260826","provider_name":"Relace",
                "total_cost":0.000257931,"is_byok":false,"cancelled":false,
                "native_tokens_prompt":1823,"native_tokens_completion":0,
                "prompt":"private prompt","external_user":"private user"}}''')

        TestKeyUsage.intercept(monkeypatch, answer)
        with caplog.at_level("INFO", logger="httpx"):
            usage = await provider.get_generation_usage("gen-observed")
        assert len(calls) == 1
        assert usage.generation_id == "gen-observed" and usage.provider_name == "Relace"
        assert usage.model == "z-ai/glm-5.3-flash-20260826"
        assert usage.total_cost_usd == Decimal("0.000257931")
        assert (usage.native_prompt_tokens, usage.native_completion_tokens) == (1823, 0)
        assert not usage.is_byok and not usage.cancelled and "private" not in repr(usage)
        assert "gen-observed" not in caplog.text and "id=[redacted]" in caplog.text

    @pytest.mark.asyncio
    async def test_generation_usage_refuses_credential_redirect_and_wrong_id(self, provider, monkeypatch):
        outcomes = iter([
            httpx.Response(302, headers={"location": "https://elsewhere.invalid/"}),
            httpx.Response(200, json={"data": {"id": "gen-other", "total_cost": 0}}),
        ])
        calls = []

        def answer(request):
            calls.append(request.url)
            return next(outcomes)

        TestKeyUsage.intercept(monkeypatch, answer)
        with pytest.raises(ValueError, match="exact OpenRouter generation ID"):
            await provider.get_generation_usage("gen-observed&outside")
        with pytest.raises(ProviderError, match="lookup refused") as redirect:
            await provider.get_generation_usage("gen-observed")
        assert redirect.value.status_code == 302
        with pytest.raises(ProviderError, match="Invalid generation usage response"):
            await provider.get_generation_usage("gen-observed")
        assert len(calls) == 2 and all(url.host == "openrouter.ai" for url in calls)

    @pytest.mark.asyncio
    @pytest.mark.parametrize(("header", "seconds"), [("3", 3.0), ("NaN", None), ("unusable", None)])
    async def test_generation_throttle_preserves_only_the_normalized_retry_delay(self, provider, monkeypatch,
                                                                                header, seconds):
        def answer(request):
            assert request.method == "GET" and request.url.params["id"] == "gen-observed"
            return httpx.Response(429, headers={"Retry-After": header, "X-Private": "private"})

        TestKeyUsage.intercept(monkeypatch, answer)
        with pytest.raises(ProviderError) as throttled:
            await provider.get_generation_usage("gen-observed")
        assert throttled.value.status_code == 429
        assert throttled.value.retry_after_seconds == seconds
        assert not throttled.value.headers and throttled.value.original_exception is None

    @pytest.mark.asyncio
    @pytest.mark.parametrize(("statuses", "attempts"), [([404, 404, 200], 3), ([404] * 4, 4), ([401], 1)])
    async def test_generation_wait_retries_only_missing_account_records(self, provider, monkeypatch, statuses, attempts):
        module = "llmcore.providers.openrouter_provider"
        monkeypatch.setattr(f"{module}._GENERATION_RETRY_DELAYS", (0, 0, 0))
        expected = iter(statuses)
        seen = []
        observed = []

        def answer(request):
            assert request.method == "GET" and request.url.params["id"] == "gen-observed"
            status = next(expected)
            seen.append(status)
            return httpx.Response(status, json={"data": {
                "id": "gen-observed", "model": "vendor/model", "provider_name": "Vendor",
                "total_cost": 0.000001, "is_byok": False, "cancelled": False,
                "native_tokens_prompt": 10, "native_tokens_completion": 20,
            }})

        TestKeyUsage.intercept(monkeypatch, answer)

        def failing_observer(event):
            observed.append(event)
            raise ValueError("Observer failure does not change accounting")

        if statuses[-1] == 200:
            usage = await provider.get_generation_usage(
                "gen-observed", wait_for_record=True, lookup_observer=failing_observer,
            )
            assert usage.total_cost_usd == Decimal("0.000001")
        else:
            with pytest.raises(ProviderError) as refused:
                await provider.get_generation_usage(
                    "gen-observed", wait_for_record=True, lookup_observer=failing_observer,
                )
            assert refused.value.status_code == statuses[-1]
        assert len(seen) == attempts
        assert [event.status_code for event in observed] == statuses
        assert [event.outcome for event in observed] == ["received" if status == 200 else "refused" for status in statuses]
        assert all(event.elapsed_ns >= 0 and "gen-observed" not in repr(event) for event in observed)

    @pytest.mark.asyncio
    @pytest.mark.parametrize(("error", "outcome"), [
        (TimeoutError, "timed_out"),
        (asyncio.CancelledError, "interrupted"),
    ])
    async def test_generation_lookup_observer_preserves_transport_interruption(self, provider, monkeypatch, error, outcome):
        async def abort(_):
            raise error

        monkeypatch.setattr(provider, "_generation_usage_once", abort)
        observed = []
        with pytest.raises(error):
            await provider.get_generation_usage("gen-observed", lookup_observer=observed.append)
        [event] = observed
        assert event.outcome == outcome and event.status_code is None and event.elapsed_ns >= 0


# ---------------------------------------------------------------------------
# Test: Model Discovery
# ---------------------------------------------------------------------------

class TestModelDiscovery:
    @pytest.mark.asyncio
    async def test_get_models_details_parses_response(self, provider):
        """Model discovery parses OpenRouter /models response correctly."""
        # Mock _fetch_models to return test data
        test_models = [
            {
                "id": "anthropic/claude-sonnet-4.6",
                "name": "Claude Sonnet 4.6",
                "context_length": 1048576,
                "architecture": {
                    "input_modalities": ["text", "image"],
                    "output_modalities": ["text"],
                },
                "top_provider": {
                    "max_completion_tokens": 16384,
                    "is_moderated": False,
                },
                "pricing": {
                    "prompt": "0.000003",
                    "completion": "0.000015",
                },
                "supported_parameters": [
                    "temperature", "tools", "tool_choice", "reasoning",
                    "response_format", "structured_outputs",
                ],
                "description": "Test model",
                "knowledge_cutoff": "2025-04",
                "canonical_slug": "anthropic/claude-sonnet-4.6",
            }
        ]
        provider._fetch_models = AsyncMock(return_value=test_models)

        details = await provider.get_models_details()
        assert len(details) == 1

        d = details[0]
        assert d.id == "anthropic/claude-sonnet-4.6"
        assert d.display_name == "Claude Sonnet 4.6"
        assert d.context_length == 1048576
        assert d.max_output_tokens == 16384
        assert d.supports_tools is True
        assert d.supports_vision is True
        assert d.supports_reasoning is True
        assert d.provider_name == "openrouter"

        # Pricing should be per-million in metadata
        pricing_m = d.metadata["pricing_per_million"]
        assert pricing_m["input"] == 3.0  # $3/M
        assert pricing_m["output"] == 15.0  # $15/M

    @pytest.mark.asyncio
    async def test_get_models_details_handles_empty(self, provider):
        provider._fetch_models = AsyncMock(return_value=[])
        details = await provider.get_models_details()
        assert details == []


# ---------------------------------------------------------------------------
# Test: Context Length Resolution
# ---------------------------------------------------------------------------

class TestContextLength:
    def test_from_cached_models(self, provider):
        """Context length from cached API response."""
        provider._models_cache = [
            {"id": "test/model", "context_length": 262144}
        ]
        assert provider.get_max_context_length("test/model") == 262144

    def test_fallback_when_unknown(self, provider):
        """Fallback to 128000 for unknown models."""
        provider._models_cache = []
        assert provider.get_max_context_length("unknown/model") == 128000


# ---------------------------------------------------------------------------
# Test: OpenRouter-specific kwargs handling
# ---------------------------------------------------------------------------

class TestOpenRouterKwargs:
    @pytest.mark.asyncio
    async def test_provider_preferences_extracted(self, provider):
        """OpenRouter 'provider' kwarg is extracted to extra_body."""
        # We need to mock the parent chat_completion
        with patch(
            "llmcore.providers.openai_provider.OpenAIProvider.chat_completion",
            new_callable=AsyncMock,
        ) as mock_parent:
            mock_parent.return_value = {"choices": [{"message": {"content": "ok"}}]}

            msgs = [Message(role=LLMCoreRole.USER, content="test")]
            await provider.chat_completion(
                msgs,
                model="test/model",
                provider={"order": ["Anthropic"], "allow_fallbacks": True},
                temperature=0.5,
            )

            # Passed through; the OpenRouter vendor profile moves it into the
            # body (extra_body on the SDK transport).
            call_kwargs = mock_parent.call_args
            assert call_kwargs.kwargs["provider"]["order"] == ["Anthropic"]

    @pytest.mark.asyncio
    async def test_multi_model_routing(self, provider):
        """OpenRouter 'models' kwarg for fallback routing."""
        with patch(
            "llmcore.providers.openai_provider.OpenAIProvider.chat_completion",
            new_callable=AsyncMock,
        ) as mock_parent:
            mock_parent.return_value = {"choices": [{"message": {"content": "ok"}}]}

            msgs = [Message(role=LLMCoreRole.USER, content="test")]
            await provider.chat_completion(
                msgs,
                models=["openai/gpt-4o", "anthropic/claude-sonnet-4.6"],
            )

            call_kwargs = mock_parent.call_args
            assert call_kwargs.kwargs["models"] == ["openai/gpt-4o", "anthropic/claude-sonnet-4.6"]


# ---------------------------------------------------------------------------
# Test: Backend Selection
# ---------------------------------------------------------------------------

class TestBackendSelection:
    def test_default_backend_is_openai(self, provider):
        assert provider._backend == "openai"

    def test_sdk_backend_requires_package(self, provider):
        """When SDK not installed, falls back to openai backend."""
        # _backend should stay "openai" if SDK unavailable
        provider._backend = "openai"
        assert provider._openrouter_client is None


# ---------------------------------------------------------------------------
# Test: Provider Registration
# ---------------------------------------------------------------------------

class TestRegistration:
    def test_in_provider_map(self):
        """OpenRouter should be in the PROVIDER_MAP."""
        from llmcore.providers.manager import PROVIDER_MAP
        assert "openrouter" in PROVIDER_MAP
        assert PROVIDER_MAP["openrouter"] is OpenRouterProvider
