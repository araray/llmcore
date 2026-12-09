"""The gpu.ai provider: catalogue filtering, context, embeddings.

gpu.ai sells text inference, media generation and GPU rental. This provider
covers the text surface only; the rental surface has no backend because
`runtimes/` has only ever had one (Colab), which is the same gap DeepInfra
has.

Its `/v1/models` is the richest catalogue of any provider integrated here —
`context_length`, `pricing`, `supported_parameters` and `aliases` inline —
which is what these tests mostly pin: that the richness is used, and that
two thirds of the catalogue (image and video) is filtered out rather than
offered to a router that cannot call it.

Offline by design. Two live behaviours are asserted only in comments
because reproducing them needs the API: `max_tokens=8` returns empty
content with 8 completion tokens consumed (reasoning eats the budget), and
`max_tokens=256` returns "OK" with 45 — both observed.
"""

from __future__ import annotations

import json

import httpx
import pytest

from llmcore.providers.gpuai_provider import (
    CHAT_MODALITIES,
    DEFAULT_GPUAI_BASE_URL,
    DEFAULT_GPUAI_MODEL,
    MIN_REASONING_MAX_TOKENS,
    GpuAiProvider,
)

CATALOGUE = {"data": [
    {"id": "gpuai/qwen3.8-flash", "object": "model", "owned_by": "gpuai",
     "name": "Qwen3.8 Flash", "author": "Qwen", "modality": "chat",
     "category": "chat", "tier": "serverless", "status": "active",
     "context_length": 262144, "aliases": ["qwen-flash"],
     "supported_parameters": ["messages", "temperature", "max_tokens", "stream"],
     "supports_tools": True, "supports_structured_outputs": True,
     "pricing": {"currency": "usd", "input_per_1m_tokens_cents": 15,
                 "output_per_1m_tokens_cents": 47}},
    {"id": "gpuai/no-stream-model", "object": "model", "owned_by": "gpuai",
     "name": "No Stream", "modality": "chat", "status": "active",
     "context_length": 8192,
     "supported_parameters": ["messages", "temperature"],
     "pricing": {"currency": "usd", "input_per_1m_tokens_cents": 10}},
    {"id": "gpuai/qwen3-embedding-8b", "object": "model", "owned_by": "gpuai",
     "name": "Qwen3 Embedding 8B", "modality": "embedding", "status": "active",
     "context_length": 40960,
     "pricing": {"currency": "usd", "input_per_1m_tokens_cents": 10}},
    # Two thirds of the real catalogue looks like this.
    {"id": "gpuai/happyhorse-1.0-t2v", "object": "model", "modality": "video",
     "name": "Happyhorse T2V", "status": "active",
     "supported_parameters": ["model", "prompt", "seconds"],
     "pricing": {"currency": "usd", "per_video_second_cents": 24}},
    {"id": "gpuai/some-image-model", "object": "model", "modality": "image",
     "name": "Some Image Model", "status": "active",
     "pricing": {"currency": "usd", "per_image_cents": 3}},
]}


class _Response:
    def __init__(self, payload, status=200):
        self._payload = payload
        self.status_code = status
        self.text = json.dumps(payload)

    def json(self):
        return self._payload


class _Http:
    """Stands in for the direct httpx client."""

    def __init__(self, get_payload=None, post_payload=None, status=200):
        self._get = get_payload
        self._post = post_payload
        self._status = status
        self.posted: list[tuple[str, dict]] = []

    async def get(self, path):
        return _Response(self._get, self._status)

    async def post(self, path, json=None):
        self.posted.append((path, json or {}))
        return _Response(self._post, self._status)


@pytest.fixture
def provider(monkeypatch):
    monkeypatch.setenv("GPUAI_API_KEY", "test-key")
    p = GpuAiProvider({})
    p._transport = "httpx"
    return p


class TestIdentityAndDefaults:
    def test_name_and_base_url(self, provider):
        assert provider.get_name() == "gpuai"
        assert provider.base_url == DEFAULT_GPUAI_BASE_URL
        assert provider.default_model == DEFAULT_GPUAI_MODEL

    async def test_named_instance_inherits_only_its_own_shared_token_tariff(self, tmp_path, monkeypatch):
        from llmcore import LLMCore
        from llmcore.model_cards import ModelCardRegistry

        monkeypatch.chdir(tmp_path)
        monkeypatch.setenv("GPUAI_API_KEY", "test-key")
        monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))
        monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path / "data"))
        options = {"base_url": "http://127.0.0.1:1/v1", "transport": "httpx", "api_key": "test-key"}
        config = {
            "llmcore": {"default_provider": "gpuai-review"},
            "providers": {
                "gpuai-review": {"type": "gpuai", **options},
                "unrelated": {"type": "openai", **options},
            },
            "embedding": {"enabled": False},
            "storage": {"vector": {"type": ""}, "session": {"type": "json", "path": str(tmp_path / "sessions")}},
        }
        model = "gpuai/qwen3.8-flash"
        async with await LLMCore.create(config_overrides=config, env_prefix=None) as client:
            ordinary = client.estimate_cost("gpuai", model, 1200, 600)
            alias = client.estimate_cost("gpuai-review", model, 1200, 600)
            assert ordinary.total_cost > 0
            assert alias.total_cost == pytest.approx(ordinary.total_cost)
            selected = client.get_provider("gpuai-review")
            assert alias.provider == selected.get_name() == "gpuai-review"
            for name, identifier in (("unrelated", model), ("missing", model), ("gpuai-review", model + ":unknown")):
                assert client.estimate_cost(name, identifier, 1200, 600).pricing_source == "unavailable"

            get_card = ModelCardRegistry.get
            vendor_card = get_card(ModelCardRegistry(), "gpuai", model)
            assert selected.get_max_context_length(model) == vendor_card.get_context_length() > 4096

            def lookup(registry, name, identifier):
                if (name, identifier) == ("gpuai-review", model):
                    context = vendor_card.context.model_copy(update={"max_input_tokens": 8192})
                    return vendor_card.model_copy(update={"pricing": None, "context": context})
                return get_card(registry, name, identifier)

            monkeypatch.setattr(ModelCardRegistry, "get", lookup)
            assert client.estimate_cost("gpuai-review", model, 1200, 600).pricing_source == "unavailable"
            assert selected.get_max_context_length(model) == 8192

    def test_the_key_is_read_from_the_environment(self, monkeypatch):
        monkeypatch.delenv("GPUAI_API_KEY", raising=False)
        monkeypatch.setenv("GPU_AI_API_KEY", "alternate")
        assert GpuAiProvider({}).api_key == "alternate"

    def test_no_media_capabilities_are_claimed(self, provider):
        # gpu.ai *has* image and video models; this provider does not serve
        # them, and claiming otherwise would make them routable.
        assert provider._MEDIA_CAPABILITIES == frozenset()


class TestCatalogue:
    async def _models(self, provider, monkeypatch, payload=CATALOGUE):
        monkeypatch.setattr(provider, "_get_http", lambda: _Http(get_payload=payload))
        return await provider.get_models_details()

    @pytest.mark.asyncio
    async def test_image_and_video_models_are_filtered_out(self, provider, monkeypatch):
        models = await self._models(provider, monkeypatch)
        ids = {m.id for m in models}
        assert "gpuai/happyhorse-1.0-t2v" not in ids
        assert "gpuai/some-image-model" not in ids
        assert len(models) == 3

    @pytest.mark.asyncio
    async def test_chat_and_embedding_are_distinguished(self, provider, monkeypatch):
        models = await self._models(provider, monkeypatch)
        kinds = {m.id: m.model_type for m in models}
        assert kinds["gpuai/qwen3.8-flash"] == "chat"
        assert kinds["gpuai/qwen3-embedding-8b"] == "embedding"

    @pytest.mark.asyncio
    async def test_the_context_window_comes_from_the_catalogue(self, provider, monkeypatch):
        models = await self._models(provider, monkeypatch)
        flash = next(m for m in models if m.id == "gpuai/qwen3.8-flash")
        assert flash.context_length == 262144
        assert flash.supports_tools is True
        assert flash.metadata["supports_structured_output"] is True

    @pytest.mark.asyncio
    async def test_streaming_absence_is_a_real_negative(self, provider, monkeypatch):
        # The catalogue enumerates accepted parameters, so a missing
        # `stream` means streaming is not accepted -- unlike a capability
        # stub on a generated card, where false means "unfilled".
        models = await self._models(provider, monkeypatch)
        by_id = {m.id: m for m in models}
        assert by_id["gpuai/qwen3.8-flash"].supports_streaming is True
        assert by_id["gpuai/no-stream-model"].supports_streaming is False

    @pytest.mark.asyncio
    async def test_the_rich_fields_are_kept_for_card_generation(self, provider, monkeypatch):
        models = await self._models(provider, monkeypatch)
        meta = next(m for m in models if m.id == "gpuai/qwen3.8-flash").metadata
        assert meta["aliases"] == ["qwen-flash"]
        assert meta["author"] == "Qwen"
        assert meta["pricing_raw"]["input_per_1m_tokens_cents"] == 15
        assert "stream" in meta["supported_parameters"]

    @pytest.mark.asyncio
    async def test_an_entry_without_an_id_is_skipped(self, provider, monkeypatch):
        models = await self._models(provider, monkeypatch,
                                    {"data": [{"modality": "chat"}]})
        assert models == []

    @pytest.mark.asyncio
    async def test_an_http_failure_raises_rather_than_returning_empty(
        self, provider, monkeypatch
    ):
        from llmcore.exceptions import LLMCoreError

        monkeypatch.setattr(
            provider, "_get_http",
            lambda: _Http(get_payload={"error": "nope"}, status=500))
        with pytest.raises(LLMCoreError):
            await provider.get_models_details()


class TestAccountBalance:
    @pytest.mark.parametrize(
        ("payload", "balance_usd", "burn"),
        [
            ({"balance_cents": 464, "balance_dollars": 5, "burn_cents_per_hour": 0}, 4.64, 0.0),
            ({"balance_dollars": -0.25, "burn_cents_per_hour": None}, -0.25, None),
            ({"balance_cents": "NaN", "burn_cents_per_hour": True}, None, None),
        ],
    )
    async def test_balance_uses_the_native_route_and_preserves_unknowns(self, monkeypatch, payload, balance_usd, burn):
        requests = []

        async def respond(_transport, request):
            requests.append(request)
            return httpx.Response(200, json={**payload, "auto_pay_enabled": False, "secret": "private-fixture"})

        monkeypatch.setattr(httpx.AsyncHTTPTransport, "handle_async_request", respond)
        provider = GpuAiProvider({
            "_instance_name": "gpuai-review", "api_key": "fixture-wallet-key",
            "base_url": "https://gpu-fixture.example/staging/v1",
        })
        try:
            view = await provider.get_balance()
            assert view.balance_usd == balance_usd
            assert view.burn_usd_per_hour == burn
            assert view.auto_pay is False
            assert "private-fixture" not in str(view)
            [request] = requests
            assert request.method == "GET"
            assert str(request.url) == "https://gpu-fixture.example/staging/v1/billing/balance"
            assert request.headers["Authorization"] == "Bearer fixture-wallet-key"
            assert request.content == b""
        finally:
            await provider.close()

    @pytest.mark.parametrize("status", [302, 403])
    async def test_wallet_errors_preserve_status_and_hide_the_body(self, provider, monkeypatch, status):
        from llmcore.exceptions import ProviderError

        requests = []

        async def respond(_transport, request):
            requests.append(request)
            return httpx.Response(status, text="private-body", headers={"Location": "https://fixture.example/"})

        monkeypatch.setattr(httpx.AsyncHTTPTransport, "handle_async_request", respond)
        try:
            with pytest.raises(ProviderError) as err:
                await provider.get_balance()
            assert err.value.status_code == status
            assert "private-body" not in str(err.value)
            assert len(requests) == 1
        finally:
            await provider.close()


class TestContextLookup:
    @pytest.mark.asyncio
    async def test_discovery_populates_the_lookup_including_aliases(
        self, provider, monkeypatch
    ):
        monkeypatch.setattr(provider, "_get_http", lambda: _Http(get_payload=CATALOGUE))
        await provider.get_models_details()
        assert provider.get_max_context_length("gpuai/qwen3.8-flash") == 262144
        assert provider.get_max_context_length("qwen-flash") == 262144

    def test_an_unknown_model_falls_back_to_the_configured_default(self, monkeypatch):
        monkeypatch.setenv("GPUAI_API_KEY", "k")
        p = GpuAiProvider({"default_context_length": 16000})
        assert p.get_max_context_length("gpuai/never-seen") == 16000

    def test_a_bad_configured_default_does_not_raise(self, monkeypatch):
        monkeypatch.setenv("GPUAI_API_KEY", "k")
        p = GpuAiProvider({"default_context_length": "not a number"})
        assert p.get_max_context_length("x") > 0


class TestEmbeddings:
    @pytest.mark.asyncio
    async def test_embeddings_follow_the_base_contract(self, provider, monkeypatch):
        # BaseProvider.create_embeddings(input_texts, *, model) -> OpenAI dict;
        # this used to take `texts` and return bare lists.
        payload = {"data": [{"embedding": [0.1, 0.2]}, {"embedding": [0.3, 0.4]}]}
        http = _Http(post_payload=payload)
        monkeypatch.setattr(provider, "_get_http", lambda: http)
        assert await provider.create_embeddings(["a", "b"]) == payload
        await provider.create_embeddings("c", dimensions=64)
        assert http.posted[-1][1] == {"model": "gpuai/qwen3-embedding-8b", "input": ["c"], "dimensions": 64}

    @pytest.mark.asyncio
    async def test_nothing_is_added_to_the_payload(self, provider, monkeypatch):
        # gpu.ai used to reject encoding_format outright; it accepts it now
        # (2026-11-16), but the payload still carries only what was asked.
        http = _Http(post_payload={"data": [{"embedding": [0.0]}]})
        monkeypatch.setattr(provider, "_get_http", lambda: http)
        await provider.create_embeddings(["a"])
        _path, body = http.posted[0]
        assert "encoding_format" not in body
        assert set(body) == {"model", "input"}

    @pytest.mark.asyncio
    async def test_an_empty_input_makes_no_request(self, provider, monkeypatch):
        http = _Http(post_payload={"data": []})
        monkeypatch.setattr(provider, "_get_http", lambda: http)
        assert (await provider.create_embeddings([]))["data"] == []
        assert http.posted == []

    @pytest.mark.asyncio
    async def test_a_failure_raises(self, provider, monkeypatch):
        from llmcore.exceptions import LLMCoreError

        monkeypatch.setattr(
            provider, "_get_http",
            lambda: _Http(post_payload={"error": "no"}, status=400))
        with pytest.raises(LLMCoreError):
            await provider.create_embeddings(["a"])


class TestReasoningBudget:
    def test_a_floor_is_documented(self):
        # Observed live: max_tokens=8 returned content='' with
        # completion_tokens=8, because the reasoning pass consumed the
        # whole budget. max_tokens=256 returned 'OK' with 45. A layer that
        # trims max_tokens to save money must stay above this.
        assert MIN_REASONING_MAX_TOKENS >= 64

    def test_chat_modality_set_is_narrow(self):
        assert CHAT_MODALITIES == frozenset({"chat"})


class TestChatSurface:

    @pytest.mark.asyncio
    async def test_native_tools_and_structured_output_reach_chat_completions(self, provider, monkeypatch):
        from llmcore.models import Message, Role, Tool

        messages = [Message(role=Role.USER, content="Record the verdict.")]
        schema = {"type": "object", "properties": {"accepted": {"type": "boolean"}}, "required": ["accepted"]}
        tool = Tool(name="record_verdict", description="Record a verdict.", parameters=schema)
        choice = {"message": {"role": "assistant", "content": None, "tool_calls": [{
            "id": "verdict", "type": "function",
            "function": {"name": tool.name, "arguments": '{"accepted":true}'},
        }]}, "finish_reason": "tool_calls", "index": 0}
        http = _Http(post_payload={"choices": [choice]})
        monkeypatch.setattr(provider, "_get_http", lambda: http)
        await provider.chat_completion(messages, tools=[tool], tool_choice="required", parallel_tool_calls=False)
        path, request = http.posted[-1]
        assert path == "/chat/completions"
        assert request["tools"][0]["function"]["parameters"] == schema
        assert request["tool_choice"] == "required" and request["parallel_tool_calls"] is False

        response_format = {"type": "json_schema", "json_schema": {"name": "verdict", "schema": schema}}
        await provider.chat_completion(messages, response_format=response_format)
        assert http.posted[-1][1]["response_format"] == response_format
        assert "tools" not in http.posted[-1][1]

    def test_text_parts_become_a_string_and_images_raise(self, provider):
        from llmcore.exceptions import ProviderError
        from llmcore.models import Message, Role

        msg = Message(role=Role.USER, content="", metadata={"content_parts": [
            {"type": "text", "text": "a"}, {"type": "text", "text": "b"}]})
        assert provider._build_message_payload(msg, "m")["content"] == "ab"
        img = Message(role=Role.USER, content="x", metadata={"inline_images": ["data:image/png;base64,AA=="]})
        with pytest.raises(ProviderError, match="text only"):
            provider._build_message_payload(img, "m")

    def test_empty_parameter_lists_still_stream(self):
        import sys
        from pathlib import Path

        sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools"))
        from cardctl.adapters.gpuai_adapter import GpuAiAdapter

        row = {"id": "gpuai/qwen3.8-flash", "modality": "chat", "context_length": 1000000,
               "supported_parameters": None,
               "pricing": {"cached_input_per_1m_tokens_cents": 4,
                           "cached_input_per_1m_tokens_microcents": 4400000}}
        model = GpuAiAdapter.__new__(GpuAiAdapter)._normalize(row)
        assert model.supports_streaming is True
        assert model.raw_api_data["_pricing"]["cached_input"] == 0.044
