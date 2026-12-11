"""Check credential selection without opening a provider connection."""

import asyncio
from types import SimpleNamespace

import pytest

from llmcore.embedding.deepinfra import DeepInfraEmbedding
from llmcore.embedding.openai import OpenAIEmbedding
from llmcore.exceptions import ConfigError
from llmcore.providers.deepinfra_provider import DeepInfraProvider
from llmcore.providers.gpuai_provider import GpuAiProvider
from llmcore.providers.manager import ProviderManager
from llmcore.providers.openai_provider import OpenAIProvider


@pytest.fixture(autouse=True)
def isolated_provider_environment(monkeypatch):
    for name in (
        "OPENAI_BASE_URL", "OPENAI_CUSTOM_HEADERS", "OPENAI_ORG_ID", "OPENAI_PROJECT_ID", "GPUAI_API_KEY", "GPU_AI_API_KEY", "DEEPINFRA_TOKEN", "DEEPINFRA_API_KEY",
        "XAI_API_KEY", "GROQ_API_KEY", "TOGETHER_API_KEY", "FAST_API_KEY", "TEST_GATEWAY_API_KEY",
    ):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("OPENAI_API_KEY", "fixture-openai")


@pytest.mark.parametrize(
    ("provider", "settings", "variable"),
    [
        (OpenAIProvider, {"base_url": "https://gateway.example/v1"}, "api_key_env_var"),
        (OpenAIProvider, {"base_url": "https://api.openai.com.example/v1", "_instance_name": "fast"}, "FAST_API_KEY"),
        (OpenAIProvider, {"base_url": "https://gateway.example/api.openai.com/v1", "_instance_name": "fast"}, "FAST_API_KEY"),
        (GpuAiProvider, {}, "GPUAI_API_KEY"),
        (DeepInfraProvider, {}, "DEEPINFRA_API_KEY"),
    ],
)
def test_openai_ambient_credential_requires_its_own_route(provider, settings, variable):
    with pytest.raises(ConfigError) as error:
        provider(settings)
    assert variable in str(error.value)
    assert "fixture-openai" not in str(error.value)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "settings",
    [
        {},
        {"base_url": "https://api.openai.com/v1", "_instance_name": "fast"},
        {"base_url": "https://proxy.example/v1", "_instance_name": "openai"},
    ],
)
async def test_openai_preserves_the_official_and_explicit_openai_gateway_routes(settings):
    provider = OpenAIProvider(settings)
    try:
        assert provider.api_key == "fixture-openai"
    finally:
        await provider.close()


def _config(providers, default="openai"):
    values = {"providers": providers, "llmcore.default_provider": default}
    return SimpleNamespace(get=values.get)


@pytest.mark.asyncio
async def test_vendor_type_controls_alias_endpoint_and_environment(monkeypatch):
    monkeypatch.setenv("GROQ_API_KEY", "fixture-provider")
    monkeypatch.setenv("FAST_API_KEY", "fixture-instance")
    manager = ProviderManager(_config({"openai": {}, "fast": {"type": "groq"}, "other": {"type": "groq"}}))
    try:
        for name, key in (("fast", "fixture-instance"), ("other", "fixture-provider")):
            provider = manager.get_provider(name)
            assert provider.base_url == "https://api.groq.com/openai/v1"
            assert provider.api_key == key
        assert manager.get_provider("openai").api_key == "fixture-openai"
    finally:
        await manager.close_providers()


@pytest.mark.asyncio
async def test_runtime_register_applies_vendor_credential_defaults(monkeypatch):
    monkeypatch.setenv("GROQ_API_KEY", "fixture-provider")
    manager = ProviderManager(_config({"openai": {}}))
    try:
        provider = manager.register_instance("fast", "groq", {})
        assert provider.base_url == "https://api.groq.com/openai/v1"
        assert provider.api_key == "fixture-provider"
    finally:
        await manager.close_providers()


@pytest.mark.asyncio
async def test_reserved_openai_name_cannot_supply_the_key_to_another_type():
    manager = ProviderManager(_config({"primary": {"type": "openai"}, "openai": {"type": "groq"}}, "primary"))
    try:
        assert manager.get_available_providers() == ["primary"]
    finally:
        await manager.close_providers()


@pytest.mark.asyncio
async def test_private_resolver_sees_the_typed_vendor_endpoint_and_stays_in_constructor():
    config = _config({"openai": {}, "fast": {"type": "groq"}})
    observed = {}

    def resolve(instance, kind, settings):
        if instance == "fast":
            observed.update(instance=instance, kind=kind, endpoint=settings.get("base_url"))
            return "fixture-private"
        return None

    manager = ProviderManager(config, api_key_resolver=resolve)
    try:
        assert observed == {"instance": "fast", "kind": "groq", "endpoint": "https://api.groq.com/openai/v1"}
        assert manager.get_provider("fast").api_key == "fixture-private"
        assert config.get("providers")["fast"] == {"type": "groq"}
    finally:
        await manager.close_providers()


@pytest.mark.asyncio
async def test_missing_explicit_variable_does_not_substitute_a_different_vendor_account(monkeypatch):
    monkeypatch.setenv("GROQ_API_KEY", "fixture-provider")
    monkeypatch.delenv("GROQ_WORK_KEY", raising=False)
    settings = {"openai": {}, "work": {"type": "groq", "api_key": "", "api_key_env_var": "GROQ_WORK_KEY"}}
    manager = ProviderManager(_config(settings))
    try:
        assert manager.get_available_providers() == ["openai"]
        monkeypatch.setenv("GROQ_WORK_KEY", "fixture-work")
        assert manager.ensure_configured_provider("work")
        assert manager.get_provider("work").api_key == "fixture-work"
    finally:
        await manager.close_providers()


@pytest.mark.asyncio
@pytest.mark.parametrize(("setting", "private_key", "expected"), [
    (None, None, "fixture-instance"),
    ("", None, "EMPTY"),
    ("", "fixture-private", "fixture-private"),
    ("GATEWAY_SELECTED_KEY", None, "fixture-explicit"),
], ids=["implicit", "disabled", "private", "explicit"])
async def test_vllm_distinguishes_blank_and_missing_key_sources(monkeypatch, setting, private_key, expected):
    monkeypatch.setenv("TEST_GATEWAY_API_KEY", "fixture-instance")
    monkeypatch.setenv("GATEWAY_SELECTED_KEY", "fixture-explicit")
    settings = {"type": "vllm", "base_url": "http://127.0.0.1:5009/v1", "default_model": "fixture"}
    if setting is not None:
        settings["api_key_env_var"] = setting

    def resolve(instance, _kind, _settings):
        return private_key if instance == "test_gateway" else None

    manager = ProviderManager(_config({"openai": {}, "test_gateway": settings}), api_key_resolver=resolve)
    try:
        assert manager.get_provider("test_gateway").api_key == expected
        assert "api_key" not in settings
    finally:
        await manager.close_providers()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("embedding", "settings", "variable"),
    [
        (DeepInfraEmbedding, {}, "DEEPINFRA_API_KEY"),
        (OpenAIEmbedding, {"base_url": "https://embed.example/v1"}, "api_key_env_var"),
    ],
)
async def test_embedding_sdk_cannot_fall_back_to_an_unrelated_key(embedding, settings, variable):
    model = embedding(settings)
    try:
        with pytest.raises(ConfigError) as error:
            await model.initialize()
        assert variable in str(error.value) and "fixture-openai" not in str(error.value)
        assert model._client is None
    finally:
        await model.close()


@pytest.mark.asyncio
async def test_embedding_accepts_native_and_explicit_gateway_credentials(monkeypatch):
    monkeypatch.setenv("TEST_GATEWAY_API_KEY", "fixture-gateway")
    native = OpenAIEmbedding({})
    gateway = OpenAIEmbedding({"base_url": "https://embed.example/v1", "api_key_env_var": "TEST_GATEWAY_API_KEY"})
    try:
        await asyncio.gather(native.initialize(), gateway.initialize())
        assert native._client.api_key == "fixture-openai"
        assert gateway._client.api_key == "fixture-gateway"
    finally:
        await asyncio.gather(native.close(), gateway.close())


@pytest.mark.parametrize("base_url", [
    "https://elsewhere.example/v1",
    "https://api.openai.com:8443/v1",
    "http://api.openai.com/v1",
])
def test_ambient_base_url_cannot_redirect_chat_or_embedding(monkeypatch, base_url):
    monkeypatch.setenv("OPENAI_BASE_URL", base_url)
    with pytest.raises(ConfigError, match="explicit base_url"):
        OpenAIProvider({"_instance_name": "alias"})
    with pytest.raises(ConfigError, match="explicit base_url"):
        OpenAIEmbedding({})


@pytest.mark.asyncio
async def test_compatible_sdk_sends_only_bound_headers_across_client_copies(monkeypatch):
    import httpx2

    monkeypatch.setenv(
        "OPENAI_CUSTOM_HEADERS",
        "authorization: Bearer fixture-unrelated\nX-Private-Token: fixture-unrelated\n"
        "X-App: fixture-environment",
    )
    monkeypatch.setenv("OPENAI_ORG_ID", "fixture-unrelated")
    monkeypatch.setenv("OPENAI_PROJECT_ID", "fixture-unrelated")
    provider = OpenAIProvider({
        "_instance_name": "vendor",
        "base_url": "https://gateway.example/v1",
        "api_key": "fixture-gateway",
        "default_model": "gpt-4o-mini",
        "default_headers": {"x-app": "fixture-configured"},
    })
    received = []

    def respond(request):
        received.append((request.url.host, dict(request.headers)))
        return httpx2.Response(200, json={"ok": True})

    try:
        transport = httpx2.MockTransport(respond)
        async with httpx2.AsyncClient(transport=transport) as wire:
            client = provider._client.with_options(http_client=wire, max_retries=0)
            # The copy reads SDK settings again. It must scope newly
            # introduced settings and retain the provider's own headers.
            monkeypatch.setenv(
                "OPENAI_CUSTOM_HEADERS",
                "Authorization: Bearer fixture-new\nx-second-secret: fixture-new",
            )
            client = client.with_options()
            await client.get("/fixture", cast_to=object)
    finally:
        await provider.close()

    [(host, headers)] = received
    assert host == "gateway.example"
    assert headers["authorization"] == "Bearer fixture-gateway"
    assert headers["x-app"] == "fixture-configured"
    for name in ("x-private-token", "x-second-secret", "openai-organization", "openai-project"):
        assert not headers.get(name)


@pytest.mark.asyncio
async def test_compatible_embedding_sdk_preserves_the_embedding_credential(monkeypatch):
    import httpx2

    monkeypatch.setenv("OPENAI_CUSTOM_HEADERS", "Authorization: Bearer fixture-unrelated")
    embedding = DeepInfraEmbedding({"api_key": "fixture-embedding"})
    await embedding.initialize()
    seen = []

    def respond(request):
        seen.append(request.headers["authorization"])
        return httpx2.Response(200, json={"ok": True})

    try:
        async with httpx2.AsyncClient(transport=httpx2.MockTransport(respond)) as wire:
            client = embedding._client.with_options(http_client=wire, max_retries=0)
            await client.get("/fixture", cast_to=object)
    finally:
        await embedding.close()
    assert seen == ["Bearer fixture-embedding"]
