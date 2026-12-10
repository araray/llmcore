"""``OPENAI_API_KEY`` is OpenAI's key and goes to no other vendor.

``OpenAIProvider`` is also the class behind xAI, Groq, Together, gpu.ai and
DeepInfra. It used to fall back to ``OPENAI_API_KEY`` whenever an instance had
no key of its own, so with only that variable set, llmcore built five clients
that would send the OpenAI key to another company's endpoint.

No request is made here: every test inspects the client that was built, or the
error raised when none could be.
"""

from __future__ import annotations

from typing import Any
from unittest.mock import MagicMock

import pytest

from llmcore.exceptions import ConfigError
from llmcore.providers.deepinfra_provider import DeepInfraProvider
from llmcore.providers.gpuai_provider import GpuAiProvider
from llmcore.providers.manager import ProviderManager
from llmcore.providers.openai_provider import OpenAIProvider

OPENAI_KEY = "sk-openai-only-for-openai"

VENDOR_VARIABLES = (
    "XAI_API_KEY",
    "GROQ_API_KEY",
    "TOGETHER_API_KEY",
    "GPUAI_API_KEY",
    "GPU_AI_API_KEY",
    "DEEPINFRA_API_KEY",
    "DEEPINFRA_TOKEN",
    "FAST_API_KEY",
    "MINE_API_KEY",
)


@pytest.fixture(autouse=True)
def only_the_openai_key(monkeypatch):
    for name in VENDOR_VARIABLES:
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("OPENAI_API_KEY", OPENAI_KEY)


def _config(providers: dict[str, dict[str, Any]], default: str = "openai") -> Any:
    store = {"llmcore.default_provider": default, "providers": providers}
    config = MagicMock()
    config.get = lambda key, default=None: store.get(key, default)
    return config


class TestTheProviderClass:
    def test_openai_itself_uses_the_variable(self):
        assert OpenAIProvider({}).api_key == OPENAI_KEY
        assert OpenAIProvider({"base_url": "https://api.openai.com/v1"}).api_key == OPENAI_KEY

    def test_the_openai_instance_keeps_it_behind_its_own_gateway(self):
        """``[providers.openai] base_url = ...`` is the user's gateway to OpenAI."""
        provider = OpenAIProvider(
            {"_instance_name": "openai", "base_url": "https://gateway.example/v1"}
        )
        assert provider.api_key == OPENAI_KEY

    @pytest.mark.parametrize(
        ("name", "base_url", "variable"),
        [
            ("xai", "https://api.x.ai/v1", "XAI_API_KEY"),
            ("groq", "https://api.groq.com/openai/v1", "GROQ_API_KEY"),
            ("together", "https://api.together.ai/v1", "TOGETHER_API_KEY"),
            ("mine", "http://localhost:8000/v1", "MINE_API_KEY"),
            # A path that merely contains the name is not OpenAI's host.
            ("mine", "https://elsewhere.example/api.openai.com/v1", "MINE_API_KEY"),
            ("mine", "https://api.openai.com.elsewhere.example/v1", "MINE_API_KEY"),
        ],
    )
    def test_another_endpoint_does_not_get_it(self, name, base_url, variable):
        with pytest.raises(ConfigError) as caught:
            OpenAIProvider({"_instance_name": name, "base_url": base_url})
        message = str(caught.value)
        assert variable in message
        assert "OPENAI_API_KEY is used only for OpenAI" in message
        assert OPENAI_KEY not in message

    def test_the_named_variable_is_what_the_error_asks_for(self):
        with pytest.raises(ConfigError, match="Set CORP_LLM_TOKEN"):
            OpenAIProvider(
                {
                    "_instance_name": "mine",
                    "base_url": "https://llm.corp.example/v1",
                    "api_key_env_var": "CORP_LLM_TOKEN",
                }
            )

    def test_its_own_key_still_works(self, monkeypatch):
        monkeypatch.setenv("CORP_LLM_TOKEN", "corp-token")
        by_variable = OpenAIProvider(
            {
                "_instance_name": "mine",
                "base_url": "https://llm.corp.example/v1",
                "api_key_env_var": "CORP_LLM_TOKEN",
            }
        )
        by_value = OpenAIProvider(
            {"_instance_name": "mine", "base_url": "https://llm.corp.example/v1", "api_key": "k"}
        )
        assert (by_variable.api_key, by_value.api_key) == ("corp-token", "k")

    @pytest.mark.parametrize("provider_class", [GpuAiProvider, DeepInfraProvider])
    def test_the_subclasses_do_not_get_it(self, provider_class):
        with pytest.raises(ConfigError) as caught:
            provider_class({})
        assert OPENAI_KEY not in str(caught.value)

    @pytest.mark.parametrize(
        ("provider_class", "variable"),
        [(GpuAiProvider, "GPUAI_API_KEY"), (DeepInfraProvider, "DEEPINFRA_API_KEY")],
    )
    def test_the_subclasses_use_their_own(self, monkeypatch, provider_class, variable):
        monkeypatch.setenv(variable, "vendor-key")
        assert provider_class({}).api_key == "vendor-key"


class TestTheProviderManager:
    SECTIONS = ("xai", "groq", "together", "gpuai", "deepinfra")

    def test_no_vendor_is_loaded_with_the_openai_key(self):
        manager = ProviderManager(_config({"openai": {}, **{name: {} for name in self.SECTIONS}}))
        assert manager.get_available_providers() == ["openai"]

    def test_a_vendor_is_loaded_with_its_own_key_and_endpoint(self, monkeypatch):
        monkeypatch.setenv("XAI_API_KEY", "xai-key")
        manager = ProviderManager(_config({"openai": {}, "xai": {}, "groq": {}}))
        assert sorted(manager.get_available_providers()) == ["openai", "xai"]
        xai = manager.get_provider("xai")
        assert xai.api_key == "xai-key"
        assert str(xai._client.base_url).startswith("https://api.x.ai/v1")
        assert manager.get_provider("openai").api_key == OPENAI_KEY

    def test_a_section_typed_as_a_vendor_gets_that_vendor(self, monkeypatch):
        """``[providers.fast] type = "groq"`` is Groq, whatever the section is called.

        It used to get no base URL, and so sent Groq's model names to OpenAI
        with the OpenAI key.
        """
        monkeypatch.setenv("GROQ_API_KEY", "groq-key")
        manager = ProviderManager(_config({"fast": {"type": "groq"}}, default="fast"))
        fast = manager.get_provider("fast")
        assert fast.api_key == "groq-key"
        assert str(fast._client.base_url).startswith("https://api.groq.com/openai/v1")

    def test_the_sections_own_variable_comes_before_the_vendors(self, monkeypatch):
        monkeypatch.setenv("GROQ_API_KEY", "groq-key")
        monkeypatch.setenv("FAST_API_KEY", "second-account")
        manager = ProviderManager(_config({"fast": {"type": "groq"}}, default="fast"))
        assert manager.get_provider("fast").api_key == "second-account"

    def test_a_typed_section_without_a_key_is_not_loaded(self):
        manager = ProviderManager(_config({"openai": {}, "fast": {"type": "groq"}}))
        assert manager.get_available_providers() == ["openai"]


class TestResolutionProblem:
    """What the router asks before it chooses a pool member."""

    def test_configured_and_discoverable_targets_have_none(self, monkeypatch):
        monkeypatch.setenv("XAI_API_KEY", "xai-key")
        manager = ProviderManager(_config({"openai": {}}))
        assert manager.resolution_problem("openai:gpt-6.2") is None
        assert manager.resolution_problem("xai:grok-5") is None
        assert manager.resolution_problem("ollama:llama4") is None

    def test_a_vendor_without_a_key_names_the_variable(self):
        manager = ProviderManager(_config({"openai": {}}))
        problem = manager.resolution_problem("groq:some-model")
        assert problem is not None and "GROQ_API_KEY" in problem

    def test_autoprovisioning_switched_off(self, monkeypatch):
        monkeypatch.setenv("XAI_API_KEY", "xai-key")
        manager = ProviderManager(_config({"openai": {}}))
        problem = manager.resolution_problem("xai:grok-5", autoprovision=False)
        assert problem is not None and "autoprovision is false" in problem

    def test_unknown_provider_and_missing_instance(self):
        manager = ProviderManager(_config({"openai": {}}))
        assert "unknown provider" in manager.resolution_problem("nosuchvendor:m")
        assert "is not configured" in manager.resolution_problem("openai:gpt-6.2#team_b")

    def test_it_agrees_with_resolve_target(self, monkeypatch):
        monkeypatch.setenv("XAI_API_KEY", "xai-key")
        manager = ProviderManager(_config({"openai": {}}))
        for spec in ("openai:gpt-6.2", "xai:grok-5", "groq:m", "nosuchvendor:m"):
            problem = manager.resolution_problem(spec)
            if problem is None:
                manager.resolve_target(spec, cache=False)
            else:
                with pytest.raises(ConfigError):
                    manager.resolve_target(spec, cache=False)
