# tests/providers/test_openai_compatible_providers.py
"""
Tests for OpenAI-compatible provider auto-detection in ProviderManager.

Covers:
- API key resolution from conventional env vars (DEEPSEEK_API_KEY, etc.)
- base_url auto-injection for known providers
- Backward compatibility: explicit api_key/base_url in config still works
- Backward compatibility: api_key_env_var mechanism still works
- Unknown provider sections are not affected
"""

from __future__ import annotations

import os
from unittest.mock import MagicMock, patch

import pytest

from llmcore.exceptions import ConfigError, InitializationError, ProviderDependencyError
from llmcore.providers.manager import (
    _OPENAI_COMPATIBLE_DEFAULTS,
    PROVIDER_MAP,
    ProviderManager,
)

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_config(providers_dict: dict, default_provider: str = "deepseek"):
    """Build a mock ConfyConfig that responds to .get() calls."""
    cfg = MagicMock()

    store = {
        "llmcore.default_provider": default_provider,
        "llmcore.log_raw_payloads": False,
        "providers": providers_dict,
    }

    def _get(key, default=None):
        return store.get(key, default)

    cfg.get = _get
    return cfg


def _mock_provider_cls():
    """Create a mock provider class whose instances pass isinstance checks."""
    cls = MagicMock()
    cls.return_value = MagicMock()
    return cls


def _patch_provider_map(overrides: dict[str, MagicMock]):
    """Context manager that temporarily replaces PROVIDER_MAP entries.

    ProviderManager resolves provider classes from PROVIDER_MAP (built at
    import time), not from module-level names.  Patching the module-level
    ``OpenAIProvider`` has no effect on the map, so we must patch the dict
    entries directly.
    """
    return patch.dict(
        "llmcore.providers.manager.PROVIDER_MAP",
        overrides,
    )


@pytest.mark.parametrize(("adapter", "extra"), [("openai", "openai"), ("deepseek", "openai"), ("kimi", "kimi")])
def test_selected_missing_sdk_reports_the_exact_configured_instance(monkeypatch, adapter, extra):
    monkeypatch.setattr(f"llmcore.providers.{adapter}_provider.openai_available", False)
    providers = {"work": {"type": adapter}}
    with pytest.raises(ProviderDependencyError) as error:
        ProviderManager(_make_config(providers, default_provider="work"))
    assert isinstance(error.value, ConfigError)
    assert isinstance(error.value, ImportError)
    assert error.value.instance == "work"
    assert error.value.package == "openai"
    assert error.value.extra == extra


@pytest.mark.asyncio
async def test_missing_sdk_diagnosis_survives_lookup_and_clears_on_retry(monkeypatch):
    monkeypatch.setattr("llmcore.providers.kimi_provider.openai_available", False)
    working = _mock_provider_cls()
    with _patch_provider_map({"ollama": working}):
        manager = ProviderManager(_make_config({"ollama": {}, "kimi": {}}, default_provider="ollama"))
    assert manager.get_provider() is working.return_value
    with pytest.raises(ProviderDependencyError) as error:
        manager.get_provider("moonshot")
    assert (error.value.instance, error.value.package, error.value.extra) == ("kimi", "openai", "kimi")
    with pytest.raises(ProviderDependencyError) as registration:
        manager.register_instance("second-kimi", "kimi", {})
    assert registration.value.instance == "second-kimi"

    loaded = _mock_provider_cls()
    with _patch_provider_map({"kimi": loaded}):
        assert manager.ensure_configured_provider("kimi")
    assert manager.get_provider("moonshot") is loaded.return_value
    assert await manager.unregister_instance("kimi", close=False)
    with _patch_provider_map({"kimi": MagicMock(side_effect=ConfigError("No credential"))}):
        assert not manager.ensure_configured_provider("kimi")
    with pytest.raises(ConfigError) as retry_error:
        manager.get_provider("moonshot")
    assert type(retry_error.value) is ConfigError


@pytest.mark.asyncio
async def test_facade_startup_retains_missing_sdk_as_the_typed_cause(tmp_path, monkeypatch):
    from llmcore import LLMCore

    monkeypatch.setattr("llmcore.providers.deepseek_provider.openai_available", False)
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path / "data"))
    with pytest.raises(InitializationError) as error:
        await LLMCore.create(
            config_overrides={
                "llmcore.default_provider": "deepseek",
                "storage.vector.type": "",
                "storage.session.type": "json",
                "storage.session.path": str(tmp_path / "sessions"),
                "embedding.enabled": False,
            },
            env_prefix=None,
            load_dotenv_file=False,
        )
    assert error.value.stage == "providers"
    cause = error.value.__cause__
    assert isinstance(cause, ProviderDependencyError)
    assert (cause.instance, cause.package, cause.extra) == ("deepseek", "openai", "openai")


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------


class TestOpenAICompatibleDefaults:
    """Verify the _OPENAI_COMPATIBLE_DEFAULTS table is consistent."""

    def test_all_compat_providers_in_provider_map(self):
        """Every entry in _OPENAI_COMPATIBLE_DEFAULTS must appear in PROVIDER_MAP."""
        for name in _OPENAI_COMPATIBLE_DEFAULTS:
            assert name in PROVIDER_MAP, f"{name} missing from PROVIDER_MAP"

    def test_all_compat_providers_have_required_keys(self):
        for name, defaults in _OPENAI_COMPATIBLE_DEFAULTS.items():
            assert "env_var" in defaults, f"{name} missing 'env_var'"
            assert "base_url" in defaults, f"{name} missing 'base_url'"
            assert defaults["env_var"].endswith("_API_KEY")
            assert defaults["base_url"].startswith("https://")


class TestApiKeyAutoDetection:
    """ProviderManager should resolve API keys from conventional env vars."""

    @patch.dict(os.environ, {"DEEPSEEK_API_KEY": "sk-deep-test-123"}, clear=False)
    def test_deepseek_api_key_from_env(self):
        """[providers.deepseek] picks up DEEPSEEK_API_KEY automatically.

        DeepSeek is now a native provider (DeepSeekProvider) that resolves
        its own API key internally, not via ``_OPENAI_COMPATIBLE_DEFAULTS``.
        The manager passes the config through; the provider reads the env
        var in its own ``__init__``.
        """
        mock_cls = _mock_provider_cls()
        with _patch_provider_map({"deepseek": mock_cls}):
            cfg = _make_config(
                {"deepseek": {"default_model": "deepseek-chat"}},
                default_provider="deepseek",
            )
            mgr = ProviderManager(cfg)

        assert "deepseek" in mgr.get_available_providers()
        # Native provider — manager does NOT inject api_key;
        # DeepSeekProvider resolves it from DEEPSEEK_API_KEY itself.
        config_passed = mock_cls.call_args[0][0]
        assert "api_key" not in config_passed

    @patch.dict(os.environ, {"MISTRAL_API_KEY": "sk-mistral-test"}, clear=False)
    def test_mistral_api_key_from_env(self):
        """[providers.mistral] picks up MISTRAL_API_KEY via api_key_env_var.

        Mistral is now a native provider (MistralProvider), not an
        OpenAI-compatible shim.  The manager resolves the key via the
        ``api_key_env_var`` config field rather than
        ``_OPENAI_COMPATIBLE_DEFAULTS``.
        """
        mock_cls = _mock_provider_cls()
        with _patch_provider_map({"mistral": mock_cls}):
            cfg = _make_config(
                {
                    "mistral": {
                        "default_model": "mistral-large-latest",
                        "api_key_env_var": "MISTRAL_API_KEY",
                    }
                },
                default_provider="mistral",
            )
            mgr = ProviderManager(cfg)

        assert "mistral" in mgr.get_available_providers()
        config_passed = mock_cls.call_args[0][0]
        assert config_passed["api_key"] == "sk-mistral-test"

    @patch.dict(os.environ, {"XAI_API_KEY": "sk-xai-test"}, clear=False)
    def test_xai_api_key_from_env(self):
        """[providers.xai] picks up XAI_API_KEY automatically."""
        mock_cls = _mock_provider_cls()
        with _patch_provider_map({"xai": mock_cls}):
            cfg = _make_config(
                {"xai": {"default_model": "grok-2"}},
                default_provider="xai",
            )
            mgr = ProviderManager(cfg)

        assert "xai" in mgr.get_available_providers()
        config_passed = mock_cls.call_args[0][0]
        assert config_passed["api_key"] == "sk-xai-test"


class TestBaseUrlAutoInjection:
    """ProviderManager should inject base_url for known compatible providers."""

    @patch.dict(os.environ, {"DEEPSEEK_API_KEY": "sk-deep-test"}, clear=False)
    def test_deepseek_base_url_injected(self):
        """DeepSeek is a native provider — base_url is NOT injected by the manager.

        DeepSeekProvider handles its own base_url defaulting internally,
        so the manager does not auto-inject it.
        """
        mock_cls = _mock_provider_cls()
        with _patch_provider_map({"deepseek": mock_cls}):
            cfg = _make_config(
                {"deepseek": {"default_model": "deepseek-chat"}},
                default_provider="deepseek",
            )
            ProviderManager(cfg)

        config_passed = mock_cls.call_args[0][0]
        # Native provider — manager does NOT inject base_url
        assert "base_url" not in config_passed

    @patch.dict(os.environ, {"DEEPSEEK_API_KEY": "sk-deep-test"}, clear=False)
    def test_explicit_base_url_not_overridden(self):
        """Explicit base_url in config is NOT overridden by defaults."""
        mock_cls = _mock_provider_cls()
        with _patch_provider_map({"deepseek": mock_cls}):
            cfg = _make_config(
                {
                    "deepseek": {
                        "default_model": "deepseek-chat",
                        "base_url": "https://custom.proxy.example/v1",
                    }
                },
                default_provider="deepseek",
            )
            ProviderManager(cfg)

        config_passed = mock_cls.call_args[0][0]
        assert config_passed["base_url"] == "https://custom.proxy.example/v1"


class TestBackwardCompatibility:
    """Existing config patterns must continue to work."""

    def test_explicit_api_key_in_config(self):
        """Explicit api_key in config is used as-is, no env lookup."""
        mock_cls = _mock_provider_cls()
        with _patch_provider_map({"deepseek": mock_cls}):
            cfg = _make_config(
                {"deepseek": {"api_key": "sk-explicit", "default_model": "deepseek-chat"}},
                default_provider="deepseek",
            )
            ProviderManager(cfg)

        config_passed = mock_cls.call_args[0][0]
        assert config_passed["api_key"] == "sk-explicit"

    @patch.dict(os.environ, {"MY_CUSTOM_KEY": "sk-custom"}, clear=False)
    def test_api_key_env_var_still_works(self):
        """api_key_env_var mechanism is still honoured."""
        mock_cls = _mock_provider_cls()
        with _patch_provider_map({"deepseek": mock_cls}):
            cfg = _make_config(
                {
                    "deepseek": {
                        "api_key_env_var": "MY_CUSTOM_KEY",
                        "default_model": "deepseek-chat",
                    }
                },
                default_provider="deepseek",
            )
            ProviderManager(cfg)

        config_passed = mock_cls.call_args[0][0]
        assert config_passed["api_key"] == "sk-custom"

    def test_ollama_unaffected(self):
        """Ollama (no API key needed) continues to work."""
        mock_cls = _mock_provider_cls()
        with _patch_provider_map({"ollama": mock_cls}):
            cfg = _make_config(
                {"ollama": {"api_url": "http://localhost:11434"}},
                default_provider="ollama",
            )
            mgr = ProviderManager(cfg)

        assert "ollama" in mgr.get_available_providers()
