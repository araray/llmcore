import subprocess
import sys
from textwrap import dedent

from llmcore.providers import manager


def test_cold_card_namespaces_match_the_runtime_registry():
    script = dedent("""
        import sys

        from llmcore.providers import manager

        namespaces = {
            name: manager.provider_model_card_namespace(name)
            for name in manager.provider_type_names()
        }
        assert namespaces["moonshot"] == "kimi"
        assert namespaces["google"] == "google"
        assert manager.provider_model_card_namespace("missing-adapter") is None
        assert manager.provider_model_card_namespace(None) is None
        assert "PROVIDER_MAP" not in vars(manager)
        assert "openai" not in sys.modules
        assert "chromadb" not in sys.modules
        for module, _ in manager._BUILTIN_PROVIDER_TYPES.values():
            assert manager.__package__ + module not in sys.modules

        assert namespaces == {
            name: adapter.model_card_provider or name
            for name, adapter in manager.PROVIDER_MAP.items()
        }
        """)
    result = subprocess.run([sys.executable, "-B", "-c", script], capture_output=True, text=True, timeout=30)
    assert result.returncode == 0, result.stderr


def test_card_namespace_uses_current_explicit_registration(monkeypatch):
    class CustomProvider:
        model_card_provider = "custom-cards"

    adapters = {"moonshot": CustomProvider, "custom": CustomProvider, "plain": object}
    monkeypatch.setitem(vars(manager), "PROVIDER_MAP", adapters)
    assert manager.provider_model_card_namespace("moonshot") == "custom-cards"
    assert manager.provider_model_card_namespace("custom") == "custom-cards"
    assert manager.provider_model_card_namespace("plain") == "plain"
    assert manager.provider_model_card_namespace("deepseek") is None
    del adapters["moonshot"]
    assert manager.provider_model_card_namespace("moonshot") is None
