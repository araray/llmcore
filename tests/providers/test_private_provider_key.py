"""The host credential resolver does not put returned keys into provider config exports."""

from confy.loader import Config

from llmcore.exceptions import ConfigError
from llmcore.providers.manager import PROVIDER_MAP, ProviderManager


class KeyedProvider:
    def __init__(self, settings, *, log_raw_payloads=False):
        self.key = settings.get("api_key")
        if not self.key:
            raise ConfigError("Missing key")
        if settings.get("fail"):
            raise RuntimeError(f"Unexpected provider error containing {self.key}")


def test_private_key_has_resolver_precedence_and_never_enters_config(monkeypatch):
    monkeypatch.setitem(PROVIDER_MAP, "keyed", KeyedProvider)
    monkeypatch.setenv("BACKUP_KEY", "env-test-value")
    config = Config(defaults={
        "llmcore": {"default_provider": "keyed"},
        "providers": {
            "keyed": {"base_url": "https://example.invalid"},
            "backup": {"type": "keyed", "api_key_env_var": "BACKUP_KEY"},
        },
    })
    before = config.as_dict()
    lookups = []

    def resolve(name, kind, settings):
        lookups.append((name, kind, dict(settings)))
        return "keyring-test-value"

    manager = ProviderManager(config, api_key_resolver=resolve)
    assert lookups == [("keyed", "keyed", {"base_url": "https://example.invalid"})]
    assert manager.get_provider("keyed").key == "keyring-test-value"
    assert manager.get_provider("backup").key == "env-test-value"
    assert config.as_dict() == before


def test_missing_provider_can_load_later_without_replacing_clients(monkeypatch, caplog):
    monkeypatch.setitem(PROVIDER_MAP, "keyed", KeyedProvider)
    config = Config(defaults={
        "llmcore": {"default_provider": "keyed"},
        "providers": {
            "keyed": {"api_key": "configured-test-value"},
            "added": {"type": "keyed"},
            "broken": {"type": "keyed", "fail": True},
        },
    })
    manager = ProviderManager(config)
    original = manager.get_provider("keyed")
    assert manager.get_available_providers() == ["keyed"]
    assert not manager.ensure_configured_provider("unknown")
    assert manager.ensure_configured_provider("added", api_key_resolver=lambda *_: "keyring-test-value")
    added = manager.get_provider("added")
    assert added.key == "keyring-test-value"
    assert manager.ensure_configured_provider("added", api_key_resolver=lambda *_: "old-test-value")
    assert manager.get_provider("added") is added
    assert manager.get_provider("keyed") is original
    assert not manager.ensure_configured_provider("broken", api_key_resolver=lambda *_: "keyring-test-value")
    assert "keyring-test-value" not in caplog.text
    assert "api_key" not in config.get("providers.added")


def test_compatible_cloud_provider_does_not_borrow_openai_environment_key(monkeypatch):
    for name in ("groq", "keyed"):
        monkeypatch.setitem(PROVIDER_MAP, name, KeyedProvider)
    monkeypatch.setenv("OPENAI_API_KEY", "openai-test-value")
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    config = Config(defaults={
        "llmcore": {"default_provider": "keyed"},
        "providers": {"keyed": {"api_key": "value"}, "groq": {}},
    })
    manager = ProviderManager(config)
    assert "groq" not in manager.get_available_providers()
    assert manager.ensure_configured_provider("groq", api_key_resolver=lambda *_: "groq-test-value")
    assert manager.get_provider("groq").key == "groq-test-value"
