"""Compare provider-scoped reads with the full catalog's lookup rules."""

import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest

from llmcore.model_cards import ModelCard, ModelCardRegistry
from llmcore.model_cards import registry as registry_module


def card(provider, model_id, *, window=2048, aliases=(), source="builtin"):
    return {
        "provider": provider,
        "model_id": model_id,
        "model_type": "chat",
        "context": {"max_input_tokens": window},
        "aliases": list(aliases),
        "source": source,
    }


def write(root, name, payload):
    path = root / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload), encoding="utf-8")
    return path


@pytest.fixture
def catalog(tmp_path, monkeypatch):
    builtins, user = tmp_path / "defaults", tmp_path / "user"
    write(builtins, "deepseek/first.json", card("deepseek", "first", aliases=("shared",)))
    write(builtins, "deepseek/second.json", card("deepseek", "second", aliases=("shared",)))
    write(builtins, "deepseek/z-first-generated.json", card("deepseek", "first", window=1024, source="generated"))
    write(builtins, "poe/third.json", card("poe", "third", aliases=("shared",)))
    legacy = write(builtins, "poe/cross-folder.json", card("deepseek", "legacy-direct", window=8192))
    write(builtins, "manifest.json", {"layout": 1, "additional_files": {"deepseek": ["poe/cross-folder.json"]}})
    overlay = write(user, "custom/arbitrary.json", [card("deepseek", "first", window=4096), card("local", "my-model")])
    monkeypatch.setattr(registry_module, "_BUILTIN_PATH", builtins)
    instance = ModelCardRegistry.for_user_path(user)
    reads = []
    read = instance._read_card_file

    def read_new(path, source):
        if (source, path) not in instance._parsed_files:
            reads.append(path)
        return read(path, source)

    monkeypatch.setattr(instance, "_read_card_file", read_new)
    return instance, builtins, overlay, legacy, reads


def test_exact_route_and_named_card_listing_only_load_their_provider(catalog):
    registry, builtins, overlay, legacy, reads = catalog
    assert reads == []
    assert registry.get("custom-deepseek", "first") is None
    assert reads == [overlay]
    first = registry.get("DeepSeek", "first")
    assert first.source == "user" and first.get_context_length() == 4096
    assert registry.get("deepseek", "legacy-direct").get_context_length() == 8192
    assert registry.get("deepseek", "FIRST") is first
    assert registry.get("deepseek", "FIRST", case_sensitive=True) is None
    assert registry.get("deepseek", "unsupported") is None
    assert registry.get("local", "my-model").source == "user"
    assert [row.model_id for row in registry.list_cards(provider="deepseek")] == ["first", "second", "legacy-direct"]
    assert reads == [overlay, *sorted((builtins / "deepseek").glob("*.json")), legacy]


def test_switch_to_global_alias_order_reuses_already_loaded_files(catalog):
    registry, builtins, _, _, reads = catalog
    assert registry.get("poe", "third").model_id == "third"  # Discover providers in reverse order.
    first = registry.get("deepseek", "first")
    assert registry.get("deepseek", "shared", case_sensitive=True) is None
    assert registry.get("deepseek", "shared") is first
    assert registry.get_by_alias("SHARED").model_id == "third"
    assert registry.get_providers() == ["deepseek", "poe", "local"]
    assert len([path for path in reads if path.is_relative_to(builtins)]) == 5
    assert len(reads) == len(set(reads))  # No read of a provider's JSON twice during promotion.


def test_saved_and_reloaded_cards_keep_the_client_user_path(catalog):
    registry, builtins, overlay, _, _ = catalog
    assert registry.get("deepseek", "first").get_context_length() == 4096
    added = ModelCard.model_validate(card("deepseek", "new-card", window=8192))
    assert registry.save_card(added).is_relative_to(overlay.parents[1])
    assert registry.get("deepseek", "new-card").source == "user"
    write(overlay.parents[1], overlay.relative_to(overlay.parents[1]), card("deepseek", "first", window=16384))
    registry.load(force_reload=True)
    assert registry.get("deepseek", "first").get_context_length() == 16384
    assert registry.get("deepseek", "new-card").get_context_length() == 8192
    assert registry.get("local", "my-model") is None
    assert registry.stats()["builtin_path"] == str(builtins)
    assert registry.stats()["user_path"] == str(overlay.parents[1])


def test_missing_layout_retains_legacy_arbitrary_card_placement(catalog):
    registry, builtins, _, _, reads = catalog
    (builtins / "manifest.json").unlink()
    assert registry.get("deepseek", "legacy-direct").provider == "deepseek"
    assert builtins / "poe/third.json" in reads


def test_competing_first_lookups_use_the_same_loaded_cards(catalog):
    registry, _, _, _, reads = catalog
    with ThreadPoolExecutor(max_workers=8) as executor:
        found = list(executor.map(lambda _: registry.get("deepseek", "first"), range(16)))
    assert found[0].source == "user" and all(value is found[0] for value in found)
    assert len(reads) == len(set(reads)) == 5


def test_packaged_layout_covers_every_card_outside_its_provider_folder():
    root = Path(registry_module.__file__).parent / "default_cards"
    layout = ModelCardRegistry._read_packaged_layout(root)
    assert layout is not None
    expected = set()
    for path in ModelCardRegistry._card_paths(root):
        outer = path.relative_to(root).parts[0]
        data = json.loads(path.read_text(encoding="utf-8"))
        for item in data if isinstance(data, list) else [data]:
            if item["provider"] != outer:
                expected.add((item["provider"], path))
    assert {(provider, path) for provider, files in layout.items() for path in files} == expected
