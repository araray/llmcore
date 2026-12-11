"""A failed filesystem publication must leave the previous preset readable."""

import os
from pathlib import Path

import pytest

from llmcore.exceptions import StorageError
from llmcore.models import ContextItemType, ContextPreset, ContextPresetItem
from llmcore.storage.json_session import JsonSessionStorage


async def test_preset_replacement_keeps_previous_content_until_publication(tmp_path, monkeypatch):
    storage = JsonSessionStorage()
    await storage.initialize({"path": str(tmp_path)})
    original = ContextPreset(name="review", items=[
        ContextPresetItem(type=ContextItemType.PRESET_FILE_REFERENCE, source_identifier="old.md"),
    ])
    replacement = ContextPreset(name="review", items=[
        ContextPresetItem(type=ContextItemType.PRESET_FILE_REFERENCE, source_identifier="new.md"),
    ])
    await storage.save_context_preset(original)
    path = tmp_path / "context_presets" / "review.json"

    def fail_publication(source, target):
        assert Path(target) == path
        assert ContextPreset.model_validate_json(path.read_text()) == original
        assert ContextPreset.model_validate_json(Path(source).read_text()) == replacement
        raise OSError("fixture publication failed")

    with monkeypatch.context() as patch:
        patch.setattr(os, "replace", fail_publication)
        with pytest.raises(StorageError, match="Failed to write preset file"):
            await storage.save_context_preset(replacement)
    assert await storage.get_context_preset("review") == original
    assert list(path.parent.iterdir()) == [path]
    await storage.save_context_preset(replacement)
    assert await storage.get_context_preset("review") == replacement
