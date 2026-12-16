"""``LLMCore.create()`` and the ``.env`` file it loads.

By default the configuration loader looks for ``.env`` in the current directory
and then in every parent, and loads the first one into the process. That is
convenient and also surprising: a key in a file three directories up reaches a
provider nobody configured. ``load_dotenv_file=False`` turns the search off and
``get_dotenv_file_path()`` says which file was used.
"""

from __future__ import annotations

import os
import socket
from pathlib import Path
from typing import Any

import pytest

from llmcore import LLMCore
from llmcore.exceptions import ConfigError, InitializationError

MARKER = "LLMCORE_TEST_DOTENV_MARKER"
VENDOR = "XAI_API_KEY"
OTHER_VENDOR_VARIABLES = (
    "OPENAI_API_KEY",
    "ANTHROPIC_API_KEY",
    "GOOGLE_API_KEY",
    "GEMINI_API_KEY",
    "DEEPSEEK_API_KEY",
    "GROQ_API_KEY",
    "TOGETHER_API_KEY",
)


@pytest.fixture
def project(monkeypatch, tmp_path) -> Path:
    """A directory tree with a ``.env`` two levels above the working directory."""
    # Registering the names first makes monkeypatch remove whatever the loader
    # writes into os.environ when the test ends.
    for name in (MARKER, VENDOR):
        monkeypatch.setenv(name, "placeholder")
        monkeypatch.delenv(name)
    for name in OTHER_VENDOR_VARIABLES:
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("HOME", str(tmp_path))

    def refuse(_self: socket.socket, address: Any, *_args: Any) -> None:
        raise AssertionError(f"a test tried to open a connection to {address!r}")

    monkeypatch.setattr(socket.socket, "connect", refuse)

    (tmp_path / ".env").write_text(f"{MARKER}=from-the-file\n{VENDOR}=xai-key-from-the-file\n")
    workdir = tmp_path / "service" / "scripts"
    workdir.mkdir(parents=True)
    monkeypatch.chdir(workdir)
    return tmp_path


def _overrides(root: Path) -> dict[str, Any]:
    return {
        "llmcore": {"default_provider": "fixture", "provider_warm_up_enabled": False},
        "providers": {"fixture": {"type": "openai", "api_key": "fixture-key",
                                  "base_url": "http://127.0.0.1:1/v1", "default_model": "gpt-4.1-mini"}},
        "embedding": {"enabled": False},
        "storage": {
            "vector": {"type": ""},
            "session": {"type": "json", "path": str(root / "sessions")},
        }
    }


@pytest.mark.parametrize("missing", [True, False])
async def test_selected_profile_is_required_before_io(project, missing):
    from confy.loader import Config

    if not getattr(Config, "supports_required_file_paths", False):
        pytest.skip("The installed Confy cannot require a layered file")
    from confy.exceptions import RequiredConfigFileError

    lower = project / ".config" / "llmcore" / "config.toml"
    lower.parent.mkdir(parents=True)
    lower.write_text('[llmcore]\ndefault_provider="lower"\n')
    selected = project / "selected.toml"
    marker = "fixture-private-invalid-profile-setting"
    if not missing:
        selected.write_text(f'"{marker}"=1\n"{marker}"=2\n')
    options = {"config_file_path": str(selected), "load_dotenv_file": False}
    with pytest.raises(RequiredConfigFileError) as read_failure:
        LLMCore.load_config(**options)
    assert read_failure.value.missing is missing
    with pytest.raises(InitializationError) as startup_failure:
        await LLMCore.create(**options, config_overrides=_overrides(project))
    assert startup_failure.value.stage == "configuration"
    assert marker not in str(startup_failure.value) and not (project / "sessions").exists()
    selected.write_text('[llmcore]\ndefault_provider="selected"\n')
    assert LLMCore.load_config(**options).get("llmcore.default_provider") == "selected"


@pytest.mark.asyncio
async def test_a_file_in_a_parent_directory_is_loaded_by_default(project):
    async with await LLMCore.create(config_overrides=_overrides(project)) as llm:
        assert os.environ[MARKER] == "from-the-file"
        assert llm.get_dotenv_file_path() == str(project / ".env")
        # The key in the file configured a provider nobody set up by hand.
        assert "xai" in llm.get_available_providers()


@pytest.mark.asyncio
async def test_the_search_can_be_turned_off(project):
    async with await LLMCore.create(
        config_overrides=_overrides(project), load_dotenv_file=False
    ) as llm:
        assert MARKER not in os.environ
        assert VENDOR not in os.environ
        assert llm.get_dotenv_file_path() is None
        assert "xai" not in llm.get_available_providers()


@pytest.mark.asyncio
async def test_a_variable_that_is_already_set_wins(project, monkeypatch):
    monkeypatch.setenv(MARKER, "from-the-environment")
    async with await LLMCore.create(config_overrides=_overrides(project)):
        assert os.environ[MARKER] == "from-the-environment"


@pytest.mark.asyncio
async def test_no_file_means_no_path(project, monkeypatch, tmp_path_factory):
    monkeypatch.chdir(tmp_path_factory.mktemp("elsewhere"))
    async with await LLMCore.create(config_overrides=_overrides(project)) as llm:
        assert llm.get_dotenv_file_path() is None
        assert MARKER not in os.environ


@pytest.mark.asyncio
async def test_reloading_keeps_the_choice(project):
    async with await LLMCore.create(
        config_overrides=_overrides(project), load_dotenv_file=False
    ) as llm:
        await llm.reload_config()
        assert MARKER not in os.environ
        assert llm.get_dotenv_file_path() is None


async def test_reload_missing_selected_profile_keeps_the_active_provider(project):
    from confy.loader import Config

    if not getattr(Config, "supports_required_file_paths", False):
        pytest.skip("The installed Confy cannot require a layered file")
    selected = project / "selected.toml"
    selected.write_text('[llmcore]\nlog_level="INFO"\n')
    async with await LLMCore.create(
        config_file_path=str(selected), config_overrides=_overrides(project), load_dotenv_file=False,
    ) as llm:
        original = llm.config
        provider = llm.get_provider("fixture")
        selected.unlink()
        with pytest.raises(ConfigError, match="Failed to reload the selected configuration"):
            await llm.reload_config()
        assert llm.config is original and llm.get_provider("fixture") is provider
        assert llm.get_config_file_path() == str(selected)


@pytest.mark.parametrize("selection", ["relative", "environment", "dotenv"])
async def test_reload_keeps_a_relative_profile_bound_to_its_original_directory(project, monkeypatch, selection):
    original_dir = project / "original"
    changed_dir = project / "changed"
    original_dir.mkdir()
    changed_dir.mkdir()
    profile_name = "selected.toml"
    original_url = "http://127.0.0.1:8313/v1"
    other_url = "http://127.0.0.1:8314/v1"
    for directory, url in ((original_dir, original_url), (changed_dir, other_url)):
        (directory / profile_name).write_text(f'[providers.fixture]\nbase_url="{url}"\n')
    options = _overrides(project)
    del options["providers"]["fixture"]["base_url"]
    monkeypatch.chdir(original_dir)
    path = profile_name
    variable = "LLMCORE_TEST_SELECTED_PROFILE"
    if selection != "relative":
        monkeypatch.setenv(variable, profile_name)
        path = "${LLMCORE_TEST_SELECTED_PROFILE}"
        if selection == "dotenv":
            monkeypatch.delenv(variable)
            (original_dir / ".env").write_text(f"{variable}={profile_name}\n")
    async with await LLMCore.create(
        config_file_path=path, config_overrides=options, env_prefix="LLMCORE_TEST_PROFILE",
        load_dotenv_file=selection == "dotenv",
    ) as llm:
        assert llm.config.get("providers.fixture.base_url") == original_url
        monkeypatch.chdir(changed_dir)
        if selection != "relative":
            monkeypatch.setenv(variable, str(changed_dir / profile_name))
        await llm.reload_config()
        assert llm.config.get("providers.fixture.base_url") == original_url
        assert llm.get_config_file_path() == str(original_dir / profile_name)
        assert str(llm.get_provider("fixture")._client.base_url).rstrip("/") == original_url


@pytest.mark.asyncio
async def test_settings_in_the_environment_still_apply_without_the_file(project, monkeypatch):
    """Turning the file off must not turn off ``LLMCORE_*`` variables."""
    monkeypatch.setenv("LLMCORE_LLMCORE__PROVIDER_RETRY_MAX_ATTEMPTS", "7")
    async with await LLMCore.create(
        config_overrides=_overrides(project), load_dotenv_file=False
    ) as llm:
        assert int(llm.config.get("llmcore.provider_retry_max_attempts")) == 7


# confy before 0.4.3 built a new Config, which searches for a .env file, for
# every nested table: at construction, and later when a section is read or a
# value is set. The switch has to hold through all of them, which is why
# llmcore requires confy 0.4.3. These tests fail with an older confy.


@pytest.mark.asyncio
async def test_reading_a_section_later_does_not_load_the_file(project):
    async with await LLMCore.create(
        config_overrides=_overrides(project), load_dotenv_file=False
    ) as llm:
        llm.config.get("providers")
        llm.config.get("no.such.section")
        llm.config.as_dict()
        assert MARKER not in os.environ


@pytest.mark.asyncio
async def test_changing_a_setting_at_run_time_does_not_load_the_file(project):
    async with await LLMCore.create(
        config_overrides=_overrides(project), load_dotenv_file=False
    ) as llm:
        llm.set_runtime_config("llmcore.log_level", "DEBUG")
        assert llm.config.get("llmcore.log_level") == "DEBUG"
        assert MARKER not in os.environ


@pytest.mark.asyncio
async def test_a_configuration_of_the_host_still_loads_its_file(project):
    """Turning the file off for llmcore must not turn it off for the process."""
    from confy.loader import Config

    async with await LLMCore.create(config_overrides=_overrides(project), load_dotenv_file=False):
        assert MARKER not in os.environ
        Config(defaults={"app": {"name": "host"}})
        assert os.environ[MARKER] == "from-the-file"
