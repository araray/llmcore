"""An ``LLMCORE_*`` variable that changes no setting is reported.

The loader maps a variable onto a key by its name. A name that maps onto
nothing was accepted in silence: ``LLMCORE_LOG_LEVEL=DEBUG`` stored ``DEBUG``
under a top-level ``log_level`` nothing reads and left ``llmcore.log_level``
alone. Thirty of the 108 variables the packaged config once named were of that
kind.
"""

from __future__ import annotations

import logging
import os
import pathlib
import re
import socket
from typing import Any

import pytest
from confy.loader import Config

from llmcore import LLMCore
from llmcore.config.environment import (
    DIRECT_VARIABLES,
    IgnoredVariable,
    find_ignored_variables,
    is_read_directly,
)

SOURCE = pathlib.Path(__file__).resolve().parents[2] / "src" / "llmcore"
SECRET = "sk-a-value-that-must-never-be-printed"

#: variable -> the key the loader stores it under
MISTAKEN = {
    "LLMCORE_LOG_LEVEL": "log_level",
    "LLMCORE_DEFAULT_PROVIDER": "default_provider",
    "LLMCORE_PROVIDERS__OPENAI__API_KEY": "providers_openai_api_key",
    "LLMCORE_PROVIDERS_BOX_A_TIMEOUT": "providers.box_a_timeout",
    "LLMCORE_MODEL_CARDS_USER_PATH": "model_cards_user_path",
}

#: variables that reach a real key
WORKING = (
    "LLMCORE_LLMCORE__LOG_LEVEL",
    "LLMCORE_ROUTING__MAX_ATTEMPTS",
    "LLMCORE_PROVIDERS_OPENAI_API_KEY",
    "LLMCORE_PROVIDERS_OPENAI_TIMEOUT",
    "LLMCORE_EMBEDDING_OPENAI_API_KEY",
    "LLMCORE_MODEL_CARDS__USER_CARDS_PATH",
)


@pytest.fixture
def clean(monkeypatch, tmp_path) -> pathlib.Path:
    """No ``LLMCORE_*`` variable, no ``.env`` above the working directory, no network."""
    for name in [n for n in os.environ if n.upper().startswith("LLMCORE_")]:
        monkeypatch.delenv(name)
    for name in ("OPENAI_API_KEY", "ANTHROPIC_API_KEY", "GOOGLE_API_KEY", "GEMINI_API_KEY"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.chdir(tmp_path)

    def refuse(_self: socket.socket, address: Any, *_args: Any) -> None:
        raise AssertionError(f"a test tried to open a connection to {address!r}")

    monkeypatch.setattr(socket.socket, "connect", refuse)
    return tmp_path


def _check(names: list[str] | None = None) -> list[IgnoredVariable]:
    defaults = LLMCore._load_package_defaults()
    loaded = Config(defaults=defaults, prefix="LLMCORE", load_dotenv_file=False).as_dict()
    bare = Config(defaults=defaults, prefix=None, load_dotenv_file=False).as_dict()
    present = [n for n in os.environ if n.upper().startswith("LLMCORE_")]
    return find_ignored_variables(loaded, bare, present if names is None else names)


def _value(path: str) -> Any:
    defaults = LLMCore._load_package_defaults()
    return Config(defaults=defaults, prefix="LLMCORE", load_dotenv_file=False).get(path)


class TestWhatIsReported:
    @pytest.mark.parametrize(("name", "read_as"), sorted(MISTAKEN.items()))
    def test_a_name_that_maps_onto_nothing(self, clean, monkeypatch, name, read_as):
        monkeypatch.setenv(name, "9")

        (ignored,) = _check()

        assert (ignored.name, ignored.read_as) == (name, read_as)

    @pytest.mark.parametrize("name", WORKING)
    def test_a_name_that_reaches_a_key_is_not(self, clean, monkeypatch, name):
        monkeypatch.setenv(name, "9")
        assert _check() == []

    def test_repeating_the_value_in_effect_is_not_a_mistake(self, clean, monkeypatch):
        monkeypatch.setenv("LLMCORE_LLMCORE__LOG_LEVEL", str(_value("llmcore.log_level")))
        assert _check() == []

    def test_all_at_once_sorted_by_name(self, clean, monkeypatch):
        twice = "LLMCORE_PROVIDERS__OPENAI__API_KEY"  # its working spelling is in WORKING
        for name in (*MISTAKEN, *WORKING):
            monkeypatch.setenv(name, "9")
        assert [item.name for item in _check()] == sorted(set(MISTAKEN) - {twice})

    def test_two_spellings_of_one_setting_are_not_reported(self, clean, monkeypatch):
        """The mistaken and the working spelling reduce to the same words. The
        setting was set, and blaming the spelling that works would be wrong."""
        monkeypatch.setenv("LLMCORE_PROVIDERS__OPENAI__API_KEY", "9")
        monkeypatch.setenv("LLMCORE_PROVIDERS_OPENAI_API_KEY", "9")

        assert _check() == []
        assert str(_value("providers.openai.api_key")) == "9"

    def test_nothing_set_nothing_found(self, clean):
        assert _check() == []


class TestTheSuggestionWorks:
    """A suggestion is only worth printing if setting it does the job."""

    @pytest.mark.parametrize(
        ("name", "suggestion", "setting"),
        [
            ("LLMCORE_LOG_LEVEL", "LLMCORE_LLMCORE__LOG_LEVEL", "llmcore.log_level"),
            (
                "LLMCORE_PROVIDERS__OPENAI__API_KEY",
                "LLMCORE_PROVIDERS_OPENAI_API_KEY",
                "providers.openai.api_key",
            ),
            (
                "LLMCORE_PROVIDER_RETRY_MAX_ATTEMPTS",
                "LLMCORE_LLMCORE__PROVIDER_RETRY_MAX_ATTEMPTS",
                "llmcore.provider_retry_max_attempts",
            ),
        ],
    )
    def test_it_sets_the_setting_it_names(self, clean, monkeypatch, name, suggestion, setting):
        monkeypatch.setenv(name, "7")
        (ignored,) = _check()
        assert (ignored.suggestion, ignored.setting) == (suggestion, setting)

        monkeypatch.delenv(name)
        monkeypatch.setenv(suggestion, "7")

        assert _check() == []
        assert str(_value(setting)) == "7"

    def test_no_guess_when_several_settings_match(self, clean, monkeypatch):
        """``default_provider`` ends several keys; naming one would be a guess."""
        monkeypatch.setenv("LLMCORE_DEFAULT_PROVIDER", "openai")
        (ignored,) = _check()
        assert ignored.suggestion is None

    def test_no_suggestion_that_repeats_the_mistake(self, clean, monkeypatch):
        monkeypatch.setenv("LLMCORE_PROVIDERS_BOX_A_TIMEOUT", "9")
        (ignored,) = _check()
        assert ignored.suggestion is None


class TestValuesStayOut:
    def test_the_description_has_names_and_paths_only(self, clean, monkeypatch):
        monkeypatch.setenv("LLMCORE_PROVIDERS__OPENAI__API_KEY", SECRET)
        (ignored,) = _check()

        assert SECRET not in ignored.describe()
        assert SECRET not in repr(ignored)
        assert "LLMCORE_PROVIDERS__OPENAI__API_KEY" in ignored.describe()


class TestVariablesTheCodeReadsItself:
    def test_they_are_never_reported(self, clean, monkeypatch):
        for name in ("LLMCORE_CONFIG", "LLMCORE_BRIDGE_FAKE", "LLMCORE_STORAGE_METRICS_ENABLED"):
            monkeypatch.setenv(name, "1")
            assert is_read_directly(name)
        assert _check() == []

    def test_the_list_covers_every_direct_read_in_the_source(self):
        """A new ``os.environ.get("LLMCORE_X")`` must be added to the list, or
        setting the variable would draw a warning that it does nothing."""
        pattern = re.compile(
            r"""(?:environ(?:\.get)?|getenv)\s*[\(\[]\s*["'](LLMCORE_[A-Z0-9_]+)["']"""
        )
        read = {
            name
            for path in SOURCE.rglob("*.py")
            for name in pattern.findall(path.read_text(encoding="utf-8"))
        }
        assert read, "the scan found nothing; the pattern is stale"
        assert {name for name in read if not is_read_directly(name)} == set()

    def test_the_storage_observability_names_are_listed(self):
        from llmcore.storage import observability

        text = pathlib.Path(observability.__file__).read_text(encoding="utf-8")
        block = text[text.index("env_map = {") : text.index("for env_suffix, config_key")]
        suffixes = re.findall(r'"([A-Z_]+)":', block)
        assert len(suffixes) >= 10
        assert {f"LLMCORE_STORAGE_{s}" for s in suffixes} <= DIRECT_VARIABLES


class TestTheFacade:
    def _overrides(self, root: pathlib.Path) -> dict[str, Any]:
        return {
            "llmcore": {"default_provider": "fixture"},
            "providers": {
                "fixture": {
                    "type": "openai", "backend": "httpx",
                    "base_url": "http://127.0.0.1:9/v1", "api_key": "placeholder",
                },
            },
            "storage": {
                "vector": {"type": ""},
                "session": {"type": "json", "path": str(root / "sessions")},
            }
        }

    async def test_create_warns_once_for_each_and_lists_them(self, clean, monkeypatch, caplog):
        monkeypatch.setenv("LLMCORE_LOG_LEVEL", "DEBUG")
        monkeypatch.setenv("LLMCORE_PROVIDERS__OPENAI__API_KEY", SECRET)
        monkeypatch.setenv("LLMCORE_ROUTING__MAX_ATTEMPTS", "5")

        with caplog.at_level(logging.WARNING, logger="llmcore.api"):
            llm = await LLMCore.create(
                config_overrides=self._overrides(clean), load_dotenv_file=False
            )
        try:
            assert llm.get_ignored_environment_variables() == [
                "LLMCORE_LOG_LEVEL",
                "LLMCORE_PROVIDERS__OPENAI__API_KEY",
            ]
            lines = [
                r.getMessage() for r in caplog.records if "changes no setting" in r.getMessage()
            ]
            assert len(lines) == 2
            assert "use LLMCORE_LLMCORE__LOG_LEVEL" in lines[0]
            assert "use LLMCORE_PROVIDERS_OPENAI_API_KEY" in lines[1]
            assert SECRET not in caplog.text
            # The mistaken name really did nothing, and the right one worked.
            assert llm.config.get("llmcore.log_level") != "DEBUG"
            assert int(llm.config.get("routing.max_attempts")) == 5
            assert "openai" not in llm.get_available_providers()
        finally:
            await llm.close()

    async def test_nothing_to_report(self, clean, caplog):
        with caplog.at_level(logging.WARNING, logger="llmcore.api"):
            llm = await LLMCore.create(
                config_overrides=self._overrides(clean), load_dotenv_file=False
            )
        try:
            assert llm.get_ignored_environment_variables() == []
            assert "changes no setting" not in caplog.text
        finally:
            await llm.close()

    async def test_a_variable_from_the_env_file_is_checked_too(self, clean, monkeypatch):
        monkeypatch.setenv("LLMCORE_LOG_LEVEL", "placeholder")  # so monkeypatch restores it
        monkeypatch.delenv("LLMCORE_LOG_LEVEL")
        (clean / ".env").write_text("LLMCORE_LOG_LEVEL=DEBUG\n")

        llm = await LLMCore.create(config_overrides=self._overrides(clean))
        try:
            assert llm.get_ignored_environment_variables() == ["LLMCORE_LOG_LEVEL"]
        finally:
            await llm.close()

    async def test_a_section_from_a_config_file_makes_the_name_real(self, clean, monkeypatch):
        """``providers.box_a`` does not exist until a file defines it."""
        config_file = clean / "llmcore.toml"
        config_file.write_text(
            '[providers.box_a]\ntype = "openai"\nbase_url = "http://127.0.0.1:9/v1"\n'
            'api_key = "none"\ndefault_model = "m"\ntimeout = 60\n'
        )
        monkeypatch.setenv("LLMCORE_PROVIDERS_BOX_A_TIMEOUT", "9")

        llm = await LLMCore.create(
            config_overrides=self._overrides(clean),
            config_file_path=str(config_file),
            load_dotenv_file=False,
        )
        try:
            assert llm.get_ignored_environment_variables() == []
            assert int(llm.config.get("providers.box_a.timeout")) == 9
        finally:
            await llm.close()

    async def test_no_prefix_no_check(self, clean, monkeypatch):
        monkeypatch.setenv("LLMCORE_LOG_LEVEL", "DEBUG")
        llm = await LLMCore.create(
            config_overrides=self._overrides(clean), env_prefix=None, load_dotenv_file=False
        )
        try:
            assert llm.get_ignored_environment_variables() == []
        finally:
            await llm.close()
