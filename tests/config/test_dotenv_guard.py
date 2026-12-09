"""The guard that keeps ``.env`` loading out of nested tables on old confy.

The stand-in below does what confy 0.4.2 does: a ``Config`` searches for a
``.env`` file when it is built, and it wraps each nested table in a new
``Config`` built with the defaults, so the nested ones search too. It is
written to a file and imported, because the guard tells confy's own code from
a caller's by the file a frame belongs to.
"""

from __future__ import annotations

import importlib.util
import sys
import types

import pytest

from llmcore.config.dotenv_guard import isolates_nested_tables, keep_dotenv_out_of_nested_tables

OLD_LOADER = """
SEARCHES = []


def find_dotenv(usecwd=False):
    return "/project/.env"


class Config(dict):
    def __init__(self, *args, load_dotenv_file=True, **kwargs):
        super().__init__(*args, **kwargs)
        if load_dotenv_file:
            self._search()
        for key, value in list(self.items()):
            if isinstance(value, dict) and not isinstance(value, Config):
                self[key] = Config(value)

    @staticmethod
    def _search():
        SEARCHES.append(find_dotenv(usecwd=True))

    def get(self, key, default=None):
        if key not in self:
            return Config()
        return super().get(key, default)
"""

NEW_LOADER = (
    OLD_LOADER.replace("self[key] = Config(value)", "self[key] = Config._from_mapping(value)")
    + """
    @classmethod
    def _from_mapping(cls, data):
        return cls(data, load_dotenv_file=False)
"""
)


def _load(tmp_path, source: str, name: str) -> types.ModuleType:
    path = tmp_path / f"{name}.py"
    path.write_text(source)
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def old_loader(tmp_path):
    return _load(tmp_path, OLD_LOADER, "old_confy_loader")


def test_the_stand_in_reproduces_the_problem(old_loader):
    old_loader.Config({"a": {"b": {"c": 1}}}, load_dotenv_file=False)

    assert old_loader.SEARCHES == ["/project/.env", "/project/.env"]


def test_nested_tables_find_no_file_once_the_guard_is_in_place(old_loader):
    assert keep_dotenv_out_of_nested_tables(old_loader) is True

    old_loader.Config({"a": {"b": {"c": 1}}}, load_dotenv_file=False)

    assert old_loader.SEARCHES == ["", ""]


def test_a_section_read_later_finds_no_file(old_loader):
    keep_dotenv_out_of_nested_tables(old_loader)
    config = old_loader.Config({"a": 1}, load_dotenv_file=False)

    config.get("missing")

    assert old_loader.SEARCHES == [""]


def test_a_configuration_built_by_a_caller_still_searches(old_loader):
    keep_dotenv_out_of_nested_tables(old_loader)

    old_loader.Config({"a": {"b": 1}})

    # The caller's own object finds the file; its nested table does not search again.
    assert old_loader.SEARCHES == ["/project/.env", ""]


def test_a_subclass_defined_elsewhere_still_searches(old_loader):
    keep_dotenv_out_of_nested_tables(old_loader)

    class HostConfig(old_loader.Config):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)

    HostConfig({"a": 1})

    assert old_loader.SEARCHES == ["/project/.env"]


def test_installing_twice_wraps_once(old_loader):
    keep_dotenv_out_of_nested_tables(old_loader)
    first = old_loader.find_dotenv

    assert keep_dotenv_out_of_nested_tables(old_loader) is True
    assert old_loader.find_dotenv is first


def test_a_release_that_isolates_nested_tables_is_left_alone(tmp_path):
    new_loader = _load(tmp_path, NEW_LOADER, "new_confy_loader")
    original = new_loader.find_dotenv

    assert isolates_nested_tables(new_loader) is True
    assert keep_dotenv_out_of_nested_tables(new_loader) is False
    assert new_loader.find_dotenv is original


def test_nothing_is_installed_when_python_dotenv_is_missing(old_loader):
    """confy sets the name to None then, and loads no file at all."""
    old_loader.find_dotenv = None

    assert keep_dotenv_out_of_nested_tables(old_loader) is False
    assert old_loader.find_dotenv is None


def test_the_installed_confy_is_handled_either_way():
    import confy.loader as loader

    assert keep_dotenv_out_of_nested_tables() is not isolates_nested_tables(loader)
    assert "confy.loader" in sys.modules
