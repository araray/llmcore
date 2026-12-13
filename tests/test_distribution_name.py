"""The names this project is installed and required by.

llmcore, confy and grimoire are published on PyPI as ``namandu-llmcore``,
``namandu-confy`` and ``namandu-grimoire``. The PyPI projects called
``llmcore``, ``confy`` and ``grimoire`` belong to other people. A requirement
written with one of those bare names asks PyPI for a package this project does
not control, so these tests fail if one comes back.
"""

from __future__ import annotations

import re
import tomllib
from importlib.metadata import PackageNotFoundError, requires, version
from pathlib import Path

import pytest

import llmcore

DISTRIBUTION = "namandu-llmcore"
FOREIGN_NAMES = {"llmcore", "confy", "grimoire"}

PROJECT = tomllib.loads((Path(__file__).parents[1] / "pyproject.toml").read_text())["project"]


def _requirement_name(requirement: str) -> str:
    return re.split(r"[\[<>=!~;@ ]", requirement.strip(), maxsplit=1)[0].lower().replace("_", "-")


def _declared_requirements() -> list[str]:
    declared = list(PROJECT["dependencies"])
    for extra in PROJECT["optional-dependencies"].values():
        declared.extend(extra)
    return declared


def test_the_distribution_is_named_namandu_llmcore() -> None:
    assert PROJECT["name"] == DISTRIBUTION


def test_no_requirement_uses_a_name_that_belongs_to_another_pypi_project() -> None:
    foreign = sorted(r for r in _declared_requirements() if _requirement_name(r) in FOREIGN_NAMES)
    assert foreign == []


def test_confy_and_grimoire_are_required_by_their_published_names() -> None:
    core = {_requirement_name(r) for r in PROJECT["dependencies"]}
    assert {"namandu-confy", "namandu-grimoire"} <= core


def test_extras_that_include_other_extras_name_this_distribution() -> None:
    nested = [r for r in _declared_requirements() if "[" in r and _requirement_name(r).endswith("llmcore")]
    assert nested, "expected the aggregate extras (all, dev) to reference this project"
    assert {_requirement_name(r) for r in nested} == {DISTRIBUTION}


def test_version_is_read_from_the_published_distribution() -> None:
    try:
        installed = version(DISTRIBUTION)
    except PackageNotFoundError:  # pragma: no cover - source-tree runs only
        pytest.skip(f"{DISTRIBUTION} is not installed; metadata unavailable")
    assert llmcore.__version__ == installed == PROJECT["version"]


def test_the_installed_metadata_requires_the_published_names() -> None:
    try:
        installed = requires(DISTRIBUTION) or []
    except PackageNotFoundError:  # pragma: no cover - source-tree runs only
        pytest.skip(f"{DISTRIBUTION} is not installed; metadata unavailable")
    names = {_requirement_name(r) for r in installed}
    assert {"namandu-confy", "namandu-grimoire"} <= names
    assert not (names & FOREIGN_NAMES)
