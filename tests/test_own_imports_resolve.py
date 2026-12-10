"""Every import of one of llmcore's own modules names a module that exists.

A relative import with one dot too few points at a package that is not there.
Under ``if TYPE_CHECKING:`` nothing fails at run time and the annotation
silently becomes ``Any``. Inside a function, the import fails only when that
branch runs. The type checker did not report either, because
``ignore_missing_imports`` was set for every module. Three such imports sat in
``agents/cognitive/phases/cycle.py``; one of them made
``CognitiveCycle.run_until_complete()`` raise ``ModuleNotFoundError`` when no
agents configuration was passed.

The check reads the source and imports nothing, so it also covers imports
that sit behind ``TYPE_CHECKING`` and inside functions.
"""

from __future__ import annotations

import ast
import asyncio
import pathlib
from unittest.mock import MagicMock

SRC = pathlib.Path(__file__).resolve().parents[1] / "src"
PACKAGE = "llmcore"
#: Generated protobuf stubs import a path that exists only for the generator.
SKIPPED_PARTS = {"_generated"}


def _exists(module: str) -> bool:
    base = SRC.joinpath(*module.split("."))
    return (
        base.with_suffix(".py").exists()
        or base.with_suffix(".pyi").exists()
        or (base / "__init__.py").exists()
    )


def _own_imports(path: pathlib.Path):
    """Yield ``(line, written, resolved)`` for each import of our own package."""
    relative = path.relative_to(SRC).with_suffix("")
    package = list(relative.parts[:-1])  # the package the module lives in
    for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
        if isinstance(node, ast.ImportFrom):
            written = "." * node.level + (node.module or "")
            if node.level:
                keep = len(package) - (node.level - 1)
                if keep < 1:
                    yield node.lineno, written, None
                    continue
                parts = package[:keep] + (node.module.split(".") if node.module else [])
                yield node.lineno, written, ".".join(parts)
            elif (node.module or "").split(".")[0] == PACKAGE:
                yield node.lineno, written, node.module
        elif isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name.split(".")[0] == PACKAGE:
                    yield node.lineno, alias.name, alias.name


def _unresolved(root: pathlib.Path = SRC / PACKAGE) -> list[str]:
    problems = []
    for path in sorted(root.rglob("*.py")):
        if SKIPPED_PARTS & set(path.parts):
            continue
        for line, written, resolved in _own_imports(path):
            if resolved is None or not _exists(resolved):
                target = resolved or "a package above the top level"
                problems.append(f"{path.relative_to(SRC)}:{line}: {written} -> {target}")
    return problems


def test_every_import_of_our_own_modules_resolves():
    problems = _unresolved()

    assert not problems, "imports of modules that do not exist:\n" + "\n".join(problems)


def test_the_check_reads_a_useful_number_of_imports():
    """Otherwise the test above would pass without checking anything."""
    seen = sum(
        1
        for path in (SRC / PACKAGE).rglob("*.py")
        if not SKIPPED_PARTS & set(path.parts)
        for _ in _own_imports(path)
    )

    assert seen > 1000, seen


def test_the_check_finds_a_wrong_relative_import(tmp_path, monkeypatch):
    """The three imports that were wrong, reproduced in a small tree."""
    package = tmp_path / PACKAGE
    module = package / "agents" / "cognitive" / "phases" / "cycle.py"
    module.parent.mkdir(parents=True)
    for folder in (package, package / "agents", package / "agents" / "cognitive", module.parent):
        (folder / "__init__.py").write_text("")
    (package / "config").mkdir()
    (package / "config" / "__init__.py").write_text("")
    (package / "config" / "agents_config.py").write_text("")
    module.write_text(
        "from typing import TYPE_CHECKING\n"
        "if TYPE_CHECKING:\n"
        "    from ..sandbox import SandboxProvider\n"
        "def run():\n"
        "    from ...config.agents_config import AgentsConfig\n"
        "    from ....config.agents_config import AgentsConfig as Right\n"
    )
    monkeypatch.setattr(f"{__name__}.SRC", tmp_path)

    problems = _unresolved(package)

    assert len(problems) == 2, problems
    assert "..sandbox -> llmcore.agents.cognitive.sandbox" in problems[0]
    assert "...config.agents_config -> llmcore.agents.config.agents_config" in problems[1]


def test_the_cycle_runs_when_no_agents_configuration_is_passed():
    """It builds the default configuration; that import pointed at no module."""
    from llmcore.agents.cognitive.models import EnhancedAgentState
    from llmcore.agents.cognitive.phases.cycle import CognitiveCycle

    cycle = CognitiveCycle(
        MagicMock(), MagicMock(), MagicMock(), MagicMock(), prompt_registry=MagicMock()
    )

    result = asyncio.run(
        cycle.run_until_complete(EnhancedAgentState(goal="x"), "session", max_iterations=1)
    )

    assert isinstance(result, str)
