"""``[agents.routing]`` and ``agents.routing.ModelRouter`` choose no model.

Two things in the tree are called "routing". ``llmcore.routing`` (the
``[routing]`` section) is the one that is applied. The agents' ``ModelRouter``
is a helper nothing calls, and ``[agents.routing]`` is a table nothing reads.
The docs and the config comments say so. These tests fail the day one of the
two statements stops being true, so that the text is corrected with the code.
"""

from __future__ import annotations

import ast
import pathlib
import tomllib

from llmcore.config.agents_config import AgentsConfig, RoutingTiersConfig

ROOT = pathlib.Path(__file__).resolve().parents[2]
SRC = ROOT / "src" / "llmcore"
ROUTER_PACKAGE = SRC / "agents" / "routing"
#: Modules that only re-export the name.
REEXPORTS = {SRC / "agents" / "__init__.py"}


def _modules():
    for path in sorted(SRC.rglob("*.py")):
        if ROUTER_PACKAGE in path.parents or path in REEXPORTS:
            continue
        yield path, ast.parse(path.read_text(encoding="utf-8"))


def test_no_module_uses_the_agents_model_router():
    users = []
    for path, tree in _modules():
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom):
                names = {alias.name for alias in node.names}
                if "ModelRouter" in names or (node.module or "").endswith("model_router"):
                    users.append(f"{path.relative_to(ROOT)}:{node.lineno}")
            elif isinstance(node, ast.Name) and node.id == "ModelRouter":
                users.append(f"{path.relative_to(ROOT)}:{node.lineno}")

    assert not users, (
        "ModelRouter is now used. Remove the 'no agent loop calls it' statements from "
        "agents/routing/, default_config.toml and docs/CONFIG_REFERENCE.md: " + ", ".join(users)
    )


def test_no_module_reads_the_agents_routing_table():
    readers = []
    for path, tree in _modules():
        if path == SRC / "config" / "agents_config.py":
            continue  # the model that lets the table load
        for node in ast.walk(tree):
            if isinstance(node, ast.Constant) and isinstance(node.value, str):
                if node.value.startswith("agents.routing"):
                    readers.append(f"{path.relative_to(ROOT)}:{node.lineno}")
            elif isinstance(node, ast.Attribute) and node.attr in (
                "fallback_enabled",
                "tiers",
            ):
                value = node.value
                if isinstance(value, ast.Attribute) and value.attr == "routing":
                    readers.append(f"{path.relative_to(ROOT)}:{node.lineno}")

    assert not readers, (
        "[agents.routing] is now read. Remove the 'Not applied' text from "
        "default_config.toml, agents_config.py, docs/CONFIG_REFERENCE.md and the "
        "schema: " + ", ".join(readers)
    )


def test_the_unused_tier_lists_name_no_model():
    """A list of model names that nothing uses only goes stale; ship none."""
    packaged = tomllib.loads((SRC / "config" / "default_config.toml").read_text(encoding="utf-8"))[
        "agents"
    ]["routing"]["tiers"]

    assert packaged == {"fast": [], "balanced": [], "capable": []}
    assert RoutingTiersConfig().model_dump() == packaged
    assert AgentsConfig().routing.tiers.model_dump() == packaged


def test_a_file_that_still_sets_the_table_loads():
    config = AgentsConfig.model_validate(
        {
            "routing": {
                "enabled": False,
                "strategy": "quality_optimized",
                "tiers": {"fast": ["some-model"]},
            }
        }
    )

    assert config.routing.tiers.fast == ["some-model"]
    assert config.routing.enabled is False


def test_the_reference_says_the_table_is_not_applied():
    reference = (ROOT / "docs" / "CONFIG_REFERENCE.md").read_text(encoding="utf-8")
    start = reference.index("## 🔀 Agents: Model Routing")
    section = reference[start : reference.index("\n## ", start + 10)]

    assert "not applied" in section.lower()
    assert "[`[routing]`](#" in section
    for key in ("enabled", "strategy", "fallback_enabled", "tiers.fast"):
        row = next(line for line in section.splitlines() if f"`agents.routing.{key}`" in line)
        assert "Not applied" in row, row
