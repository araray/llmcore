"""``import llmcore`` works with the core dependencies alone.

CI installs every extra, so a module that the package imports unconditionally
but declares only in an extra goes unnoticed there. ``httpx`` was one: three
provider modules that the provider manager always loads (OpenRouter, Poe,
vLLM) import it unconditionally, and after the vendor SDKs moved to ``httpx2``
nothing in a plain install brought it in. ``pip install "namandu-llmcore[openai]"``
produced a package whose import failed.

The test starts a fresh interpreter in which every module that belongs only to
an extra cannot be imported, and imports the package and its main client there.
"""

from __future__ import annotations

import importlib.metadata as metadata
import pathlib
import re
import subprocess
import sys
import textwrap
import tomllib

import pytest

packaging_requirements = pytest.importorskip("packaging.requirements")
Requirement = packaging_requirements.Requirement

ROOT = pathlib.Path(__file__).resolve().parents[1]
PROJECT = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))["project"]


def _name(distribution: str) -> str:
    return re.sub(r"[-_.]+", "-", distribution).lower()


def _core_closure() -> set[str]:
    """Every installed distribution a plain ``pip install namandu-llmcore`` brings in."""
    seen: set[str] = set()
    queue = [Requirement(spec) for spec in PROJECT["dependencies"]]
    while queue:
        requirement = queue.pop()
        name = _name(requirement.name)
        if name in seen:
            continue
        seen.add(name)
        try:
            declared = metadata.requires(requirement.name) or []
        except metadata.PackageNotFoundError:
            continue
        wanted = requirement.extras or {""}
        for spec in declared:
            child = Requirement(spec)
            if child.marker is None or any(child.marker.evaluate({"extra": e}) for e in wanted):
                queue.append(child)
    return seen


def _optional_modules() -> set[str]:
    """Top-level modules that come only from distributions named in an extra."""
    core = _core_closure()
    optional = {
        _name(Requirement(spec).name)
        for specs in PROJECT["optional-dependencies"].values()
        for spec in specs
    } - core
    optional.discard(_name(PROJECT["name"]))  # extras such as "all" name the package itself
    blocked: set[str] = set()
    for module, distributions in metadata.packages_distributions().items():
        providers = {_name(d) for d in distributions}
        if providers and providers <= optional:
            blocked.add(module)
    return blocked


def _import_without(blocked: set[str]) -> subprocess.CompletedProcess[str]:
    script = textwrap.dedent(
        f"""
        import importlib.abc, sys

        BLOCKED = {sorted(blocked)!r}

        class Refuse(importlib.abc.MetaPathFinder):
            def find_spec(self, name, path=None, target=None):
                if name.partition(".")[0] in BLOCKED:
                    raise ModuleNotFoundError(f"No module named {{name!r}}", name=name)
                return None

        sys.meta_path.insert(0, Refuse())

        # A probe for an absent module answers None; it does not raise.
        import importlib.util
        _find_spec = importlib.util.find_spec

        def find_spec(name, package=None):
            if name.partition(".")[0] in BLOCKED:
                return None
            return _find_spec(name, package)

        importlib.util.find_spec = find_spec
        import llmcore
        from llmcore import LLMCore
        assert LLMCore is llmcore.LLMCore
        print("IMPORTED", llmcore.__version__)
        """
    )
    return subprocess.run(
        [sys.executable, "-c", script],
        capture_output=True,
        text=True,
        timeout=180,
        cwd=str(ROOT),
        env={"PYTHONPATH": str(ROOT / "src"), "PATH": "/usr/bin:/bin", "HOME": str(ROOT)},
        check=False,
    )


def test_the_blocked_set_is_not_empty():
    """Otherwise the test below would pass without testing anything."""
    blocked = _optional_modules()
    assert {"openai", "anthropic"} & blocked, sorted(blocked)[:20]
    assert "pydantic" not in blocked and "aiohttp" not in blocked


def test_the_package_imports_with_core_dependencies_only():
    result = _import_without(_optional_modules())

    assert "IMPORTED" in result.stdout, (
        "import llmcore needs a module that only an extra installs. Declare it in "
        "[project] dependencies or import it where it is used:\n" + result.stderr[-1500:]
    )


def test_the_check_catches_a_missing_module():
    """The client cannot import with its core ``pydantic`` dependency blocked."""
    result = _import_without({"pydantic"})

    assert "IMPORTED" not in result.stdout
    assert "pydantic" in result.stderr


def test_provider_discovery_only_imports_the_selected_adapter():
    script = textwrap.dedent(
        """
        import sys

        from llmcore import LLMCore
        from llmcore.providers import manager

        unrelated = ("anthropic", "llmcore.providers.anthropic_provider")
        assert all(name not in sys.modules for name in unrelated)
        names = manager.provider_type_names()
        assert {"openai", "deepseek", "anthropic", "moonshot"} <= set(names)
        assert manager.get_provider_type("unknown") is None
        assert "llmcore.providers.deepseek_provider" not in sys.modules
        assert manager.get_provider_type("deepseek").__name__ == "DeepSeekProvider"
        assert manager.get_provider_type("moonshot") is manager.get_provider_type("kimi")
        assert all(name not in sys.modules for name in unrelated)

        registry = manager.PROVIDER_MAP
        assert type(registry) is dict
        assert registry is manager.PROVIDER_MAP
        assert tuple(registry) == names
        assert registry["anthropic"] is manager.AnthropicProvider
        marker = type("CustomProvider", (), {})
        registry["custom"] = marker
        del registry["deepseek"]
        assert "custom" in manager.provider_type_names()
        assert manager.get_provider_type("custom") is marker
        assert "deepseek" not in manager.provider_type_names()
        assert manager.get_provider_type("deepseek") is None
        """
    )
    result = subprocess.run(
        [sys.executable, "-B", "-c", script],
        cwd=ROOT,
        env={"PYTHONPATH": str(ROOT / "src"), "PATH": "/usr/bin:/bin", "HOME": str(ROOT)},
        capture_output=True,
        text=True,
        timeout=180,
        check=False,
    )
    assert result.returncode == 0, result.stderr


def test_lite_prompt_registry_keeps_darwin_exports_deferred():
    import llmcore

    script = textwrap.dedent(
        """
        import sys

        sys.path.insert(0, sys.argv[1])
        import llmcore
        from llmcore import LLMCoreError
        from llmcore.exceptions import LLMCoreError as Error
        assert LLMCoreError is Error
        assert "LLMCore" in dir(llmcore)
        assert "llmcore.api" not in sys.modules
        assert "llmcore.providers.manager" not in sys.modules
        assert "llmcore.storage" not in sys.modules
        from grimoire import Grimoire
        from llmcore.config.grimoire_config import GrimoireConfig
        from llmcore.grimoire_runtime import build_prompt_registry, bundled_pack_path

        registry = build_prompt_registry(Grimoire(bundled_pack_path()), GrimoireConfig())
        assert registry.get_template("thinking_prompt").grimoire_id == "llmcore/cognitive/think"
        assert registry.render_messages(
            "planning_prompt", {"goal": "G", "context": "C", "constraints": "K", "existing_plan_section": ""}
        )
        assert "EnhancedAgentManager" in dir(llmcore)
        assert "EnhancedAgentManager" in dir(llmcore.agents)
        from llmcore import PromptRegistry
        from llmcore.agents.prompts.registry import PromptRegistry as Registry
        assert PromptRegistry is Registry
        assert "llmcore.agents.manager" not in sys.modules
        assert "llmcore.agents.cognitive" not in sys.modules

        from llmcore import EnhancedAgentManager, HITLManager
        from llmcore.agents.manager import EnhancedAgentManager as Manager
        from llmcore.agents.hitl import HITLManager as HITL
        from llmcore.tokens import get_counter
        assert EnhancedAgentManager is llmcore.agents.EnhancedAgentManager is Manager
        assert HITLManager is HITL
        assert llmcore.get_token_counter is get_counter
        assert not hasattr(llmcore.agents, "__missing_lazy_export__")
        assert not hasattr(llmcore, "__missing_lazy_export__")

        for package in (llmcore, llmcore.agents):
            exported = {}
            exec(f"from {package.__name__} import *", exported)
            assert all(exported[name] is getattr(package, name) for name in package.__all__)
        """
    )
    origin = pathlib.Path(llmcore.__file__).resolve().parents[1]
    result = subprocess.run(
        [sys.executable, "-I", "-c", script, str(origin)], capture_output=True, text=True, timeout=180,
    )
    assert result.returncode == 0, result.stderr
