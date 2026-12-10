# tests/docs/test_docs_consistency.py
"""The hand-written documentation must not describe a library that is not there.

Each check here corresponds to a defect that was found in the docs by reading
them against the code:

* a relative link whose target had been moved;
* a method on ``llm`` that had never existed, recommended in the README;
* a keyword argument a documented call does not accept;
* environment variables, named in the packaged config and the README, that set
  nothing because the name did not map onto a real key;
* a guide nobody could find because no index mentioned it.

None of them needs a network, a key or a running service.
"""

from __future__ import annotations

import ast
import importlib
import inspect
import pathlib
import re
import textwrap

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[2]
DOCS = ROOT / "docs"
INDEX = DOCS / "README.md"

#: Files that are read as documentation.
PAGES = sorted(
    p
    for p in (ROOT / "README.md", ROOT / "AGENTS.md", ROOT / "llms.txt", *DOCS.rglob("*.md"))
    if p.is_file()
)

FENCE = re.compile(r"^(\s*)```(\w*)\s*$")
LINK = re.compile(r"\[[^\]]*\]\(([^)\s]+)\)")


def rel(path: pathlib.Path) -> str:
    return path.relative_to(ROOT).as_posix()


def fences(path: pathlib.Path, *languages: str) -> list[tuple[int, str]]:
    """``(first line number, source)`` for each fenced block in the given languages."""
    lines = path.read_text(encoding="utf-8").split("\n")
    out: list[tuple[int, str]] = []
    i = 0
    while i < len(lines):
        opened = FENCE.match(lines[i])
        if opened:
            j = i + 1
            while j < len(lines) and lines[j].strip() != "```":
                j += 1
            if opened.group(2) in languages:
                out.append((i + 2, textwrap.dedent("\n".join(lines[i + 1 : j]))))
            i = j + 1
        else:
            i += 1
    return out


def prose(path: pathlib.Path) -> list[tuple[int, str]]:
    """``(line number, text)`` for every line outside a fenced block."""
    out: list[tuple[int, str]] = []
    inside = False
    for number, line in enumerate(path.read_text(encoding="utf-8").split("\n"), 1):
        if line.strip().startswith("```"):
            inside = not inside
        elif not inside:
            out.append((number, line))
    return out


# --------------------------------------------------------------------------
# Links and the index
# --------------------------------------------------------------------------


def test_relative_links_resolve() -> None:
    """A link to another page must find the file, and the heading if it names one."""
    broken: list[str] = []
    for page in PAGES:
        for number, line in prose(page):
            for match in LINK.finditer(line):
                target, _, fragment = match.group(1).partition("#")
                if not target or re.match(r"^[a-z][a-z0-9+.-]*:", target):
                    continue
                path = (page.parent / target).resolve()
                if not path.exists():
                    broken.append(f"{rel(page)}:{number} -> {match.group(1)}")
                elif fragment and path.suffix == ".md" and fragment not in _anchors(path):
                    broken.append(f"{rel(page)}:{number} -> {match.group(1)} (no such heading)")
    assert not broken, "broken relative links:\n  " + "\n  ".join(broken)


def _slug(heading: str) -> str:
    """GitHub's anchor for a heading."""
    text = re.sub(r"`", "", heading.strip().lower())
    text = re.sub(r"[^\w\- ]", "", text)
    return text.replace(" ", "-")


def _anchors(page: pathlib.Path) -> set[str]:
    """Every anchor GitHub gives the page: a repeated heading gets ``-1``, ``-2``, ..."""
    anchors: set[str] = set()
    seen: dict[str, int] = {}
    for _, line in prose(page):
        if not line.startswith("#"):
            continue
        slug = _slug(line.lstrip("#"))
        count = seen.get(slug, 0)
        seen[slug] = count + 1
        anchors.add(slug if count == 0 else f"{slug}-{count}")
    anchors |= set(re.findall(r'<a (?:id|name)="([^"]+)"', page.read_text(encoding="utf-8")))
    return anchors


def test_same_page_anchors_resolve() -> None:
    broken: list[str] = []
    for page in PAGES:
        lines = prose(page)
        anchors = _anchors(page)
        for number, line in lines:
            for match in LINK.finditer(line):
                target = match.group(1)
                if target.startswith("#") and target[1:] not in anchors:
                    broken.append(f"{rel(page)}:{number} -> {target}")
    assert not broken, "anchors with no matching heading:\n  " + "\n  ".join(broken)


def test_every_doc_is_reachable_from_the_index() -> None:
    """A guide that no index links to is a guide nobody reads."""
    assert INDEX.is_file(), "docs/README.md (the documentation index) is missing"
    linked = {
        (INDEX.parent / m.group(1).split("#")[0]).resolve()
        for _, line in prose(INDEX)
        for m in LINK.finditer(line)
        if not re.match(r"^[a-z][a-z0-9+.-]*:", m.group(1))
    }
    orphans = sorted(rel(p) for p in DOCS.rglob("*.md") if p != INDEX and p.resolve() not in linked)
    assert not orphans, f"not linked from docs/README.md: {orphans}"


def test_llms_txt_lists_every_doc() -> None:
    """The agent-facing index must not lag the human one."""
    llms = ROOT / "llms.txt"
    assert llms.is_file(), "llms.txt is missing"
    text = llms.read_text(encoding="utf-8")
    missing = sorted(rel(p) for p in DOCS.rglob("*.md") if f"({rel(p)})" not in text)
    assert not missing, f"not listed in llms.txt: {missing}"


# --------------------------------------------------------------------------
# Code in the docs against the real surface
# --------------------------------------------------------------------------


def _surface() -> dict[tuple[str, ...], type]:
    from llmcore import LLMCore
    from llmcore.api import RoutingFacade
    from llmcore.media.jobs import MediaJobManager
    from llmcore.media.manager import MediaManager
    from llmcore.media.routers import AudioRouter, ImageRouter, VideoRouter
    from llmcore.runtimes.manager import RuntimeManager

    return {
        (): LLMCore,
        ("media",): MediaManager,
        ("media", "images"): ImageRouter,
        ("media", "audio"): AudioRouter,
        ("media", "video"): VideoRouter,
        ("media", "jobs"): MediaJobManager,
        ("routing",): RoutingFacade,
        ("runtimes",): RuntimeManager,
    }


def _chain(node: ast.AST) -> tuple[str | None, tuple[str, ...]]:
    parts: list[str] = []
    while isinstance(node, ast.Attribute):
        parts.append(node.attr)
        node = node.value
    if isinstance(node, ast.Name):
        return node.id, tuple(reversed(parts))
    return None, ()


def _parse(source: str) -> ast.Module | None:
    try:
        return compile(  # type: ignore[return-value]
            source, "<doc>", "exec", flags=ast.PyCF_ONLY_AST | ast.PyCF_ALLOW_TOP_LEVEL_AWAIT
        )
    except SyntaxError:
        return None  # a fragment, not a program: nothing to check mechanically


def test_documented_facade_calls_match_real_signatures() -> None:
    """``llm.<method>(...)`` in a Python block must name a real method and real keywords."""
    surface = _surface()
    problems: list[str] = []
    checked = 0
    for page in PAGES:
        for first, source in fences(page, "python", "py"):
            tree = _parse(source)
            if tree is None:
                continue
            instances = {"llm"}
            for node in ast.walk(tree):
                if isinstance(node, ast.Assign):
                    value = node.value.value if isinstance(node.value, ast.Await) else node.value
                    if isinstance(value, ast.Call) and _chain(value.func) == (
                        "LLMCore",
                        ("create",),
                    ):
                        instances |= {t.id for t in node.targets if isinstance(t, ast.Name)}
            for node in ast.walk(tree):
                if not isinstance(node, ast.Call):
                    continue
                base, chain = _chain(node.func)
                if base not in instances or not chain or chain[:-1] not in surface:
                    continue
                owner = surface[chain[:-1]]
                where = f"{rel(page)}:{first + node.lineno - 1} {base}.{'.'.join(chain)}"
                checked += 1
                member = getattr(owner, chain[-1], None)
                if member is None:
                    problems.append(f"{where}: {owner.__name__} has no member '{chain[-1]}'")
                    continue
                if not callable(member):
                    problems.append(f"{where}: '{chain[-1]}' is not callable")
                    continue
                params = inspect.signature(member).parameters
                open_ended = any(p.kind is p.VAR_KEYWORD for p in params.values())
                for keyword in node.keywords:
                    if keyword.arg and keyword.arg not in params and not open_ended:
                        problems.append(f"{where}: no keyword '{keyword.arg}'")
                positional = [
                    p
                    for p in params.values()
                    if p.kind in (p.POSITIONAL_ONLY, p.POSITIONAL_OR_KEYWORD) and p.name != "self"
                ]
                variadic = any(p.kind is p.VAR_POSITIONAL for p in params.values())
                if len(node.args) > len(positional) and not variadic:
                    problems.append(f"{where}: takes {len(positional)} positional arguments")
    assert checked > 100, "the check found almost nothing to check; has the docs layout changed?"
    assert not problems, "documented calls that do not match the code:\n  " + "\n  ".join(problems)


def test_methods_named_in_prose_exist() -> None:
    """`llm.something()` written in a sentence must exist too."""
    surface = _surface()
    mention = re.compile(r"`(?:await )?llm\.([a-z_][\w.]*)\(")
    problems: list[str] = []
    for page in PAGES:
        for number, line in prose(page):
            for match in mention.finditer(line):
                chain = tuple(match.group(1).split("."))
                owner = surface.get(chain[:-1])
                if owner is not None and not hasattr(owner, chain[-1]):
                    problems.append(f"{rel(page)}:{number} llm.{match.group(1)}()")
    assert not problems, "methods named in the docs that do not exist:\n  " + "\n  ".join(problems)


def test_documented_imports_resolve() -> None:
    """``from llmcore... import X`` in a Python block must be importable."""
    line_re = re.compile(r"^\s*from\s+(llmcore[\w.]*)\s+import\s+([^(#\n]+?)\s*(?:#.*)?$")
    problems: list[str] = []
    for page in PAGES:
        for first, source in fences(page, "python", "py"):
            for offset, line in enumerate(source.split("\n")):
                match = line_re.match(line)
                if not match:
                    continue
                try:
                    module = importlib.import_module(match.group(1))
                except ModuleNotFoundError as error:
                    if not (error.name or "").startswith("llmcore"):
                        continue  # an optional third-party dependency is not installed
                    problems.append(f"{rel(page)}:{first + offset} no module {match.group(1)}")
                    continue
                except ImportError:
                    continue
                for name in (n.strip().split(" as ")[0] for n in match.group(2).split(",")):
                    if name and name != "*" and not hasattr(module, name):
                        problems.append(
                            f"{rel(page)}:{first + offset} {match.group(1)} has no '{name}'"
                        )
    assert not problems, "imports in the docs that fail:\n  " + "\n  ".join(problems)


# --------------------------------------------------------------------------
# Counts the README states as measured
# --------------------------------------------------------------------------


def test_readme_counts_match_the_code() -> None:
    """The README says its counts are measured. These four can be, cheaply."""
    import tomllib

    from llmcore.media.models import MediaCapability

    # Read from the source: other suites inject doubles into the live registry.
    from tools.docgen.providers import registered_names

    text = (ROOT / "README.md").read_text(encoding="utf-8")
    names = registered_names()
    providers = len(names["providers"])
    aliases = len(names["aliases"])
    extras = len(
        tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))["project"][
            "optional-dependencies"
        ]
    )
    expected = {
        rf"\| \*\*Providers\*\* \| \*\*{providers}\*\* behind one interface "
        rf"\(plus {aliases} alias spellings\)": "the Providers row of 'At a glance'",
        rf"\| \*\*Install extras\*\* \| \*\*{extras}\*\*": "the Install extras row",
        rf"\| \*\*Media capabilities\*\* \| \*\*{len(MediaCapability)}\*\*": (
            "the Media capabilities row"
        ),
        rf"badge/providers-{providers}-blue": "the providers badge",
    }
    stale = [what for pattern, what in expected.items() if not re.search(pattern, text)]
    assert not stale, (
        f"README.md is out of date in: {stale}. The code has {providers} providers, "
        f"{aliases} aliases, {extras} extras and {len(MediaCapability)} media capabilities."
    )


# --------------------------------------------------------------------------
# Environment variables
# --------------------------------------------------------------------------

#: Names that look like configuration variables and are something else.
NOT_CONFIG = {"LLMCORE_AGENTIC_SYSTEM_MASTER_PLAN_G3"}


def _flat(data: dict, prefix: str = "") -> dict[str, object]:
    out: dict[str, object] = {}
    for key, value in data.items():
        path = f"{prefix}.{key}" if prefix else key
        if isinstance(value, dict) and value:
            out.update(_flat(value, path))
        else:
            out[path] = value
    return out


def _sections(data: dict, prefix: str = "") -> set[str]:
    out: set[str] = set()
    for key, value in data.items():
        if isinstance(value, dict):
            path = f"{prefix}.{key}" if prefix else key
            out.add(path)
            out |= _sections(value, path)
    return out


def _tables_of_tables(data: dict, prefix: str = "") -> set[str]:
    """Sections that hold only named sub-tables, such as ``providers``.

    A plain value stored directly in one of them is not a setting: it is what
    a variable with a mis-split name leaves behind (``providers.box_a_timeout``
    when ``providers.box_a.timeout`` was meant).
    """
    out: set[str] = set()
    for key, value in data.items():
        if isinstance(value, dict):
            path = f"{prefix}.{key}" if prefix else key
            if value and all(isinstance(v, dict) for v in value.values()):
                out.add(path)
            out |= _tables_of_tables(value, path)
    return out


def _documented_variables() -> dict[str, str]:
    """``{variable: where it is first mentioned}`` across the docs and the packaged config."""
    sources = [*PAGES, ROOT / "src" / "llmcore" / "config" / "default_config.toml"]
    found: dict[str, str] = {}
    for path in sources:
        for number, line in enumerate(path.read_text(encoding="utf-8").split("\n"), 1):
            if "does not" in line or "do not" in line or "not `LLMCORE" in line:
                continue  # a sentence warning against a spelling may name it
            if "changes no setting" in line or "get_ignored_environment_variables" in line:
                continue  # the warning for an ignored variable, and the call that lists them
            for name in re.findall(r"\bLLMCORE_[A-Z0-9_]+\b", line):
                if name.endswith("_") or name in NOT_CONFIG:
                    continue
                found.setdefault(name, f"{rel(path)}:{number}")
    return found


def test_documented_environment_variables_set_a_real_key(
    monkeypatch: pytest.MonkeyPatch, tmp_path: pathlib.Path
) -> None:
    """Setting a documented ``LLMCORE_*`` variable must change a key in a real section.

    The loader maps a variable onto a key by name. A name that does not map
    onto anything is not rejected: it is stored under an invented key nothing
    reads, so the setting is silently ignored. The packaged config and the
    README both documented such names.
    """
    from confy.loader import Config

    from llmcore import LLMCore

    monkeypatch.chdir(tmp_path)  # no stray .env
    for name in [n for n in __import__("os").environ if n.startswith("LLMCORE_")]:
        monkeypatch.delenv(name)

    defaults = LLMCore._load_package_defaults()
    base = _flat(Config(defaults=defaults, prefix="LLMCORE", load_dotenv_file=False).as_dict())
    sections = _sections(defaults)
    containers = _tables_of_tables(defaults)

    ignored: list[str] = []
    for name, where in sorted(_documented_variables().items()):
        monkeypatch.setenv(name, "docs-guard-sentinel")
        loaded = _flat(
            Config(defaults=defaults, prefix="LLMCORE", load_dotenv_file=False).as_dict()
        )
        monkeypatch.delenv(name)
        changed = [path for path, value in loaded.items() if base.get(path, object()) != value]
        real = [
            p
            for p in changed
            if p.rpartition(".")[0] in sections
            and not (p not in base and p.rpartition(".")[0] in containers)
        ]
        if not changed or len(real) != len(changed):
            ignored.append(f"{name} ({where}) -> {changed or 'nothing'}")
    assert not ignored, (
        "documented variables that do not set a real configuration key:\n  " + "\n  ".join(ignored)
    )
