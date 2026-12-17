"""Build ``docs/reference/PROVIDERS.md`` from the registries in the source.

One row per provider name a config file may use, with what the code declares
about it: the class behind it, its aliases, the environment variables searched
for its key, the pip extra that installs its dependencies, whether it serves
chat, and the media capabilities it declares. Search providers, embedding
models and storage backends get the same treatment from their own registries.
"""

from __future__ import annotations

import ast
import tomllib

from .common import (
    DOCS,
    GENERATED_NOTE,
    ROOT,
    SRC,
    Module,
    cell,
    find_class,
    find_def,
    imports_of,
    load,
    module_file,
    rel,
    summary_of,
    table,
)

#: Usage guides whose file name does not follow ``<Name>_provider_usage.md``.
GUIDES: dict[str, str] = {
    "huggingface": "HuggingFace_media_usage.md",
    "ollama": "Local_servers_usage.md",
    "vllm": "Local_servers_usage.md",
}

#: Providers whose ``chat_completion`` exists but is not conversational chat.
CHAT_NOTES: dict[str, str] = {
    "typesafe": "judgments (needs `questions=`)",
}

#: Search-provider guides all live in one file.
SEARCH_GUIDE = "Search_providers_usage.md"

DASH = "—"


def _assigned(mod: Module, name: str) -> ast.AST | None:
    node = find_def(mod, name)
    if isinstance(node, (ast.Assign, ast.AnnAssign)):
        return node.value
    return None


def _str_keys(node: ast.AST | None) -> list[str]:
    if isinstance(node, ast.Dict):
        return [
            k.value for k in node.keys if isinstance(k, ast.Constant) and isinstance(k.value, str)
        ]
    return []


def _class_map(mod: Module, name: str) -> list[tuple[str, str]]:
    """``[(key, class name)]`` for a ``{"key": SomeClass}`` registry."""
    node = _assigned(mod, name)
    out: list[tuple[str, str]] = []
    if isinstance(node, ast.Dict):
        for key, value in zip(node.keys, node.values, strict=True):
            if isinstance(key, ast.Constant) and isinstance(value, ast.Name):
                out.append((str(key.value), value.id))
    return out


def _builtin_provider_specs(manager: Module) -> dict[str, tuple[str, str]]:
    node = _assigned(manager, "_BUILTIN_PROVIDER_TYPES")
    return ast.literal_eval(node) if node is not None else {}


def _enum_values(mod: Module, cls_name: str) -> dict[str, str]:
    cls = find_class(mod, cls_name)
    out: dict[str, str] = {}
    if cls is None:
        return out
    for node in cls.body:
        if isinstance(node, ast.Assign) and len(node.targets) == 1:
            target = node.targets[0]
            if isinstance(target, ast.Name) and isinstance(node.value, ast.Constant):
                out[target.id] = str(node.value.value)
    return out


def _names_in(mod: Module, node: ast.AST | None) -> list[str]:
    """String members of ``frozenset({...})``, ``frozenset(NAME)`` or a set literal."""
    if node is None:
        return []
    if isinstance(node, ast.Call) and node.args:
        return _names_in(mod, node.args[0])
    if isinstance(node, (ast.Set, ast.List, ast.Tuple)):
        return [
            e.value for e in node.elts if isinstance(e, ast.Constant) and isinstance(e.value, str)
        ]
    if isinstance(node, ast.Name):
        return _str_keys(_assigned(mod, node.id))
    return []


def _class_attr(cls: ast.ClassDef, name: str) -> ast.AST | None:
    for node in cls.body:
        if isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
            if node.target.id == name:
                return node.value
        elif isinstance(node, ast.Assign):
            if any(isinstance(t, ast.Name) and t.id == name for t in node.targets):
                return node.value
    return None


def _method(cls: ast.ClassDef, name: str) -> ast.FunctionDef | ast.AsyncFunctionDef | None:
    for node in cls.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name == name:
            return node
    return None


def _always_raises(fn: ast.FunctionDef | ast.AsyncFunctionDef | None) -> bool:
    """True when a method's body is nothing but a docstring and a ``raise``."""
    if fn is None:
        return False
    body = list(fn.body)
    if body and isinstance(body[0], ast.Expr) and isinstance(body[0].value, ast.Constant):
        body = body[1:]
    return len(body) == 1 and isinstance(body[0], ast.Raise)


def _ordered(names: list[str], order: list[str]) -> list[str]:
    rank = {name: i for i, name in enumerate(order)}
    return sorted(dict.fromkeys(names), key=lambda n: (rank.get(n, len(rank)), n))


def _vendor_media(openai_mod: Module, key: str) -> list[str] | None:
    """Media declared for an OpenAI-compatible vendor in ``_VENDOR_PROFILES``."""
    node = _assigned(openai_mod, "_VENDOR_PROFILES")
    if not isinstance(node, ast.Dict):
        return None
    for k, v in zip(node.keys, node.values, strict=True):
        if isinstance(k, ast.Constant) and k.value == key and isinstance(v, ast.Call):
            for kw in v.keywords:
                if kw.arg == "media":
                    return _names_in(openai_mod, kw.value)
            return []
    return None


def _guide_for(key: str) -> str:
    name = GUIDES.get(key)
    if name is None:
        wanted = f"{key}_provider_usage.md"
        name = next(
            (p.name for p in sorted(DOCS.glob("*_provider_usage.md")) if p.name.lower() == wanted),
            None,
        )
    if name and (DOCS / name).is_file():
        return f"[{name}](../{name})"
    return DASH


def _code_list(names: list[str]) -> str:
    return ", ".join(f"`{n}`" for n in names) if names else DASH


def _extras() -> set[str]:
    data = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    return set(data.get("project", {}).get("optional-dependencies", {}))


def _default_config() -> dict:
    return tomllib.loads((SRC / "config" / "default_config.toml").read_text(encoding="utf-8"))


def _credentials(manager: Module) -> dict[str, list[str]]:
    out: dict[str, list[str]] = {}
    compat = _assigned(manager, "_OPENAI_COMPATIBLE_DEFAULTS")
    if compat is not None:
        for key, value in ast.literal_eval(compat).items():
            out[key] = [value["env_var"]]
    cls = find_class(manager, "ProviderManager")
    fn = _method(cls, "_discover_credential") if cls else None
    if fn is not None:
        for node in ast.walk(fn):
            if isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
                if node.target.id == "extra" and node.value is not None:
                    for key, names in ast.literal_eval(node.value).items():
                        out.setdefault(key, []).extend(
                            n for n in names if n not in out.get(key, [])
                        )
    return out


def registered_names() -> dict[str, list[str]]:
    """Names in each registry, read from the source and not from the live objects.

    Tests inject doubles into the live registries with ``monkeypatch.setitem``.
    A count or a coverage check that read them would depend on what ran before
    it, so the guards in ``tests/docs`` use this instead.
    """
    manager = load(SRC / "providers" / "manager.py")
    search = load(SRC / "search" / "manager.py")
    alias_node = _assigned(manager, "_PROVIDER_INSTANCE_ALIASES")
    aliases: dict[str, str] = ast.literal_eval(alias_node) if alias_node is not None else {}
    names = _builtin_provider_specs(manager)
    return {
        "providers": [key for key in names if key not in aliases],
        "aliases": [key for key in names if key in aliases],
        "search": [key for key, _ in _class_map(search, "SEARCH_PROVIDER_MAP")],
    }


def _chat_providers() -> str:
    manager = load(SRC / "providers" / "manager.py")
    openai_mod = load(SRC / "providers" / "openai_provider.py")
    capability_order = list(
        _enum_values(load(SRC / "media" / "models.py"), "MediaCapability").values()
    )
    capability_names = _enum_values(load(SRC / "media" / "models.py"), "MediaCapability")
    specs = _builtin_provider_specs(manager)
    registry = [(key, cls_name) for key, (_, cls_name) in specs.items()]
    alias_node = _assigned(manager, "_PROVIDER_INSTANCE_ALIASES")
    aliases: dict[str, str] = ast.literal_eval(alias_node) if alias_node is not None else {}
    credentials = _credentials(manager)
    extras = _extras()
    defaults = _default_config().get("providers", {})

    rows: list[list[str]] = []
    media_rows: list[list[str]] = []
    for key, cls_name in registry:
        if key in aliases:
            continue
        module, _ = specs[key]
        path = module_file(f"llmcore.providers{module}")
        mod = load(path) if path else None
        cls = find_class(mod, cls_name) if mod else None
        shared = sum(1 for k, c in registry if c == cls_name and k not in aliases) > 1

        media: list[str] = []
        notes: list[str] = []
        if shared and cls_name == "OpenAIProvider" and key != "openai":
            media = _vendor_media(openai_mod, key) or []
        elif cls is not None and mod is not None:
            declared = _class_attr(cls, "_MEDIA_CAPABILITIES")
            if declared is not None:
                media = _names_in(mod, declared)
            else:
                fn = _method(cls, "media_capabilities")
                if fn is not None:
                    for node in ast.walk(fn):
                        if (
                            isinstance(node, ast.Attribute)
                            and isinstance(node.value, ast.Name)
                            and node.value.id == "MediaCapability"
                            and node.attr in capability_names
                        ):
                            media.append(capability_names[node.attr])
            for attr, label in (
                ("_VERTEX_ONLY_MEDIA_CAPABILITIES", "Vertex AI only"),
                ("_DEV_ONLY_MEDIA_CAPABILITIES", "Developer API only"),
            ):
                only = _names_in(mod, _class_attr(cls, attr))
                if only:
                    notes.append(f"{_code_list(_ordered(only, capability_order))} ({label})")
        media = _ordered(media, capability_order)

        chat = (
            "no" if cls is not None and _always_raises(_method(cls, "chat_completion")) else "yes"
        )
        chat = CHAT_NOTES.get(key, chat)
        bases = (
            {mod.segment(b) for b in cls.bases} if cls is not None and mod is not None else set()
        )
        if key in extras:
            extra = f"`llmcore[{key}]`"
        elif mod is not None and (
            "from openai import" in mod.source
            or "OpenAIProvider" in bases
            or cls_name == "OpenAIProvider"
        ):
            extra = "`namandu-llmcore[openai]`"
        else:
            extra = DASH
        also = sorted(k for k, v in aliases.items() if v == key)
        section = defaults.get(key, {})
        default_model = section.get("default_model") if isinstance(section, dict) else None
        rows.append(
            [
                f"`{key}`",
                _code_list(also),
                f"`{cls_name}`",
                chat,
                _code_list(credentials.get(key, [])),
                extra,
                f"`{default_model}`" if default_model else DASH,
                _guide_for(key),
            ]
        )
        if media or notes:
            text = _code_list(media) if media else ""
            if notes:
                text = "; ".join([text, *notes]) if text else "; ".join(notes)
            media_rows.append([f"`{key}`", text])

    parts = [
        "## Chat and media providers",
        "",
        f"From `PROVIDER_MAP` in `{rel(manager.path)}`. The name is what goes in "
        "`[providers.<name>]`, in `provider_name=` and before the colon in a "
        '`target="<name>:<model>"`. An alias resolves to the same instance.',
        "",
        "- **Chat** is `no` when `chat_completion()` always raises: the provider "
        "serves media only.",
        "- **Key variables** are searched in the order shown when the config gives "
        "no `api_key` or `api_key_env_var`. `<NAME>_API_KEY` is tried last for every "
        "provider.",
        "- **Extra** is the pip extra that installs what the provider needs: "
        '`pip install "llmcore[<extra>]"`.',
        "- **Default model** is `default_model` in the packaged configuration.",
        "",
        table(
            [
                "Name",
                "Aliases",
                "Class",
                "Chat",
                "Key variables",
                "Extra",
                "Default model",
                "Guide",
            ],
            rows,
        ),
        "",
        "### Media capabilities declared",
        "",
        "What each provider class says it can serve through `llm.media`. A provider "
        "not listed declares none. `llm.media.capabilities()` reports what the "
        "running configuration really offers.",
        "",
        table(["Name", "Capabilities"], media_rows),
        "",
    ]
    return "\n".join(parts)


def _search_providers() -> str:
    manager = load(SRC / "search" / "manager.py")
    registry = _class_map(manager, "SEARCH_PROVIDER_MAP")
    env_node = _assigned(manager, "_SEARCH_PROVIDER_ENV_DEFAULTS")
    env: dict[str, str] = ast.literal_eval(env_node) if env_node is not None else {}
    imported = imports_of("llmcore.search.manager")
    base = load(SRC / "search" / "base.py")
    capability_names = _enum_values(base, "SearchCapability")
    order = list(capability_names.values())
    extras = _extras()

    by_class: dict[str, list[str]] = {}
    for key, cls_name in registry:
        by_class.setdefault(cls_name, []).append(key)

    rows: list[list[str]] = []
    for cls_name, keys in by_class.items():
        key, also = keys[0], keys[1:]
        origin = imported.get(cls_name)
        found = None
        if origin:
            from .common import resolve

            found = resolve(origin[0], origin[1])
        caps: list[str] = []
        if found is not None and isinstance(found[1], ast.ClassDef):
            fn = _method(found[1], "get_capabilities")
            if fn is not None:
                for node in ast.walk(fn):
                    if (
                        isinstance(node, ast.Attribute)
                        and isinstance(node.value, ast.Name)
                        and node.value.id == "SearchCapability"
                        and node.attr in capability_names
                    ):
                        caps.append(capability_names[node.attr])
        rows.append(
            [
                f"`{key}`",
                _code_list(sorted(also)),
                f"`{cls_name}`",
                _code_list(_ordered(caps, order)),
                f"`{env[key]}`" if key in env else DASH,
                f"`llmcore[{key}]`" if key in extras else DASH,
            ]
        )
    guide = f"[{SEARCH_GUIDE}](../{SEARCH_GUIDE})" if (DOCS / SEARCH_GUIDE).is_file() else ""
    parts = [
        "## Search providers",
        "",
        f"From `SEARCH_PROVIDER_MAP` in `{rel(manager.path)}`. The name goes in "
        "`[search_providers.<name>]`. A call a provider does not list under "
        "Capabilities raises the built-in `NotImplementedError`."
        + (f" Usage: {guide}." if guide else ""),
        "",
        table(["Name", "Aliases", "Class", "Capabilities", "Key variable", "Extra"], rows),
        "",
    ]
    return "\n".join(parts)


def _embedding_models() -> str:
    manager = load(SRC / "embedding" / "manager.py")
    rows = [
        [f"`{key}`", f"`{cls}`", "with the package"]
        for key, cls in _class_map(manager, "EMBEDDING_PROVIDER_CLASS_MAP")
    ]
    lazy = _assigned(manager, "_LAZY_PROVIDER_MAP")
    if lazy is not None:
        for key, (_module, cls) in ast.literal_eval(lazy).items():
            rows.append([f"`{key}`", f"`{cls}`", "on first use (needs its SDK installed)"])
    parts = [
        "## Embedding models",
        "",
        f"From `{rel(manager.path)}`. The name is the part before the colon in "
        '`[llmcore] default_embedding_model = "<name>:<model>"`; a value without a '
        "colon is a local sentence-transformers model.",
        "",
        table(["Name", "Class", "Loaded"], rows),
        "",
    ]
    return "\n".join(parts)


def _storage() -> str:
    manager = load(SRC / "storage" / "manager.py")
    imported = imports_of("llmcore.storage.manager")

    def rows_for(name: str) -> list[list[str]]:
        out = []
        for key, cls_name in _class_map(manager, name):
            doc = ""
            origin = imported.get(cls_name)
            if origin:
                from .common import resolve

                found = resolve(origin[0], origin[1])
                if found is not None and isinstance(found[1], ast.ClassDef):
                    doc = summary_of(ast.get_docstring(found[1]))
            out.append([f"`{key}`", f"`{cls_name}`", cell(doc) or DASH])
        return out

    parts = [
        "## Storage backends",
        "",
        f"From `{rel(manager.path)}`. Session backends are chosen with "
        "`[storage.session] type`, vector backends with `[storage.vector] type`.",
        "",
        "### Session storage",
        "",
        table(["Type", "Class", "Summary"], rows_for("SESSION_STORAGE_MAP")),
        "",
        "### Vector storage",
        "",
        table(["Type", "Class", "Summary"], rows_for("VECTOR_STORAGE_MAP")),
        "",
    ]
    return "\n".join(parts)


def build() -> str:
    head = [
        "# Providers reference",
        "",
        GENERATED_NOTE,
        "",
        "Every provider name `llmcore` accepts, read from the registries in the "
        "source. For the settings each one takes, see the "
        "[configuration reference](../CONFIG_REFERENCE.md); for models, context "
        "windows and prices, see [model cards](../model_cards.md).",
        "",
        "**Contents:** [Chat and media providers](#chat-and-media-providers) · "
        "[Search providers](#search-providers) · [Embedding models](#embedding-models) · "
        "[Storage backends](#storage-backends)",
        "",
    ]
    body = [_chat_providers(), _search_providers(), _embedding_models(), _storage()]
    return "\n".join(head) + "\n" + "\n".join(body).rstrip() + "\n"
