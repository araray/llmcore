"""Build ``docs/reference/API.md`` from the source.

The page lists what a caller can reach: the :class:`LLMCore` facade grouped by
task, the subsystem objects hanging off it, the provider interface, the data
models, the exceptions and the package's exports. Names, signatures and
summaries are taken from the source text, so the page cannot describe a
method that does not exist.
"""

from __future__ import annotations

import ast

from .common import (
    GENERATED_NOTE,
    SRC,
    Member,
    Module,
    cell,
    find_class,
    imports_of,
    load,
    members_of,
    module_file,
    rel,
    render_signature,
    resolve,
    signature,
    summary_of,
    table,
)

#: Facade members by task, in reading order. A member named nowhere here still
#: appears, under "Other", so a new method is never silently left out.
FACADE_GROUPS: list[tuple[str, str, list[str]]] = [
    (
        "Lifecycle and configuration",
        "Create one instance per application and close it when done. Runtime "
        "configuration changes stay in memory until written with "
        "`sync_config_to_file`.",
        [
            "load_config",
            "create",
            "close",
            "reload_config",
            "reload_config_from_file",
            "get_runtime_config",
            "set_runtime_config",
            "diff_config",
            "is_config_dirty",
            "sync_config_to_file",
            "get_config_file_path",
            "get_dotenv_file_path",
            "get_ignored_environment_variables",
            "get_default_config_path",
            "set_log_level",
            "set_raw_payload_logging",
        ],
    ),
    (
        "Chat",
        "`chat` returns text, or an async generator of text when `stream=True`. "
        "`chat_with_usage` also returns token counts. Any keyword argument not "
        "named in the signature is passed to the provider unchanged.",
        [
            "chat",
            "chat_with_usage",
            "preview_context_for_chat",
            "measure_rendered_chat_window",
            "default_context_reserves",
            "default_response_token_reserve",
            "get_last_interaction_context_info",
            "get_last_raw_response",
            "discard_transient_state",
        ],
    ),
    (
        "Providers and models",
        "What is configured, what each provider serves, and direct access to a provider instance.",
        [
            "get_available_providers",
            "get_provider",
            "get_openai_provider",
            "ensure_configured_provider",
            "ensure_configured_provider_async",
            "get_provider_details",
            "get_provider_model_details",
            "validate_model_for_provider",
            "pull_model",
            "update_config_add_model",
        ],
    ),
    (
        "Model cards, tokens and cost",
        "Model cards hold context windows, capabilities and prices. These methods "
        "read them and price usage with them.",
        [
            "get_model_card",
            "get_chat_model_card",
            "get_chat_tariff_card",
            "list_chat_model_cards",
            "list_model_cards",
            "get_model_card_providers",
            "get_models_for_provider",
            "get_model_card_registry_stats",
            "save_model_card",
            "get_model_context_length",
            "get_model_context_length_info",
            "get_model_pricing",
            "estimate_model_cost",
            "estimate_cost",
            "estimate_session_cost",
            "get_session_token_stats",
            "record_agent_usage",
        ],
    ),
    (
        "Sessions",
        "Conversations are stored by the configured session backend.",
        [
            "create_session",
            "get_session",
            "list_sessions",
            "delete_session",
            "update_session_name",
            "fork_session",
            "clone_session",
            "get_messages_by_range",
            "delete_messages",
            "copy_messages_to_session",
            "export_session",
            "import_session",
            "create_bundle",
            "import_bundle",
        ],
    ),
    (
        "Route inspection and recorded completions",
        "Inspect a configured route, pin the stored session input, and reopen a verified reply.",
        [
            "preview_chat_target",
            "preview_chat_destination",
            "preview_buffered_retry_destination",
            "preview_context_retry_target",
            "preview_guarded_pool",
            "can_record_tool_stream",
            "can_record_context_stream",
            "can_observe_scheduled_stream_results",
            "can_recover_guarded_tool_cutoff",
            "get_session_input_pin",
            "get_saved_chat_completion",
            "recover_openai_completion",
            "recover_openai_text_response",
            "preview_stored_response_destination",
            "recover_card_native_completion",
            "recover_openrouter_native_completion",
        ],
    ),
    (
        "Context items and presets",
        "Extra material attached to a session, and named sets of it.",
        [
            "add_context_item",
            "get_context_item",
            "remove_context_item",
            "export_context_items",
            "save_context_preset",
            "get_context_preset",
            "list_context_presets",
            "delete_context_preset",
        ],
    ),
    (
        "Vector store and RAG",
        "Needs a vector backend (`chromadb` or `pgvector`) and an embedding model.",
        [
            "add_documents_to_vector_store",
            "search_vector_store",
            "list_vector_collections",
            "list_rag_collections",
            "get_rag_collection_info",
            "delete_rag_collection",
        ],
    ),
    (
        "Web search",
        "Needs a configured search provider. Not every provider supports every call.",
        [
            "get_available_search_providers",
            "get_search_provider",
            "web_search",
            "batch_web_search",
            "scrape_url",
            "discover",
            "list_datasets",
            "get_dataset_metadata",
            "dataset_search",
        ],
    ),
    (
        "Agents and hosted engines",
        "The Darwin agent system, and the engines a host application drives itself.",
        [
            "create_enhanced_agent_manager",
            "describe_hosted_advice_engine",
            "run_hosted_advice_engine",
            "describe_hosted_tool_engine",
            "run_hosted_tool_engine",
        ],
    ),
    (
        "Subsystems",
        "Properties that return the objects documented further down this page.",
        ["media", "routing", "runtimes", "grimoire", "prompt_registry"],
    ),
]

#: ``(heading, how to reach it, module, class, note)`` for objects off the facade.
SUBSYSTEMS: list[tuple[str, str, str, str, str]] = [
    (
        "Media",
        "llm.media",
        "llmcore.media.manager",
        "MediaManager",
        "Image, audio and video work, routed to a configured provider that can do it.",
    ),
    ("Media: images", "llm.media.images", "llmcore.media.routers", "ImageRouter", ""),
    ("Media: audio", "llm.media.audio", "llmcore.media.routers", "AudioRouter", ""),
    ("Media: video", "llm.media.video", "llmcore.media.routers", "VideoRouter", ""),
    (
        "Routing",
        "llm.routing",
        "llmcore.api",
        "RoutingFacade",
        "Inspection only: routing itself happens inside `chat()` through `target=`, "
        "`pool=`, `lane=` and `profile=`.",
    ),
    (
        "Remote GPU runtimes",
        "llm.runtimes",
        "llmcore.runtimes.manager",
        "RuntimeManager",
        "Starting a runtime spends money; read the runtimes guide first.",
    ),
    (
        "Research",
        "llmcore.research.ResearchClient",
        "llmcore.research.api",
        "ResearchClient",
        "Built on its own, not through the facade.",
    ),
]

#: Data models worth a field table, as ``(module, class)``.
MODELS: list[tuple[str, str]] = [
    ("llmcore.models", "Role"),
    ("llmcore.models", "Message"),
    ("llmcore.models", "Tool"),
    ("llmcore.models", "ToolCall"),
    ("llmcore.models", "ToolResult"),
    ("llmcore.models", "ChatSession"),
    ("llmcore.models", "ContextItemType"),
    ("llmcore.models", "ContextItem"),
    ("llmcore.models", "ContextDocument"),
    ("llmcore.models", "ModelDetails"),
    ("llmcore.models", "CostEstimate"),
    ("llmcore.models", "SessionTokenStats"),
    ("llmcore.usage", "ChatUsage"),
]

_EXPORT_GROUP_TITLES = {
    "agents": "Agents",
    "api": "Facade",
    "autonomous": "Autonomous operation",
    "config": "Configuration",
    "context": "Context",
    "embedding": "Embedding",
    "exceptions": "Exceptions",
    "ingestion": "Ingestion and chunking",
    "integration": "Integration",
    "memory": "Memory",
    "model_cards": "Model cards",
    "models": "Data models",
    "observability": "Observability",
    "providers": "Providers",
    "search": "Search",
    "sessions": "Sessions",
    "storage": "Storage",
    "tracing": "Tracing",
    "usage": "Usage",
}


def _member_table(members: list[Member]) -> str:
    return table(
        ["Member", "Kind", "Summary"],
        [[f"`{m.name}`", m.kind, cell(m.summary) or "—"] for m in members],
    )


def _signature_block(members: list[Member]) -> str:
    lines = [m.signature for m in members]
    return "```python\n" + "\n".join(lines) + "\n```"


def _class_section(
    heading: str, mod: Module, cls: ast.ClassDef, intro: str, *, level: int = 3
) -> str:
    members = members_of(mod, cls)
    hashes = "#" * level
    parts = [f"{hashes} {heading}", ""]
    if intro:
        parts += [intro, ""]
    doc = summary_of(ast.get_docstring(cls))
    parts += [f"`{cls.name}` in `{rel(mod.path)}`." + (f" {doc}" if doc else ""), ""]
    if members:
        parts += [_member_table(members), "", _signature_block(members), ""]
    return "\n".join(parts)


def _facade() -> str:
    mod = load(SRC / "api.py")
    cls = find_class(mod, "LLMCore")
    assert cls is not None, "LLMCore not found in api.py"
    members = {m.name: m for m in members_of(mod, cls)}
    parts = [
        "## The facade: `LLMCore`",
        "",
        f"`LLMCore` in `{rel(mod.path)}` is the one object most programs need. It is "
        "created with `await LLMCore.create(...)`, never with `LLMCore()`. `async` "
        "members must be awaited.",
        "",
    ]
    seen: set[str] = set()
    for title, intro, names in FACADE_GROUPS:
        present = [members[n] for n in names if n in members]
        if not present:
            continue
        seen.update(m.name for m in present)
        parts += [
            f"### {title}",
            "",
            intro,
            "",
            _member_table(present),
            "",
            _signature_block(present),
            "",
        ]
    rest = [m for name, m in sorted(members.items()) if name not in seen]
    if rest:
        parts += [
            "### Other",
            "",
            "Members not yet filed under a task above (add them to `FACADE_GROUPS` in "
            "`tools/docgen/api.py`).",
            "",
            _member_table(rest),
            "",
            _signature_block(rest),
            "",
        ]
    return "\n".join(parts)


def _subsystems() -> str:
    parts = ["## Subsystem objects", ""]
    for heading, reach, dotted, cls_name, note in SUBSYSTEMS:
        path = module_file(dotted)
        if path is None:
            continue
        mod = load(path)
        cls = find_class(mod, cls_name)
        if cls is None:
            continue
        intro = f"Reached as `{reach}`." + (f" {note}" if note else "")
        parts.append(_class_section(heading, mod, cls, intro))
    return "\n".join(parts)


def _provider_interface() -> str:
    mod = load(SRC / "providers" / "base.py")
    cls = find_class(mod, "BaseProvider")
    assert cls is not None
    intro = (
        "What `llm.get_provider(name)` returns. Every provider implements this "
        "interface; many add methods of their own, described in their usage guides. "
        "Responses are provider-shaped dictionaries, so read them through the "
        "`extract_*` methods."
    )
    return "## The provider interface: `BaseProvider`\n\n" + _class_section(
        "Members", mod, cls, intro
    )


def _fields(mod: Module, cls: ast.ClassDef) -> list[list[str]]:
    rows: list[list[str]] = []
    for node in cls.body:
        if isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
            name = node.target.id
            if name.startswith("_") or name == "model_config":
                continue
            default, description = "", ""
            value = node.value
            if isinstance(value, ast.Call) and mod.segment(value.func).split(".")[-1] == "Field":
                for kw in value.keywords:
                    if kw.arg == "description":
                        description = _literal_text(mod, kw.value)
                    elif kw.arg == "default":
                        default = mod.segment(kw.value)
                    elif kw.arg == "default_factory":
                        default = _FACTORIES.get(mod.segment(kw.value), "*(generated)*")
                if value.args:
                    default = mod.segment(value.args[0])
                if default in ("...", ""):
                    default = "*(required)*"
            elif value is not None:
                default = mod.segment(value)
            else:
                default = "*(required)*"
            shown = default if default.startswith("*(") else (f"`{default}`" if default else "")
            rows.append(
                [
                    f"`{name}`",
                    f"`{cell(mod.segment(node.annotation))}`",
                    cell(shown),
                    cell(description),
                ]
            )
        elif isinstance(node, ast.Assign) and len(node.targets) == 1:
            target = node.targets[0]
            if isinstance(target, ast.Name) and target.id.isupper():
                rows.append([f"`{target.id}`", "member", f"`{cell(mod.segment(node.value))}`", ""])
    return rows


#: How a ``default_factory`` is shown; anything else reads "generated".
_FACTORIES = {"dict": "{}", "list": "[]", "set": "set()"}

#: Decorators that mark Pydantic plumbing rather than methods a caller uses.
_PLUMBING = {
    "field_validator",
    "field_serializer",
    "model_validator",
    "validator",
    "root_validator",
    "model_serializer",
    "computed_field",
}


def _is_plumbing(mod: Module, cls: ast.ClassDef, name: str) -> bool:
    for node in cls.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name == name:
            names = {mod.segment(d).split("(")[0].split(".")[-1] for d in node.decorator_list}
            return bool(names & _PLUMBING)
    return False


def _literal_text(mod: Module, node: ast.AST) -> str:
    try:
        value = ast.literal_eval(node)
    except Exception:
        return mod.segment(node)
    return value if isinstance(value, str) else str(value)


def _models() -> str:
    parts = [
        "## Data models",
        "",
        "Fields as declared in the source. A default of *(required)* means the field "
        "must be given.",
        "",
    ]
    for dotted, name in MODELS:
        found = resolve(dotted, name)
        if found is None or not isinstance(found[1], ast.ClassDef):
            continue
        mod, cls = found
        doc = summary_of(ast.get_docstring(cls))
        rows = _fields(mod, cls)
        parts += [f"### `{name}`", "", f"`{rel(mod.path)}`." + (f" {doc}" if doc else ""), ""]
        if rows:
            parts += [table(["Field", "Type", "Default", "Description"], rows), ""]
        public = [m for m in members_of(mod, cls) if not _is_plumbing(mod, cls, m.name)]
        methods = [m for m in public if m.kind != "property"]
        props = [m for m in public if m.kind == "property"]
        if props:
            parts += ["Properties: " + ", ".join(f"`{m.name}`" for m in props) + ".", ""]
        if methods:
            parts += ["Methods:", "", _signature_block(methods), ""]
    return "\n".join(parts)


def _exceptions() -> str:
    mod = load(SRC / "exceptions.py")
    classes = [n for n in mod.tree.body if isinstance(n, ast.ClassDef)]
    names = {c.name for c in classes}
    children: dict[str, list[ast.ClassDef]] = {}
    roots: list[ast.ClassDef] = []
    for c in classes:
        bases = [mod.segment(b) for b in c.bases]
        parent = next((b for b in bases if b in names), None)
        if parent is None:
            roots.append(c)
        else:
            children.setdefault(parent, []).append(c)

    lines: list[str] = []

    def walk(c: ast.ClassDef, depth: int) -> None:
        doc = summary_of(ast.get_docstring(c))
        lines.append(f"{'  ' * depth}- `{c.name}`" + (f": {doc}" if doc else ""))
        for child in children.get(c.name, []):
            walk(child, depth + 1)

    for root in roots:
        walk(root, 0)

    parts = [
        "## Exceptions",
        "",
        f"All in `{rel(mod.path)}`; every one derives from `LLMCoreError`. Catch the "
        "narrowest class that tells you what to do next.",
        "",
        *lines,
        "",
    ]
    inits: list[str] = []
    for c in classes:
        for node in c.body:
            if isinstance(node, ast.FunctionDef) and node.name == "__init__":
                params, _ = signature(mod, node)
                if params and params != ["message: str"]:
                    inits.append(render_signature(c.name, params, ""))
    if inits:
        parts += [
            "Constructor arguments, which are also the attributes each error carries:",
            "",
            "```python",
            *inits,
            "```",
            "",
        ]
    return "\n".join(parts)


def _all_names() -> list[str]:
    mod = load(SRC / "__init__.py")
    for node in mod.tree.body:
        if isinstance(node, ast.Assign) and any(
            isinstance(t, ast.Name) and t.id == "__all__" for t in node.targets
        ):
            return [str(x) for x in ast.literal_eval(node.value)]
    return []


def _exports() -> str:
    names = _all_names()
    imported = imports_of("llmcore")
    groups: dict[str, list[str]] = {}
    for name in names:
        origin = imported.get(name)
        key = "package"
        if origin is not None:
            tail = origin[0].split(".")
            key = tail[1] if len(tail) > 1 else "package"
        groups.setdefault(key, []).append(name)
    parts = [
        "## Everything `from llmcore import ...` offers",
        "",
        f"{len(names)} names, grouped by the subpackage they come from. A name not "
        "listed here is imported from its subpackage, for example "
        "`from llmcore.media import MediaRef`.",
        "",
    ]
    rows = []
    for key in sorted(groups, key=lambda k: _EXPORT_GROUP_TITLES.get(k, k).lower()):
        title = _EXPORT_GROUP_TITLES.get(key, key)
        listed = ", ".join(f"`{n}`" for n in sorted(groups[key], key=str.lower))
        rows.append([title, f"`llmcore.{key}`" if key != "package" else "`llmcore`", listed])
    parts += [table(["Area", "Defined in", "Names"], rows), ""]
    return "\n".join(parts)


def build() -> str:
    head = [
        "# API reference",
        "",
        GENERATED_NOTE,
        "",
        "Names, signatures and one-line summaries for the public surface of "
        "`llmcore`, read from the source. Each table is followed by the exact "
        "signatures. For how to use these together, start with the "
        "[manual](../MANUAL.md) or the [cheat sheet](cheatsheet.md).",
        "",
        "**Contents:** [The facade](#the-facade-llmcore) · "
        "[Subsystem objects](#subsystem-objects) · "
        "[The provider interface](#the-provider-interface-baseprovider) · "
        "[Data models](#data-models) · [Exceptions](#exceptions) · "
        "[Exports](#everything-from-llmcore-import--offers)",
        "",
    ]
    body = [_facade(), _subsystems(), _provider_interface(), _models(), _exceptions(), _exports()]
    text = "\n".join(head) + "\n" + "\n".join(body)
    return _tidy(text)


def _tidy(text: str) -> str:
    out: list[str] = []
    blank = False
    for line in text.splitlines():
        line = line.rstrip()
        if not line:
            if not blank:
                out.append("")
            blank = True
        else:
            out.append(line)
            blank = False
    return "\n".join(out).rstrip() + "\n"
