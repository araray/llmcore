"""Build ``docs/reference/cli.md`` from the argument parsers themselves.

Each command's parser is captured by calling its entry point with
``ArgumentParser.parse_args`` replaced, so the reference lists exactly the
commands and options the program accepts and nothing has to be refactored to
expose a parser. The parser is walked rather than asked for ``--help`` text
because that text is laid out differently by different Python versions.
"""

from __future__ import annotations

import argparse
import importlib
from pathlib import Path

from .common import GENERATED_NOTE, cell, squash, table

#: ``(how it is run, module, entry function, where it comes from, guide)``.
COMMANDS: list[tuple[str, str, str, str, str]] = [
    ("llmcore-routing", "llmcore.routing.cli", "main", "installed", "Routing_usage.md"),
    ("llmcore-runtimes", "llmcore.runtimes.cli", "main", "installed", "Runtimes_usage.md"),
    ("llmcore-storage", "llmcore.storage.cli", "main", "installed", ""),
    ("llmcore-bridge", "llmcore.bridge.cli", "main", "installed", ""),
    (
        "python -m llmcore.research",
        "llmcore.research.__main__",
        "main",
        "module",
        "Research_usage.md",
    ),
    ("python -m tools.cardctl", "tools.cardctl.cli", "main", "checkout", "model_cards.md"),
    (
        "python -m tools.diagrams",
        "tools.diagrams.__main__",
        "main",
        "checkout",
        "Diagrams_usage.md",
    ),
    ("python -m tools.openai_contract", "tools.openai_contract", "main", "checkout", "OpenAI_provider_usage.md"),
    ("python -m tools.docgen", "tools.docgen.__main__", "main", "checkout", ""),
]

_ORIGIN = {
    "installed": "Installed on `PATH` with the package.",
    "module": "Ships with the package; run it with `python -m`.",
    "checkout": "Repository tool: run it from the root of a checkout.",
}


class _Captured(Exception):
    def __init__(self, parser: argparse.ArgumentParser) -> None:
        super().__init__("parser captured")
        self.parser = parser


def capture(module: str, entry: str) -> argparse.ArgumentParser:
    """Return the parser ``module.entry`` builds, without running the command."""
    fn = getattr(importlib.import_module(module), entry)
    original = argparse.ArgumentParser.parse_args

    def stop(self: argparse.ArgumentParser, *args: object, **kwargs: object) -> None:
        raise _Captured(self)

    argparse.ArgumentParser.parse_args = stop  # type: ignore[method-assign]
    try:
        fn([])
    except _Captured as caught:
        return caught.parser
    finally:
        argparse.ArgumentParser.parse_args = original  # type: ignore[method-assign]
    raise RuntimeError(f"{module}.{entry} never parsed its arguments")


def _text(value: str | None, action: argparse.Action | None = None) -> str:
    if not value or value is argparse.SUPPRESS:
        return ""
    if action is not None and "%(" in value:
        try:
            value = value % {**vars(action), "prog": ""}
        except (KeyError, TypeError, ValueError):
            pass
    return squash(value).replace("``", "`")


def _first_paragraph(value: str | None) -> str:
    if not value:
        return ""
    lines: list[str] = []
    for line in value.strip().splitlines():
        if not line.strip():
            break
        lines.append(line.strip())
    return squash(" ".join(lines)).replace("``", "`")


def _value_of(action: argparse.Action) -> str:
    if isinstance(
        action,
        (
            argparse._StoreTrueAction,
            argparse._StoreFalseAction,
            argparse._StoreConstAction,
            argparse._CountAction,
            argparse.BooleanOptionalAction,
        ),
    ):
        return "flag"
    if action.choices:
        return " \\| ".join(f"`{c}`" for c in action.choices)
    kind = getattr(action.type, "__name__", None) if action.type is not None else "str"
    kind = {"Path": "path", "str": "text", "int": "integer", "float": "number"}.get(
        kind or "", "value"
    )
    if isinstance(action, argparse._AppendAction):
        return f"{kind}, repeatable"
    if action.nargs in ("*", "+") or isinstance(action.nargs, int):
        return f"{kind}, {'one or more' if action.nargs == '+' else 'several'}"
    if action.nargs == "?":
        return f"{kind}, optional"
    return kind


def _default_of(action: argparse.Action) -> str:
    default = action.default
    if default is None or default is argparse.SUPPRESS or isinstance(default, bool):
        return ""
    if isinstance(default, (list, tuple, dict)) and not default:
        return ""
    text = str(default)
    home = str(Path.home())
    if text.startswith(home):
        text = "~" + text[len(home) :]
    return f"`{text}`"


def _rows(parser: argparse.ArgumentParser) -> tuple[list[list[str]], list[list[str]]]:
    positional: list[list[str]] = []
    options: list[list[str]] = []
    for action in parser._actions:
        if isinstance(
            action, (argparse._HelpAction, argparse._SubParsersAction, argparse._VersionAction)
        ):
            continue
        help_text = cell(_text(action.help, action))
        if action.option_strings:
            names = ", ".join(f"`{s}`" for s in action.option_strings)
            if action.required:
                help_text = f"**Required.** {help_text}".strip()
            options.append([names, _value_of(action), _default_of(action), help_text or "—"])
        else:
            name = action.metavar if isinstance(action.metavar, str) else action.dest
            positional.append(
                [f"`{name}`", _value_of(action), _default_of(action), help_text or "—"]
            )
    return positional, options


def _subcommands(parser: argparse.ArgumentParser) -> list[tuple[str, str, argparse.ArgumentParser]]:
    out: list[tuple[str, str, argparse.ArgumentParser]] = []
    for action in parser._actions:
        if isinstance(action, argparse._SubParsersAction):
            helps = {a.dest: a.help for a in action._choices_actions}
            seen: set[int] = set()
            for name, sub in action.choices.items():
                if id(sub) in seen:  # an alias of a command already listed
                    continue
                seen.add(id(sub))
                out.append((name, _text(helps.get(name)), sub))
    return out


def _usage(
    command: str, positional: list[list[str]], options: list[list[str]], has_subcommands: bool
) -> str:
    parts = [command]
    if options:
        parts.append("[options]")
    for row in positional:
        name = row[0].strip("`")
        parts.append(f"[{name}]" if "optional" in row[1] else f"<{name}>")
    if has_subcommands:
        parts.append("<command> ...")
    return " ".join(parts)


def _render(command: str, parser: argparse.ArgumentParser, level: int, summary: str) -> list[str]:
    positional, options = _rows(parser)
    subs = _subcommands(parser)
    parts = [f"{'#' * level} `{command}`", ""]
    text = summary or _first_paragraph(parser.description)
    if text:
        text = text[0].upper() + text[1:]
        parts += [text if text.endswith((".", ":", "?", ")")) else text + ".", ""]
    parts += ["```text", _usage(command, positional, options, bool(subs)), "```", ""]
    if positional:
        parts += [table(["Argument", "Value", "Default", "Description"], positional), ""]
    if options:
        parts += [table(["Option", "Value", "Default", "Description"], options), ""]
    if subs:
        parts += [
            table(
                ["Command", "Does"],
                [[f"`{name}`", cell(helped) or "—"] for name, helped, _ in subs],
            ),
            "",
        ]
        for name, helped, sub in subs:
            parts += _render(f"{command} {name}", sub, min(level + 1, 4), helped)
    return parts


def build() -> str:
    from .common import DOCS

    parts = [
        "# Command-line reference",
        "",
        GENERATED_NOTE,
        "",
        "Every command, argument and option, read from the argument parsers. "
        "Options listed under a command go after that command's name; options "
        "listed under the program go before the command. Every program also "
        "accepts `-h` / `--help`.",
        "",
    ]
    index: list[list[str]] = []
    bodies: list[str] = []
    for command, module, entry, origin, guide in COMMANDS:
        parser = capture(module, entry)
        guide_link = f"[{guide}](../{guide})" if guide and (DOCS / guide).is_file() else "—"
        index.append([f"`{command}`", _ORIGIN[origin], guide_link])
        section = _render(command, parser, 2, "")
        section.insert(2, _ORIGIN[origin])
        section.insert(3, "")
        bodies.append("\n".join(section))
    parts += [table(["Program", "Where it comes from", "Guide"], index), ""]
    text = "\n".join(parts) + "\n" + "\n".join(bodies)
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
