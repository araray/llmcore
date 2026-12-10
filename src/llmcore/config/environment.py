"""Find ``LLMCORE_*`` environment variables that reach no setting.

The configuration loader maps a variable onto a key by its name. A name that
maps onto nothing is not rejected: the value is stored under a key nothing
reads, and the setting the user meant keeps its old value. ``LLMCORE_LOG_LEVEL``
is the usual example. It is stored as ``log_level`` at the top level, while the
setting is ``llmcore.log_level`` and is spelled ``LLMCORE_LLMCORE__LOG_LEVEL``.

``find_ignored_variables`` compares the configuration built with and without
the environment and reports the variables that only produced such a key. It
looks at names and key paths. It never reads, returns or logs a value.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from typing import Any

__all__ = ["IgnoredVariable", "find_ignored_variables", "is_read_directly"]

#: Variables the code reads from the environment itself, without the loader.
DIRECT_VARIABLES = frozenset(
    {
        "LLMCORE_CONFIG",
        "LLMCORE_CONFIG_PATH",
        "LLMCORE_DRIVE_CACHE",
        "LLMCORE_PROMPT_USAGE_PATH",
        "LLMCORE_STORAGE_SESSION_DB_URL",
        "LLMCORE_STORAGE_VECTOR_DB_URL",
        # llmcore.storage.observability.ObservabilityConfig.from_environment
        "LLMCORE_STORAGE_ENABLED",
        "LLMCORE_STORAGE_LOG_QUERIES",
        "LLMCORE_STORAGE_LOG_SLOW_QUERIES",
        "LLMCORE_STORAGE_SLOW_QUERY_THRESHOLD_SECONDS",
        "LLMCORE_STORAGE_INCLUDE_QUERY_PARAMS",
        "LLMCORE_STORAGE_METRICS_ENABLED",
        "LLMCORE_STORAGE_METRICS_BACKEND",
        "LLMCORE_STORAGE_METRICS_PREFIX",
        "LLMCORE_STORAGE_METRICS_PORT",
        "LLMCORE_STORAGE_EVENT_LOGGING_ENABLED",
        "LLMCORE_STORAGE_EVENT_RETENTION_DAYS",
        "LLMCORE_STORAGE_EVENT_TABLE_NAME",
        "LLMCORE_STORAGE_TRACING_ENABLED",
        "LLMCORE_STORAGE_TRACING_BACKEND",
        "LLMCORE_STORAGE_TRACING_ENDPOINT",
        "LLMCORE_STORAGE_TRACING_SERVICE_NAME",
        "LLMCORE_STORAGE_TRACING_SAMPLE_RATE",
    }
)

#: Prefixes of variables the code reads itself (the bridge's test switches).
DIRECT_PREFIXES = ("LLMCORE_BRIDGE_",)


@dataclass(frozen=True)
class IgnoredVariable:
    """One variable that was accepted and changed no setting.

    Attributes:
        name: The variable, for example ``LLMCORE_LOG_LEVEL``.
        read_as: The key the loader stored it under, for example ``log_level``.
        suggestion: The variable that sets the setting it resembles, when
            exactly one setting matches; otherwise ``None``.
        setting: The setting ``suggestion`` sets, for example
            ``llmcore.log_level``.
    """

    name: str
    read_as: str
    suggestion: str | None = None
    setting: str | None = None

    def describe(self) -> str:
        """One sentence for a log line. Names and key paths only."""
        text = (
            f"Environment variable {self.name} is set but changes no setting: "
            f"it was read as '{self.read_as}', which nothing uses."
        )
        if self.suggestion:
            text += f" To set {self.setting}, use {self.suggestion}."
        return text


def is_read_directly(name: str) -> bool:
    """True for a variable the code reads itself, so the loader's view of it does not matter."""
    upper = name.upper()
    return upper in DIRECT_VARIABLES or upper.startswith(DIRECT_PREFIXES)


def _flat(data: Mapping[str, Any], prefix: str = "") -> dict[str, Any]:
    out: dict[str, Any] = {}
    for key, value in data.items():
        path = f"{prefix}.{key}" if prefix else str(key)
        if isinstance(value, Mapping) and value:
            out.update(_flat(value, path))
        else:
            out[path] = value
    return out


def _sections(data: Mapping[str, Any], prefix: str = "") -> set[str]:
    out: set[str] = set()
    for key, value in data.items():
        if isinstance(value, Mapping):
            path = f"{prefix}.{key}" if prefix else str(key)
            out.add(path)
            out |= _sections(value, path)
    return out


def _tables_of_tables(data: Mapping[str, Any], prefix: str = "") -> set[str]:
    """Sections that hold only named sub-tables, such as ``providers``.

    A plain value stored directly in one of them is not a setting. It is what
    a mis-split name leaves behind: ``providers.box_a_timeout`` when
    ``providers.box_a.timeout`` was meant.
    """
    out: set[str] = set()
    for key, value in data.items():
        if isinstance(value, Mapping):
            path = f"{prefix}.{key}" if prefix else str(key)
            if value and all(isinstance(item, Mapping) for item in value.values()):
                out.add(path)
            out |= _tables_of_tables(value, path)
    return out


def _token(text: str) -> str:
    """A name or key path reduced to lower-case words joined by one underscore."""
    return re.sub(r"[._]+", "_", text.lower()).strip("_")


def _variable(prefix: str, setting: str, separator: str) -> str:
    return f"{prefix}_" + separator.join(part.upper() for part in setting.split("."))


def _suggest(
    token: str,
    name: str,
    prefix: str,
    settings: Mapping[str, Any],
    sections: set[str],
    containers: set[str],
) -> tuple[str | None, str | None]:
    """The variable that sets the setting ``token`` resembles: ``(variable, setting)``."""
    # A setting with a value: two underscores between levels always reach it.
    exact = [key for key in settings if _token(key) == token]
    tail = [key for key in settings if _token(key).endswith("_" + token)]
    for matches in (exact, tail):
        if len(matches) == 1:
            candidate = _variable(prefix, matches[0], "__")
            if candidate.upper() != name.upper():
                return candidate, matches[0]
        if matches:
            return None, None  # several settings match; do not guess

    # A key with no value yet, inside a section that exists: one underscore
    # between levels, which the loader splits at the section.
    owners = sorted(
        (
            section
            for section in sections
            if section not in containers and token.startswith(_token(section) + "_")
        ),
        key=len,
        reverse=True,
    )
    if owners:
        section = owners[0]
        key = token[len(_token(section)) + 1 :]
        candidate = _variable(prefix, f"{section}.{key}", "_")
        if candidate.upper() != name.upper():
            return candidate, f"{section}.{key}"
    return None, None


def find_ignored_variables(
    with_environment: Mapping[str, Any],
    without_environment: Mapping[str, Any],
    names: Iterable[str],
    prefix: str = "LLMCORE",
) -> list[IgnoredVariable]:
    """Report the variables that were stored under a key nothing reads.

    Args:
        with_environment: The configuration as loaded, without caller overrides.
        without_environment: The same configuration loaded with the
            environment left out.
        names: The names of the environment variables that carry ``prefix``.
        prefix: The prefix, without the trailing underscore.

    Returns:
        One entry for each ignored variable, sorted by name. A variable that
        set a real key, that repeats a value already in effect, or that the
        code reads itself is not reported.
    """
    base = _flat(without_environment)
    loaded = _flat(with_environment)
    sections = _sections(without_environment)
    containers = _tables_of_tables(without_environment)

    stray: dict[str, str] = {}
    applied: set[str] = set()
    for path, value in loaded.items():
        if path in base:
            if base[path] != value:
                applied.add(_token(path))
            continue
        parent = path.rpartition(".")[0]
        if parent not in sections or parent in containers:
            stray[_token(path)] = path
        else:
            applied.add(_token(path))
    # Two spellings of one setting, one that works and one that does not,
    # reduce to the same words and cannot be told apart by name. The setting
    # was set, so neither is reported.
    for token in applied:
        stray.pop(token, None)

    marker = prefix.rstrip("_").upper() + "_"
    found: list[IgnoredVariable] = []
    for name in sorted(set(names)):
        upper = name.upper()
        if not upper.startswith(marker) or is_read_directly(name):
            continue
        token = _token(upper[len(marker) :])
        path = stray.get(token)
        if path is None:
            continue
        suggestion, setting = _suggest(token, name, marker.rstrip("_"), base, sections, containers)
        found.append(IgnoredVariable(name, path, suggestion, setting))
    return found
