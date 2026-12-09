"""Generate the reference pages under ``docs/reference/`` from the source.

    python -m tools.docgen            # write the pages
    python -m tools.docgen --check    # fail if a committed page is stale

Three pages are generated: ``api.md`` (the public Python surface),
``providers.md`` (every provider name and what the code declares about it) and
``cli.md`` (every command and option). They are committed so they can be read
on GitHub and by tools that only see the repository; a test regenerates them
and fails when they differ, so they cannot drift from the code.
"""

from __future__ import annotations

from collections.abc import Callable

from . import api, cli, providers

#: File name under ``docs/reference/`` and the function that builds its text.
PAGES: dict[str, Callable[[], str]] = {
    "api.md": api.build,
    "providers.md": providers.build,
    "cli.md": cli.build,
}


def build_all() -> dict[str, str]:
    """Return ``{file name: text}`` for every generated page."""
    return {name: build() for name, build in PAGES.items()}


__all__ = ["PAGES", "build_all"]
