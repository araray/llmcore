"""Regenerate the reference pages in ``docs/reference/``.

python -m tools.docgen            # write the pages
python -m tools.docgen --check    # fail if a committed page is stale
"""

from __future__ import annotations

import argparse
import difflib
import pathlib
import sys

from . import build_all
from .common import OUT_DIR


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m tools.docgen", description=__doc__)
    parser.add_argument(
        "--check",
        action="store_true",
        help="verify the committed pages match the source; write nothing",
    )
    parser.add_argument("--out", default=None, help="write somewhere other than docs/reference")
    args = parser.parse_args(argv)

    out_dir = pathlib.Path(args.out) if args.out else OUT_DIR
    pages = build_all()

    if args.check:
        stale = 0
        for name, text in pages.items():
            path = out_dir / name
            current = path.read_text(encoding="utf-8") if path.is_file() else ""
            if current == text:
                continue
            stale += 1
            print(f"stale: {path}", file=sys.stderr)
            diff = difflib.unified_diff(
                current.splitlines(), text.splitlines(), "committed", "generated", lineterm="", n=1
            )
            for line in list(diff)[:40]:
                print("  " + line, file=sys.stderr)
        if stale:
            print("Run `python -m tools.docgen` and commit the result.", file=sys.stderr)
            return 1
        print(f"{len(pages)} reference pages are current.")
        return 0

    out_dir.mkdir(parents=True, exist_ok=True)
    for name, text in pages.items():
        path = out_dir / name
        changed = not path.is_file() or path.read_text(encoding="utf-8") != text
        path.write_text(text, encoding="utf-8")
        print(f"{'wrote' if changed else 'unchanged'}  {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
