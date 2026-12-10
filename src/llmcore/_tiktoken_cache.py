"""Read tiktoken vocabularies without invoking its downloader."""

from __future__ import annotations

import hashlib
import logging
import os
import tempfile
from functools import lru_cache
from pathlib import Path
from types import FunctionType
from typing import Any

logger = logging.getLogger(__name__)


def cached_encoding(name: str) -> Any | None:
    """Return an in-memory or verified disk encoding, or fall back on a miss."""
    try:
        from tiktoken.registry import ENCODINGS

        if (encoding := ENCODINGS.get(name)) is not None:
            return encoding
        directory = os.environ.get("TIKTOKEN_CACHE_DIR", os.environ.get("DATA_GYM_CACHE_DIR"))
        if directory == "":
            return None
        cache = Path(directory) if directory is not None else Path(tempfile.gettempdir(), "data-gym-cache")
        return _load_builtin(name, cache.absolute())
    except (ImportError, OSError, KeyError, ValueError):
        # Misses aren't cached. An operator can warm the disk cache separately
        # and later calls can use it without restarting the llmcore process.
        return None
    except Exception as exc:
        logger.debug("Could not load cached tiktoken encoding %s (%s)", name, type(exc).__name__)
        return None


@lru_cache(maxsize=8)
def _load_builtin(name: str, cache: Path) -> Any:
    from tiktoken import Encoding, load
    from tiktoken_ext import openai_public

    constructors = openai_public.ENCODING_CONSTRUCTORS
    if name not in constructors:
        raise KeyError(name)

    def read_cached(blobpath: str, expected_hash: str | None = None) -> bytes:
        cache_key = hashlib.sha1(blobpath.encode(), usedforsecurity=False).hexdigest()
        contents = (cache / cache_key).read_bytes()
        if expected_hash is None or not load.check_hash(contents, expected_hash):
            raise ValueError("Cached vocabulary lacks a matching tiktoken digest")
        return contents

    # Keep the installed tiktoken version's regexes, special tokens, checksums
    # and parsers. Bind its built-in constructors to a private cache-only
    # reader so unrelated code in the process retains its own loader.
    loaders = {**vars(load), "read_file_cached": read_cached, "read_file": read_cached}
    builders = {**vars(openai_public)}
    for name_in_loader in ("load_tiktoken_bpe", "data_gym_to_mergeable_bpe_ranks"):
        builders[name_in_loader] = _bind(getattr(load, name_in_loader), loaders)
    local_constructors = {}
    for encoding_name, constructor in constructors.items():
        local = _bind(constructor, builders)
        builders[constructor.__name__] = local
        local_constructors[encoding_name] = local
    return Encoding(**local_constructors[name]())


def _bind(function: FunctionType, scope: dict[str, Any]) -> FunctionType:
    bound = FunctionType(function.__code__, scope, function.__name__, function.__defaults__, function.__closure__)
    bound.__kwdefaults__ = function.__kwdefaults__
    return bound
