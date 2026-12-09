# src/llmcore/config/dotenv_guard.py
"""Keep ``load_dotenv_file=False`` true with confy releases before 0.4.3.

confy 0.4.2 wraps every nested table of a configuration in a new ``Config``
that is built with the default ``load_dotenv_file=True``. Each of these
searches for a ``.env`` file from the current directory upward and loads it.
The switch on the outer object is therefore undone as soon as the
configuration has one nested table, and again later, whenever a section is
read or assigned. confy 0.4.3 wraps nested tables with
``Config._from_mapping``, which loads nothing.

For the older releases this module gives nested tables the behaviour of 0.4.3:
the search for a ``.env`` file finds nothing when the ``Config`` that runs it
was built by confy itself. A ``Config`` built by any other caller searches as
before and follows its own ``load_dotenv_file``, so a host application that
uses confy for its own configuration still gets its ``.env`` file.

The guard replaces one name in ``confy.loader`` (``find_dotenv``) for the rest
of the process. It is installed only when a caller asks for
``load_dotenv_file=False`` and the installed confy needs it. When llmcore
requires confy 0.4.3 or later, delete this module and its call in ``api.py``.
"""

from __future__ import annotations

import logging
import sys
import threading
from types import ModuleType
from typing import Any

logger = logging.getLogger(__name__)

_MARK = "_llmcore_nested_dotenv_guard"
_lock = threading.Lock()


def isolates_nested_tables(loader: ModuleType) -> bool:
    """Whether this confy keeps ``.env`` loading out of nested tables by itself."""
    return hasattr(getattr(loader, "Config", None), "_from_mapping")


def _built_by_the_loader(loader_file: str) -> bool:
    """Whether the ``Config`` being constructed was created by confy's own code.

    Walks up the stack to the nearest ``Config.__init__`` and looks at its
    caller. confy wraps nested tables from functions of the same module
    (``_wrap_nested_items``, ``get``, ``__setattr__``, ``set_by_dot``). Any
    other caller is building a configuration of its own.
    """
    frame: Any = sys._getframe(2)  # the caller of the replaced find_dotenv
    while frame is not None:
        code = frame.f_code
        if code.co_name == "__init__" and code.co_filename == loader_file:
            caller = frame.f_back
            return caller is not None and caller.f_code.co_filename == loader_file
        frame = frame.f_back
    return False


def keep_dotenv_out_of_nested_tables(loader: ModuleType | None = None) -> bool:
    """Install the guard when the installed confy needs it.

    Args:
        loader: The ``confy.loader`` module. Imported when omitted; a
            parameter so that the guard can be tested against a stand-in.

    Returns:
        ``True`` when the guard is in place after the call, ``False`` when
        this confy does not need it (0.4.3 or later, or python-dotenv is not
        installed, in which case confy loads no file at all).
    """
    if loader is None:
        import confy.loader as loader  # type: ignore[no-redef]
    assert loader is not None
    if isolates_nested_tables(loader):
        return False

    with _lock:
        original = getattr(loader, "find_dotenv", None)
        if original is None:
            return False
        if getattr(original, _MARK, False):
            return True
        loader_file = loader.Config.__init__.__code__.co_filename

        def find_dotenv(*args: Any, **kwargs: Any) -> str:
            if _built_by_the_loader(loader_file):
                return ""
            return original(*args, **kwargs)

        setattr(find_dotenv, _MARK, True)
        loader.find_dotenv = find_dotenv  # type: ignore[attr-defined]

    logger.info(
        "This confy release loads the .env file again for every nested table. "
        "llmcore turned that off for nested tables in this process, because "
        "load_dotenv_file=False was requested. confy 0.4.3 or later does not need it."
    )
    return True
