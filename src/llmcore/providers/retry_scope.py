# src/llmcore/providers/retry_scope.py
"""Who retries a failed request.

Three layers can retry the same request: the vendor's SDK client (two retries
by default), ``ProviderManager.chat_completion_with_retry`` (the
``[llmcore] provider_retry_*`` policy) and the router (one more attempt at the
same target). Left alone they multiply: a target that kept answering 503 was
sent six requests by a pool before the router moved on.

The rule here is that one layer owns the retries of a call. A layer that
retries enters :func:`caller_owns_retries` around its attempts. While the block
runs, the layers below it make a single attempt: an SDK client built with
:func:`retry_aware` reports ``max_retries == 0``, and a provider with a retry
loop of its own reads :func:`sdk_retries_suspended`.

A call made outside any such block, for example a host that calls
``provider.chat_completion`` directly, is unchanged: the SDK retries as it is
configured to.

The scope is a context variable, so it applies to the current task only and
concurrent calls do not see each other's.
"""

from __future__ import annotations

import functools
from collections.abc import Awaitable, Callable, Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from typing import Any, TypeVar

_CALLER_OWNS_RETRIES: ContextVar[bool] = ContextVar("llmcore_caller_owns_retries", default=False)

_STORED = "_llmcore_configured_max_retries"
_AWARE_CLASSES: dict[type, type] = {}

T = TypeVar("T")


@contextmanager
def caller_owns_retries() -> Iterator[None]:
    """Inside the block, the layers below make one attempt per request."""
    token = _CALLER_OWNS_RETRIES.set(True)
    try:
        yield
    finally:
        _CALLER_OWNS_RETRIES.reset(token)


def sdk_retries_suspended() -> bool:
    """True while a caller owns the retries of the current call."""
    return _CALLER_OWNS_RETRIES.get()


def owns_retries(func: Callable[..., Awaitable[T]]) -> Callable[..., Awaitable[T]]:
    """Decorator: the coroutine function owns the retries of the calls it makes."""

    @functools.wraps(func)
    async def wrapper(*args: Any, **kwargs: Any) -> T:
        with caller_owns_retries():
            return await func(*args, **kwargs)

    return wrapper


def retry_aware(client_cls: Any) -> Any:
    """Return ``client_cls`` with a ``max_retries`` that stands down for an owner.

    The OpenAI and Anthropic SDK clients read ``self.max_retries`` each time
    they send a request. The returned subclass stores the configured number and
    reports zero while :func:`sdk_retries_suspended` is true. ``with_options``
    and ``copy`` keep the subclass.

    Anything that is not such a client class, for example the stand-in a test
    patches in, is returned as it is.
    """
    if not isinstance(client_cls, type) or not hasattr(client_cls, "with_options"):
        return client_cls
    aware = _AWARE_CLASSES.get(client_cls)
    if aware is None:

        def _get(self: Any) -> int:
            return 0 if _CALLER_OWNS_RETRIES.get() else self.__dict__.get(_STORED, 0)

        def _set(self: Any, value: int) -> None:
            self.__dict__[_STORED] = value

        aware = type(
            client_cls.__name__,
            (client_cls,),
            {
                "max_retries": property(_get, _set),
                "__module__": client_cls.__module__,
                "__qualname__": client_cls.__qualname__,
                "__doc__": client_cls.__doc__,
            },
        )
        _AWARE_CLASSES[client_cls] = aware
    return aware
