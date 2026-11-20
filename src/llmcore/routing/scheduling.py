"""Caller-owned admission for a resolved non-streaming provider attempt."""

from __future__ import annotations

import inspect
from contextlib import AbstractAsyncContextManager
from typing import Any, Protocol


class RequestSchedule(Protocol):
    def slot(self, provider: str, model: str) -> AbstractAsyncContextManager[None]: ...


async def call_provider(
    provider: Any, *, schedule: RequestSchedule | None, model: str, **kwargs: Any
) -> Any:
    """Hold the slot through the complete provider reply, including mapped errors."""
    if schedule is None:
        return await provider.chat_completion(model=model, **kwargs)
    method = provider.chat_completion
    if "disable_sdk_retries" in inspect.signature(method).parameters:
        kwargs["disable_sdk_retries"] = True
    async with schedule.slot(provider.get_name(), model):
        return await method(model=model, **kwargs)
