"""Caller-owned admission for a resolved non-streaming provider attempt."""

from __future__ import annotations

import inspect
from contextlib import AbstractAsyncContextManager
from typing import Any, Protocol

from llmcore.exceptions import LLMCoreError


class RequestScheduleError(LLMCoreError):
    """Admission or release failed in the caller's schedule. Stop this request."""

    retryable = False


class RequestSchedule(Protocol):
    def slot(self, provider: str, model: str) -> AbstractAsyncContextManager[None]: ...


async def call_provider(
    provider: Any, *, schedule: RequestSchedule | None, model: str, instance: str | None = None, **kwargs: Any
) -> Any:
    """Hold the slot through the complete provider reply, including mapped errors."""
    if schedule is None:
        return await provider.chat_completion(model=model, **kwargs)
    method = provider.chat_completion
    if "disable_sdk_retries" in inspect.signature(method).parameters:
        kwargs["disable_sdk_retries"] = True
    provider_error = None
    try:
        async with schedule.slot(instance or provider.get_name(), model):
            try:
                return await method(model=model, **kwargs)
            except Exception as exc:
                provider_error = exc
                raise
    except Exception as exc:
        if exc is provider_error:
            raise
        raise RequestScheduleError(f"Request scheduling failed: {exc}") from exc
