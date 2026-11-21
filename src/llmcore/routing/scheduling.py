"""Caller-owned admission for a resolved non-streaming provider attempt."""

from __future__ import annotations

import asyncio
import inspect
from contextlib import AbstractAsyncContextManager
from dataclasses import replace
from typing import Any, Protocol

from llmcore.context.recovery import ContextRecovery, ContextRecoveryDispatch, ContextRetryRefused
from llmcore.exceptions import LLMCoreError
from llmcore.providers.base import adapter_name
from llmcore.routing.observations import ObservationRequest
from llmcore.routing.reservations import SpendUnconfirmed


class RequestScheduleError(LLMCoreError):
    """Admission or release failed in the caller's schedule. Stop this request."""

    retryable = False


class RequestSchedule(Protocol):
    def slot(self, provider: str, model: str) -> AbstractAsyncContextManager[None]: ...


async def call_provider(
    provider: Any, *, schedule: RequestSchedule | None, model: str, instance: str | None = None,
    observations: ObservationRequest | None = None, observed_context: Any = None,
    context_recovery: ContextRecovery | None = None, **kwargs: Any,
) -> Any:
    """Hold the slot through the complete provider reply, including mapped errors."""
    method = provider.chat_completion
    if context_recovery is not None:
        native = instance and "context_recovery" in inspect.signature(method).parameters
        if native:
            media = tuple(
                (index, message)
                for index, message in enumerate(kwargs["context"])
                if any(value for key, value in message.metadata.items()
                       if key.startswith("inline_") or key == "content_parts")
            ) if context_recovery.target else ()
            kwargs["context_recovery"] = ContextRecoveryDispatch(
                context_recovery, adapter_name(provider), instance, model,
                observed_context.max_tokens_for_model,
                (observed_context.reserved_response_tokens or 0) + (observed_context.safety_margin_tokens or 0),
                media,
            )
        elif context_recovery.retry_after or context_recovery.target:
            raise ContextRetryRefused("The rejected route can no longer supply native retry evidence")
    if schedule is None and observations is None:
        return await method(model=model, **kwargs)
    if schedule is not None and "disable_sdk_retries" in inspect.signature(method).parameters:
        kwargs["disable_sdk_retries"] = True
    stream = bool(kwargs.get("stream"))
    observation = observations.begin(adapter_name(provider), instance, model, streaming=stream) if observations else None
    entered = False
    provider_error = None
    result = None

    async def invoke():
        nonlocal entered, provider_error
        entered = True
        if observation is not None:
            observation.enter_adapter(kwargs.get("context"), kwargs.get("tools"), observed_context)
            if guarded := kwargs.get("guarded_attempt"):
                kwargs["guarded_attempt"] = replace(guarded, observation=observation)
        try:
            reply = await method(model=model, **kwargs)
        except Exception as exc:
            provider_error = exc
            raise
        if observation is not None and not stream:
            observation.received(reply)
        return reply

    try:
        if schedule is None:
            result = await invoke()
        else:
            async with schedule.slot(instance or provider.get_name(), model):
                result = await invoke()
    except asyncio.CancelledError:
        if observation is not None:
            observation.finish("cancelled")
        raise
    except Exception as exc:
        if schedule is None or exc is provider_error:
            if observation is not None:
                if observation.denied:
                    outcome = "budget_denied"
                elif observation.reservation_id or isinstance(exc, SpendUnconfirmed):
                    outcome = "unconfirmed"
                else:
                    outcome = "failed"
                observation.finish(outcome, exc)
            raise
        if observation is not None:
            observation.finish("schedule_release_failed" if entered else "schedule_denied")
        raise RequestScheduleError(f"Request scheduling failed: {exc}") from exc
    if observation is not None:
        if stream:
            observation.emit("stream_opened")
        else:
            observation.finish("returned")
    return result
