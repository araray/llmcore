"""Caller-owned admission for a resolved provider attempt."""

from __future__ import annotations

import asyncio
import inspect
from collections.abc import Callable
from contextlib import AbstractAsyncContextManager, aclosing, asynccontextmanager, nullcontext
from dataclasses import replace
from typing import Any, Protocol

from llmcore.context.recovery import (
    ContextRecovery, ContextRecoveryDispatch, ContextRetryRefused, supports_recovery_dispatch,
)
from llmcore.exceptions import RequestScheduleError
from llmcore.providers.base import adapter_name
from llmcore.routing.http_observation import ScheduledChatRequest
from llmcore.routing.observations import ObservationRequest
from llmcore.routing.reservations import SpendUnconfirmed


class RequestSchedule(Protocol):
    """Admit the resolved provider attempt.

    A schedule may also implement async `pool_cooldowns(instances)` and return
    a mapping from configured instance names to Unix-second deadlines.
    Guarded pools use those deadlines for ordering. The slot remains authoritative.
    """

    def slot(self, provider: str, model: str) -> AbstractAsyncContextManager[None]: ...


@asynccontextmanager
async def _resolved_slot(schedule: RequestSchedule, provider: str, model: str):
    entered = False
    body_error = None
    try:
        async with schedule.slot(provider, model):
            entered = True
            try:
                yield
            except BaseException as exc:
                body_error = exc
                raise
    except Exception as exc:
        if exc is body_error:
            raise
        raise RequestScheduleError(f"Request scheduling failed: {exc}", during_release=entered) from exc
    if body_error is not None:
        # A schedule can observe a transport failure but cannot turn it into success.
        raise body_error


async def _scheduled_stream(source, schedule: RequestSchedule, provider: str, model: str):
    async with _resolved_slot(schedule, provider, model):
        async with aclosing(source):
            async for chunk in source:
                yield chunk


async def _scheduled_recorded_stream(invoke, schedule, provider, model, observation, native_request):
    async with _resolved_slot(schedule, provider, model):
        # The adapter may open HTTP during either invocation or iteration.
        with native_request.scope() if native_request is not None else nullcontext():
            source = await invoke()
            if observation is not None:
                observation.emit("stream_opened")
                observation.emit("stream_consumed")
            async with aclosing(source):
                async for chunk in source:
                    yield chunk


async def call_provider(
    provider: Any, *, schedule: RequestSchedule | None, model: str, instance: str | None = None,
    observations: ObservationRequest | None = None, observed_context: Any = None,
    context_recovery: ContextRecovery | None = None, deferred_stream_open: bool = False,
    scheduled_request: ScheduledChatRequest | None = None, before_dispatch: Callable[[], None] | None = None,
    **kwargs: Any,
) -> Any:
    """Hold the slot through the complete provider reply, including mapped errors."""
    method = provider.chat_completion
    stream = bool(kwargs.get("stream"))
    if context_recovery is not None:
        native = instance and supports_recovery_dispatch(provider, model, stream=stream)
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
                tuple(message.id for message in kwargs["context"]) if context_recovery.image_limits else (),
                reserved_response_tokens=observed_context.reserved_response_tokens or 0,
                mandatory_input_tokens=observed_context.mandatory_input_tokens,
            )
        elif (context_recovery.retry_after or context_recovery.target or context_recovery.image_limits
              or context_recovery.checks_input_limit):
            raise ContextRetryRefused("The rejected route can no longer supply native retry evidence")
    if schedule is None and observations is None:
        if before_dispatch is not None:
            before_dispatch()
        return await method(model=model, **kwargs)
    if schedule is not None and "disable_sdk_retries" in inspect.signature(method).parameters:
        kwargs["disable_sdk_retries"] = True
    observation = observations.begin(adapter_name(provider), instance, model, streaming=stream) if observations else None
    if stream and schedule is not None and not deferred_stream_open and kwargs.get("guarded_attempt") is None:
        raise RequestScheduleError("Streaming schedules require a lazy guarded provider attempt")

    async def invoke():
        if before_dispatch is not None:
            before_dispatch()
        if observation is not None:
            supports_http = getattr(provider, "supports_chat_http_observation", False) is True
            observation.enter_adapter(
                kwargs.get("context"), kwargs.get("tools"), observed_context,
                supports_http=supports_http,
            )
            if observation.http_capture is not None:
                kwargs["http_capture"] = observation.http_capture
            if guarded := kwargs.get("guarded_attempt"):
                kwargs["guarded_attempt"] = replace(guarded, observation=observation)
        reply = await method(model=model, **kwargs)
        if observation is not None and not stream:
            observation.received(reply)
        return reply

    if deferred_stream_open:
        return _scheduled_recorded_stream(
            invoke, schedule, instance or provider.get_name(), model, observation, scheduled_request,
        )

    try:
        if schedule is None or stream:
            # The guarded adapter only prepares the iterator here. The first
            # pull acquires the slot before it can reserve spend or open HTTP.
            result = await invoke()
        else:
            async with _resolved_slot(schedule, instance or provider.get_name(), model):
                result = await invoke()
                if observation is not None:
                    observation.emit("schedule_releasing")
    except asyncio.CancelledError:
        if observation is not None:
            observation.finish("cancelled")
        raise
    except RequestScheduleError as exc:
        if observation is not None:
            observation.finish("schedule_release_failed" if exc.during_release else "schedule_denied")
        raise
    except Exception as exc:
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
        if stream:
            observation.emit("stream_opened")
        else:
            observation.finish("returned")
    if stream and schedule is not None:
        return _scheduled_stream(result, schedule, instance or provider.get_name(), model)
    return result
