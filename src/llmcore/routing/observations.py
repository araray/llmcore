"""Call-local metadata for resolved provider attempts and visible SDK dispatches."""

from __future__ import annotations

import asyncio
import inspect
import re
import time
import uuid
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Literal

from llmcore.exceptions import ProviderError, RequestScheduleError
from llmcore.routing.context_manifest import (
    AttemptContextPolicy,
    ContextManifest,
    ContextPacking,
    capture_context,
    capture_context_packing,
)
from llmcore.routing.http_observation import HttpCapture
from llmcore.routing.reservations import SpendUnconfirmed

Phase = Literal[
    "resolved", "adapter_entered", "budget_denied", "sdk_entered", "sdk_returned",
    "stream_opened", "stream_consumed", "finished",
]
Outcome = Literal[
    "returned", "failed", "cancelled", "closed", "schedule_denied", "schedule_release_failed",
    "budget_denied", "unconfirmed",
]


@dataclass(frozen=True, slots=True)
class AttemptObservation:
    """Metadata from a named boundary, without prompts, tool arguments or wire bodies."""

    request_id: str
    attempt_id: str
    ordinal: int
    sequence: int
    phase: Phase
    elapsed_ns: int
    provider: str | None
    configured_instance: str | None
    model: str | None
    requested_pool: str | None
    streaming: bool
    dropped_before: int
    messages: int | None = None
    tools: int | None = None
    reported_model: str | None = None
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    cached_prompt_tokens: int | None = None
    reservation_id: str | None = None
    status_code: int | None = None
    chunks: int | None = None
    outcome: Outcome | None = None
    context_manifest: ContextManifest | None = None
    required_input_tokens: int | None = None
    available_input_tokens: int | None = None
    required_context_source: Literal["history_handoff", "request_guidance"] | None = None
    destination_revision: str | None = None
    http_observation: Literal["enabled", "unsupported"] | None = None
    context_packing: ContextPacking | None = None


AttemptObserver = Callable[[AttemptObservation], bool | None]


def _label(value):
    # These are configured route identifiers, not URLs or arbitrary provider text.
    if isinstance(value, str) and re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_.:/@+#-]{0,199}", value) and "://" not in value:
        return value
    return None


def _count(value):
    return value if type(value) is int and 0 <= value <= 2**63 - 1 else None


class ObservationRequest:
    """Owned by one public call, with no registration or cross-call caches."""

    def __init__(
        self, observer: AttemptObserver, pool: str | None,
        context_policy: AttemptContextPolicy | None = None,
    ):
        self.observer = observer
        self.pool = _label(pool)
        self.context_policy = context_policy
        self.id = uuid.uuid4().hex
        self.started_ns = time.monotonic_ns()
        self.sequence = self.ordinal = self.dropped = 0
        self.latest: ResolvedObservation | None = None

    def begin(self, provider, instance, model, *, streaming):
        self.ordinal += 1
        self.latest = ResolvedObservation(
            self, self.ordinal, _label(provider), _label(instance), _label(model), streaming,
        )
        self.latest.emit("resolved")
        return self.latest

    def reject_required_context(self, provider, instance, model, *, streaming, error):
        attempt = self.begin(provider, instance, model, streaming=streaming)
        attempt.emit(
            "finished", outcome="failed",
            required_input_tokens=_count(error.required_input), available_input_tokens=_count(error.available_input),
            required_context_source=error.source if error.source in {"history_handoff", "request_guidance"} else None,
        )

    def publish(self, phase, attempt, **fields):
        self.sequence += 1
        event = AttemptObservation(
            self.id, attempt.id, attempt.ordinal, self.sequence, phase,
            time.monotonic_ns() - self.started_ns, attempt.provider, attempt.instance, attempt.model,
            self.pool, attempt.streaming, self.dropped, destination_revision=attempt.destination_revision, **fields,
        )
        try:
            accepted = self.observer(event)
            if inspect.iscoroutine(accepted):
                accepted.close()
                self.dropped += 1
            elif accepted is False:
                self.dropped += 1
        except (Exception, asyncio.CancelledError):
            # The synchronous consumer cannot alter a result or a provider error.
            self.dropped += 1


class ResolvedObservation:
    def __init__(self, request, ordinal, provider, instance, model, streaming):
        self.request = request
        self.id = uuid.uuid4().hex
        self.ordinal = ordinal
        self.provider, self.instance, self.model = provider, instance, model
        self.streaming = streaming
        self.chunks = 0
        self.reservation_id = None
        self.destination_revision = None
        self.denied = False
        self.reported_model = None
        self.prompt_tokens = self.completion_tokens = self.cached_prompt_tokens = None
        self.http_capture: HttpCapture | None = None

    def emit(self, phase, **fields):
        self.request.publish(phase, self, **fields)

    def enter_adapter(self, context, tools, details=None, *, supports_http=False):
        manifest = None
        packing = None
        http_observation = None
        if (policy := self.request.context_policy) is not None:
            if policy.capture_manifest:
                try:
                    manifest = capture_context(policy, context, tools, details)
                except Exception:
                    # Interpreting optional evidence must not disrupt the provider call.
                    pass
            if policy.capture_preparation:
                try:
                    packing = capture_context_packing(context, details, manifest=manifest)
                except Exception:
                    pass
            if policy.http_observer is not None:
                http_observation = "enabled" if supports_http else "unsupported"
                if supports_http:
                    self.http_capture = HttpCapture(
                        self.request.id, self.id, self.request.started_ns, policy.key, policy.http_observer,
                        policy.http_body_observer, policy.http_progress_observer,
                    )
        self.emit(
            "adapter_entered",
            messages=len(context) if isinstance(context, (list, tuple)) else None,
            tools=len(tools) if isinstance(tools, (list, tuple)) else 0 if tools is None else None,
            context_manifest=manifest,
            context_packing=packing,
            http_observation=http_observation,
        )

    def reserve(self, reservation_id, *, denied=False):
        self.reservation_id = reservation_id
        self.denied = denied
        if self.http_capture is not None and not denied:
            self.http_capture.reservation_id = reservation_id
        self.emit("budget_denied" if denied else "sdk_entered", reservation_id=reservation_id)

    def received(self, response, *, sdk=False):
        if isinstance(response, dict):
            if reported := _label(response.get("model")):
                self.reported_model = reported
            usage = response.get("usage")
            if isinstance(usage, dict):
                details = usage.get("prompt_tokens_details")
                cached = details.get("cached_tokens") if isinstance(details, dict) else None
                if cached is None:
                    cached = usage.get("prompt_cache_hit_tokens", usage.get("cache_read_input_tokens"))
                for name, value in (
                    ("prompt_tokens", usage.get("prompt_tokens", usage.get("input_tokens"))),
                    ("completion_tokens", usage.get("completion_tokens", usage.get("output_tokens"))),
                    ("cached_prompt_tokens", cached),
                ):
                    if (count := _count(value)) is not None:
                        setattr(self, name, count)
        if sdk:
            self.emit("sdk_returned", reservation_id=self.reservation_id, **self._response_fields())

    def _response_fields(self):
        return {
            "reported_model": self.reported_model, "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens, "cached_prompt_tokens": self.cached_prompt_tokens,
        }

    def finish(self, outcome: Outcome, error: BaseException | None = None):
        if isinstance(error, SpendUnconfirmed):
            error = error.provider_error
        status = error.status_code if isinstance(error, ProviderError) else None
        self.emit(
            "finished", outcome=outcome, reservation_id=self.reservation_id,
            status_code=status if type(status) is int and 100 <= status <= 599 else None,
            chunks=self.chunks if self.streaming else None,
            **self._response_fields(),
        )

    def observe_chunk(self, chunk):
        self.chunks += 1
        self.received(chunk)

    @contextmanager
    def consume_stream(self) -> Iterator[None]:
        self.emit("stream_consumed")
        try:
            yield
        except GeneratorExit:
            self.finish("closed")
            raise
        except asyncio.CancelledError:
            self.finish("cancelled")
            raise
        except RequestScheduleError as exc:
            self.finish("schedule_release_failed" if exc.during_release else "schedule_denied")
            raise
        except BaseException as exc:
            outcome = "budget_denied" if self.denied else "unconfirmed" if self.reservation_id else "failed"
            self.finish(outcome, exc)
            raise
        else:
            self.finish("returned")
