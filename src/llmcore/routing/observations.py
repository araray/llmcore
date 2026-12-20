"""Call-local metadata for resolved provider attempts and visible SDK dispatches."""

from __future__ import annotations

import asyncio
import inspect
import re
import sys
import time
import uuid
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Literal

from llmcore.context.native_input import PreparedNativeInput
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
from llmcore.usage import reported_cache_read_tokens, reported_reasoning_tokens

Phase = Literal[
    "resolved", "adapter_entered", "budget_denied", "sdk_entered", "sdk_returned",
    "stream_opened", "stream_consumed", "schedule_releasing", "finished", "native_input_prepared",
]
Outcome = Literal[
    "returned", "failed", "cancelled", "closed", "schedule_denied", "schedule_release_failed",
    "budget_denied", "unconfirmed",
]
_TimeoutScope = Literal["connect", "pool", "write", "read"]
_ConnectionScope = Literal["connect", "read", "write", "close", "protocol", "proxy"]


@dataclass(frozen=True, slots=True)
class TransportFailure:
    """Typed diagnosis of a route failure, independent of delivery or spend."""

    kind: Literal["connection", "timeout"]
    timeout_scope: _TimeoutScope | None = None
    connection_scope: _ConnectionScope | None = None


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
    required_context_source: Literal["history_handoff", "request_guidance", "chat_request"] | None = None
    destination_revision: str | None = None
    http_observation: Literal["enabled", "unsupported"] | None = None
    context_packing: ContextPacking | None = None
    native_input: PreparedNativeInput | None = None
    transport_failure: TransportFailure | None = None
    reasoning_tokens: int | None = None
    status_source: Literal["stream"] | None = None
    budget_admission_ns: int | None = None


AttemptObserver = Callable[[AttemptObservation], bool | None]
# An explicit, synchronous inspection of one bounded query before adapter entry.
# The text is never part of AttemptObservation or ContextManifest.
PreparedQueryObserver = Callable[[str, str], None]


@dataclass(frozen=True, slots=True)
class StreamActivity:
    """Normalized chunk counts and a confirmed end of the provider stream."""

    request_id: str
    attempt_id: str
    chunks: int
    reasoning_chunks: int
    text_chunks: int
    tool_call_chunks: int
    usage_chunks: int
    latest_payload: Literal["reasoning", "text", "tool_call"] | None
    drained: bool = False


StreamActivityObserver = Callable[[StreamActivity], None]
_STREAM_ACTIVITY_INTERVAL_NS = 1_000_000_000


def _label(value):
    # These are configured route identifiers, not URLs or arbitrary provider text.
    if isinstance(value, str) and re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_.:/@+#-]{0,199}", value) and "://" not in value:
        return value
    return None


def _count(value):
    return value if type(value) is int and 0 <= value <= 2**63 - 1 else None


def _transport_failure(error: BaseException | None) -> TransportFailure | None:
    # Inspect the exception types of loaded transports without loading an
    # optional SDK in installations that do not use it.
    clients = tuple(client for name in ("httpx", "httpx2") if (client := sys.modules.get(name)) is not None)
    timeout_scopes: tuple[tuple[str, _TimeoutScope], ...] = (
        ("ConnectTimeout", "connect"), ("PoolTimeout", "pool"),
        ("WriteTimeout", "write"), ("ReadTimeout", "read"),
    )
    connection_scopes: tuple[tuple[str, _ConnectionScope], ...] = (
        ("ConnectError", "connect"), ("ReadError", "read"), ("WriteError", "write"),
        ("CloseError", "close"), ("ProtocolError", "protocol"), ("ProxyError", "proxy"),
    )
    for _ in range(6):
        if error is None:
            break
        for name, timeout_scope in timeout_scopes:
            if any(isinstance(error, getattr(client, name, ())) for client in clients):
                return TransportFailure("timeout", timeout_scope)
        if isinstance(error, TimeoutError) or any(
            isinstance(error, getattr(client, "TimeoutException", ())) for client in clients
        ):
            return TransportFailure("timeout")
        for name, connection_scope in connection_scopes:
            if any(isinstance(error, getattr(client, name, ())) for client in clients):
                return TransportFailure("connection", connection_scope=connection_scope)
        if isinstance(error, ConnectionError) or any(
            isinstance(error, getattr(client, "TransportError", ())) for client in clients
        ):
            return TransportFailure("connection")
        if isinstance(error, SpendUnconfirmed) and error.provider_error is not None:
            error = error.provider_error
        elif isinstance(error, ProviderError) and error.original_exception is not None:
            error = error.original_exception
        else:
            error = error.__cause__
    return None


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
            required_context_source=(error.source
                                     if error.source in {"history_handoff", "request_guidance", "chat_request"} else None),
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
        self.reasoning_tokens = None
        self.http_capture: HttpCapture | None = None
        self._stream_observer = getattr(request.context_policy, "stream_activity_observer", None) if streaming else None
        self._stream_drained = False
        if self._stream_observer is not None:
            self._stream_counts = {"reasoning_chunks": 0, "text_chunks": 0, "tool_call_chunks": 0, "usage_chunks": 0}
            self._latest_payload = None
            self._last_activity_count = self._next_activity_ns = 0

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
            if policy.prepared_query_observer is not None and manifest is not None:
                for match in manifest.prepared_text:
                    if (match.source == "query" and match.position is not None
                            and match.status in ("matched", "changed")):
                        try:
                            result = policy.prepared_query_observer(self.id, context[match.position - 1].content)
                            if inspect.iscoroutine(result):
                                result.close()
                        except (Exception, asyncio.CancelledError):
                            pass
                        break
            if policy.capture_preparation:
                try:
                    packing = capture_context_packing(context, details, manifest=manifest)
                except Exception:
                    pass
            if policy.http_observer is not None:
                http_observation = "enabled" if supports_http else "unsupported"
            if supports_http and (policy.http_observer is not None or policy.capture_native_input):
                self.http_capture = HttpCapture(
                    self.request.id, self.id, self.request.started_ns, policy.key, policy.http_observer,
                    policy.http_body_observer, policy.http_progress_observer,
                    self._observe_native_input if policy.capture_native_input else None,
                )
        self.emit(
            "adapter_entered",
            messages=len(context) if isinstance(context, (list, tuple)) else None,
            tools=len(tools) if isinstance(tools, (list, tuple)) else 0 if tools is None else None,
            context_manifest=manifest,
            context_packing=packing,
            http_observation=http_observation,
        )

    def _observe_native_input(self, estimate: PreparedNativeInput):
        self.emit("native_input_prepared", native_input=estimate)

    def reserve(self, reservation_id, *, admission_ns, denied=False):
        self.reservation_id = reservation_id
        self.denied = denied
        if self.http_capture is not None and not denied:
            self.http_capture.reservation_id = reservation_id
        self.emit("budget_denied" if denied else "sdk_entered",
                  reservation_id=reservation_id, budget_admission_ns=admission_ns)

    def received(self, response, *, sdk=False):
        if isinstance(response, dict):
            model = response.get("model")
            if isinstance(model, str) and model != self.reported_model:
                if reported := _label(model):
                    self.reported_model = reported
            usage = response.get("usage")
            if isinstance(usage, dict):
                output = _count(usage.get("completion_tokens", usage.get("output_tokens")))
                if output is not None:
                    if output != self.completion_tokens:
                        self.reasoning_tokens = None
                    details = usage.get("completion_tokens_details")
                    if isinstance(details, dict) and details.get("reasoning_tokens") is not None:
                        self.reasoning_tokens = reported_reasoning_tokens(usage, output)
                    self.completion_tokens = output
                if (prompt := _count(usage.get("prompt_tokens", usage.get("input_tokens")))) is not None:
                    self.prompt_tokens = prompt
                if (cached := reported_cache_read_tokens(usage)) is not None:
                    self.cached_prompt_tokens = cached
        if sdk:
            self.emit("sdk_returned", reservation_id=self.reservation_id, **self._response_fields())

    def _response_fields(self):
        return {
            "reported_model": self.reported_model, "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens, "cached_prompt_tokens": self.cached_prompt_tokens,
            "reasoning_tokens": self.reasoning_tokens,
        }

    def finish(self, outcome: Outcome, error: BaseException | None = None):
        if self._stream_observer is not None:
            self._publish_stream_activity()
        provider_error = error.provider_error if isinstance(error, SpendUnconfirmed) else error
        status = provider_error.status_code if isinstance(provider_error, ProviderError) else None
        status = status if type(status) is int and 100 <= status <= 599 else None
        diagnosis = (
            _transport_failure(error)
            if error is not None and outcome in ("failed", "unconfirmed") and (status is None or status < 400)
            else None
        )
        self.emit(
            "finished", outcome=outcome, reservation_id=self.reservation_id,
            status_code=status, transport_failure=diagnosis,
            status_source=("stream" if isinstance(error, SpendUnconfirmed) and error.in_band and status is not None
                           and status >= 400 and outcome == "unconfirmed" else None),
            chunks=self.chunks if self.streaming else None,
            **self._response_fields(),
        )

    def observe_chunk(self, chunk):
        self.chunks += 1
        self.received(chunk)
        if self._stream_observer is not None:
            first_payload = isinstance(chunk, dict) and self._count_stream_payload(chunk)
            now = time.monotonic_ns()
            if first_payload or now >= self._next_activity_ns:
                self._next_activity_ns = now + _STREAM_ACTIVITY_INTERVAL_NS
                self._publish_stream_activity()

    def _count_stream_payload(self, chunk):
        reasoning = text = tools = False
        choices = chunk.get("choices")
        if isinstance(choices, list):
            for choice in choices:
                delta = choice.get("delta") if isinstance(choice, dict) else None
                if isinstance(delta, dict):
                    reasoning |= any(isinstance(delta.get(key), str) and bool(delta[key])
                                     for key in ("reasoning", "reasoning_content"))
                    reasoning |= isinstance(delta.get("reasoning_details"), list) and bool(delta["reasoning_details"])
                    text |= isinstance(delta.get("content"), str) and bool(delta["content"])
                    tools |= isinstance(delta.get("tool_calls"), list) and bool(delta["tool_calls"])
        first_payload = False
        for kind, present in (("reasoning", reasoning), ("text", text), ("tool_call", tools)):
            if present:
                key = f"{kind}_chunks"
                first_payload |= self._stream_counts[key] == 0
                self._stream_counts[key] += 1
                self._latest_payload = kind
        self._stream_counts["usage_chunks"] += int(isinstance(chunk.get("usage"), dict) and bool(chunk["usage"]))
        return first_payload

    def mark_stream_drained(self):
        """Report a clean, validated drain before staging the reply or settling its charge."""
        if self._stream_observer is not None and not self._stream_drained:
            self._stream_drained = True
            self._publish_stream_activity(force=True)

    def _publish_stream_activity(self, *, force=False):
        if not force and self.chunks == self._last_activity_count:
            return
        self._last_activity_count = self.chunks
        activity = StreamActivity(self.request.id, self.id, self.chunks, latest_payload=self._latest_payload,
                                  drained=self._stream_drained, **self._stream_counts)
        try:
            result = self._stream_observer(activity)
            if inspect.iscoroutine(result):
                result.close()
        except (Exception, asyncio.CancelledError):
            pass  # This optional sink cannot affect stream consumption.

    @contextmanager
    def consume_stream(self, *, emit_consumed: bool = True) -> Iterator[None]:
        if emit_consumed:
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
