"""Bounded observations at model HTTP request and response-body boundaries."""

from __future__ import annotations

import asyncio
import hmac
import inspect
import json
import time
from collections.abc import AsyncGenerator
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Literal

from llmcore.context.native_input import (
    ANTHROPIC_MESSAGES_API, CHAT_COMPLETIONS_API, RESPONSES_API, PreparedNativeInput, measure_native_input,
)
from llmcore.exceptions import ProviderRequestNotSent, StreamCompletionUnconfirmed
from llmcore.routing.destination import native_chat_request_revision

if TYPE_CHECKING:
    from collections.abc import Callable
    from llmcore.usage import NativeToolResultCapture

MAX_FINGERPRINT_BYTES = 4 * 1024 * 1024
MAX_BODY_BYTES = 1024 * 1024
MAX_EXCHANGES = 8
MAX_PROGRESS = 24
_LIVE_PROGRESS_INTERVAL_NS = 1_000_000_000
HttpEndpoint = Literal["chat_completions", "responses", "messages"]
_CONTENT_ENCODINGS = frozenset({"identity", "gzip", "deflate", "br", "zstd"})
_EXTENSION = "llmcore.http-observation"
_active: ContextVar[HttpCapture | None] = ContextVar("llmcore-http-observation", default=None)
_scheduled_request: ContextVar[ScheduledChatRequest | None] = ContextVar("llmcore-scheduled-chat", default=None)


@dataclass(frozen=True, slots=True)
class HttpObservation:
    request_id: str
    attempt_id: str
    sequence: int
    dropped_before: int
    exchange: int
    elapsed_ns: int
    phase: Literal["request", "headers", "progress", "end", "exchange_limit"]
    byte_count: int | None = None
    fragments: int | None = None
    fingerprint: str | None = None
    status_code: int | None = None
    response_mode: Literal["raw_stream", "buffered", "unavailable"] | None = None
    outcome: Literal["eof", "closed", "cancelled", "failed", "unavailable"] | None = None
    content_encoding: Literal["identity", "gzip", "deflate", "br", "zstd", "other"] | None = None
    reservation_id: str | None = None
    endpoint: HttpEndpoint | None = None


@dataclass(frozen=True, slots=True)
class HttpBodyObservation:
    """Private body-only ingress with an optional endpoint category for requests.

    Terminal observations carry the observed byte count as their offset.
    """

    attempt_id: str
    exchange: int
    direction: Literal["request", "response"]
    offset: int
    data: bytes | None = field(repr=False)
    outcome: Literal["buffered", "eof", "closed", "cancelled", "failed", "unavailable"] | None = None
    endpoint: HttpEndpoint | None = None


@dataclass(frozen=True, slots=True)
class HttpResponseProgress:
    """The latest cumulative response measurement for an active exchange."""

    request_id: str
    attempt_id: str
    exchange: int
    elapsed_ns: int
    byte_count: int
    fragments: int


if TYPE_CHECKING:
    HttpObserver = Callable[[HttpObservation], bool | None]
    HttpBodyObserver = Callable[[HttpBodyObservation], None]
    HttpProgressObserver = Callable[[HttpResponseProgress], None]


class HttpCapture:
    def __init__(self, request_id, attempt_id, started_ns, key, observer, body_observer=None,
                 progress_observer=None, native_input_observer=None):
        self.request_id, self.attempt_id = request_id, attempt_id
        self.started_ns, self.key, self.observer = started_ns, key, observer
        self.body_observer = body_observer
        self.progress_observer = progress_observer
        self.native_input_observer = native_input_observer
        self.sequence = self.dropped = self.exchanges = 0
        self.reservation_id: str | None = None
        self.awaiting_headers: _Body | None = None

    def emit(self, exchange, phase, **fields):
        if self.observer is None:
            return
        self.sequence += 1
        event = HttpObservation(
            self.request_id, self.attempt_id, self.sequence, self.dropped, exchange,
            time.monotonic_ns() - self.started_ns, phase, reservation_id=self.reservation_id, **fields,
        )
        try:
            accepted = self.observer(event)
            if inspect.iscoroutine(accepted):
                accepted.close()
                self.dropped += 1
            elif accepted is False:
                self.dropped += 1
        except (Exception, asyncio.CancelledError):
            self.dropped += 1

    def begin(self, data, *, endpoint: HttpEndpoint | None = None):
        # An SDK can start another exchange without exposing the previous
        # exception to the adapter. Close that observation before the retry.
        self.end_unanswered("unavailable")
        self.exchanges += 1
        number = self.exchanges
        if number == MAX_EXCHANGES + 1:
            self.emit(number, "exchange_limit")
        if number > MAX_EXCHANGES:
            return None
        if (self.native_input_observer is not None and endpoint in ("chat_completions", "messages", "responses")
                and isinstance(data, bytes) and len(data) <= MAX_FINGERPRINT_BYTES):
            api = {"chat_completions": CHAT_COMPLETIONS_API, "messages": ANTHROPIC_MESSAGES_API,
                   "responses": RESPONSES_API}[endpoint]
            self._measure_native_input(data, number, api)
        if self.observer is None:
            return None
        body = _Body(self, number, "request", endpoint=endpoint)
        if isinstance(data, bytes):
            body.add(data)
        self.emit(number, "request", endpoint=endpoint, **body.summary() if isinstance(data, bytes) else {})
        body.deliver(body.byte_count, None, "buffered" if isinstance(data, bytes) else "unavailable")
        self.awaiting_headers = _Body(self, number, "response")
        return self.awaiting_headers

    def end_unanswered(self, outcome):
        body, self.awaiting_headers = self.awaiting_headers, None
        if body is not None and outcome is not None:
            body.end(outcome)

    def accept_headers(self, body):
        if body is not self.awaiting_headers:
            return False
        self.awaiting_headers = None
        return True

    def _measure_native_input(self, data, number, api):
        try:
            body = json.loads(data)
            field = "input" if api == RESPONSES_API else "messages"
            if isinstance(body, dict) and isinstance(body.get(field), list):
                self.native_input_observer(PreparedNativeInput(number, *measure_native_input(body, api=api)))
        except (TypeError, ValueError, RecursionError):
            pass  # Optional counts have no bearing on dispatch.


class _Body:
    def __init__(self, capture, number, direction, *, endpoint=None):
        self.capture, self.number = capture, number
        self.direction = direction
        self.endpoint = endpoint
        self.byte_count = self.fragments = 0
        self.hash = hmac.new(capture.key, f"http-{direction}\0".encode("ascii"), "sha256")
        self.ended = False
        self.next_progress_ns = 0

    def add(self, data):
        if self.capture.body_observer is not None and self.byte_count < MAX_BODY_BYTES and data:
            self.deliver(self.byte_count, data[:MAX_BODY_BYTES - self.byte_count])
        self.byte_count += len(data)
        self.fragments += 1
        if self.byte_count > MAX_FINGERPRINT_BYTES:
            self.hash = None
        if self.hash is not None:
            self.hash.update(data)

    def deliver(self, offset, data, outcome=None):
        if (observer := self.capture.body_observer) is None:
            return
        try:
            result = observer(HttpBodyObservation(
                self.capture.attempt_id, self.number, self.direction, offset, data, outcome, endpoint=self.endpoint,
            ))
            if inspect.iscoroutine(result):
                result.close()
        except (Exception, asyncio.CancelledError):
            # Body delivery has its own gap policy. Metadata and SDK delivery continue.
            pass

    def summary(self):
        return {
            "byte_count": self.byte_count, "fragments": self.fragments,
            "fingerprint": self.hash.hexdigest()[:32] if self.hash is not None else None,
        }

    def progress(self, data):
        self.add(data)
        if self.fragments <= MAX_PROGRESS:
            self.capture.emit(self.number, "progress", byte_count=self.byte_count, fragments=self.fragments)
        elif (observer := self.capture.progress_observer) is not None:
            now = time.monotonic_ns()
            if now >= self.next_progress_ns:
                self.next_progress_ns = now + _LIVE_PROGRESS_INTERVAL_NS
                capture = self.capture
                try:
                    result = observer(HttpResponseProgress(
                        capture.request_id, capture.attempt_id, self.number, now - capture.started_ns,
                        self.byte_count, self.fragments,
                    ))
                    if inspect.iscoroutine(result):
                        result.close()
                except (Exception, asyncio.CancelledError):
                    pass  # Live progress does not participate in the private trace sequence.

    def end(self, outcome):
        if not self.ended:
            self.ended = True
            self.capture.emit(self.number, "end", outcome=outcome,
                              **self.summary() if outcome != "unavailable" else {})
            self.deliver(self.byte_count, None, outcome)


@contextmanager
def http_scope(capture):
    token = _active.set(capture)
    unanswered = "unavailable"
    try:
        yield
    except ProviderRequestNotSent:
        # Consumers certify a pre-send failure from the typed exception
        # and the original request-only exchange.
        unanswered = None
        raise
    except asyncio.CancelledError:
        unanswered = "cancelled"
        raise
    except BaseException:
        unanswered = "failed"
        raise
    finally:
        _active.reset(token)
        if capture is not None:
            capture.end_unanswered(unanswered)


@dataclass(slots=True)
class ScheduledChatRequest:
    revision: str
    tool_results: NativeToolResultCapture | None = None
    seen: bool = False
    stored_openai_response: bool = False
    expected_model: str | None = None

    @contextmanager
    def scope(self):
        token = _scheduled_request.set(self)
        try:
            yield
            if not self.seen:
                raise StreamCompletionUnconfirmed("The scheduled stream had no native request boundary")
        finally:
            _scheduled_request.reset(token)

    def check(self, url, endpoint, data):
        api = {"chat_completions": CHAT_COMPLETIONS_API, "messages": ANTHROPIC_MESSAGES_API,
               "responses": RESPONSES_API}.get(endpoint)
        if self.seen or api is None or self.revision != native_chat_request_revision(url, api=api):
            raise StreamCompletionUnconfirmed("The stream requires a single request at its pinned native destination")
        self.seen = True
        if self.tool_results is None and api != RESPONSES_API:
            return
        if not isinstance(data, bytes) or len(data) > MAX_FINGERPRINT_BYTES:
            raise StreamCompletionUnconfirmed("The native request body could not be checked for tool-result evidence")
        try:
            body = json.loads(data)
        except (ValueError, RecursionError) as exc:
            raise StreamCompletionUnconfirmed("The native request body is not valid JSON") from exc
        messages = body.get("input" if api == RESPONSES_API else "messages") if isinstance(body, dict) else None
        if (not isinstance(messages, list) or not all(isinstance(message, dict) for message in messages)
                or body.get("stream") is not True):
            raise StreamCompletionUnconfirmed("Tool-result evidence requires a native streaming message list")
        if api == RESPONSES_API:
            if self.expected_model is not None and body.get("model") != self.expected_model:
                raise StreamCompletionUnconfirmed("Scheduled Responses requires its pinned model")
            if (body.get("store") is not self.stored_openai_response or body.get("truncation") not in (None, "disabled")
                    or any(body.get(field) is not None for field in (
                        "previous_response_id", "conversation", "prompt", "context_management",
                    ))
                    or any(item.get("type") == "item_reference" for item in messages)
                    or (body.get("background") is not True if self.stored_openai_response else body.get("background"))):
                mode = "stored background" if self.stored_openai_response else "stateless"
                raise StreamCompletionUnconfirmed(
                    f"Scheduled Responses requires untruncated input and its admitted {mode} storage policy"
                )
            if self.tool_results is not None:
                self.tool_results.observe_openai_responses(body)
        elif api == ANTHROPIC_MESSAGES_API:
            self.tool_results.observe_anthropic_messages(messages)
        else:
            self.tool_results.observe(messages)


def has_scheduled_chat_request() -> bool:
    return _scheduled_request.get() is not None


def _stream_tap(source, body, stream_type):
    class ObservedStream(stream_type):
        async def __aiter__(self):
            iterator = source.__aiter__()
            try:
                async for part in iterator:
                    body.progress(part)
                    yield part
            except GeneratorExit:
                body.end("closed")
                raise
            except asyncio.CancelledError:
                body.end("cancelled")
                raise
            except BaseException:
                body.end("failed")
                raise
            else:
                body.end("eof")
            finally:
                if isinstance(iterator, AsyncGenerator):
                    await iterator.aclose()

        async def aclose(self):
            body.end("closed")
            await source.aclose()

    return ObservedStream()


async def _request(request, http_module, endpoints):
    capture = _active.get()
    scheduled = _scheduled_request.get()
    if capture is None and scheduled is None:
        return
    request.extensions.pop(_EXTENSION, None)
    if request.method != "POST":
        if scheduled is not None:
            scheduled.check(str(request.url), None, None)
        return
    path = request.url.path
    for suffix, endpoint in endpoints:
        if path.endswith(suffix):
            break
    else:
        if scheduled is not None:
            scheduled.check(str(request.url), None, None)
        return
    try:
        data = request.content
    except http_module.RequestNotRead:
        data = None
    if scheduled is not None:
        scheduled.check(str(request.url), endpoint, data)
    if capture is not None and (body := capture.begin(data, endpoint=endpoint)):
        request.extensions[_EXTENSION] = body


async def _response(response, http_module):
    body = response.request.extensions.pop(_EXTENSION, None)
    if body is None or not body.capture.accept_headers(body):
        return

    if response.is_stream_consumed:
        try:
            data = response.content
        except http_module.ResponseNotRead:
            mode = "unavailable"
        else:
            mode = "buffered"
    elif isinstance(response.stream, http_module.AsyncByteStream):
        mode = "raw_stream"
    else:
        mode = "unavailable"
    encoding = response.headers.get("content-encoding", "identity").strip().lower()
    body.capture.emit(
        body.number, "headers", status_code=response.status_code, response_mode=mode,
        content_encoding=encoding if encoding in _CONTENT_ENCODINGS else "other",
    )
    if mode == "raw_stream":
        response.stream = _stream_tap(response.stream, body, http_module.AsyncByteStream)
    elif mode == "buffered":
        body.add(data)
        body.end("eof")
    else:
        body.end("unavailable")


def _http_hooks(http_module, endpoints):
    """Adapt to the HTTP library's own request errors and async stream type."""
    async def request_hook(request):
        await _request(request, http_module, endpoints)

    async def response_hook(response):
        await _response(response, http_module)

    return {"request": [request_hook], "response": [response_hook]}


def chat_http_hooks(http_module, *, observe_responses=False):
    endpoints = (("/chat/completions", "chat_completions"),)
    if observe_responses:
        endpoints += (("/responses", "responses"),)
    return _http_hooks(http_module, endpoints)


def messages_http_hooks(http_module):
    """Observe Claude generation traffic at the Messages boundary."""
    return _http_hooks(http_module, (("/messages", "messages"),))


def native_chat_http_client(timeout, *, observe_responses=False):
    """Use the SDK defaults with passive model exchange hooks."""
    import httpx2
    from openai import DefaultAsyncHttpxClient

    return DefaultAsyncHttpxClient(timeout=timeout, event_hooks=chat_http_hooks(
        httpx2, observe_responses=observe_responses,
    ))
