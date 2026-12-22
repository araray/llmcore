"""Proof of a rejected native input and a fence for a smaller retry."""

from __future__ import annotations

import inspect
from collections import Counter
from collections.abc import Awaitable, Callable, Mapping
from dataclasses import asdict, dataclass, field
from typing import Any, NoReturn

from llmcore.context.native_input import ANTHROPIC_MESSAGES_API, CHAT_COMPLETIONS_API, RESPONSES_API, measure_native_input
from llmcore.exceptions import ConfigError, ContextLengthError, RequiredContextOverflow
from llmcore.models import Message


def supports_recovery_dispatch(adapter: Any, model: str | None = None, *, stream: bool = False) -> bool:
    """Check the adapter implementation and its resolved transport."""
    per_model = getattr(adapter, "supports_context_recovery_for_model", None)
    if callable(per_model):
        enabled = per_model(model, stream=stream)
    else:
        capability = "supports_native_stream_context_recovery" if stream else "supports_native_context_recovery"
        enabled = getattr(adapter, capability, not stream)
    return (
        enabled is True
        and "context_recovery" in inspect.signature(adapter.chat_completion).parameters
    )


@dataclass(frozen=True, slots=True)
class ChatInputRejection:
    """One definitive rejection of serialized model input."""

    provider: str
    instance: str
    model: str
    input_tokens: int
    input_bytes: int
    context_window: int
    reserved_tokens: int
    api: str = field(default=CHAT_COMPLETIONS_API, kw_only=True)
    serving_input_tokens: int | None = field(default=None, kw_only=True)
    serving_context_window: int | None = field(default=None, kw_only=True)

    def __post_init__(self) -> None:
        if (
            not all(
                isinstance(part, str) and part
                for part in (self.provider, self.instance, self.model)
            )
            or any(
                type(n) is not int or n <= 0
                for n in (self.input_tokens, self.input_bytes, self.context_window)
            )
            or type(self.reserved_tokens) is not int
            or self.reserved_tokens < 0
            or self.api not in (CHAT_COMPLETIONS_API, RESPONSES_API, ANTHROPIC_MESSAGES_API)
            or (self.api == RESPONSES_API and self.provider not in ("openai", "kimi", "deepseek"))
            or (self.api == ANTHROPIC_MESSAGES_API and self.provider not in ("anthropic", "commandcode"))
        ):
            raise ValueError("Invalid native context rejection receipt")
        actual, window = self.serving_input_tokens, self.serving_context_window
        if (actual is not None or window is not None) and not (
            type(self) is ChatInputRejection and self.api == CHAT_COMPLETIONS_API
            and type(actual) is int and type(window) is int
            and 0 < self.context_window <= window < actual < 2**63
        ):
            raise ValueError("Invalid serving context counts")

    def record(self) -> dict[str, Any]:
        """Serialize with the established Chat Completions receipt shape."""
        values = asdict(self)
        if self.api == CHAT_COMPLETIONS_API:
            del values["api"]
        if self.serving_input_tokens is None:
            del values["serving_input_tokens"]
            del values["serving_context_window"]
        return values


@dataclass(frozen=True, slots=True)
class ImageRequestLimits:
    """Limits for the serialized image parts of one native request."""

    max_count: int | None = None
    max_encoded_bytes: int | None = None

    def __post_init__(self) -> None:
        limits = (self.max_count, self.max_encoded_bytes)
        if all(limit is None for limit in limits) or any(
            limit is not None and (type(limit) is not int or limit <= 0) for limit in limits
        ):
            raise ValueError("Image limits must include a positive count or encoded-byte ceiling")

    def exceeded(self, count: int, size: int) -> bool:
        return ((self.max_count is not None and count > self.max_count)
                or (self.max_encoded_bytes is not None and size > self.max_encoded_bytes))


@dataclass(frozen=True, slots=True)
class ImageLimitRejection(ChatInputRejection):
    """Local no-send evidence and the oldest wire occurrences needed to fit."""

    limits: ImageRequestLimits
    image_count: int
    image_encoded_bytes: int
    offload_count: int
    image_source_ids: tuple[str, ...]

    def __post_init__(self) -> None:
        ChatInputRejection.__post_init__(self)
        if (
            not isinstance(self.limits, ImageRequestLimits)
            or type(self.image_count) is not int or self.image_count <= 0
            or type(self.image_encoded_bytes) is not int or self.image_encoded_bytes < 0
            or type(self.offload_count) is not int or not 1 <= self.offload_count <= self.image_count
            or not isinstance(self.image_source_ids, tuple)
            or len(self.image_source_ids) > min(8, self.offload_count)
            or any(not isinstance(key, str) or not key for key in self.image_source_ids)
            or len(set(self.image_source_ids)) != len(self.image_source_ids)
            or not self.limits.exceeded(self.image_count, self.image_encoded_bytes)
        ):
            raise ValueError("Invalid native image limit receipt")


@dataclass(frozen=True, slots=True)
class LocalInputLimitRejection(ChatInputRejection):
    """The serialized input exceeded its allowance before generation."""

    input_limit: int
    counted_input_tokens: int | None = field(default=None, kw_only=True)

    def __post_init__(self) -> None:
        ChatInputRejection.__post_init__(self)
        counted = self.counted_input_tokens
        if (
            type(self.input_limit) is not int
            or not 0 <= self.input_limit <= max(0, self.context_window - self.reserved_tokens)
            or (counted is None and self.input_tokens <= self.input_limit)
            or (counted is not None and (
                self.api != RESPONSES_API or type(counted) is not int or not self.input_limit < counted < 2**63
            ))
        ):
            raise ValueError("Invalid local input limit receipt")

    def record(self) -> dict[str, Any]:
        values = ChatInputRejection.record(self)
        if self.counted_input_tokens is None:
            del values["counted_input_tokens"]
        return values


@dataclass(frozen=True, slots=True)
class PreparationInputRejection:
    """Mandatory messages exceeded a member's preparation budget before serialization."""

    provider: str
    instance: str
    model: str
    input_tokens: int
    input_limit: int
    context_window: int
    reserved_tokens: int
    preparation_source: str

    def __post_init__(self) -> None:
        if (
            not all(isinstance(value, str) and value for value in (self.provider, self.instance, self.model))
            or any(type(value) is not int for value in (
                self.input_tokens, self.input_limit, self.context_window, self.reserved_tokens,
            ))
            or self.context_window <= 0 or self.reserved_tokens < 0
            or self.input_limit != max(0, self.context_window - self.reserved_tokens)
            or self.input_tokens <= self.input_limit
            or self.preparation_source not in ("chat_request", "history_handoff", "request_guidance", "tool_feedback")
        ):
            raise ValueError("Invalid required input preparation receipt")

    def record(self) -> dict[str, Any]:
        return asdict(self)


class PreparationInputRejected(RequiredContextOverflow):
    """A durable preparation refusal eligible for a saved guarded pool walk."""

    def __init__(self, receipt: PreparationInputRejection):
        super().__init__(
            receipt.model, receipt.context_window, receipt.input_tokens, receipt.input_limit,
            receipt.reserved_tokens, source=receipt.preparation_source,
        )
        self.receipt = receipt
        self.request_not_sent = True


class ContextRequestRejected(ContextLengthError):
    """A definitive refusal at the native boundary or by the provider."""

    def __init__(self, receipt: ChatInputRejection):
        self.receipt = receipt
        image_limit = isinstance(receipt, ImageLimitRejection)
        input_limit = isinstance(receipt, LocalInputLimitRejection)
        counted = receipt.counted_input_tokens if input_limit else None
        self.request_not_sent = image_limit or input_limit
        self.status_code = None if self.request_not_sent else 400
        reason = "The provider refused the chat input on context length."
        if image_limit:
            reason = "The native chat input exceeded its configured image limits."
        elif input_limit:
            reason = ("The provider counted more input tokens than the native chat allowance."
                      if counted is not None else "The estimated native chat input exceeded its token allowance.")
        super().__init__(
            receipt.model, receipt.context_window, counted if counted is not None else receipt.input_tokens, reason,
        )


PoolInputRejection = LocalInputLimitRejection | PreparationInputRejection


def local_input_refusal(error, provider, instance, model) -> PoolInputRejection | None:
    if (isinstance(error, (ContextRequestRejected, PreparationInputRejected)) and error.request_not_sent is True
            and isinstance(receipt := error.receipt, (LocalInputLimitRejection, PreparationInputRejection))
            and (receipt.provider, receipt.instance, receipt.model) == (provider, instance, model)):
        return receipt
    return None


@dataclass(frozen=True, slots=True)
class GuardedPoolInputRecovery:
    """Retain local refusals before advancing a saved guarded chat's pool."""

    record_refusal: Callable[[PoolInputRejection], Awaitable[None]]
    previous: tuple[PoolInputRejection, ...] = ()
    include_preparation: bool = False

    def __post_init__(self) -> None:
        allowed = (LocalInputLimitRejection,)
        if self.include_preparation:
            allowed += (PreparationInputRejection,)
        if (not callable(self.record_refusal) or not isinstance(self.previous, tuple)
                or type(self.include_preparation) is not bool
                or any(not isinstance(receipt, allowed) for receipt in self.previous)):
            raise ValueError("Guarded pool recovery requires a recorder and typed local refusals")


class ContextRetryRefused(ContextLengthError):
    """The requested context retry was fenced before SDK dispatch."""

    def __init__(self, detail: str):
        self.detail = detail
        super().__init__(message=detail)


def is_native_context_rejection(error: BaseException) -> bool:
    from openai import APIStatusError

    return isinstance(error, APIStatusError) and error.status_code == 400 and error.code == "context_length_exceeded"


@dataclass(frozen=True, slots=True)
class ContextRecovery:
    """Opt in to rejection evidence and, optionally, pin a configured recovery route."""

    retry_after: ChatInputRejection | PreparationInputRejection | None = None
    target: str | None = None
    image_limits: ImageRequestLimits | None = None
    max_input_tokens: int | None = None
    enforce_input_window: bool = False

    def __post_init__(self) -> None:
        if self.retry_after is not None and not isinstance(self.retry_after, (ChatInputRejection, PreparationInputRejection)):
            raise ValueError("A context retry needs the original rejection receipt")
        if self.target is not None and (
            not isinstance(self.target, str) or not self.target.strip()
        ):
            raise ValueError("A context recovery route needs an exact configured target")
        if self.image_limits is not None and not isinstance(self.image_limits, ImageRequestLimits):
            raise ValueError("Image recovery requires configured native image limits")
        if self.max_input_tokens is not None and (
            type(self.max_input_tokens) is not int or self.max_input_tokens <= 0
        ):
            raise ValueError("A native input limit must be a positive estimated token count")
        if type(self.enforce_input_window) is not bool:
            raise ValueError("Native input window enforcement must be boolean")
        if isinstance(self.retry_after, (LocalInputLimitRejection, PreparationInputRejection)) and (
            not self.checks_input_limit or self.target is not None
        ):
            raise ValueError("A local input retry needs an input limit on the same route")
        if isinstance(self.retry_after, PreparationInputRejection) and self.image_limits is not None:
            raise ValueError("A preparation retry requires a text request without a native image limit")
        if isinstance(self.retry_after, ImageLimitRejection) and (
            self.target is not None or self.image_limits != self.retry_after.limits
        ):
            raise ValueError("An image retry must use the rejected route and its original image limits")

    @property
    def checks_input_limit(self) -> bool:
        return self.enforce_input_window or self.max_input_tokens is not None

    def input_limit(self, context_window: int, reserved_tokens: int) -> int:
        """Resolve the estimated input allowance for one native request."""
        available = max(0, context_window - reserved_tokens)
        if self.max_input_tokens is not None:
            return min(self.max_input_tokens, available)
        return available


@dataclass(frozen=True, slots=True)
class ContextRecoveryDispatch:
    """Producer-owned identity and budget for one resolved adapter entry."""

    policy: ContextRecovery
    provider: str
    instance: str
    model: str
    context_window: int
    reserved_tokens: int
    prepared_media: tuple[tuple[int, Message], ...] = ()
    prepared_sources: tuple[str, ...] = ()
    reserved_response_tokens: int | None = None
    mandatory_input_tokens: int | None = None

    def refuse_configuration(self, reason: str) -> NoReturn:
        if self.policy.retry_after is not None:
            raise ContextRetryRefused(reason)
        raise ConfigError(reason)

    def prepare_responses_input(self, params: Mapping[str, Any]) -> list[int] | None:
        """Fence prepared fields and collect item origins when media needs verification."""
        extensions = params.get("extra_body")
        protected = {
            "model", "stream", "messages", "input", "instructions", "tools", "tool_choice", "text", "response_format",
        }
        if ({"input", "instructions"} & params.keys()
                or (isinstance(extensions, Mapping) and protected & extensions.keys())):
            self.refuse_configuration("Context recovery requires the prepared Responses fields")
        return [] if self.policy.image_limits or self.prepared_media else None

    def check(
        self, body: dict, *, api: str = CHAT_COMPLETIONS_API, input_indices: tuple[int, ...] = (),
        guarded_output_tokens: int | None = None,
    ) -> ChatInputRejection:
        """Check and measure the final native body before any spend admission."""
        prior = self.policy.retry_after
        if isinstance(prior, ChatInputRejection) and prior.api != api:
            self.refuse_configuration("The context retry's native API changed")
        if isinstance(prior, PreparationInputRejection) and (
            type(self.mandatory_input_tokens) is not int or not 0 <= self.mandatory_input_tokens <= prior.input_limit
        ):
            self.refuse_configuration("Mandatory input still exceeds the original preparation allowance or lacks a measurement")
        messages = body.get("messages", ())
        sources = self.prepared_sources
        if api == RESPONSES_API:
            messages = body["input"]
            if (
                any(body.get(key) is not None for key in (
                    "previous_response_id", "conversation", "prompt", "context_management",
                ))
                or body.get("background")
                or body.get("truncation") not in (None, "disabled")
                or any(item.get("type") == "item_reference" for item in messages)
            ):
                self.refuse_configuration("Responses recovery requires complete local input without server-side truncation")
            if self.policy.image_limits:
                if len(input_indices) != len(messages) or any(
                    index < 0 or index >= len(sources) for index in input_indices
                ):
                    self.refuse_configuration("Responses recovery could not verify serialized image origins")
                sources = tuple(sources[index] for index in input_indices)
        if api == ANTHROPIC_MESSAGES_API and (self.policy.image_limits or self.prepared_media):
            self.refuse_configuration("Anthropic recovery cannot verify this native media projection")
        reserved_tokens = self.reserved_tokens
        if guarded_output_tokens is not None:
            response_reserve = self.reserved_response_tokens
            margin = max(0, reserved_tokens - response_reserve) if response_reserve is not None else 0
            reserved_tokens = max(reserved_tokens, guarded_output_tokens + margin)
        measurement = (
            self.provider,
            self.instance,
            self.model,
            *measure_native_input(body, api=api),
            self.context_window,
            reserved_tokens,
        )
        evidence = ChatInputRejection(*measurement, api=api)
        route = f"{self.provider}:{self.model}#{self.instance}"
        if limits := self.policy.image_limits:
            image_type = "input_image" if api == RESPONSES_API else "image_url"
            images = _wire_images(messages, sources, image_type=image_type)
            count, size = len(images), sum(length for _, length in images)
            if limits.exceeded(count, size):
                if prior is not None:
                    raise ContextRetryRefused("The prepared retry still exceeds the original image limits")
                remaining, removed = size, 0
                for _, length in images:
                    remaining -= length
                    removed += 1
                    if not limits.exceeded(count - removed, remaining):
                        break
                origins = [origin for origin, _ in images[:removed]]
                offload_sources = tuple(dict.fromkeys(origins)) if removed <= 8 and all(origins) else ()
                raise ContextRequestRejected(ImageLimitRejection(
                    *measurement, limits, count, size, removed, offload_sources, api=api,
                ))
            if isinstance(prior, ImageLimitRejection) and (
                len(sources) != len(messages)
                or any(origin in prior.image_source_ids for origin, _ in images)
            ):
                raise ContextRetryRefused("The prepared retry still includes a selected older image occurrence")
        if self.policy.target:
            if route != self.policy.target:
                raise ContextRetryRefused("The context retry route changed")
            available = self.context_window - reserved_tokens
            if prior:
                rejected_route = f"{prior.provider}:{prior.model}#{prior.instance}"
                if (
                    route == rejected_route
                    or available <= prior.context_window - prior.reserved_tokens
                ):
                    raise ContextRetryRefused(
                        "The authorized route has no larger usable context window"
                    )
            if evidence.input_tokens > available:
                raise ContextRetryRefused(
                    "The prepared native input exceeds the authorized route's budget"
                )
            if api == RESPONSES_API and self.prepared_media:
                self._verify_responses_media(messages, input_indices)
            elif any(
                index >= len(messages)
                or not _retains_media(original, messages[index].get("content"))
                for index, original in self.prepared_media
            ):
                raise ContextRetryRefused("The authorized route would omit prepared media")
        elif prior:
            if (self.provider, self.instance, self.model) != (
                prior.provider,
                prior.instance,
                prior.model,
            ):
                raise ContextRetryRefused("The context retry route changed")
            if isinstance(prior, ChatInputRejection) and not isinstance(prior, ImageLimitRejection) and (
                evidence.input_tokens >= prior.input_tokens
                or evidence.input_bytes >= prior.input_bytes
            ):
                raise ContextRetryRefused("The prepared native context did not shrink")
        if self.policy.checks_input_limit:
            limit = self.policy.input_limit(self.context_window, reserved_tokens)
            if isinstance(prior, LocalInputLimitRejection) and prior.input_limit != limit:
                # Older guarded receipts can have omitted part of the actual output
                # allowance. Keep their route and cap and require the tighter bound.
                previous_limit = self.policy.input_limit(prior.context_window, prior.reserved_tokens)
                if not (
                    guarded_output_tokens is not None
                    and self.context_window == prior.context_window
                    and reserved_tokens > prior.reserved_tokens
                    and limit < previous_limit == prior.input_limit
                ):
                    raise ContextRetryRefused("The estimated native input limit changed")
            if evidence.input_tokens > limit:
                raise ContextRequestRejected(LocalInputLimitRejection(*measurement, input_limit=limit, api=api))
        return evidence

    def check_counted_input(self, evidence: ChatInputRejection, tokens: int | None) -> None:
        """Apply the same local allowance to a count of the prepared native input."""
        if not self.policy.checks_input_limit:
            return
        prior = self.policy.retry_after
        if tokens is None:
            if isinstance(prior, LocalInputLimitRejection) and prior.counted_input_tokens is not None:
                raise ContextRetryRefused("The Responses retry requires a provider input count")
            return
        limit = self.policy.input_limit(evidence.context_window, evidence.reserved_tokens)
        if tokens > limit:
            raise ContextRequestRejected(LocalInputLimitRejection(
                **evidence.record(), input_limit=limit, counted_input_tokens=tokens,
            ))

    def _verify_responses_media(self, items, input_indices):
        from llmcore.providers.openai_responses import retains_user_media

        if len(items) != len(input_indices):
            self.refuse_configuration("Responses recovery could not verify serialized media origins")
        user_items = {index: item for index, item in zip(input_indices, items, strict=True)
                      if item.get("role") == "user"}
        if any(not retains_user_media(original, user_items.get(index, {})) for index, original in self.prepared_media):
            raise ContextRetryRefused("The authorized Responses route would omit or change prepared media")

    async def send(
        self, client: Any, messages: list[dict], params: dict, *, stream: bool = False,
        classify_rejection: Callable[[BaseException], bool] = is_native_context_rejection,
    ) -> Any:
        from openai import APIStatusError, AsyncStream
        from openai.types.chat import ChatCompletion, ChatCompletionChunk

        params = dict(params)
        extensions = params.pop("extra_body", {})
        body = {**params, **extensions, "model": self.model, "messages": messages, "stream": stream}
        evidence = self.check(body)
        try:
            return await client.with_options(max_retries=0).post(
                "/chat/completions",
                cast_to=ChatCompletion,
                body=body,
                options={"follow_redirects": False},
                stream=stream,
                stream_cls=AsyncStream[ChatCompletionChunk] if stream else None,
            )
        except APIStatusError as exc:
            if classify_rejection(exc):
                raise ContextRequestRejected(evidence) from None
            raise

    async def send_responses(
        self, client: Any, body: dict, *, stream: bool = False, input_indices: tuple[int, ...] = (),
    ) -> Any:
        from openai import APIStatusError

        evidence = self.check(body, api=RESPONSES_API, input_indices=input_indices)
        try:
            return await send_pinned_responses(client, body, stream=stream)
        except APIStatusError as exc:
            if is_native_context_rejection(exc):
                raise ContextRequestRejected(evidence) from None
            raise


async def send_pinned_responses(client: Any, body: dict, *, stream: bool) -> Any:
    """Use one SDK request without a retry or redirect at the native Responses boundary."""
    from openai import AsyncStream
    from openai.types.responses import Response, ResponseStreamEvent

    return await client.with_options(max_retries=0).post(
        "/responses",
        cast_to=Response,
        body=body,
        options={"follow_redirects": False},
        stream=stream,
        stream_cls=AsyncStream[ResponseStreamEvent] if stream else None,
    )


def _wire_images(messages, sources, *, image_type="image_url"):
    """Count serialized image occurrences and the full bytes of inline data URLs."""
    images = []
    for index, message in enumerate(messages):
        content = message.get("content")
        if not isinstance(content, list):
            continue
        origin = sources[index] if len(sources) == len(messages) else None
        for part in content:
            if not isinstance(part, dict) or part.get("type") != image_type:
                continue
            image = part.get("image_url")
            url = image.get("url") if isinstance(image, dict) else image
            length = len(url.encode()) if isinstance(url, str) and url[:5].lower() == "data:" else 0
            images.append((origin, length))
    return images


def _retains_media(original: Message, content: Any) -> bool:
    if not isinstance(content, list) or not all(isinstance(part, dict) for part in content):
        return False
    metadata = original.metadata
    if "content_parts" in metadata:
        return content == metadata["content_parts"]
    supported = {"inline_images": "image_url", "inline_videos": "video_url"}
    expected = Counter()
    for key, value in metadata.items():
        if key.startswith("inline_") and value:
            if key not in supported or not isinstance(value, (list, tuple)):
                return False
            expected[supported[key]] = len(value)
    return (
        expected == Counter(part.get("type") for part in content if part.get("type") != "text")
        and "".join(part.get("text", "") for part in content if part.get("type") == "text")
        == original.content
    )


def verify_recovery_input(
    prepared: list[Message],
    query_id: str,
    query_text: str,
    required: list[Message],
) -> None:
    by_id = {message.id: message for message in prepared}
    query = by_id.get(f"final_query_{query_id}")
    if query is None or query.content != query_text:
        raise ContextRetryRefused("The authorized route would truncate the current query")
    for original in required:
        actual = by_id.get(original.id)
        if (
            actual is None
            or actual.role != original.role
            or actual.content != original.content
            or actual.tool_call_id != original.tool_call_id
            or actual.metadata != original.metadata
        ):
            raise ContextRetryRefused("The authorized route would change required input")
