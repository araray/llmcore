"""Proof of a rejected native input and a fence for a smaller retry."""

from __future__ import annotations

import inspect
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, NoReturn

from llmcore.context.native_input import measure_native_input
from llmcore.exceptions import ConfigError, ContextLengthError
from llmcore.models import Message


def supports_recovery_dispatch(adapter: Any) -> bool:
    """Check the adapter implementation and its resolved transport."""
    return (
        getattr(adapter, "supports_native_context_recovery", True) is True
        and "context_recovery" in inspect.signature(adapter.chat_completion).parameters
    )


@dataclass(frozen=True, slots=True)
class ChatInputRejection:
    """One definitive rejection of the native chat completions input."""

    provider: str
    instance: str
    model: str
    input_tokens: int
    input_bytes: int
    context_window: int
    reserved_tokens: int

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
        ):
            raise ValueError("Invalid native context rejection receipt")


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
    """The serialized input exceeded its estimated budget before transport."""

    input_limit: int

    def __post_init__(self) -> None:
        ChatInputRejection.__post_init__(self)
        if (
            type(self.input_limit) is not int
            or not 0 <= self.input_limit <= max(0, self.context_window - self.reserved_tokens)
            or self.input_tokens <= self.input_limit
        ):
            raise ValueError("Invalid local input limit receipt")


class ContextRequestRejected(ContextLengthError):
    """A definitive refusal at the native boundary or by the provider."""

    def __init__(self, receipt: ChatInputRejection):
        self.receipt = receipt
        image_limit = isinstance(receipt, ImageLimitRejection)
        input_limit = isinstance(receipt, LocalInputLimitRejection)
        self.request_not_sent = image_limit or input_limit
        self.status_code = None if self.request_not_sent else 400
        reason = "The provider refused the chat input on context length."
        if image_limit:
            reason = "The native chat input exceeded its configured image limits."
        elif input_limit:
            reason = "The estimated native chat input exceeded its configured token limit."
        super().__init__(
            receipt.model, receipt.context_window, receipt.input_tokens, reason,
        )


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

    retry_after: ChatInputRejection | None = None
    target: str | None = None
    image_limits: ImageRequestLimits | None = None
    max_input_tokens: int | None = None

    def __post_init__(self) -> None:
        if self.retry_after is not None and not isinstance(self.retry_after, ChatInputRejection):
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
        if isinstance(self.retry_after, LocalInputLimitRejection) and (
            self.max_input_tokens is None or self.target is not None
        ):
            raise ValueError("A local input retry needs a configured limit on the same route")
        if isinstance(self.retry_after, ImageLimitRejection) and (
            self.target is not None or self.image_limits != self.retry_after.limits
        ):
            raise ValueError("An image retry must use the rejected route and its original image limits")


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

    def refuse_configuration(self, reason: str) -> NoReturn:
        if self.policy.retry_after is not None:
            raise ContextRetryRefused(reason)
        raise ConfigError(reason)

    def check(self, body: dict) -> ChatInputRejection:
        """Check and measure the final native body before any spend admission."""
        messages = body["messages"]
        measurement = (
            self.provider,
            self.instance,
            self.model,
            *measure_native_input(body),
            self.context_window,
            self.reserved_tokens,
        )
        evidence = ChatInputRejection(*measurement)
        route = f"{self.provider}:{self.model}#{self.instance}"
        prior = self.policy.retry_after
        if limits := self.policy.image_limits:
            images = _wire_images(messages, self.prepared_sources)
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
                sources = tuple(dict.fromkeys(origins)) if removed <= 8 and all(origins) else ()
                raise ContextRequestRejected(ImageLimitRejection(*measurement, limits, count, size, removed, sources))
            if isinstance(prior, ImageLimitRejection) and (
                len(self.prepared_sources) != len(messages)
                or any(origin in prior.image_source_ids for origin, _ in images)
            ):
                raise ContextRetryRefused("The prepared retry still includes a selected older image occurrence")
        if self.policy.target:
            if route != self.policy.target:
                raise ContextRetryRefused("The context retry route changed")
            available = self.context_window - self.reserved_tokens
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
            if any(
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
            if not isinstance(prior, ImageLimitRejection) and (
                evidence.input_tokens >= prior.input_tokens
                or evidence.input_bytes >= prior.input_bytes
            ):
                raise ContextRetryRefused("The prepared native context did not shrink")
        if self.policy.max_input_tokens is not None:
            limit = min(self.policy.max_input_tokens, max(0, self.context_window - self.reserved_tokens))
            if isinstance(prior, LocalInputLimitRejection) and prior.input_limit != limit:
                raise ContextRetryRefused("The estimated native input limit changed")
            if evidence.input_tokens > limit:
                raise ContextRequestRejected(LocalInputLimitRejection(*measurement, input_limit=limit))
        return evidence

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


def _wire_images(messages, sources):
    """Count serialized image occurrences and the full bytes of inline data URLs."""
    images = []
    for index, message in enumerate(messages):
        content = message.get("content")
        if not isinstance(content, list):
            continue
        origin = sources[index] if len(sources) == len(messages) else None
        for part in content:
            if not isinstance(part, dict) or part.get("type") != "image_url":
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
