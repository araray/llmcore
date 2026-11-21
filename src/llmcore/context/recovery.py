"""Proof of a rejected native input and a fence for a smaller retry."""

from __future__ import annotations

import json
from collections import Counter
from dataclasses import dataclass
from typing import Any

from llmcore.exceptions import ContextLengthError
from llmcore.models import Message
from llmcore.tokens import EstimateCounter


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


class ContextRequestRejected(ContextLengthError):
    """One completed SDK request rejected before producing a completion."""

    def __init__(self, receipt: ChatInputRejection):
        self.receipt = receipt
        self.status_code = 400
        super().__init__(
            receipt.model,
            receipt.context_window,
            receipt.input_tokens,
            "The provider refused the chat input on context length.",
        )


class ContextRetryRefused(ContextLengthError):
    """The requested context retry was fenced before SDK dispatch."""

    def __init__(self, detail: str):
        self.detail = detail
        super().__init__(message=detail)


@dataclass(frozen=True, slots=True)
class ContextRecovery:
    """Opt in to rejection evidence and, optionally, pin a configured recovery route."""

    retry_after: ChatInputRejection | None = None
    target: str | None = None

    def __post_init__(self) -> None:
        if self.retry_after is not None and not isinstance(self.retry_after, ChatInputRejection):
            raise ValueError("A context retry needs the original rejection receipt")
        if self.target is not None and (
            not isinstance(self.target, str) or not self.target.strip()
        ):
            raise ValueError("A context recovery route needs an exact configured target")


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

    async def send(self, client: Any, messages: list[dict], params: dict) -> Any:
        from openai import APIStatusError
        from openai.types.chat import ChatCompletion

        params = dict(params)
        extensions = params.pop("extra_body", {})
        body = {**params, **extensions, "model": self.model, "messages": messages, "stream": False}
        encoded = json.dumps(
            {key: body[key] for key in ("messages", "tools", "response_format") if key in body},
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
        )
        evidence = ChatInputRejection(
            self.provider,
            self.instance,
            self.model,
            EstimateCounter().count(encoded),
            len(encoded.encode("utf-8")),
            self.context_window,
            self.reserved_tokens,
        )
        route = f"{self.provider}:{self.model}#{self.instance}"
        prior = self.policy.retry_after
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
            if (
                evidence.input_tokens >= prior.input_tokens
                or evidence.input_bytes >= prior.input_bytes
            ):
                raise ContextRetryRefused("The prepared native context did not shrink")

        try:
            return await client.with_options(max_retries=0).post(
                "/chat/completions",
                cast_to=ChatCompletion,
                body=body,
                options={"follow_redirects": False},
            )
        except APIStatusError as exc:
            if exc.status_code == 400 and exc.code == "context_length_exceeded":
                raise ContextRequestRejected(evidence) from None
            raise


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
