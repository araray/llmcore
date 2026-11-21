"""Proof of a rejected native input and a fence for a smaller retry."""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any

from llmcore.exceptions import ContextLengthError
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
    """Opt in to definitive rejection evidence or request a strictly smaller retry."""

    retry_after: ChatInputRejection | None = None

    def __post_init__(self) -> None:
        if self.retry_after is not None and not isinstance(self.retry_after, ChatInputRejection):
            raise ValueError("A context retry needs the original rejection receipt")


@dataclass(frozen=True, slots=True)
class ContextRecoveryDispatch:
    """Producer-owned identity and budget for one resolved adapter entry."""

    policy: ContextRecovery
    provider: str
    instance: str
    model: str
    context_window: int
    reserved_tokens: int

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
        if prior := self.policy.retry_after:
            if (evidence.provider, evidence.instance, evidence.model) != (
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
