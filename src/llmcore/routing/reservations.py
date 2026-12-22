"""Price a bounded text completion and admit each paid dispatch against a caller-owned ledger."""

from __future__ import annotations

import asyncio
import hashlib
import json
import uuid
from collections.abc import AsyncGenerator, Awaitable, Callable, Mapping
from contextlib import aclosing, asynccontextmanager
from dataclasses import dataclass, replace
from decimal import ROUND_CEILING, Decimal
from time import monotonic_ns
from typing import TYPE_CHECKING, Any, Protocol

from llmcore.context.native_input import CHAT_COMPLETIONS_API, RESPONSES_API
from llmcore.context.recovery import ContextRequestRejected, is_native_context_rejection
from llmcore.exceptions import ProviderError
from llmcore.model_cards.schema import ModelCard
from llmcore.routing.http_observation import http_scope
from llmcore.routing.verified_chat import VerifiedChatCapture
from llmcore.sessions.completion import NativeStreamEvidence, validate_completion_key
from llmcore.usage import reported_cache_read_tokens, reported_reasoning_tokens

if TYPE_CHECKING:
    from llmcore.context.recovery import ContextRecoveryDispatch
    from llmcore.routing.observations import ResolvedObservation
    from llmcore.usage import NativeToolResultCapture


class SpendError(ValueError):
    """The request cannot proceed under the caller's spending contract."""


class DestinationChanged(SpendError):
    """A pinned provider destination cannot be confirmed before dispatch."""

    def __init__(self):
        super().__init__("The guarded chat destination is unavailable or changed")


class SpendAdmissionUnavailable(SpendError):
    """The spending store could not confirm admission before provider dispatch."""


class SpendUnconfirmed(SpendError):
    """A dispatched attempt cannot supply a confirmed receipt or exact-route answer."""

    retryable = False

    def __init__(
        self, message: str = "Dispatched attempt could not be confirmed.",
        *, provider_error: ProviderError | None = None, rejected_before_response: bool = False,
        in_band: bool = False,
    ):
        super().__init__(message)
        self.provider_error = provider_error
        self.rejected_before_response = rejected_before_response
        self.in_band = in_band


def pooled_fallback_error(error: BaseException | None) -> ProviderError | None:
    """Return evidence of a definite rejection before a guarded answer began."""
    if not isinstance(error, SpendUnconfirmed) or not error.rejected_before_response:
        return None
    provider_error = error.provider_error
    if provider_error is not None and provider_error.status_code == 429:
        # Only an SDK HTTP rejection authorizes another paid dispatch. A timeout,
        # arbitrary HTTP 5xx or an error inferred from text has no such proof.
        from openai import APIStatusError

        original = provider_error.original_exception
        if isinstance(original, APIStatusError) and original.status_code == 429:
            return provider_error
    return None


@dataclass(frozen=True)
class GuardedPoolCooldownRecovery:
    """Retain verified pool cooldowns and restore their original UTC deadlines in milliseconds."""

    record: Callable[[str, int], Awaitable[None]]
    previous: Mapping[str, int]


@dataclass(frozen=True)
class SpendQuote:
    provider: str
    model: str
    price_revision: str
    input_limit: int
    output_limit: int
    input_nusd: int  # Upper tariff per token in billionths of a US dollar.
    output_nusd: int
    configured_instance: str | None = None

    @property
    def ceiling_nusd(self) -> int:
        return self.input_limit * self.input_nusd + self.output_limit * self.output_nusd

    @classmethod
    def from_card(
        cls, provider: str, model: str, card: ModelCard | None, output_limit: int
    ) -> SpendQuote:
        pricing = card.pricing if card else None
        if (
            not pricing
            or card.provider != provider
            or model not in (card.model_id, *(card.aliases or ()))
            or pricing.currency != "USD"
            or not pricing.per_million_tokens
            or pricing.per_unit
        ):
            raise SpendError(f"No supported USD text tariff for {provider}:{model}")
        context = card.context
        if (
            not context
            or context.max_input_tokens <= 0
            or (context.max_output_tokens is not None and context.max_output_tokens <= 0)
            or type(output_limit) is not int
            or output_limit <= 0
        ):
            raise SpendError("Shared spending requires finite model input and output ceilings")

        # Use the largest applicable tariff across every context bracket. A local
        # token estimate can omit serialized tool schemas and provider framing.
        rates = [pricing.per_million_tokens]
        rates.extend(pricing.rates_for(t.threshold_tokens) for t in pricing.context_tiers or [])

        def ceiling(fields: tuple[str, ...]) -> int:
            values = [
                Decimal(str(v))
                for rate in rates
                for field in fields
                if (v := getattr(rate, field)) is not None
            ]
            if any(not v.is_finite() or v < 0 for v in values):
                raise SpendError("Invalid model tariff")
            return int((max(values) * 1000).to_integral_value(rounding=ROUND_CEILING))

        revision = json.dumps(
            {
                "context": context.model_dump(mode="json"),
                "pricing": pricing.model_dump(mode="json"),
            },
            sort_keys=True,
            separators=(",", ":"),
        )
        return cls(
            provider,
            model,
            hashlib.sha256(revision.encode()).hexdigest(),
            context.max_input_tokens,
            min(context.max_output_tokens or output_limit, output_limit),
            ceiling(("input", "cached_input", "cache_write")),
            ceiling(("output", "reasoning_output")),
        )


class SpendGuard(Protocol):
    """A successful admit authorizes one send. Reused attempt IDs must refuse dispatch."""

    output_limit: int

    async def admit(self, attempt: str, quote: SpendQuote) -> None: ...
    async def finish(
        self, attempt: str, *, usage: dict[str, int] | None, model: str | None
    ) -> None: ...


@dataclass(frozen=True)
class VerifiedTextReply:
    """Visible text and provider usage from a destination-bound terminal reply."""

    text: str
    finish_reason: str
    model: str
    destination_revision: str
    prompt_tokens: int
    completion_tokens: int
    output_limit: int | None = None
    reasoning_limit: int | None = None
    reasoning_tokens: int | None = None
    cached_prompt_tokens: int | None = None


@dataclass(frozen=True, slots=True)
class CardStreamTerminal:
    """Internal boundary for retaining a verified native reply before settlement."""

    attempt: str
    quote: SpendQuote
    usage: dict[str, int]


_RESPONSES_COUNT_FIELDS = frozenset({
    "model", "input", "instructions", "tools", "tool_choice", "reasoning", "text", "parallel_tool_calls", "truncation",
})


def _guarded_responses_input(item: dict) -> bool:
    if not isinstance(item, dict):
        return False
    kind = item.get("type", "message")
    if kind == "message":
        content = item.get("content")
        return item.get("role") in ("user", "assistant", "system", "developer") and (
            isinstance(content, str) or isinstance(content, list) and all(
                isinstance(part, dict) and part.get("type") in ("input_text", "output_text")
                and isinstance(part.get("text"), str) for part in content
            )
        )
    if kind == "reasoning":
        return isinstance(item.get("encrypted_content"), str) and bool(item["encrypted_content"])
    if kind == "function_call":
        return all(isinstance(item.get(key), str) for key in ("call_id", "name", "arguments"))
    return kind == "function_call_output" and all(isinstance(item.get(key), str) for key in ("call_id", "output"))


def reported_token_counts(response: dict[str, Any]) -> dict[str, int] | None:
    """Return complete provider counts that agree with any supplied total."""
    counts = response.get("usage")
    fields = ("prompt_tokens", "completion_tokens")
    if not isinstance(counts, dict) or any(
        type(counts.get(k)) is not int or counts[k] < 0 for k in fields
    ):
        return None
    result = {key: counts[key] for key in fields}
    total = counts.get("total_tokens", sum(result.values()))
    if type(total) is not int or total != sum(result.values()):
        return None
    return result


@dataclass(frozen=True)
class GuardedAttempt:
    guard: SpendGuard
    quote: SpendQuote
    observation: ResolvedObservation | None = None
    completion_key: str | None = None
    tool_result_capture: NativeToolResultCapture | None = None
    expected_destination_revision: str | None = None
    allow_tool_proposal_rejection: bool = False
    stage_native_openrouter: bool = False
    verified_chat_capture: VerifiedChatCapture | None = None
    stage_native_card: bool = False
    accept_truncated_tool_stream: bool = False

    def __post_init__(self):
        if self.verified_chat_capture is not None and getattr(self.quote, "charge_basis", None) is not None:
            raise SpendError("Verified chat capture requires a card-priced native transport")

    def _sdk_sender(self, client: Any, *, api: str = CHAT_COMPLETIONS_API):
        sdk = client.with_options(max_retries=0)
        if expected := self.expected_destination_revision:
            from llmcore.routing.destination import native_chat_revision

            if native_chat_revision(sdk, api=api) != expected:
                raise DestinationChanged()
            if self.observation is not None:
                self.observation.destination_revision = expected
        return sdk.post

    def _body(self, messages: list[dict], params: dict, output_key: str, *, stream: bool,
              text_extensions: frozenset[str] = frozenset()) -> dict:
        # Qualify the actual serialized shape at the SDK call site. Gate built-in
        # paid tools, media, extra completions and wire overrides before admission.
        if any(
            m.get("content") is not None and not isinstance(m["content"], str) for m in messages
        ):
            raise SpendError("Shared spending requires text-only messages")
        if any(t.get("type") != "function" for t in params.get("tools", [])):
            raise SpendError("Shared spending supports local function tools")
        allowed_extensions = {"thinking", "reasoning_effort"} | text_extensions
        if params.get("n", 1) != 1 or set(params.get("extra_body", {})) - allowed_extensions:
            raise SpendError("Unpriced provider options in guarded request")
        allowed = {
            output_key,
            "extra_body",
            "tools",
            "tool_choice",
            "n",
            "temperature",
            "top_p",
            "presence_penalty",
            "frequency_penalty",
            "stop",
            "seed",
            "response_format",
            "parallel_tool_calls",
            "logprobs",
            "top_logprobs",
            "logit_bias",
        }
        if set(params) - allowed:
            raise SpendError("Unpriced transport options in guarded request")
        limit = params.get(output_key, self.quote.output_limit)
        if type(limit) is not int or limit <= 0:
            raise SpendError("Invalid output limit")
        params = {**params, output_key: min(limit, self.quote.output_limit)}
        extensions = params.pop("extra_body", {})
        return {
            "model": self.quote.model,
            "messages": messages,
            "stream": stream,
            **params,
            **extensions,
        }

    async def _admit(self) -> str:
        attempt = self.completion_key or uuid.uuid4().hex
        observation = self.observation
        started = monotonic_ns() if observation is not None else 0
        try:
            await self.guard.admit(attempt, self.quote)
        except SpendAdmissionUnavailable:
            # No confirmed admission or spending refusal to attach to the attempt.
            raise
        except Exception as exc:
            if observation is not None:
                observation.reserve(attempt, admission_ns=monotonic_ns() - started, denied=True)
            raise SpendError(f"Shared budget admission failed: {exc}") from exc
        if observation is not None:
            observation.reserve(attempt, admission_ns=monotonic_ns() - started)
        return attempt

    async def _finish(self, attempt: str, *, usage: dict[str, int] | None, model: str | None) -> None:
        try:
            await self.guard.finish(attempt, usage=usage, model=model)
        except Exception as exc:
            raise SpendUnconfirmed("Dispatched attempt could not be settled") from exc

    def _capture_request(self, body: dict) -> str | None:
        capture = self.verified_chat_capture
        if capture is None:
            return None
        if not self.expected_destination_revision or self.completion_key is None:
            raise SpendError("Verified chat capture requires a pinned destination and charge ID")
        try:
            validate_completion_key(self.completion_key)
            return capture.prepare(body)
        except (ValueError, TypeError, RecursionError) as exc:
            raise SpendError("The guarded request cannot be encoded for recovery") from exc

    async def _finish_reply(self, attempt, *, body, digest, raw, usage, model):
        capture = self.verified_chat_capture
        capture_error = None
        if capture is not None:
            try:
                reply = None
                limit = body.get("max_completion_tokens", body.get("max_tokens", self.quote.output_limit))
                if (raw is not None and usage is not None and usage["prompt_tokens"] <= self.quote.input_limit
                        and usage["completion_tokens"] <= limit):
                    reply = capture.verify(body, digest, self.expected_destination_revision, raw, usage)
                if reply is None:
                    raise ValueError("The provider did not supply a bounded verified reply")
                await capture.save(attempt, reply)
            except Exception as exc:
                capture_error = exc
        # A failure to retain a reply does not erase valid provider usage.
        await self._finish(attempt, usage=usage, model=model)
        if capture_error is not None:
            raise SpendUnconfirmed("Dispatched chat reply could not be retained for recovery") from capture_error

    def _text_reply_limit(self, body: dict) -> int:
        limit = getattr(self.guard, "verified_text_reply_limit", 0)
        if (type(limit) is int and limit > 0 and self.expected_destination_revision and not body.get("tools")
                and callable(getattr(self.guard, "stage_verified_text_reply", None))):
            return limit
        return 0

    async def _stage_text_reply(self, attempt, text, reason, usage, body, reported_usage):
        limit = body.get(
            "max_output_tokens", body.get("max_completion_tokens", body.get("max_tokens", self.quote.output_limit)),
        )
        if (reason not in ("stop", "length") or usage is None
                or type(limit) is not int or limit <= 0
                or usage["prompt_tokens"] > self.quote.input_limit
                or usage["completion_tokens"] > min(limit, self.quote.output_limit)):
            return
        try:
            thinking = body.get("thinking_token_budget")
            cached = reported_cache_read_tokens(reported_usage)
            await self.guard.stage_verified_text_reply(attempt, VerifiedTextReply(
                text, reason, self.quote.model, self.expected_destination_revision, **usage,
                output_limit=limit,
                reasoning_limit=thinking if type(thinking) is int and 0 <= thinking <= limit else None,
                reasoning_tokens=reported_reasoning_tokens(reported_usage, usage["completion_tokens"]),
                cached_prompt_tokens=cached if cached is not None and cached <= usage["prompt_tokens"] else None,
            ))
        except Exception as exc:
            raise SpendUnconfirmed("Dispatched text reply could not be saved for settlement") from exc

    async def _stage_buffered_text_reply(self, attempt, body, raw, usage) -> None:
        limit = self._text_reply_limit(body)
        if not limit or raw.get("error"):
            return
        choices = raw.get("choices")
        if not isinstance(choices, list) or len(choices) != 1 or not isinstance(choice := choices[0], dict):
            return
        message = choice.get("message")
        if (choice.get("index", 0) == 0 and isinstance(message, dict) and message.get("role") == "assistant"
                and not any(message.get(key) for key in ("tool_calls", "function_call", "refusal"))
                and isinstance(content := message.get("content"), str)
                and len(content.encode(errors="surrogatepass")) <= limit):
            await self._stage_text_reply(attempt, content, choice.get("finish_reason"), usage, body, raw.get("usage"))

    def _confirm_pool_usage(self, usage: dict[str, int] | None) -> None:
        if self.quote.configured_instance is None:
            return
        if usage is None:
            raise SpendUnconfirmed("The guarded pool member returned no verified usage receipt")
        if usage["prompt_tokens"] > self.quote.input_limit or usage["completion_tokens"] > self.quote.output_limit:
            raise SpendUnconfirmed("The guarded pool member exceeded its admitted token limits")

    async def create(
        self, client: Any, messages: list[dict], params: dict, *, output_key: str,
        map_error: Callable[[Exception, str], ProviderError] | None = None,
        context_recovery: ContextRecoveryDispatch | None = None,
    ) -> Any:
        body = self._body(messages, params, output_key, stream=False)
        context_evidence = context_recovery.check(body, guarded_output_tokens=body[output_key]) if context_recovery else None
        digest = self._capture_request(body)
        from openai import APIStatusError
        from openai.types.chat import ChatCompletion

        # The SDK's typed request API prohibits redirects per dispatch without
        # changing the shared HTTP client or its ordinary retry policy.
        send = self._sdk_sender(client)
        attempt = await self._admit()
        try:
            response = await send(
                "/chat/completions",
                cast_to=ChatCompletion,
                body=body,
                options={"follow_redirects": False},
            )
            raw = response.model_dump(exclude_none=True)
            if self.observation is not None:
                self.observation.received(raw, sdk=True)
            model = raw.get("model")
            usage = reported_token_counts(raw) if model == self.quote.model else None
        except BaseException as exc:
            await self._finish(attempt, usage=None, model=None)
            if context_evidence is not None and is_native_context_rejection(exc):
                raise ContextRequestRejected(context_evidence) from None
            if self.quote.configured_instance and isinstance(exc, Exception):
                mapped = map_error(exc, self.quote.model) if map_error and isinstance(exc, APIStatusError) else None
                raise SpendUnconfirmed(
                    "Dispatched pool member could not confirm its outcome",
                    provider_error=mapped if isinstance(mapped, ProviderError) else None,
                    rejected_before_response=isinstance(exc, APIStatusError),
                ) from exc
            raise
        try:
            await self._stage_buffered_text_reply(attempt, body, raw, usage)
        finally:
            await self._finish_reply(attempt, body=body, digest=digest, raw=raw, usage=usage,
                                     model=model if isinstance(model, str) else None)
        if model != self.quote.model:
            raise SpendUnconfirmed("Provider response did not confirm the selected model")
        self._confirm_pool_usage(usage)
        return response

    async def create_httpx(
        self, client: Any, messages: list[dict], params: dict, *, output_key: str,
        check_response: Callable[[Any, str], None], text_extensions: frozenset[str] = frozenset(),
        context_recovery: ContextRecoveryDispatch | None = None,
        classify_context_rejection: Callable[[Any, Any], ContextRequestRejected | None] | None = None,
    ) -> dict:
        """Admit and settle one exact buffered Chat Completions HTTP request."""
        from llmcore.routing.destination import native_chat_request_revision

        body = self._body(messages, params, output_key, stream=False, text_extensions=text_extensions)
        context_evidence = context_recovery.check(body, guarded_output_tokens=body[output_key]) if context_recovery else None
        digest = self._capture_request(body)
        request = client.build_request("POST", "chat/completions", json=body)
        actual = native_chat_request_revision(str(request.url))
        expected = self.expected_destination_revision
        if actual is None or (expected is not None and actual != expected):
            raise DestinationChanged()
        if expected is not None and self.observation is not None:
            self.observation.destination_revision = actual
        attempt = await self._admit()
        try:
            response = await client.send(request, follow_redirects=False)
            if not response.is_success:
                if context_evidence is not None and classify_context_rejection is not None:
                    if rejection := classify_context_rejection(response, context_evidence):
                        raise rejection
                check_response(response, self.quote.model)
            raw = response.json()
            if not isinstance(raw, dict):
                raise SpendUnconfirmed("The completion response was not a JSON object")
            if self.observation is not None:
                self.observation.received(raw)
            model = raw.get("model")
            usage = reported_token_counts(raw) if model == self.quote.model else None
        except BaseException:
            await self._finish(attempt, usage=None, model=None)
            raise
        try:
            await self._stage_buffered_text_reply(attempt, body, raw, usage)
        finally:
            await self._finish_reply(attempt, body=body, digest=digest, raw=raw, usage=usage,
                                     model=model if isinstance(model, str) else None)
        if model != self.quote.model:
            raise SpendUnconfirmed("Provider response did not confirm the selected model")
        self._confirm_pool_usage(usage)
        return raw

    def _stream_body(self, messages, params, output_key, *, text_extensions=frozenset()) -> dict:
        stream_options = params.get("stream_options", {"include_usage": True})
        if (
            not isinstance(stream_options, dict) or set(stream_options) != {"include_usage"}
            or stream_options["include_usage"] is not True
        ):
            raise SpendError("Guarded streams require a provider usage trailer")
        if (params.get("tools") or "tool_choice" in params) and self.completion_key is None:
            raise SpendError("Guarded tool streams require a pinned completion")
        body = self._body(
            messages, {key: value for key, value in params.items() if key != "stream_options"},
            output_key, stream=True, text_extensions=text_extensions,
        )
        body["stream_options"] = {"include_usage": True}
        return body

    def stream(
        self,
        client: Any,
        messages: list[dict],
        params: dict,
        *,
        output_key: str,
        chunks: Callable[[Any, str], AsyncGenerator[dict[str, Any], None]],
        extract_text: Callable[[dict[str, Any]], str],
        map_error: Callable[[Exception, str], Exception],
        context_recovery: ContextRecoveryDispatch | None = None,
        allow_usage_trailer: bool = False,
    ) -> AsyncGenerator[dict[str, Any] | CardStreamTerminal, None]:
        """Open one SDK request on first pull and settle verified terminal usage."""
        body = self._stream_body(messages, params, output_key)
        context_evidence = context_recovery.check(body, guarded_output_tokens=body[output_key]) if context_recovery else None

        @asynccontextmanager
        async def open_stream(send):
            from openai import AsyncStream
            from openai.types.chat import ChatCompletionChunk

            with http_scope(self.observation.http_capture if self.observation is not None else None):
                response = await send(
                    "/chat/completions",
                    cast_to=ChatCompletionChunk,
                    body=body,
                    options={"follow_redirects": False},
                    stream=True,
                    stream_cls=AsyncStream[ChatCompletionChunk],
                )
            async with aclosing(chunks(response, self.quote.model)) as source:
                yield source

        return self._verified_stream(
            body, lambda: open_stream(self._sdk_sender(client)), extract_text=extract_text,
            map_error=map_error, context_evidence=context_evidence, allow_usage_trailer=allow_usage_trailer, sdk=True,
        )

    def _responses_body(self, body, *, stream, context_recovery=None):
        allowed = {"model", "input", "instructions", "stream", "tools", "tool_choice", "reasoning", "text",
                   "include", "store", "max_output_tokens", "temperature", "top_p", "parallel_tool_calls", "truncation"}
        if (not self.expected_destination_revision or self.verified_chat_capture is not None
                or getattr(self.quote, "charge_basis", None) is not None):
            raise SpendError("Guarded Responses requires a pinned destination and card-priced text")
        if (set(body) - allowed or body.get("model") != self.quote.model or body.get("stream") is not stream
                or body.get("store") is not False or body.get("truncation") not in (None, "disabled")
                or body.get("include", []) not in ([], ["reasoning.encrypted_content"])
                or not isinstance(body.get("instructions", ""), str)
                or not all(_guarded_responses_input(item) for item in body["input"])
                or any(tool.get("type") != "function" for tool in body.get("tools", ()))):
            raise SpendError("Guarded Responses requires stateless text and local function tools")
        if (not stream or self.completion_key is None) and (
            body.get("tools") or body.get("tool_choice") not in (None, "none")
            or context_recovery is not None
            or any(item.get("type", "message") != "message" for item in body["input"])
        ):
            if not stream:
                raise SpendError("Guarded buffered Responses requires stateless tool-free text")
            raise SpendError("Guarded Responses tool and context recovery streams require a pinned completion")
        if not stream and self.completion_key is not None:
            raise SpendError("Guarded buffered Responses requires a request without a saved completion key")
        limit = body.get("max_output_tokens", self.quote.output_limit)
        if type(limit) is not int or limit <= 0:
            raise SpendError("Invalid guarded Responses output limit")
        return {**body, "max_output_tokens": min(limit, self.quote.output_limit)}

    async def create_responses(self, client, body, *, map_error, context_recovery=None, count_input=False):
        """Admit a stateless buffered SDK request and settle the original charge."""
        from openai import APIStatusError

        from llmcore.providers.openai_responses import guarded_response_usage, normalize_guarded_response_text

        body = self._responses_body(body, stream=False, context_recovery=context_recovery)
        if count_input and getattr(self.guard, "requires_admission_before_input", False) is not True:
            body = json.loads(json.dumps(body, allow_nan=False))
            tokens = await self._count_responses_input(client, body)
            attempt_scope = replace(self, quote=self._responses_input_quote(tokens))
        else:
            attempt_scope = self

        send = self._sdk_sender(client, api=RESPONSES_API)
        attempt = await attempt_scope._admit()
        usage = None
        try:
            try:
                with http_scope(self.observation.http_capture if self.observation is not None else None):
                    response = await send("/responses", cast_to=dict, body=body, options={"follow_redirects": False})
            except Exception as exc:
                rejected = isinstance(exc, APIStatusError)
                mapped = map_error(exc, self.quote.model) if rejected else None
                raise SpendUnconfirmed(
                    "Dispatched Responses request could not confirm its outcome", provider_error=mapped,
                    rejected_before_response=rejected,
                ) from exc
            reported = guarded_response_usage(response, self.quote.model)
            usage = reported_token_counts({"usage": reported})
            if usage is None:
                raise SpendUnconfirmed("Responses reply did not confirm its model and terminal usage")
            if self.observation is not None:
                self.observation.received({"model": self.quote.model, "usage": reported}, sdk=True)
            if (usage["prompt_tokens"] > attempt_scope.quote.input_limit
                    or usage["completion_tokens"] > body["max_output_tokens"]):
                raise SpendUnconfirmed("The guarded Responses request exceeded its admitted token limits")
            raw = normalize_guarded_response_text(response)
            await attempt_scope._stage_buffered_text_reply(attempt, body, raw, usage)
            return raw
        finally:
            await attempt_scope._finish(attempt, usage=usage, model=self.quote.model if usage is not None else None)

    def _responses_input_quote(self, tokens):
        if tokens is None:
            return self.quote
        if tokens > self.quote.input_limit:
            raise SpendError("The counted Responses input exceeds the model card's input limit")
        return replace(self.quote, input_limit=tokens)

    def stream_responses(self, client, body, *, chunks, extract_text, map_error, context_recovery=None, count_input=False):
        """Admit the prepared, destination-bound Responses SDK request once."""
        body = self._responses_body(body, stream=True, context_recovery=context_recovery)
        count_input = count_input and getattr(self.guard, "requires_admission_before_input", False) is not True
        if count_input:
            # Take a private JSON snapshot before the first await. The same ordered
            # instructions, input items and tool schemas go to both endpoints.
            try:
                body = json.loads(json.dumps(body, allow_nan=False))
            except (TypeError, ValueError) as exc:
                raise SpendError("The guarded Responses input is not valid JSON") from exc
        context_evidence = context_recovery.check(
            body, api=RESPONSES_API, guarded_output_tokens=body["max_output_tokens"],
        ) if context_recovery else None

        @asynccontextmanager
        async def open_stream(send):
            from openai import AsyncStream
            from openai.types.responses import Response, ResponseStreamEvent

            with http_scope(self.observation.http_capture if self.observation is not None else None):
                response = await send(
                    "/responses", cast_to=Response, body=body, options={"follow_redirects": False},
                    stream=True, stream_cls=AsyncStream[ResponseStreamEvent],
                )
            async with aclosing(chunks(response)) as source:
                yield source

        def verified(attempt):
            return attempt._verified_stream(
                body, lambda: open_stream(attempt._sdk_sender(client, api=RESPONSES_API)), extract_text=extract_text,
                map_error=map_error, context_evidence=context_evidence, sdk=True, api=RESPONSES_API,
            )

        async def counted():
            tokens = await self._count_responses_input(client, body)
            if context_recovery is not None:
                context_recovery.check_counted_input(context_evidence, tokens)
            quote = self._responses_input_quote(tokens)
            async with aclosing(verified(replace(self, quote=quote))) as source:
                async for chunk in source:
                    yield chunk

        if not count_input and context_recovery is not None:
            context_recovery.check_counted_input(context_evidence, None)
        return counted() if count_input else verified(self)

    async def _count_responses_input(self, client, body) -> int | None:
        from openai import APIError

        def input_json():
            return json.dumps({key: value for key, value in body.items() if key in _RESPONSES_COUNT_FIELDS},
                              separators=(",", ":"), allow_nan=False)

        send = self._sdk_sender(client, api=RESPONSES_API)
        encoded = input_json()
        try:
            counted = await send("/responses/input_tokens", cast_to=dict, body=json.loads(encoded),
                                 options={"follow_redirects": False})
        except (APIError, json.JSONDecodeError):
            return None
        if hashlib.sha256(input_json().encode()).digest() != hashlib.sha256(encoded.encode()).digest():
            raise SpendError("The guarded Responses input changed during token counting")
        if not isinstance(counted, dict) or counted.get("object") != "response.input_tokens":
            return None
        tokens = counted.get("input_tokens")
        return tokens if type(tokens) is int and 0 < tokens < 2**63 else None

    def stream_httpx(
        self,
        client: Any,
        messages: list[dict],
        params: dict,
        *,
        output_key: str,
        chunks: Callable[[Any], AsyncGenerator[dict[str, Any], None]],
        extract_text: Callable[[dict[str, Any]], str],
        check_response: Callable[[Any, str], None],
        text_extensions: frozenset[str] = frozenset(),
        named_tool_stop: str | None = None,
        context_recovery: ContextRecoveryDispatch | None = None,
        classify_context_rejection: Callable[[Any, Any], ContextRequestRejected | None] | None = None,
    ) -> AsyncGenerator[dict[str, Any] | CardStreamTerminal, None]:
        """Stream a pinned HTTPX Chat Completions request with one budget admission."""
        from llmcore.routing.destination import native_chat_request_revision

        body = self._stream_body(messages, params, output_key, text_extensions=text_extensions)
        context_evidence = context_recovery.check(body, guarded_output_tokens=body[output_key]) if context_recovery else None

        @asynccontextmanager
        async def open_stream(request):
            with http_scope(self.observation.http_capture if self.observation is not None else None):
                response = await client.send(request, follow_redirects=False, stream=True)
            async with aclosing(response):
                if not response.is_success:
                    await response.aread()
                    if context_evidence is not None and classify_context_rejection is not None:
                        if rejection := classify_context_rejection(response, context_evidence):
                            raise rejection
                    check_response(response, self.quote.model)
                async with aclosing(chunks(response)) as source:
                    yield source

        def prepare():
            request = client.build_request("POST", "chat/completions", json=body)
            actual = native_chat_request_revision(str(request.url))
            expected = self.expected_destination_revision
            if actual is None or (expected is not None and actual != expected):
                raise DestinationChanged()
            if expected is not None and self.observation is not None:
                self.observation.destination_revision = actual
            return open_stream(request)

        return self._verified_stream(body, prepare, extract_text=extract_text, named_tool_stop=named_tool_stop)

    def _verified_stream(
        self, body, prepare, *, extract_text, map_error=None, context_evidence=None, allow_usage_trailer=False,
        named_tool_stop=None, sdk=False, api=CHAT_COMPLETIONS_API,
    ) -> AsyncGenerator[dict[str, Any] | CardStreamTerminal, None]:
        if self.tool_result_capture is not None:
            if api == RESPONSES_API:
                self.tool_result_capture.observe_openai_responses(body)
            else:
                self.tool_result_capture.observe(body["messages"])
        size_limit = self._text_reply_limit(body)
        digest = self._capture_request(body)
        capture_limit = self.verified_chat_capture.max_bytes if self.verified_chat_capture else 0

        async def consume() -> AsyncGenerator[dict[str, Any] | CardStreamTerminal, None]:
            opened = prepare()
            text_limit = max(size_limit, capture_limit)
            text_parts: list[str] | None = [] if text_limit else None
            size = 0
            evidence = NativeStreamEvidence(
                allow_tools=bool(body.get("tools")), allow_usage_trailer=allow_usage_trailer,
                named_tool_stop=named_tool_stop,
            )
            usage = None
            reported_usage = None
            attempt = await self._admit()
            responded = False
            try:
                async with opened as source:
                    responded = True
                    async for chunk in source:
                        response_id = chunk.get("id") if isinstance(chunk, dict) else None
                        if (
                            usage is not None or not isinstance(response_id, str) or not response_id.strip()
                            or chunk.get("model") != self.quote.model
                        ):
                            raise SpendUnconfirmed("Stream frames did not confirm a single charged reply")
                        has_usage = chunk.get("usage") is not None
                        counts = reported_token_counts(chunk) if has_usage else None
                        text = extract_text(chunk)
                        evidence.observe(chunk, text, reported_usage=counts is not None)
                        if evidence.invalid:
                            raise SpendUnconfirmed("Stream frames did not confirm a single charged reply")
                        if text_parts is not None and text:
                            size += len(text.encode(errors="surrogatepass"))
                            if size <= text_limit:
                                text_parts.append(text)
                            else:
                                text_parts = None
                        if has_usage:
                            usage = counts
                            reported_usage = chunk["usage"]
                            if usage is None or not evidence.finish_reason:
                                raise SpendUnconfirmed("Stream did not supply a valid terminal usage receipt")
                        yield chunk
                reason, calls = evidence.require_terminal(
                    allow_rejection=self.allow_tool_proposal_rejection,
                    accept_truncated_tools=api == RESPONSES_API or (
                        self.accept_truncated_tool_stream and self.expected_destination_revision is not None
                    ),
                )
                if usage is None:
                    raise SpendUnconfirmed("Stream ended without a provider usage receipt")
            except BaseException as exc:
                await self._finish(attempt, usage=None, model=None)
                if not responded and isinstance(exc, ContextRequestRejected):
                    raise
                if context_evidence is not None and not responded and is_native_context_rejection(exc):
                    raise ContextRequestRejected(context_evidence) from None
                if isinstance(exc, (GeneratorExit, asyncio.CancelledError, SpendUnconfirmed)):
                    raise
                if not isinstance(exc, Exception):
                    raise
                sdk_rejection = False
                if sdk:
                    from openai import APIStatusError

                    sdk_rejection = isinstance(exc, APIStatusError)
                mapped = map_error(exc, self.quote.model) if sdk_rejection else exc
                provider_error = mapped if isinstance(mapped, ProviderError) else None
                raise SpendUnconfirmed(
                    "Dispatched stream could not confirm its outcome", provider_error=provider_error,
                    rejected_before_response=not responded and sdk_rejection,
                ) from exc
            if self.observation is not None:
                self.observation.mark_stream_drained()
                self.observation.received({"model": self.quote.model, "usage": reported_usage}, sdk=sdk)
            raw = None
            if digest is not None and text_parts is not None and size <= capture_limit:
                message = {"role": "assistant", "content": "".join(text_parts)}
                if calls is not None:
                    message["tool_calls"] = calls
                raw = {"id": evidence.response_id, "usage": reported_usage,
                       "choices": [{"message": message, "finish_reason": reason}]}
            try:
                if size_limit and text_parts is not None and size <= size_limit:
                    await self._stage_text_reply(attempt, "".join(text_parts), reason, usage, body, reported_usage)
                limit = min(self.quote.output_limit, body.get("max_output_tokens", self.quote.output_limit))
                if (self.stage_native_card and usage["prompt_tokens"] <= self.quote.input_limit
                        and usage["completion_tokens"] <= limit):
                    yield CardStreamTerminal(attempt, self.quote, usage)
            finally:
                # A local staging failure still leaves verified provider usage.
                await self._finish_reply(attempt, body=body, digest=digest, raw=raw, usage=usage, model=self.quote.model)
            if api == RESPONSES_API and (
                usage["prompt_tokens"] > self.quote.input_limit or usage["completion_tokens"] > body["max_output_tokens"]
            ):
                raise SpendUnconfirmed("The guarded Responses request exceeded its admitted token limits")
            self._confirm_pool_usage(usage)

        return consume()
