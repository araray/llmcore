"""Route Darwin's native tool intents to a scoped, effect-owning host."""

from __future__ import annotations

import json
import re
from collections.abc import Awaitable, Callable, Sequence
from dataclasses import dataclass
from uuid import UUID

from ...models import Message, Tool, ToolCall, ToolResult
from .hosted_advice import (
    _NATIVE_THINK_PROMPT,
    _PROMPTS,
    AdviceModelReply,
    _check_host_inputs,
    _describe_hosted,
    _HostModel,
    _reply_payload,
    _run_hosted_cycle,
    _StopAdvice,
)

_THINK = "cognitive.think"
_TERMINAL_NAMES = frozenset({"finish", "final_answer"})


@dataclass(frozen=True)
class HostedToolModelRequest:
    request_id: str
    operation: str
    ordinal: int
    messages: tuple[Message, ...]
    tools: tuple[Tool, ...]


@dataclass(frozen=True)
class HostedToolModelReply(AdviceModelReply):
    tool_calls: tuple[ToolCall, ...] = ()


@dataclass(frozen=True)
class HostedToolRequest:
    model_request_id: str
    provider_call_id: str
    call: ToolCall  # call.id is the host effect coordinate, independent of provider reuse.


@dataclass(frozen=True)
class HostedToolRunResult:
    status: str
    response: str = ""
    model_requests: int = 0
    tool_requests: int = 0
    termination_reason: str | None = None
    pending_effect: HostedToolRequest | None = None


class HostedToolDeferred(Exception):
    """The host needs approval or cannot yet confirm the effect's outcome."""

    def __init__(self, status: str):
        if status not in ("approval_pending", "effect_unconfirmed"):
            raise ValueError("A deferred tool must be awaiting approval or reconciliation")
        self.status = status
        super().__init__(status)


def describe_hosted_darwin_tools(registry) -> dict:
    prompts = tuple(_NATIVE_THINK_PROMPT if name == "thinking_prompt" else name for name in _PROMPTS)
    return {
        **_describe_hosted(registry, prompts),
        "protocol": "llmcore.hosted-darwin-tools.v1",
        "tools": "host_native",
        "native_calls_per_reply": 1,
    }


def _require_json(value):
    json.dumps(value, sort_keys=True, allow_nan=False)


class _HostTools:
    def __init__(self, definitions, request_tool, cap):
        self.definitions = {}
        for definition in definitions:
            if (not isinstance(definition, Tool) or not re.fullmatch(r"[a-zA-Z0-9_-]+", definition.name)
                    or definition.name in _TERMINAL_NAMES or definition.name in self.definitions):
                raise ValueError("Hosted Darwin requires unique native tool names and reserves finish and final_answer")
            _require_json(definition.parameters)
            self.definitions[definition.name] = definition.model_copy(deep=True)
        if not self.definitions or not callable(request_tool) or type(cap) is not int or cap < 1:
            raise ValueError("Hosted Darwin tools require a catalog, callback and positive effect limit")
        self._request_tool = request_tool
        self._cap = cap
        self.count = 0
        self.pending = None
        self.deferred = None
        self._result = None

    def get_tool_definitions(self, tool_names=None):
        names = self.definitions if tool_names is None else tool_names
        return [self.definitions[name].model_copy(deep=True) for name in names if name in self.definitions]

    def get_tool_names(self):
        return list(self.definitions)

    def reset_proposal(self):
        self.pending = self._result = None

    async def execute_tool(self, *, tool_call):
        pending = self.pending
        if pending is None or tool_call != pending.call:
            raise _StopAdvice("unadmitted_tool_call")
        # Darwin's ACT phase retries a returned error. Reuse the settled
        # feedback under the same coordinate before considering another effect.
        if self._result is not None:
            return self._result.model_copy(deep=True)
        if self.count >= self._cap:
            raise _StopAdvice("tool_attempt_limit")
        self.count += 1
        try:
            result = await self._request_tool(HostedToolRequest(
                pending.model_request_id, pending.provider_call_id, pending.call.model_copy(deep=True),
            ))
        except HostedToolDeferred as exc:
            self.deferred = pending
            raise _StopAdvice(exc.status) from None
        except Exception:
            self.deferred = pending
            raise _StopAdvice("effect_unconfirmed") from None
        if not isinstance(result, ToolResult) or result.tool_call_id != pending.call.id:
            self.deferred = pending
            raise _StopAdvice("effect_unconfirmed")
        self._result = result.model_copy(deep=True)
        return self._result.model_copy(deep=True)


class _ToolModel(_HostModel):
    def __init__(self, provider, model, request_model, model_cap, run_id, tool_host):
        super().__init__(provider, model, request_model, model_cap)
        self._run_id = run_id
        self._tool_host = tool_host
        self._offered = frozenset()

    def _prepare_request(self, operation, context, tools, number):
        tools = tuple(tools or ())
        if tools and (operation != _THINK or any(
            not isinstance(tool, Tool) or tool != self._tool_host.definitions.get(tool.name) for tool in tools
        )):
            raise _StopAdvice("unadmitted_tool_catalog")
        self._offered = frozenset(tool.name for tool in tools)
        self._tool_host.reset_proposal()
        return HostedToolModelRequest(
            f"{self._run_id}/model/{number}", operation, number,
            tuple(message.model_copy(deep=True) for message in context),
            tuple(tool.model_copy(deep=True) for tool in tools),
        )

    def _apply_reply(self, request, reply):
        if (not isinstance(reply, HostedToolModelReply) or not isinstance(reply.text, str)
                or not isinstance(reply.tool_calls, tuple)
                or (not reply.text.strip() and not reply.tool_calls)
                or any(type(value) is not int or value < 0 for value in (reply.prompt_tokens, reply.completion_tokens))):
            raise _StopAdvice("invalid_model_reply")
        if len(reply.tool_calls) > 1:
            raise _StopAdvice("unsupported_tool_batch")
        payload = _reply_payload(reply)
        if reply.tool_calls:
            [proposed] = reply.tool_calls
            if (request.operation != _THINK or not isinstance(proposed, ToolCall)
                    or not proposed.id.strip() or proposed.name not in self._offered):
                raise _StopAdvice("unadmitted_tool_call")
            try:
                _require_json(proposed.arguments)
            except (TypeError, ValueError, RecursionError):
                raise _StopAdvice("invalid_tool_arguments") from None
            call = proposed.model_copy(deep=True, update={"id": f"{self._run_id}/tool/{request.ordinal}"})
            self._tool_host.pending = HostedToolRequest(request.request_id, proposed.id, call)
            payload["tool_calls"] = [call.model_dump()]
        return payload


async def run_hosted_darwin_tools(
    *,
    registry,
    descriptor: dict,
    run_id: str,
    question: str,
    context: str,
    provider: str,
    model: str,
    tools: Sequence[Tool],
    max_iterations: int,
    max_model_attempts: int,
    max_tool_attempts: int,
    request_model: Callable[[HostedToolModelRequest], Awaitable[HostedToolModelReply]],
    request_tool: Callable[[HostedToolRequest], Awaitable[ToolResult]],
    planning_mode: str = "complex_only",
) -> HostedToolRunResult:
    """Run a fresh cycle that can propose native calls through one host callback.

    The caller owns authorization, effects, and durable receipts. A deferred
    or uncertain effect halts this cycle. The result does not carry a resumable
    cognitive checkpoint.
    """
    if descriptor != describe_hosted_darwin_tools(registry):
        return HostedToolRunResult("engine_changed")
    _check_host_inputs(question, context, provider, model, max_iterations, max_model_attempts, request_model)
    try:
        normalized_id = UUID(run_id).hex
    except (ValueError, TypeError, AttributeError) as exc:
        raise ValueError("Hosted Darwin tools require a host-assigned UUID") from exc
    host = _HostTools(tools, request_tool, max_tool_attempts)
    adapter = _ToolModel(provider, model, request_model, max_model_attempts, normalized_id, host)
    status, response, reason = await _run_hosted_cycle(
        registry=registry, descriptor=descriptor, question=question, context=context, provider=provider, model=model,
        max_iterations=max_iterations, planning_mode=planning_mode, adapter=adapter, tools=host, native_tools=True,
    )
    return HostedToolRunResult(status, response, adapter.requests, host.count, reason, host.deferred)
