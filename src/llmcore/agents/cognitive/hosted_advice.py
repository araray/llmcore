"""Run a Darwin advice turn with host-owned model dispatch and isolated context."""

from __future__ import annotations

from collections.abc import Awaitable, Callable
from contextlib import aclosing
from dataclasses import dataclass
from typing import Any
from uuid import uuid4

from ...config.agents_config import AgentsConfig
from ...models import Message
from .models import EnhancedAgentState
from .phases.cycle import CognitiveCycle

_PROMPTS = ("planning_prompt", "thinking_prompt", "reflection_prompt", "finalize_prompt")
_OPERATIONS = frozenset(("cognitive.plan", "cognitive.think", "cognitive.reflect", "cognitive.finalize"))


@dataclass(frozen=True)
class AdviceModelRequest:
    """A buffered model intent submitted to the embedding host."""

    operation: str
    messages: tuple[Message, ...]


@dataclass(frozen=True)
class AdviceModelReply:
    text: str
    prompt_tokens: int = 0
    completion_tokens: int = 0


@dataclass(frozen=True)
class HostedAdviceResult:
    status: str
    response: str = ""
    model_requests: int = 0


class AdviceModelRefused(Exception):
    """The host declined a phase or could not confirm its model outcome."""

    def __init__(self, status: str):
        if not isinstance(status, str) or not status or status == "returned":
            raise ValueError("A refused advice request requires a failure status")
        self.status = status
        super().__init__(status)


class _StopAdvice(BaseException):
    """Exit the cycle before its standalone exception recovery can reroute work."""

    def __init__(self, status: str):
        self.status = status


def _prompt_identity(registry, template_id):
    version = registry.get_template(template_id).active_version
    digest = getattr(version, "content_hash", None)
    if not isinstance(digest, str) or not digest:
        raise ValueError(f"Hosted Darwin requires a content identity for {template_id}")
    return digest


def describe_hosted_darwin_advice(registry) -> dict:
    """Describe the available advice surface without constructing a runner."""
    return {
        "engine": "darwin",
        "protocol": "llmcore.hosted-darwin-advice.v1",
        "model_dispatch": "host",
        "context": "supplied_only",
        "tools": False,
        "recovery": "terminal_only",
        "prompt_hashes": {name: _prompt_identity(registry, name) for name in _PROMPTS},
    }


class _PinnedPrompts:
    def __init__(self, registry, identities):
        self._registry = registry
        self._identities = identities

    def render_messages(self, template_id, variables):
        expected = self._identities.get(template_id)
        if not expected or _prompt_identity(self._registry, template_id) != expected:
            raise _StopAdvice("engine_changed")
        messages = self._registry.render_messages(template_id, variables)
        if _prompt_identity(self._registry, template_id) != expected:
            raise _StopAdvice("engine_changed")
        if template_id == "thinking_prompt":
            system = [message for message in messages if message["role"] == "system"]
            other = [message for message in messages if message["role"] != "system"]
            messages = [*system, {"role": "system", "content": (
                "This hosted run has no tools. Provide the completed advice after Final Answer:. "
                "Use that text format instead of proposing an action or calling a finish tool."
            )}, *other]
        return messages


class _SuppliedContext:
    def __init__(self, context):
        self._context = context

    async def retrieve_relevant_context(self, *, goal):
        return [self._context] if self._context else []


class _AdviceTools:
    def get_tool_definitions(self, tool_names=None):
        return []

    async def execute_tool(self, *args, **kwargs):
        raise _StopAdvice("tool_denied")


class _HostModel:
    """The cycle can inspect this model but holds no real provider reference."""

    def __init__(self, provider, model, request_model, max_model_attempts):
        self._provider = provider
        self.default_model = model
        self._request_model = request_model
        self._max_model_attempts = max_model_attempts
        self.requests = 0

    def get_provider(self, name=None):
        if name != self._provider:
            raise _StopAdvice("route_changed")
        return self

    def get_name(self):
        return self._provider

    @staticmethod
    def extract_response_content(response):
        return response["content"]

    async def chat_completion_with_retry(self, provider, *, context, model, stream, operation, tools=None, **kwargs):
        if provider is not self or model != self.default_model:
            raise _StopAdvice("route_changed")
        if stream or tools or operation not in _OPERATIONS:
            raise _StopAdvice("unsupported_model_request")
        if self.requests >= self._max_model_attempts:
            raise _StopAdvice("model_attempt_limit")
        self.requests += 1
        try:
            reply = await self._request_model(AdviceModelRequest(operation, tuple(context)))
        except AdviceModelRefused as exc:
            raise _StopAdvice(exc.status) from None
        except Exception:
            raise _StopAdvice("host_dispatch_failed") from None
        if (not isinstance(reply, AdviceModelReply) or not isinstance(reply.text, str) or not reply.text.strip()
                or any(type(value) is not int or value < 0 for value in (reply.prompt_tokens, reply.completion_tokens))):
            raise _StopAdvice("invalid_model_reply")
        return {"content": reply.text, "usage": {"prompt_tokens": reply.prompt_tokens,
                                                "completion_tokens": reply.completion_tokens,
                                                "total_tokens": reply.prompt_tokens + reply.completion_tokens}}


async def run_hosted_darwin_advice(
    *,
    registry: Any,
    descriptor: dict,
    question: str,
    context: str,
    provider: str,
    model: str,
    max_iterations: int,
    max_model_attempts: int,
    request_model: Callable[[AdviceModelRequest], Awaitable[AdviceModelReply]],
    planning_mode: str = "complex_only",
) -> HostedAdviceResult:
    """Run the cognitive cycle without shared storage, tools, or provider access."""
    if descriptor != describe_hosted_darwin_advice(registry):
        return HostedAdviceResult("engine_changed")
    if (not all(isinstance(value, str) and value.strip() for value in (question, provider, model))
            or not isinstance(context, str) or not callable(request_model)
            or any(type(cap) is not int or cap < 1 for cap in (max_iterations, max_model_attempts))):
        raise ValueError("Hosted Darwin requires a question, direct route, callback, and positive limits")
    adapter = _HostModel(provider, model, request_model, max_model_attempts)
    config = AgentsConfig(activities={"enabled": False}, planning={"mode": planning_mode})
    cycle = CognitiveCycle(
        provider_manager=adapter, memory_manager=_SuppliedContext(context), storage_manager=None,
        tool_manager=_AdviceTools(), prompt_registry=_PinnedPrompts(registry, descriptor["prompt_hashes"]),
        agents_config=config,
    )
    state = EnhancedAgentState(goal=question, context=context, session_id=uuid4().hex)
    status = "engine_incomplete"
    try:
        async with aclosing(cycle.run_streaming(
            agent_state=state, session_id=state.session_id, max_iterations=max_iterations,
            provider_name=provider, model_name=model, skip_validation=True, agents_config=config,
        )) as updates:
            async for update in updates:
                if update.is_final and state.final_answer:
                    return HostedAdviceResult("returned", state.final_answer, adapter.requests)
    except _StopAdvice as stop:
        status = stop.status
    return HostedAdviceResult(status, model_requests=adapter.requests)
