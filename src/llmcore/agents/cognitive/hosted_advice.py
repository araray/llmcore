"""Run a Darwin advice turn with host-owned model dispatch and isolated context."""

from __future__ import annotations

import json
from collections.abc import Awaitable, Callable
from contextlib import aclosing
from dataclasses import dataclass
from typing import Any
from uuid import uuid4

from ...config.agents_config import AgentsConfig
from ...models import Message
from .models import EnhancedAgentState, TerminationReason
from .phases.cycle import CognitiveCycle

_PROMPTS = ("planning_prompt", "thinking_prompt", "reflection_prompt", "finalize_prompt")
_NATIVE_THINK_PROMPT = "native_thinking_prompt"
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


def describe_hosted_darwin_advice(
    registry, *, replayable: bool = False, reflect_initial_context: bool = False,
) -> dict:
    """Describe the available advice surface without constructing a runner."""
    if type(reflect_initial_context) is not bool:
        raise ValueError("Hosted reflection context requires a boolean")
    descriptor = _describe_hosted(registry, _PROMPTS)
    if reflect_initial_context:
        descriptor["reflect_initial_context"] = True
    if replayable:
        descriptor.update(protocol="llmcore.hosted-darwin-advice.v2", recovery="phase_prefix")
    return descriptor


def _describe_hosted(registry, prompts) -> dict:
    return {
        "engine": "darwin",
        "protocol": "llmcore.hosted-darwin-advice.v1",
        "model_dispatch": "host",
        "context": "supplied_only",
        "tools": False,
        "recovery": "terminal_only",
        "prompt_hashes": {name: _prompt_identity(registry, name) for name in prompts},
    }


class _PinnedPrompts:
    def __init__(
        self, registry, identities, *, native_tools=False, replayable=False, compact_context=False,
        retry_history_iterations=0, retry_history_excerpt_chars=None, project_history_context=None,
    ):
        self._registry = registry
        self._identities = identities
        self._native_tools = native_tools
        self._replayable = replayable
        self._compact_context = compact_context
        self._retry_history_iterations = retry_history_iterations
        self._retry_history_excerpt_chars = retry_history_excerpt_chars
        self._project_history_context = project_history_context
        self._reduced_history = None

    def render_messages(self, template_id, variables):
        if self._project_history_context is not None:
            variables = {
                key: self._project_history_context(key, value)
                if key in {"goal", "context", "initial_context"} and isinstance(value, str) else value
                for key, value in variables.items()
            }
        rendered = self._render_messages(template_id, variables)
        self._reduced_history = None
        limit = self._retry_history_iterations
        if not limit or template_id not in {"thinking_prompt", "finalize_prompt"}:
            return rendered
        try:
            rows = json.loads(variables.get("history", "")).get("recent_iterations")
        except (ValueError, TypeError, AttributeError):
            return rendered
        if not isinstance(rows, list) or not rows:
            return rendered
        retained = rows[-limit:]
        omitted = len(rows) - len(retained)
        changed = (
            _clip_retry_history(retained, self._retry_history_excerpt_chars)
            if self._retry_history_excerpt_chars is not None else False
        )
        if not omitted and not changed:
            return rendered
        shortened = self._render_messages(template_id, {
            **variables,
            "history": json.dumps({
                "recent_iterations": retained,
                "older_iterations_omitted": omitted,
            }, ensure_ascii=False, separators=(",", ":")),
        })
        if (shortened and rendered and shortened[:-1] == rendered[:-1]
                and shortened[-1]["role"] == rendered[-1]["role"] == "user"
                and 0 < len(shortened[-1]["content"].encode()) < len(rendered[-1]["content"].encode())):
            self._reduced_history = tuple((row["role"], row["content"]) for row in rendered), shortened[-1]["content"]
        return rendered

    def take_reduced_history(self, context):
        projection, self._reduced_history = self._reduced_history, None
        if projection and tuple((message.role, message.content) for message in context) == projection[0]:
            return projection[1]
        return None

    def _render_messages(self, template_id, variables):
        if self._native_tools and template_id == "thinking_prompt":
            template_id = _NATIVE_THINK_PROMPT
        native_decision = template_id == _NATIVE_THINK_PROMPT
        if self._compact_context and native_decision:
            variables = {**variables, "tools": "Use the native function schemas attached to this request."}
        expected = self._identities.get(template_id)
        if not expected or _prompt_identity(self._registry, template_id) != expected:
            raise _StopAdvice("engine_changed")
        messages = self._registry.render_messages(template_id, variables)
        if _prompt_identity(self._registry, template_id) != expected:
            raise _StopAdvice("engine_changed")
        instructions = None
        if template_id == "thinking_prompt":
            instructions = (
                "This hosted run has no tools. Provide the completed advice after Final Answer:. "
                "Use that text format instead of proposing an action or calling a finish tool."
            )
        elif self._compact_context and native_decision:
            instructions = (
                "Use the retained tool results to decide what remains. The plan step is guidance. "
                "Reuse an observation while its inputs and revision are current. "
                "After a change, verify the new revision when the assignment requires it. "
                "When the evidence satisfies the assignment, return the final answer."
            )
        elif self._replayable and template_id == "finalize_prompt":
            instructions = "Start the user-facing result with Final Answer:. Return only the final report."
            if variables.get("reason") == TerminationReason.TOOL_ATTEMPT_LIMIT.value:
                instructions += (
                    " The native tool allowance is exhausted. Use only settled tool results. "
                    "Report completed work and observed checks, and identify any remaining work or unverified claims."
                )
        if instructions:
            system = [message for message in messages if message["role"] == "system"]
            other = [message for message in messages if message["role"] != "system"]
            messages = [*system, {"role": "system", "content": instructions}, *other]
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
        if stream or operation not in _OPERATIONS:
            raise _StopAdvice("unsupported_model_request")
        if self.requests >= self._max_model_attempts:
            raise _StopAdvice("model_attempt_limit")
        request = self._prepare_request(operation, context, tools, self.requests + 1)
        self.requests += 1
        try:
            reply = await self._request_model(request)
        except AdviceModelRefused as exc:
            raise _StopAdvice(exc.status) from None
        except Exception:
            raise _StopAdvice("host_dispatch_failed") from None
        return await self._apply_reply(request, reply)

    @staticmethod
    def _prepare_request(operation, context, tools, number):
        if tools:
            raise _StopAdvice("unsupported_model_request")
        return AdviceModelRequest(operation, tuple(context))

    @staticmethod
    async def _apply_reply(request, reply):
        if (not isinstance(reply, AdviceModelReply) or not isinstance(reply.text, str) or not reply.text.strip()
                or any(type(value) is not int or value < 0 for value in (reply.prompt_tokens, reply.completion_tokens))):
            raise _StopAdvice("invalid_model_reply")
        return _reply_payload(reply)


def _reply_payload(reply):
    return {"content": reply.text, "usage": {"prompt_tokens": reply.prompt_tokens,
                                            "completion_tokens": reply.completion_tokens,
                                            "total_tokens": reply.prompt_tokens + reply.completion_tokens}}


def _clip_retry_history(rows, chars):
    """Clip result and observation text without removing native call positions."""
    def clip(record, field, marker, limit):
        if not isinstance(record, dict) or not isinstance(value := record.get(field), str) or len(value) <= limit:
            return False
        record[field] = value[:limit]
        record[marker] = True
        return True

    changed = False
    for row in rows:
        if not isinstance(row, dict):
            continue
        observation, result = row.get("observation"), row.get("tool_result")
        changed |= clip(observation, "content", "truncated", chars)
        changed |= clip(observation, "expected_outcome", "expected_outcome_truncated", chars)
        changed |= clip(result, "content", "truncated", chars)
        if isinstance(result, dict) and isinstance(calls := result.get("calls"), list) and calls:
            limit = max(1, chars // len(calls))
            for call in calls:
                changed |= clip(call, "content", "truncated", limit)
    return changed


def _check_host_inputs(question, context, provider, model, max_iterations, max_model_attempts, request_model):
    if (not all(isinstance(value, str) and value.strip() for value in (question, provider, model))
            or not isinstance(context, str) or not callable(request_model)
            or any(type(cap) is not int or cap < 1 for cap in (max_iterations, max_model_attempts))):
        raise ValueError("Hosted Darwin requires a question, direct route, callback, and positive limits")


async def _run_hosted_cycle(
    *, registry, descriptor, question, context, provider, model, max_iterations, planning_mode, adapter, tools,
    native_tools=False, replayable=False, reflection_mode="on_action", require_final_answer=False, compact_context=False,
    history_options=None, compact_observation_actions=False, finalize_on_tool_limit=False, on_tool_limit=None,
    retry_history_iterations=0, retry_history_excerpt_chars=None, history_result_content=None,
    project_history_context=None, prepare_history_results=None, optional_phase_gate=None,
):
    def tool_limit_reached():
        return finalize_on_tool_limit and tools.remaining == 0

    def reflection_skip_reason():
        return TerminationReason.TOOL_ATTEMPT_LIMIT.value if tool_limit_reached() else None

    config = AgentsConfig(
        activities={"enabled": False}, planning={"mode": planning_mode},
        reflection={"mode": reflection_mode},
        convergence={"require_final_answer": require_final_answer},
        # Native intents go to the host's approval broker with their full
        # arguments. The cycle only sees the result after that handoff.
        validation={"deterministic_guards": not native_tools},
        # An identical probe can observe different state after an effect.
        # The native host settles retries by operation identity.
        redundancy={"enabled": not native_tools},
    )
    prompts = _PinnedPrompts(
        registry, descriptor["prompt_hashes"], native_tools=native_tools, replayable=replayable,
        compact_context=compact_context, retry_history_iterations=retry_history_iterations,
        retry_history_excerpt_chars=retry_history_excerpt_chars, project_history_context=project_history_context,
    )
    if retry_history_iterations:
        adapter.take_reduced_history = prompts.take_reduced_history
    cycle = CognitiveCycle(
        provider_manager=adapter, memory_manager=_SuppliedContext(context), storage_manager=None,
        tool_manager=tools, prompt_registry=prompts,
        agents_config=config, include_timing_in_history=not replayable, compact_model_history=compact_context,
        compact_observation_actions=compact_observation_actions, **(history_options or {}),
        reflection_skip_reason=reflection_skip_reason if finalize_on_tool_limit else None,
        history_result_content=history_result_content,
        prepare_history_results=prepare_history_results,
    )
    if optional_phase_gate is not None:
        cycle = cycle.with_optional_phase_gate(optional_phase_gate)
    state = EnhancedAgentState(goal=question, context=context, session_id=uuid4().hex)
    try:
        async with aclosing(cycle.run_streaming(
            agent_state=state, session_id=state.session_id, max_iterations=max_iterations,
            provider_name=provider, model_name=model, skip_validation=True, agents_config=config,
            reflect_initial_context=descriptor.get("reflect_initial_context") is True,
        )) as updates:
            async for update in updates:
                if update.is_final and state.final_answer:
                    return "returned", state.final_answer, state.termination_reason
                if (
                    update.status == "in_progress" and not update.is_final and tool_limit_reached()
                ):
                    break
            else:
                return "engine_incomplete", "", state.termination_reason
        reason = TerminationReason.TOOL_ATTEMPT_LIMIT
        state.termination_reason = reason.value
        if on_tool_limit is not None and await on_tool_limit():
            return "host_handoff", "", reason.value
        if await cycle._force_finalize(state, reason=reason, provider_name=provider, model_name=model):
            return "returned", state.final_answer, reason.value
        return reason.value, "", reason.value
    except _StopAdvice as stop:
        return stop.status, "", state.termination_reason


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
    replayable = descriptor.get("protocol") == "llmcore.hosted-darwin-advice.v2"
    if descriptor != describe_hosted_darwin_advice(
        registry, replayable=replayable, reflect_initial_context=descriptor.get("reflect_initial_context") is True,
    ):
        return HostedAdviceResult("engine_changed")
    _check_host_inputs(question, context, provider, model, max_iterations, max_model_attempts, request_model)
    adapter = _HostModel(provider, model, request_model, max_model_attempts)
    status, text, _ = await _run_hosted_cycle(
        registry=registry, descriptor=descriptor, question=question, context=context, provider=provider, model=model,
        max_iterations=max_iterations, planning_mode=planning_mode, adapter=adapter, tools=_AdviceTools(),
        replayable=replayable,
    )
    return HostedAdviceResult(status, text, adapter.requests)
