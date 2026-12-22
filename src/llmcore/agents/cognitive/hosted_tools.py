"""Route Darwin's native tool intents to a scoped, effect-owning host."""

from __future__ import annotations

import json
import re
from collections.abc import Awaitable, Callable, Sequence
from dataclasses import dataclass, replace
from uuid import UUID

from ...config.agents_config import ReflectMode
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
from .hosted_replay import (
    HostedPhaseReceipt,
    HostedProposalRejection,
    HostedReplay,
    _canonical_json,
    _fingerprint,
    _portable_text,
    valid_reused_calls,
)
from .models import NativeBatchItem, NativeBatchResult

_THINK = "cognitive.think"
_BATCH_ACTION = "_hosted_native_batch"
_RESERVED_NAMES = frozenset({"finish", "final_answer", _BATCH_ACTION})
_HISTORY_OPTIONS = {
    "iterations": "max_history_iterations",
    "excerpt_chars": "max_history_observation_chars",
    "finalize_iterations": "finalize_history_iterations",
    "finalize_excerpt_chars": "finalize_history_observation_chars",
}
_RETRY_HISTORY_EXCERPT = "retry_excerpt_chars"


@dataclass(frozen=True)
class HostedToolBudget:
    """Remaining native positions and model requests at one hosted phase."""

    tool_positions: int
    later_model_requests: int


@dataclass(frozen=True)
class HostedToolLimit:
    """The last settled proposal and the model allowance at the tool ceiling."""

    model_request_id: str
    effect_ids: tuple[str, ...]
    later_model_requests: int


@dataclass(frozen=True)
class HostedToolModelRequest:
    request_id: str
    operation: str
    ordinal: int
    messages: tuple[Message, ...]
    tools: tuple[Tool, ...]
    input_sha256: str | None = None
    repair_of: int | None = None
    budget: HostedToolBudget | None = None
    reduced_history_prompt: str | None = None


@dataclass(frozen=True)
class HostedToolModelReply(AdviceModelReply):
    tool_calls: tuple[ToolCall, ...] = ()
    proposal_rejection: HostedProposalRejection | None = None
    reused_call_ids: tuple[str, ...] = ()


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
    host_handoff: HostedToolLimit | None = None


class HostedToolDeferred(Exception):
    """The host needs approval or cannot yet confirm the effect's outcome."""

    def __init__(self, status: str):
        if status not in ("approval_pending", "effect_unconfirmed"):
            raise ValueError("A deferred tool must be awaiting approval or reconciliation")
        self.status = status
        super().__init__(status)


class _CorrectProposal(Exception):
    def __init__(self, rejection: HostedProposalRejection):
        self.rejection = rejection
        super().__init__(rejection.status)


def describe_hosted_darwin_tools(
    registry, *, replayable=False, reflection_mode=ReflectMode.ON_ACTION, require_final_answer=False,
    compact_context=False, max_calls_per_reply=1, history_limits=None, max_proposal_repairs=0,
    compact_observation_actions=False, finalize_on_tool_limit=False, allow_host_handoff=False,
    retry_history_iterations=0, retry_excerpt_keep_tail=False, reflect_initial_context=False,
    project_history_results=False, project_history_context=False,
    prepare_history_results=False,
) -> dict:
    reflection = ReflectMode(reflection_mode)
    if type(reflect_initial_context) is not bool:
        raise ValueError("Hosted reflection context requires a boolean")
    if type(require_final_answer) is not bool:
        raise ValueError("The hosted completion policy requires a boolean")
    if type(compact_context) is not bool:
        raise ValueError("The hosted context policy requires a boolean")
    if type(project_history_results) is not bool or (project_history_results and not replayable):
        raise ValueError("Hosted result projection requires recorded replay and a boolean policy")
    if type(project_history_context) is not bool or (project_history_context and not replayable):
        raise ValueError("Hosted context projection requires recorded replay and a boolean policy")
    if type(prepare_history_results) is not bool or (prepare_history_results and not project_history_results):
        raise ValueError("Hosted history preparation requires recorded result projection")
    if type(compact_observation_actions) is not bool or (compact_observation_actions and not compact_context):
        raise ValueError("Compacting observation actions requires compact hosted context")
    if type(max_calls_per_reply) is not int or max_calls_per_reply < 1:
        raise ValueError("The hosted native call limit requires a positive integer")
    if max_calls_per_reply > 1 and not replayable:
        raise ValueError("Hosted native batches require recorded replay")
    if type(max_proposal_repairs) is not int or max_proposal_repairs < 0:
        raise ValueError("Hosted proposal repairs require a nonnegative integer limit")
    if max_proposal_repairs and not replayable:
        raise ValueError("Hosted proposal repairs require recorded replay")
    if type(finalize_on_tool_limit) is not bool or (finalize_on_tool_limit and not replayable):
        raise ValueError("Hosted tool limit finalization requires a boolean and recorded replay")
    if type(allow_host_handoff) is not bool or (allow_host_handoff and not finalize_on_tool_limit):
        raise ValueError("Hosted handoff requires recorded tool limit finalization")
    if type(retry_history_iterations) is not int or retry_history_iterations < 0 or (
        retry_history_iterations and not replayable
    ):
        raise ValueError("Hosted retry history requires a nonnegative limit and recorded replay")
    if history_limits is not None and (
        not isinstance(history_limits, dict) or not history_limits.keys() <= {*_HISTORY_OPTIONS, _RETRY_HISTORY_EXCERPT}
        or any(type(value) is not int or value < 1 for value in history_limits.values())
    ):
        raise ValueError("Hosted history limits require known fields and positive integers")
    if history_limits and _RETRY_HISTORY_EXCERPT in history_limits and not retry_history_iterations:
        raise ValueError("Hosted retry excerpts require a retry history iteration limit")
    if type(retry_excerpt_keep_tail) is not bool or (
        retry_excerpt_keep_tail and _RETRY_HISTORY_EXCERPT not in (history_limits or {})
    ):
        raise ValueError("Keeping the hosted retry tail requires a boolean and a retry excerpt limit")
    prompts = tuple(_NATIVE_THINK_PROMPT if name == "thinking_prompt" else name for name in _PROMPTS)
    return {
        **_describe_hosted(registry, prompts),
        "protocol": "llmcore.hosted-darwin-tools.v4" if max_proposal_repairs else (
            "llmcore.hosted-darwin-tools.v3" if max_calls_per_reply > 1 else
            "llmcore.hosted-darwin-tools.v2" if replayable else "llmcore.hosted-darwin-tools.v1"
        ),
        "tools": "host_native",
        "native_calls_per_reply": max_calls_per_reply,
        **({"recovery": "host_phase_replay"} if replayable else {}),
        **({"reflection_mode": reflection.value} if reflection != ReflectMode.ON_ACTION else {}),
        **({"reflect_initial_context": True} if reflect_initial_context else {}),
        **({"require_final_answer": True} if require_final_answer else {}),
        **({"compact_context": True} if compact_context else {}),
        **({"compact_observation_actions": True} if compact_observation_actions else {}),
        **({"project_history_results": True} if project_history_results else {}),
        **({"project_history_context": True} if project_history_context else {}),
        **({"prepare_history_results": True} if prepare_history_results else {}),
        **({"history_limits": dict(history_limits)} if history_limits else {}),
        **({"max_proposal_repairs": max_proposal_repairs} if max_proposal_repairs else {}),
        **({"finalize_on_tool_limit": True} if finalize_on_tool_limit else {}),
        **({"allow_host_handoff": True} if allow_host_handoff else {}),
        **({"retry_history_iterations": retry_history_iterations} if retry_history_iterations else {}),
        **({"retry_excerpt_keep_tail": True} if retry_excerpt_keep_tail else {}),
    }


def _require_json(value):
    json.dumps(value, sort_keys=True, allow_nan=False)


def hosted_effect_id(model_request_id: str, position: int = 1, *, batch: bool = False) -> str:
    run, number = model_request_id.split("/model/", 1)
    prefix = f"{run}/tool/{number}"
    return f"{prefix}/{position}" if batch else prefix


class _HostTools:
    def __init__(self, definitions, request_tool, cap, replay=None):
        self.definitions = {}
        for definition in definitions:
            if (not isinstance(definition, Tool) or not re.fullmatch(r"[a-zA-Z0-9_-]+", definition.name)
                    or definition.name in _RESERVED_NAMES or definition.name in self.definitions):
                raise ValueError("Hosted Darwin requires unique native tool names outside its reserved action names")
            _require_json(definition.parameters)
            self.definitions[definition.name] = definition.model_copy(deep=True)
        if not self.definitions or not callable(request_tool) or type(cap) is not int or cap < 1:
            raise ValueError("Hosted Darwin tools require a catalog, callback and positive effect limit")
        self._request_tool = request_tool
        self._replay = replay
        self._cap = cap
        self.count = 0
        self.admitted = 0
        self.pending = ()
        self.action = None
        self.deferred = None
        self._result = None
        self.replayed = False
        self._reused_ids = frozenset()
        self._rejected_tool_retries = 0
        self._direct_retry_ready = False

    def get_tool_definitions(self, tool_names=None):
        names = self.definitions if tool_names is None else tool_names
        return [self.definitions[name].model_copy(deep=True) for name in names if name in self.definitions]

    def get_tool_names(self):
        return list(self.definitions)

    def reset_proposal(self):
        self.pending = ()
        self.action = self._result = None
        self.replayed = False
        self._reused_ids = frozenset()
        self._direct_retry_ready = False

    def rejected_tool_retry_phase_gate(self, _phase, _state, _iteration):
        # REFLECT and the following PLAN precede the new THINK request,
        # which clears this flag when it resets the proposal.
        return "host-confirmed preflight rejection" if self._direct_retry_ready else None

    def require_capacity(self, count):
        if count > self.remaining:
            raise _StopAdvice("tool_attempt_limit")

    @property
    def remaining(self):
        return self._cap - self.admitted

    def offer(self, request_id, calls, *, replayed, reused_call_ids=()):
        grouped = len(calls) > 1
        self.pending = tuple(
            HostedToolRequest(request_id, call.id, call.model_copy(
                deep=True, update={"id": hosted_effect_id(request_id, position, batch=grouped)},
            ))
            for position, call in enumerate(calls, 1)
        )
        self.action = ToolCall(
            id=f"{hosted_effect_id(request_id)}/batch", name=_BATCH_ACTION, arguments={},
        ) if grouped else self.pending[0].call
        self.replayed = replayed
        self._reused_ids = frozenset(reused_call_ids)
        return self.action.model_dump()

    async def _dispatch_effect(self, pending):
        try:
            if pending.provider_call_id in self._reused_ids:
                dispatch = self._replay.reuse_effect
            else:
                dispatch = self._replay.reconcile_effect if self.replayed else self._request_tool
                self.count += 1
            result = await dispatch(HostedToolRequest(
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
        return result.model_copy(deep=True)

    async def _execute_batch(self):
        results = []
        blocked_by = None
        for pending in self.pending:
            if blocked_by is None:
                result = await self._dispatch_effect(pending)
                results.append(result)
                if result.is_error:
                    blocked_by = pending.call.id
            else:
                try:
                    await self._replay.record_skipped(pending, blocked_by)
                except Exception:
                    self.deferred = pending
                    raise _StopAdvice("effect_unconfirmed") from None
                results.append(None)
        output = tuple(results)
        if finish := self._replay.finish_batch:
            try:
                output = await finish(self.pending, output)
            except Exception:
                self.deferred = self.pending[-1]
                raise _StopAdvice("effect_unconfirmed") from None
            if not isinstance(output, tuple) or len(output) != len(self.pending) or any(
                observed is not None if original is None else (
                    not isinstance(observed, ToolResult)
                    or (observed.tool_call_id, observed.is_error) != (original.tool_call_id, original.is_error)
                )
                for original, observed in zip(results, output, strict=True)
            ):
                self.deferred = self.pending[-1]
                raise _StopAdvice("effect_unconfirmed")
        calls = tuple(NativeBatchItem(
            provider_call_id=pending.provider_call_id, effect_id=pending.call.id,
            name=pending.call.name, arguments=pending.call.arguments,
            status="not_dispatched" if result is None else "failed" if result.is_error else "succeeded",
            content="" if result is None else result.content,
        ) for pending, result in zip(self.pending, output, strict=True))
        return NativeBatchResult(
            tool_call_id=self.action.id, is_error=blocked_by is not None, calls=calls,
            content="\n".join(f"{call.provider_call_id} ({call.name}): {call.status}" for call in calls),
        )

    async def execute_tool(self, *, tool_call):
        if not self.pending or tool_call != self.action:
            raise _StopAdvice("unadmitted_tool_call")
        # Darwin retries failed ACTs internally. Reuse the original result
        # without repeating a dispatched or skipped position.
        if self._result is None:
            fresh = len(self.pending) - len(self._reused_ids)
            self.require_capacity(fresh)
            self.admitted += fresh
            if len(self.pending) > 1:
                self._result = await self._execute_batch()
            else:
                [pending] = self.pending
                self._result = await self._dispatch_effect(pending)
                if (fresh and self._result.is_error and self._replay is not None
                        and self._rejected_tool_retries < self._replay.max_rejected_tool_retries):
                    try:
                        confirmed = self._replay.retry_rejected_tool(HostedToolRequest(
                            pending.model_request_id, pending.provider_call_id, pending.call.model_copy(deep=True),
                        ))
                        if type(confirmed) is not bool:
                            raise ValueError("Rejected tool proof must return a boolean")
                    except Exception:
                        self.deferred = pending
                        raise _StopAdvice("effect_unconfirmed") from None
                    if confirmed:
                        self._rejected_tool_retries += 1
                        self.admitted -= 1
                        self._direct_retry_ready = self._replay.direct_rejected_tool_retry
        return self._result.model_copy(deep=True)


class _ToolModel(_HostModel):
    def __init__(self, provider, model, request_model, model_cap, run_id, tool_host, *, replay=None, binding=None,
                 max_calls_per_reply=1, max_proposal_repairs=0, select_tool_names=None):
        super().__init__(provider, model, self._dispatch if replay is not None else request_model, model_cap)
        self._run_id = run_id
        self._tool_host = tool_host
        self._offered = frozenset()
        self._live_request = request_model
        self._replay = replay
        self._binding = binding
        self._batch_cap = max_calls_per_reply
        self._repair_cap = max_proposal_repairs
        self._repair_of = None
        self._repairs_used = 0
        self._select_tool_names = select_tool_names
        self.take_reduced_history = None
        self._reduced_history_prompt = None
        self.replayed = 0

    async def chat_completion_with_retry(self, provider, *, context, **kwargs):
        original = tuple(context)
        reduced = self.take_reduced_history(original) if self.take_reduced_history else None
        self._reduced_history_prompt = reduced
        diagnostics = set()
        self._repair_of = None
        while True:
            try:
                return await super().chat_completion_with_retry(provider, context=context, **kwargs)
            except _CorrectProposal as exc:
                issue = exc.rejection
                signature = issue.status, issue.detail, issue.allowed_tools
                if (self._repairs_used >= self._repair_cap or signature in diagnostics
                        or not original or original[-1].role != "user"):
                    raise _StopAdvice(issue.status) from None
                if self.requests >= self._max_model_attempts:
                    raise _StopAdvice("model_attempt_limit") from None
                diagnostics.add(signature)
                self._repairs_used += 1
                self._repair_of = self.requests
                if issue.allowed_tools:
                    kwargs["tools"] = tuple(tool for tool in kwargs["tools"] if tool.name in issue.allowed_tools)
                guidance = (
                    "\n\nThe preceding native tool proposal was rejected before any call executed. "
                    "Correct the proposal using the attached schemas. Preserve the task and existing evidence. "
                    f"{issue.detail}"
                )
                corrected = original[-1].model_copy(update={"content": original[-1].content + guidance})
                self._reduced_history_prompt = reduced + guidance if reduced else None
                context = (*original[:-1], corrected)

    async def _dispatch(self, request):
        if request.ordinal > len(self._replay.receipts):
            return await self._live_request(request)
        prior = self._replay.receipts[request.ordinal - 1]
        if (prior.request_id, prior.input_sha256, prior.operation) != (
            request.request_id, request.input_sha256, request.operation,
        ):
            raise _StopAdvice("replay_changed")
        self.replayed += 1
        return HostedToolModelReply(
            prior.text, prior.prompt_tokens, prior.completion_tokens, prior.tool_calls, prior.proposal_rejection,
            prior.reused_call_ids,
        )

    def _prepare_request(self, operation, context, tools, number):
        tools = tuple(tools or ())
        if tools and (operation != _THINK or any(
            not isinstance(tool, Tool) or tool != self._tool_host.definitions.get(tool.name) for tool in tools
        )):
            raise _StopAdvice("unadmitted_tool_catalog")
        budget = HostedToolBudget(self._tool_host.remaining, self._max_model_attempts - number)
        if tools and self._select_tool_names is not None:
            offered = tuple(tool.name for tool in tools)
            try:
                selected = self._select_tool_names(number, budget, offered)
            except Exception:
                raise _StopAdvice("host_dispatch_failed") from None
            if (not isinstance(selected, tuple)
                    or any(not isinstance(name, str) or name not in offered for name in selected)
                    or len(set(selected)) != len(selected)):
                raise _StopAdvice("unadmitted_tool_catalog")
            tools = tuple(tool for tool in tools if tool.name in selected)
        self._offered = frozenset(tool.name for tool in tools)
        self._tool_host.reset_proposal()
        fingerprint = None
        if self._replay is not None:
            fingerprint = _fingerprint({
                "binding": self._binding["sha256"], "operation": operation, "ordinal": number,
                **({"repair_of": self._repair_of} if self._repair_of is not None else {}),
                "messages": [message.model_dump(mode="json", exclude={"id", "session_id", "timestamp"}) for message in context],
                "tools": [tool.model_dump(mode="json") for tool in tools],
                **({"reduced_history_prompt": self._reduced_history_prompt} if self._reduced_history_prompt else {}),
            })
        return HostedToolModelRequest(
            f"{self._run_id}/model/{number}", operation, number,
            tuple(message.model_copy(deep=True) for message in context),
            tuple(tool.model_copy(deep=True) for tool in tools),
            fingerprint,
            self._repair_of,
            budget,
            self._reduced_history_prompt,
        )

    async def _record_reply(self, request, reply, calls):
        receipt = HostedPhaseReceipt(
            request_id=request.request_id, input_sha256=request.input_sha256, operation=request.operation,
            text=reply.text, prompt_tokens=reply.prompt_tokens, completion_tokens=reply.completion_tokens,
            tool_calls=tuple(calls), proposal_rejection=reply.proposal_rejection, reused_call_ids=reply.reused_call_ids,
        )
        try:
            await self._replay.record_model(receipt.model_copy(deep=True))
        except Exception:
            raise _StopAdvice("phase_receipt_unavailable") from None

    async def _reject_proposal(self, request, reply, rejection):
        if not self._repair_cap or request.operation != _THINK or not request.tools:
            raise _StopAdvice(rejection.status)
        if not frozenset(rejection.allowed_tools) <= self._offered:
            raise _StopAdvice("unadmitted_tool_catalog")
        if request.ordinal > len(self._replay.receipts):
            await self._record_reply(request, replace(reply, text="", proposal_rejection=rejection), ())
        raise _CorrectProposal(rejection)

    async def _apply_reply(self, request, reply):
        if (not isinstance(reply, HostedToolModelReply) or not isinstance(reply.text, str)
                or not isinstance(reply.tool_calls, tuple)
                or (not reply.text.strip() and not reply.tool_calls and self._replay is None)
                or any(type(value) is not int or value < 0 for value in (reply.prompt_tokens, reply.completion_tokens))):
            raise _StopAdvice("invalid_model_reply")
        if reply.proposal_rejection is not None:
            if (not isinstance(reply.proposal_rejection, HostedProposalRejection)
                    or reply.tool_calls or reply.text or reply.reused_call_ids):
                raise _StopAdvice("invalid_model_reply")
            await self._reject_proposal(request, reply, reply.proposal_rejection)
        if len(reply.tool_calls) > self._batch_cap:
            await self._reject_proposal(request, reply, HostedProposalRejection(
                status="unsupported_tool_batch", detail=f"Propose at most {self._batch_cap} calls in one reply.",
            ))
        replayed = self._replay is not None and request.ordinal <= len(self._replay.receipts)
        calls = []
        provider_ids = set()
        for proposed in reply.tool_calls:
            if (request.operation != _THINK or not isinstance(proposed, ToolCall)
                    or not proposed.id.strip() or proposed.name not in self._offered or proposed.id in provider_ids):
                await self._reject_proposal(request, reply, HostedProposalRejection(
                    status="unadmitted_tool_call", detail="Use only offered native tools and unique, nonempty call IDs.",
                ))
            provider_ids.add(proposed.id)
            try:
                _require_json(proposed.arguments)
            except (TypeError, ValueError, RecursionError):
                await self._reject_proposal(request, reply, HostedProposalRejection(
                    status="invalid_tool_arguments", detail="Supply finite JSON arguments for every proposed call.",
                ))
            if self._replay is not None:
                # Dictionary order appears in the reflection prompt. Keep
                # the live and reopened proposal identical after JSON storage.
                proposed = proposed.model_copy(update={"arguments": json.loads(_canonical_json(proposed.arguments))})
            calls.append(proposed)
        if (not valid_reused_calls(reply.reused_call_ids, calls)
                or (reply.reused_call_ids and not (self._replay and self._replay.reuse_effect))):
            raise _StopAdvice("invalid_model_reply")
        fresh = len(calls) - len(reply.reused_call_ids)
        if calls and self._batch_cap > 1:
            if 0 < self._tool_host.remaining < fresh:
                await self._reject_proposal(request, reply, HostedProposalRejection(
                    status="tool_attempt_limit",
                    detail=f"Only {self._tool_host.remaining} tool positions remain. Select the next necessary calls.",
                ))
            self._tool_host.require_capacity(fresh)
        if self._replay is not None and not replayed:
            reply = replace(reply, text=_portable_text(request.operation, reply.text, self._binding["goal"], bool(calls)))
            await self._record_reply(request, reply, calls)
        payload = _reply_payload(reply)
        if calls:
            payload["tool_calls"] = [self._tool_host.offer(
                request.request_id, calls, replayed=replayed, reused_call_ids=reply.reused_call_ids,
            )]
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
    replay: HostedReplay | None = None,
    reflection_mode: ReflectMode | str = ReflectMode.ON_ACTION,
    require_final_answer: bool = False,
    compact_context: bool = False,
    max_calls_per_reply: int = 1,
    history_limits: dict[str, int] | None = None,
    max_proposal_repairs: int = 0,
    compact_observation_actions: bool = False,
    finalize_on_tool_limit: bool = False,
    select_tool_names: Callable[[int, HostedToolBudget, tuple[str, ...]], tuple[str, ...]] | None = None,
    allow_host_handoff: bool = False,
    request_handoff: Callable[[HostedToolLimit], Awaitable[bool]] | None = None,
    retry_history_iterations: int = 0,
    retry_excerpt_keep_tail: bool = False,
    reflect_initial_context: bool = False,
    project_history_result: Callable[[int, str, ToolResult], str | None] | None = None,
    project_history_context: Callable[[int, str, str], str | None] | None = None,
    prepare_history_results: Callable[[int], Awaitable[None]] | None = None,
) -> HostedToolRunResult:
    """Run a fresh cycle that can propose native calls through one host callback.

    The caller owns authorization, effects, and durable receipts. A deferred
    or uncertain effect halts this cycle. A replay profile can rebuild the
    same cycle from a proven prefix and an effect reconciliation callback.
    The optional selector receives the model request ordinal, its tool
    budget and the offered names in catalog order. It may keep a subset.
    Replay requires the same selection for each saved request.
    The pinned history projector may replace result text for later prompts.
    It receives the next model ordinal and the original tool result.
    The optional context projector receives that ordinal, the prompt field,
    and its original value before the prompt template is rendered.
    The optional preparation hook runs before rendering iteration history.
    It receives the next model ordinal and may await the host's recorded
    inputs or a new snapshot for a later prompt.
    An admitted handoff callback can return control at a settled tool limit
    before synthesis. A previously recorded synthesis still replays.
    A replay host can return a limited number of failed single-tool positions
    to the tool budget. Its proof callback must read settled evidence that
    authorization and effects did not occur, including on replay. The
    callback never runs for a batch or a successful tool result.
    A host can opt into a direct retry after a confirmed rejection.
    The cycle records the failed observation and defers optional
    reflection and planning until after the next decision.
    """
    if descriptor != describe_hosted_darwin_tools(
        registry, replayable=replay is not None, reflection_mode=reflection_mode,
        require_final_answer=require_final_answer, compact_context=compact_context, max_calls_per_reply=max_calls_per_reply,
        history_limits=history_limits, max_proposal_repairs=max_proposal_repairs,
        compact_observation_actions=compact_observation_actions,
        finalize_on_tool_limit=finalize_on_tool_limit, allow_host_handoff=allow_host_handoff,
        retry_history_iterations=retry_history_iterations, retry_excerpt_keep_tail=retry_excerpt_keep_tail,
        reflect_initial_context=reflect_initial_context,
        project_history_results=project_history_result is not None,
        project_history_context=project_history_context is not None,
        prepare_history_results=prepare_history_results is not None,
    ):
        return HostedToolRunResult("engine_changed")
    _check_host_inputs(question, context, provider, model, max_iterations, max_model_attempts, request_model)
    if select_tool_names is not None and not callable(select_tool_names):
        raise ValueError("The hosted tool selector must be callable")
    if project_history_result is not None and not callable(project_history_result):
        raise ValueError("The hosted history projector must be callable")
    if project_history_context is not None and not callable(project_history_context):
        raise ValueError("The hosted context projector must be callable")
    if prepare_history_results is not None and not callable(prepare_history_results):
        raise ValueError("The hosted history preparation hook must be callable")
    if (request_handoff is not None) != allow_host_handoff or (
        request_handoff is not None and not callable(request_handoff)
    ):
        raise ValueError("Hosted handoff requires its admitted callback")
    try:
        normalized_id = UUID(run_id).hex
    except (ValueError, TypeError, AttributeError) as exc:
        raise ValueError("Hosted Darwin tools require a host-assigned UUID") from exc
    if replay is not None:
        if (not isinstance(replay, HostedReplay) or not callable(replay.record_model)
                or not isinstance(replay.receipts, tuple) or len(replay.receipts) > max_model_attempts
                or (replay.receipts and not callable(replay.reconcile_effect))
                or (max_calls_per_reply > 1 and not callable(replay.record_skipped))
                or (replay.finish_batch is not None and not callable(replay.finish_batch))
                or (replay.reuse_effect is not None and not callable(replay.reuse_effect))
                or type(replay.max_rejected_tool_retries) is not int or replay.max_rejected_tool_retries < 0
                or (bool(replay.max_rejected_tool_retries) != (replay.retry_rejected_tool is not None))
                or (replay.retry_rejected_tool is not None and not callable(replay.retry_rejected_tool))
                or type(replay.direct_rejected_tool_retry) is not bool
                or (replay.direct_rejected_tool_retry and not replay.max_rejected_tool_retries)
                or any(not isinstance(row, HostedPhaseReceipt) or row.request_id != f"{normalized_id}/model/{n}"
                       for n, row in enumerate(replay.receipts, 1))):
            raise ValueError("Hosted Darwin replay requires a contiguous model prefix and effect reconciliation")
        replay = replace(replay, receipts=tuple(row.model_copy(deep=True) for row in replay.receipts))
    host = _HostTools(tools, request_tool, max_tool_attempts, replay)
    binding = None
    if replay is not None:
        binding = {"goal": question, "sha256": _fingerprint({
            "descriptor": descriptor, "run_id": normalized_id, "goal": question, "context": context,
            "provider": provider, "model": model, "tools": [tool.model_dump(mode="json") for tool in host.get_tool_definitions()],
            "limits": [max_iterations, max_model_attempts, max_tool_attempts, planning_mode],
            **({"max_rejected_tool_retries": replay.max_rejected_tool_retries} if replay.max_rejected_tool_retries else {}),
            **({"direct_rejected_tool_retry": True} if replay.direct_rejected_tool_retry else {}),
        })}
    adapter = _ToolModel(
        provider, model, request_model, max_model_attempts, normalized_id, host, replay=replay, binding=binding,
        max_calls_per_reply=max_calls_per_reply, max_proposal_repairs=max_proposal_repairs,
        select_tool_names=select_tool_names,
    )
    handoff = None

    def project_text(callback, kind, original):
        try:
            content = callback(adapter.requests + 1, kind, original)
        except Exception:
            raise _StopAdvice("host_dispatch_failed") from None
        if content is not None and not isinstance(content, str):
            raise _StopAdvice("host_dispatch_failed")
        return content

    def history_result_content(name, result):
        return project_text(project_history_result, name, result)

    def history_context_content(field, text):
        projection = project_text(project_history_context, field, text)
        return text if projection is None else projection

    async def prepare_history():
        try:
            await prepare_history_results(adapter.requests + 1)
        except Exception:
            raise _StopAdvice("host_dispatch_failed") from None

    async def on_tool_limit():
        nonlocal handoff
        if adapter.replayed != len(replay.receipts):
            return False
        limit = HostedToolLimit(
            host.pending[0].model_request_id, tuple(effect.call.id for effect in host.pending),
            max_model_attempts - adapter.requests,
        )
        try:
            decision = await request_handoff(limit)
        except Exception:
            raise _StopAdvice("host_handoff_unconfirmed") from None
        if type(decision) is not bool:
            raise _StopAdvice("host_handoff_unconfirmed")
        if decision:
            handoff = limit
        return decision

    status, response, reason = await _run_hosted_cycle(
        registry=registry, descriptor=descriptor, question=question, context=context, provider=provider, model=model,
        max_iterations=max_iterations, planning_mode=planning_mode, adapter=adapter, tools=host, native_tools=True,
        replayable=replay is not None, reflection_mode=reflection_mode, require_final_answer=require_final_answer,
        compact_context=compact_context, compact_observation_actions=compact_observation_actions,
        history_options={option: history_limits[key] for key, option in _HISTORY_OPTIONS.items() if key in (history_limits or {})},
        retry_history_iterations=retry_history_iterations,
        retry_history_excerpt_chars=(history_limits or {}).get(_RETRY_HISTORY_EXCERPT),
        retry_excerpt_keep_tail=retry_excerpt_keep_tail,
        finalize_on_tool_limit=finalize_on_tool_limit,
        on_tool_limit=on_tool_limit if allow_host_handoff else None,
        history_result_content=history_result_content if project_history_result is not None else None,
        project_history_context=history_context_content if project_history_context is not None else None,
        prepare_history_results=prepare_history if prepare_history_results is not None else None,
        optional_phase_gate=host.rejected_tool_retry_phase_gate if replay and replay.direct_rejected_tool_retry else None,
    )
    if replay is not None and status == "returned" and adapter.replayed != len(replay.receipts):
        status, response = "replay_changed", ""
    return HostedToolRunResult(status, response, adapter.requests, host.count, reason, host.deferred, handoff)
