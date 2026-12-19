# src/llmcore/agents/cognitive/models.py
"""
Enhanced cognitive cycle models for Darwin Layer 2.

This module defines the data models for the 8-phase enhanced cognitive cycle:
PERCEIVE → PLAN → THINK → VALIDATE → ACT → OBSERVE → REFLECT → UPDATE

The models extend llmcore's existing AgentState with additional capabilities
for multi-phase reasoning, validation, and learning.

Design Principles:
    - Composability: Each phase has clear inputs and outputs
    - Traceability: Complete history of all iterations
    - Extensibility: Easy to add new phases or modify existing ones
    - Type Safety: Pydantic models for validation

References:
    - Technical Spec: Section 5.3 (Enhanced Cognitive Cycle)
    - Dossier: Step 2.4 (Cognitive Cycle Models)
"""

import hashlib
import json
import math
import uuid
from datetime import datetime, timezone
from enum import Enum
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, PrivateAttr, model_validator

# Import existing models from llmcore
from ...models import AgentState, ToolCall, ToolResult

STATE_SNAPSHOT_VERSION = "llmcore.enhanced_agent_state.v1"
_CONTEXT_COMPRESSION_KEY = "_context_compression"
_JSON_VALUE_DEPTH = 5
_HISTORY_ARGUMENT_CHARS = 1000
# tool_result → calls → position → arguments surrounds one already bounded argument object.
_HISTORY_ENVELOPE_DEPTH = 4
#: Working-memory key holding recorded action signatures (redundancy, 2.4).
ACTION_SIGNATURES_KEY = "action_signatures"


class NativeBatchItem(BaseModel):
    """An outcome for one provider call in a host-executed native batch."""

    provider_call_id: str
    effect_id: str
    name: str
    arguments: dict[str, Any]
    status: Literal["succeeded", "failed", "not_dispatched"]
    content: str = ""


class NativeBatchResult(ToolResult):
    """Keep call boundaries when a batch passes through one ACT iteration."""

    calls: tuple[NativeBatchItem, ...] = Field(min_length=2)


def _truncate_text(value: Any, max_chars: int) -> tuple[str, bool]:
    text = "" if value is None else str(value)
    if max_chars < 1 or len(text) <= max_chars:
        return text, False
    suffix = "...[truncated]"
    keep = max(0, max_chars - len(suffix))
    return f"{text[:keep]}{suffix}", True


def _coerce_nonnegative_int(value: Any) -> int:
    try:
        return max(0, int(value or 0))
    except (TypeError, ValueError):
        return 0


def _coerce_nonnegative_float(value: Any) -> float:
    try:
        number = float(value or 0.0)
    except (TypeError, ValueError):
        return 0.0
    return number if math.isfinite(number) and number >= 0.0 else 0.0


def _json_safe(
    value: Any,
    *,
    max_string_chars: int = 2000,
    max_items: int = 50,
    _depth: int = 0,
    _max_depth: int = _JSON_VALUE_DEPTH,
) -> Any:
    if _depth >= _max_depth:
        return _truncate_text(value, max_string_chars)[0]

    if value is None or isinstance(value, bool | int | str):
        if isinstance(value, str):
            return _truncate_text(value, max_string_chars)[0]
        return value

    if isinstance(value, float):
        return value if math.isfinite(value) else str(value)

    if isinstance(value, datetime):
        return value.isoformat()

    if isinstance(value, Enum):
        return value.value

    if isinstance(value, BaseModel):
        return _json_safe(
            value.model_dump(mode="json"),
            max_string_chars=max_string_chars,
            max_items=max_items,
            _depth=_depth + 1,
            _max_depth=_max_depth,
        )

    if isinstance(value, dict):
        safe: dict[str, Any] = {}
        items = list(value.items())
        for index, (key, item) in enumerate(items):
            if index >= max_items:
                safe["__truncated_items__"] = len(items) - max_items
                break
            safe[str(key)] = _json_safe(
                item,
                max_string_chars=max_string_chars,
                max_items=max_items,
                _depth=_depth + 1,
                _max_depth=_max_depth,
            )
        return safe

    if isinstance(value, list | tuple | set):
        values = list(value)
        safe_list = [
            _json_safe(
                item,
                max_string_chars=max_string_chars,
                max_items=max_items,
                _depth=_depth + 1,
                _max_depth=_max_depth,
            )
            for item in values[:max_items]
        ]
        if len(values) > max_items:
            safe_list.append({"__truncated_items__": len(values) - max_items})
        return safe_list

    return _truncate_text(value, max_string_chars)[0]


def _merge_history_summaries(
    *summary_lists: Any,
    max_iterations: int = 5,
    max_string_chars: int = 1000,
    max_items: int = 50,
    typed_history_arguments: bool = False,
    content_limits: dict[str, int] | None = None,
) -> list[dict[str, Any]]:
    """Merge bounded iteration summaries without duplicating restored history."""
    max_iterations = max(0, max_iterations)
    if max_iterations == 0:
        return []

    summaries: list[dict[str, Any]] = []
    seen: set[str] = set()
    for raw_summaries in summary_lists:
        if not isinstance(raw_summaries, list):
            continue
        for raw_summary in raw_summaries[-max_iterations:]:
            if not isinstance(raw_summary, dict):
                continue
            if content_limits is not None:
                raw_summary = _bound_history_content(raw_summary, content_limits)
            safe_summary = _json_safe(
                raw_summary,
                max_string_chars=max_string_chars,
                max_items=max_items,
                _max_depth=_JSON_VALUE_DEPTH + (_HISTORY_ENVELOPE_DEPTH if typed_history_arguments else 0),
            )
            if not isinstance(safe_summary, dict):
                continue
            fingerprint = json.dumps(safe_summary, ensure_ascii=False, sort_keys=True)
            if fingerprint in seen:
                continue
            seen.add(fingerprint)
            summaries.append(safe_summary)

    return summaries[-max_iterations:]


def _bound_history_content(summary: dict[str, Any], limits: dict[str, int]) -> dict[str, Any]:
    """Trim observation fields separately from tool arguments and retain clipping evidence."""
    for field, limit in limits.items():
        row = summary.get(field)
        if isinstance(row, dict) and isinstance(content := row.get("content"), str):
            text, clipped = _truncate_text(content, limit)
            if clipped:
                summary = {**summary, field: {**row, "content": text[:limit], "truncated": True}}
    return summary


def _history_native_positions(summaries: Any) -> int:
    if not isinstance(summaries, list):
        return 0
    maximum = 0
    for row in summaries:
        result = row.get("tool_result") if isinstance(row, dict) else None
        calls = result.get("calls") if isinstance(result, dict) else None
        if isinstance(calls, list):
            maximum = max(maximum, len(calls))
    return maximum


class _SnapshotHistoryBounds(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    max_iterations: int = Field(ge=0)
    max_observation_chars: int = Field(gt=0)
    max_items: int = Field(gt=0)


# =============================================================================
# ENUMERATIONS
# =============================================================================


class CognitivePhase(str, Enum):
    """Phases of the enhanced cognitive cycle."""

    PERCEIVE = "perceive"  # Gather and process inputs
    PLAN = "plan"  # Strategic decomposition
    THINK = "think"  # Reasoning about next action
    VALIDATE = "validate"  # Verify action safety
    ACT = "act"  # Execute chosen action
    OBSERVE = "observe"  # Process action results
    REFLECT = "reflect"  # Learn and evaluate
    UPDATE = "update"  # Update state and memory


class IterationStatus(str, Enum):
    """Status of a cognitive iteration."""

    IN_PROGRESS = "in_progress"  # Currently executing
    COMPLETED = "completed"  # Successfully completed
    FAILED = "failed"  # Failed with error
    INTERRUPTED = "interrupted"  # Interrupted by HITL or limit


class ValidationResult(str, Enum):
    """Result of action validation."""

    APPROVED = "approved"  # Action is safe to execute
    REJECTED = "rejected"  # Action should not be executed
    REQUIRES_HUMAN_APPROVAL = "requires_human_approval"  # Needs HITL


class ConfidenceLevel(str, Enum):
    """Confidence levels for decisions."""

    LOW = "low"  # 0-40%
    MEDIUM = "medium"  # 40-70%
    HIGH = "high"  # 70-100%


class TerminationReason(str, Enum):
    """Why an agent run stopped.

    Stamped on ``EnhancedAgentState.termination_reason`` at every stop site
    so callers (and benchmarks) can distinguish native convergence from
    rescued or aborted runs.
    """

    FINISH_TOOL = "finish_tool"  # Model called the finish tool natively
    FINAL_ANSWER_TEXT = "final_answer_text"  # Parsed from text/activity protocol
    FORCED_FINALIZE = "forced_finalize"  # In-loop finalize at budget edge
    SYNTHESIS_FALLBACK = "synthesis_fallback"  # Exhaustion synthesis pass
    PROGRESS_STALL_FINALIZED = "progress_stall_finalized"
    PLAN_COMPLETE = "plan_complete"  # UPDATE flipped is_finished (plan/progress done)
    UPDATE_STOPPED = "update_stopped"  # UPDATE stopped the loop un-finished
    HUMAN_APPROVAL_REQUIRED = "human_approval_required"  # Paused for HITL
    CIRCUIT_BREAKER = "circuit_breaker"  # Circuit breaker tripped
    MAX_ITERATIONS = "max_iterations"  # Budget exhausted without an answer
    TOOL_ATTEMPT_LIMIT = "tool_attempt_limit"  # Hosted effects exhausted, report from settled evidence
    ERROR = "error"  # Hard error aborted the run


# =============================================================================
# PHASE USAGE (2.7)
# =============================================================================


class PhaseUsage(BaseModel):
    """Token/cost usage captured from one phase's provider call (2.7).

    Defined here (not in ``phases/usage.py``) because the phase output
    models below reference it and the phases package imports this module —
    ``phases.usage`` re-exports it alongside ``extract_usage``.
    """

    prompt_tokens: int = Field(
        default=0,
        ge=0,
        description=(
            "Prompt/input tokens, including any served from cache "
            "(cached_tokens is a subset of this, never additional)"
        ),
    )
    completion_tokens: int = Field(default=0, ge=0, description="Completion/output tokens")
    total_tokens: int = Field(default=0, ge=0, description="Total tokens")
    cached_tokens: int = Field(
        default=0, ge=0, description="Prompt tokens served from cache (subset of prompt_tokens)"
    )
    cache_write_tokens: int = Field(
        default=0,
        ge=0,
        description="Tokens written to the prompt cache.",
    )
    cache_write_in_prompt: bool | None = Field(
        default=False, description="Whether prompt_tokens includes cache writes. None means unknown."
    )
    cache_write_12h_tokens: int | None = Field(default=None, ge=0, description="Cache writes with 12-hour retention.")
    cost: float | None = Field(
        default=None,
        description="Cost from model-card pricing (None when pricing is unknown)",
    )
    provider: str | None = Field(default=None, description="Provider name")
    model: str | None = Field(default=None, description="Model id")


# =============================================================================
# PHASE INPUT/OUTPUT MODELS
# =============================================================================


class PerceiveInput(BaseModel):
    """Input to the PERCEIVE phase."""

    goal: str = Field(..., description="Current task goal")
    context_query: str | None = Field(
        default=None, description="Optional specific query for context retrieval"
    )
    force_refresh: bool = Field(
        default=False, description="Force refresh of context even if cached"
    )


class PerceiveOutput(BaseModel):
    """Output from the PERCEIVE phase."""

    retrieved_context: list[str] = Field(
        default_factory=list, description="Context items retrieved from memory"
    )
    working_memory_snapshot: dict[str, Any] = Field(
        default_factory=dict, description="Snapshot of working memory state"
    )
    environmental_state: dict[str, Any] = Field(
        default_factory=dict, description="Current environmental state (sandbox, tools, etc.)"
    )
    perceived_at: datetime = Field(
        default_factory=lambda: datetime.now(timezone.utc).replace(tzinfo=None), description="When perception occurred"
    )


class PlanInput(BaseModel):
    """Input to the PLAN phase."""

    goal: str = Field(..., description="The goal to plan for")
    context: str | None = Field(default=None, description="Relevant context for planning")
    constraints: str | None = Field(default=None, description="Constraints or requirements")
    existing_plan: list[str] | None = Field(default=None, description="Existing plan to refine")


class PlanStepSpec(BaseModel):
    """A structured plan step with optional tool intent.

    Legacy prose-only plans are represented by setting only ``description``.
    ``tool_name`` and ``input`` let future planners pre-commit a tool call
    without forcing the rest of the cognitive cycle to change shape.
    """

    index: int = Field(default=0, ge=0, description="0-based step index within the plan")
    description: str = Field(default="", description="Human-readable step description")
    tool_name: str | None = Field(default=None, description="Optional intended tool name")
    input: dict[str, Any] | None = Field(
        default=None, description="Optional structured tool input arguments"
    )
    depends_on: list[int] = Field(
        default_factory=list, description="Prior step indices this step depends on"
    )
    estimated_cost: float | None = Field(default=None, description="Optional planner cost estimate")

    def __str__(self) -> str:
        """Return the prose description for backward-compatible string use."""
        return self.description

    def __contains__(self, item: str) -> bool:
        """Allow legacy tests/callers to use substring checks on a step."""
        return item in self.description


class PlanOutput(BaseModel):
    """Output from the PLAN phase."""

    plan_steps: list[PlanStepSpec] = Field(
        default_factory=list, description="Ordered list of structured actionable steps"
    )
    reasoning: str = Field(default="", description="Strategic reasoning behind the plan")
    estimated_iterations: int | None = Field(
        default=None, description="Estimated iterations to complete plan"
    )
    risks_identified: list[str] = Field(
        default_factory=list, description="Potential risks or challenges identified"
    )
    tokens_used: int | None = Field(default=None, description="Provider tokens used")
    usage: PhaseUsage | None = Field(
        default=None, description="Typed provider usage for this phase's LLM call (2.7)"
    )
    created_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc).replace(tzinfo=None))

    @model_validator(mode="before")
    @classmethod
    def _lift_legacy_plan_steps(cls, data: Any) -> Any:
        """Accept legacy ``list[str]`` plans and structured dictionaries."""
        if not isinstance(data, dict):
            return data
        raw_steps = data.get("plan_steps")
        if raw_steps is None:
            return data
        if not isinstance(raw_steps, list):
            return data

        normalized_steps: list[Any] = []
        for index, step in enumerate(raw_steps):
            if isinstance(step, PlanStepSpec):
                normalized_steps.append(step)
            elif isinstance(step, str):
                normalized_steps.append({"index": index, "description": step})
            elif isinstance(step, dict):
                step_data = dict(step)
                step_data.setdefault("index", index)
                if "description" not in step_data and "step" in step_data:
                    step_data["description"] = str(step_data["step"])
                normalized_steps.append(step_data)
            else:
                normalized_steps.append({"index": index, "description": str(step)})

        output_data = dict(data)
        output_data["plan_steps"] = normalized_steps
        return output_data

    @property
    def step_descriptions(self) -> list[str]:
        """Return plan steps as plain descriptions for legacy state storage."""
        return [step.description for step in self.plan_steps]


class ThinkInput(BaseModel):
    """Input to the THINK phase."""

    goal: str = Field(..., description="Current objective")
    current_step: str = Field(..., description="Current plan step")
    current_step_spec: PlanStepSpec | None = Field(
        default=None, description="Structured plan step when the planner provided one"
    )
    history: str = Field(default="", description="Recent actions and observations")
    context: str = Field(default="", description="Relevant context from memory")
    available_tools: list[dict[str, Any]] = Field(
        default_factory=list, description="Available tools for the agent"
    )
    remaining_steps: int | None = Field(
        default=None,
        description="Iterations remaining in the run's budget (None = unlimited/unknown)",
    )


class ThinkOutput(BaseModel):
    """Output from the THINK phase."""

    thought: str = Field(..., description="Agent's reasoning")
    proposed_action: ToolCall | None = Field(default=None, description="Proposed tool call")
    is_final_answer: bool = Field(
        default=False, description="Whether this provides the final answer"
    )
    final_answer: str | None = Field(default=None, description="Final answer if task is complete")
    confidence: ConfidenceLevel = Field(
        default=ConfidenceLevel.MEDIUM, description="Confidence in the decision"
    )
    reasoning_tokens: int | None = Field(default=None, description="Tokens used in reasoning")
    using_activity_fallback: bool = Field(
        default=False, description="Whether activity fallback was used instead of native tools"
    )
    final_answer_source: str | None = Field(
        default=None,
        description=(
            "How the final answer was produced when is_final_answer is True: "
            "'finish_tool' (native finish call), 'text' (Final Answer: parse), "
            "or 'activity' (XML activity protocol)"
        ),
    )
    expected_outcome: str | None = Field(
        default=None,
        description=(
            "Optional 'Expected:' line parsed from the ReAct text — what a "
            "successful result of the proposed action looks like (2.6)"
        ),
    )
    usage: PhaseUsage | None = Field(
        default=None, description="Typed provider usage for this phase's LLM call (2.7)"
    )


class ValidateInput(BaseModel):
    """Input to the VALIDATE phase."""

    goal: str = Field(..., description="Current objective")
    proposed_action: ToolCall = Field(..., description="Action to validate")
    reasoning: str = Field(..., description="Reasoning behind the action")
    risk_tolerance: str = Field(default="medium", description="Risk tolerance level")


class ValidateOutput(BaseModel):
    """Output from the VALIDATE phase."""

    result: ValidationResult = Field(..., description="Validation result")
    confidence: ConfidenceLevel = Field(..., description="Confidence in validation")
    concerns: list[str] = Field(default_factory=list, description="Issues or concerns identified")
    suggestions: list[str] = Field(default_factory=list, description="Suggestions for improvement")
    requires_human_approval: bool = Field(
        default=False, description="Whether human approval is needed"
    )
    approval_prompt: str | None = Field(
        default=None, description="Prompt to show to human if approval needed"
    )
    tokens_used: int | None = Field(default=None, description="Provider tokens used")
    usage: PhaseUsage | None = Field(
        default=None, description="Typed provider usage for this phase's LLM call (2.7)"
    )


class NativeDecisionCheckpoint(BaseModel):
    """A settled buffered native tool decision before deterministic or model validation."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    session_id: str
    iteration: int = Field(ge=1)
    action: ToolCall

    @staticmethod
    def from_response(state: "EnhancedAgentState", response: dict[str, Any]) -> "NativeDecisionCheckpoint | None":
        """Use Darwin's native parser without retaining the response text."""
        from .phases.think import _extract_native_tool_call

        current = state.current_iteration
        if (current is None or current.think_output is not None or current.act_output is not None
                or not isinstance(response, dict) or response.get("error")):
            return None
        incomplete = ("length", "max_tokens", "content_filter", "error")
        choices = response.get("choices")
        if response.get("finish_reason") in incomplete or (
            isinstance(choices, list)
            and any(isinstance(choice, dict) and choice.get("finish_reason") in incomplete for choice in choices)
        ):
            return None
        if action := _extract_native_tool_call(response):
            return NativeDecisionCheckpoint(session_id=state.session_id, iteration=current.iteration_number, action=action)
        return None


class ActResumeCheckpoint(NativeDecisionCheckpoint):
    """A host-owned, validated native proposal at the boundary before execution."""

    expected_outcome: str | None = None

    @classmethod
    def capture(cls, state: "EnhancedAgentState") -> "ActResumeCheckpoint":
        current = state.current_iteration
        if (current is None or current.act_output is not None or current.think_output is None
                or current.think_output.using_activity_fallback or current.think_output.is_final_answer
                or current.think_output.proposed_action is None or current.validate_output is None
                or current.validate_output.result != ValidationResult.APPROVED
                or current.validate_output.requires_human_approval):
            raise ValueError("No validated native action is ready for ACT.")
        return cls(
            session_id=state.session_id,
            iteration=current.iteration_number,
            action=current.think_output.proposed_action.model_copy(deep=True),
            expected_outcome=current.think_output.expected_outcome,
        )


class ObserveResumeCheckpoint(ActResumeCheckpoint):
    """A host-attested native result ready for the original iteration's OBSERVE phase."""

    result: ToolResult
    tool_call_already_counted: bool = Field(
        default=False, strict=True, description="The accompanying state already counts this native call"
    )

    @model_validator(mode="after")
    def _matches_action(self) -> "ObserveResumeCheckpoint":
        if self.result.tool_call_id != self.action.id:
            raise ValueError("The saved native result belongs to a different tool call.")
        return self


class ActInput(BaseModel):
    """Input to the ACT phase."""

    tool_call: ToolCall = Field(..., description="Tool call to execute")
    validation_result: ValidationResult | None = Field(
        default=None, description="Result of validation phase"
    )


class ActOutput(BaseModel):
    """Output from the ACT phase."""

    tool_result: ToolResult = Field(..., description="Result of tool execution")
    execution_time_ms: float = Field(default=0.0, description="Execution time in milliseconds")
    success: bool = Field(..., description="Whether execution succeeded")
    _tool_calls_accounted: bool = PrivateAttr(default=False)


class ObserveInput(BaseModel):
    """Input to the OBSERVE phase."""

    action_taken: ToolCall = Field(..., description="Action that was taken")
    action_result: ToolResult = Field(..., description="Result of the action")
    expected_outcome: str | None = Field(default=None, description="What was expected to happen")


class ObserveOutput(BaseModel):
    """Output from the OBSERVE phase."""

    observation: str = Field(..., description="Processed observation of the result")
    matches_expectation: bool | None = Field(
        default=None, description="Whether result matched expectation"
    )
    insights: list[str] = Field(default_factory=list, description="Key insights from observation")
    follow_up_needed: bool = Field(default=False, description="Whether follow-up action is needed")


class ReflectInput(BaseModel):
    """Input to the REFLECT phase."""

    goal: str = Field(..., description="Original goal")
    plan: list[str] = Field(..., description="Current plan")
    current_step_index: int = Field(..., description="Current step index")
    last_action: ToolCall | None = Field(
        default=None, description="Last action taken (None if no action was proposed)"
    )
    observation: str = Field(..., description="Observation from OBSERVE phase")
    initial_context: str = Field(default="", description="Context already supplied for this run")
    iteration_number: int = Field(..., description="Current iteration number")
    action_success: bool | None = Field(
        default=None,
        description="Whether the executed action succeeded (None = no action executed)",
    )
    matches_expectation: bool | None = Field(
        default=None,
        description="Whether the observation matched THINK's expected outcome",
    )
    follow_up_needed: bool | None = Field(
        default=None,
        description="Whether OBSERVE flagged follow-up work",
    )


class ReflectOutput(BaseModel):
    """Output from the REFLECT phase."""

    evaluation: str = Field(..., description="Assessment of action effectiveness")
    progress_estimate: float = Field(
        default=0.0, ge=0.0, le=1.0, description="Estimated progress toward goal (0.0 to 1.0)"
    )
    insights: list[str] = Field(
        default_factory=list, description="Key learnings from this iteration"
    )
    plan_needs_update: bool = Field(default=False, description="Whether plan should be modified")
    updated_plan: list[str] | None = Field(
        default=None, description="Updated plan if modification needed"
    )
    step_completed: bool = Field(default=False, description="Whether current step is complete")
    next_focus: str | None = Field(default=None, description="What to prioritize next")
    tokens_used: int | None = Field(default=None, description="Provider tokens used")
    usage: PhaseUsage | None = Field(
        default=None, description="Typed provider usage for this phase's LLM call (2.7)"
    )


class UpdateInput(BaseModel):
    """Input to the UPDATE phase."""

    reflection: ReflectOutput = Field(..., description="Output from REFLECT phase")
    current_state: "EnhancedAgentState" = Field(..., description="Current agent state")


class UpdateOutput(BaseModel):
    """Output from the UPDATE phase."""

    state_updates: dict[str, Any] = Field(
        default_factory=dict, description="Updates to apply to agent state"
    )
    memory_updates: list[dict[str, Any]] = Field(
        default_factory=list, description="Updates to store in episodic memory"
    )
    working_memory_updates: dict[str, Any] = Field(
        default_factory=dict, description="Updates to working memory"
    )
    should_continue: bool = Field(default=True, description="Whether to continue cognitive loop")


# =============================================================================
# ITERATION TRACKING
# =============================================================================


class CycleIteration(BaseModel):
    """
    Complete record of a single cognitive cycle iteration.

    Tracks all 8 phases and their inputs/outputs for full traceability.

    Example:
        >>> iteration = CycleIteration(iteration_number=1)
        >>> iteration.perceive_output = PerceiveOutput(...)
        >>> iteration.plan_output = PlanOutput(...)
        >>> # ... all phases
        >>> iteration.mark_completed()
    """

    id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    iteration_number: int = Field(..., ge=1, description="Iteration sequence number")
    status: IterationStatus = Field(
        default=IterationStatus.IN_PROGRESS, description="Current status"
    )

    # Timestamps
    started_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc).replace(tzinfo=None))
    completed_at: datetime | None = Field(default=None)

    # Phase outputs (populated as phases complete)
    perceive_output: PerceiveOutput | None = None
    plan_output: PlanOutput | None = None
    think_output: ThinkOutput | None = None
    validate_output: ValidateOutput | None = None
    act_output: ActOutput | None = None
    observe_output: ObserveOutput | None = None
    reflect_output: ReflectOutput | None = None
    update_output: UpdateOutput | None = None

    # Metadata
    total_tokens_used: int = Field(default=0, description="Total tokens in this iteration")
    total_prompt_tokens: int = Field(
        default=0, description="Total prompt tokens across phase usage records (2.7)"
    )
    total_completion_tokens: int = Field(
        default=0, description="Total completion tokens across phase usage records (2.7)"
    )
    total_cached_tokens: int = Field(
        default=0,
        description=(
            "Prompt tokens served from cache across phase usage records "
            "(a subset of total_prompt_tokens, never additional)"
        ),
    )
    total_cache_write_tokens: int = Field(
        default=0,
        description=(
            "Tokens written to the prompt cache across phase usage records "
            "(additional to total_prompt_tokens)"
        ),
    )
    total_cost: float = Field(
        default=0.0, description="Total provider cost for this iteration (2.7)"
    )
    total_time_ms: float = Field(default=0.0, description="Total time in milliseconds")
    error: str | None = Field(default=None, description="Error if failed")

    def mark_completed(self, success: bool = True) -> None:
        """Mark iteration as completed."""
        self.completed_at = datetime.now(timezone.utc).replace(tzinfo=None)
        self.status = IterationStatus.COMPLETED if success else IterationStatus.FAILED

        # Calculate total time
        if self.started_at and self.completed_at:
            delta = self.completed_at - self.started_at
            self.total_time_ms = delta.total_seconds() * 1000

    def mark_interrupted(self, reason: str) -> None:
        """Mark iteration as interrupted."""
        self.status = IterationStatus.INTERRUPTED
        self.completed_at = datetime.now(timezone.utc).replace(tzinfo=None)
        self.error = f"Interrupted: {reason}"

    @property
    def duration_ms(self) -> float:
        """Get iteration duration in milliseconds."""
        if self.completed_at and self.started_at:
            delta = self.completed_at - self.started_at
            return delta.total_seconds() * 1000
        return 0.0

    @property
    def phases_completed(self) -> set[CognitivePhase]:
        """Get set of completed phases."""
        completed = set()
        if self.perceive_output:
            completed.add(CognitivePhase.PERCEIVE)
        if self.plan_output:
            completed.add(CognitivePhase.PLAN)
        if self.think_output:
            completed.add(CognitivePhase.THINK)
        if self.validate_output:
            completed.add(CognitivePhase.VALIDATE)
        if self.act_output:
            completed.add(CognitivePhase.ACT)
        if self.observe_output:
            completed.add(CognitivePhase.OBSERVE)
        if self.reflect_output:
            completed.add(CognitivePhase.REFLECT)
        if self.update_output:
            completed.add(CognitivePhase.UPDATE)
        return completed

    def update_token_totals_from_phases(self) -> int:
        """Set and return total provider tokens captured by phase outputs.

        The legacy per-phase token fields drive ``total_tokens_used``; typed
        ``PhaseUsage`` records (2.7) additionally drive the prompt/completion
        splits and the iteration cost.
        """
        total = sum(
            token_count
            for token_count in (
                self.plan_output.tokens_used if self.plan_output else None,
                self.think_output.reasoning_tokens if self.think_output else None,
                self.validate_output.tokens_used if self.validate_output else None,
                self.reflect_output.tokens_used if self.reflect_output else None,
            )
            if token_count is not None
        )
        self.total_tokens_used = total

        prompt_total = 0
        completion_total = 0
        cached_total = 0
        cache_write_total = 0
        cost_total = 0.0
        for usage in (
            self.plan_output.usage if self.plan_output else None,
            self.think_output.usage if self.think_output else None,
            self.validate_output.usage if self.validate_output else None,
            self.reflect_output.usage if self.reflect_output else None,
        ):
            if usage is None:
                continue
            prompt_total += usage.prompt_tokens
            completion_total += usage.completion_tokens
            cached_total += usage.cached_tokens
            cache_write_total += usage.cache_write_tokens
            if usage.cost:
                cost_total += usage.cost
        self.total_prompt_tokens = prompt_total
        self.total_completion_tokens = completion_total
        self.total_cached_tokens = cached_total
        self.total_cache_write_tokens = cache_write_total
        self.total_cost = cost_total

        return total

    def to_history_summary(
        self,
        *,
        max_observation_chars: int = 1000,
        max_tool_result_chars: int = 1000,
        max_argument_chars: int = 1000,
    ) -> dict[str, Any]:
        """Return a compact, JSON-safe summary suitable for future prompts."""
        action_payload = None
        if self.think_output and self.think_output.proposed_action:
            action = self.think_output.proposed_action
            action_payload = {
                "id": action.id,
                "name": action.name,
                "arguments": _json_safe(
                    action.arguments,
                    max_string_chars=max_argument_chars,
                    max_items=20,
                ),
            }

        observation_payload = None
        if self.observe_output:
            content, truncated = _truncate_text(
                self.observe_output.observation,
                max_observation_chars,
            )
            observation_payload = {
                "content": content,
                "truncated": truncated,
                "matches_expectation": self.observe_output.matches_expectation,
                "follow_up_needed": self.observe_output.follow_up_needed,
                "insights": _json_safe(
                    self.observe_output.insights,
                    max_string_chars=300,
                    max_items=10,
                ),
            }

        tool_result_payload = None
        if self.act_output and self.act_output.tool_result:
            result = self.act_output.tool_result
            content, truncated = _truncate_text(result.content, max_tool_result_chars)
            tool_result_payload = {
                "tool_call_id": result.tool_call_id,
                "content": content,
                "truncated": truncated,
                "is_error": result.is_error,
                "execution_success": self.act_output.success,
                "execution_time_ms": self.act_output.execution_time_ms,
            }
            if isinstance(result, NativeBatchResult):
                count = len(result.calls)
                content_limit = max(1, max_tool_result_chars // count)
                argument_limit = max(1, max_argument_chars // count)
                outcomes = []
                for call in result.calls:
                    content, truncated = _truncate_text(call.content, content_limit)
                    outcomes.append({
                        "provider_call_id": call.provider_call_id, "effect_id": call.effect_id,
                        "name": call.name, "status": call.status, "content": content, "truncated": truncated,
                        "arguments": _json_safe(call.arguments, max_string_chars=argument_limit, max_items=20),
                    })
                tool_result_payload["calls"] = outcomes

        reflect_payload = None
        if self.reflect_output:
            reflect_payload = {
                "progress_estimate": self.reflect_output.progress_estimate,
                "step_completed": self.reflect_output.step_completed,
                "plan_needs_update": self.reflect_output.plan_needs_update,
                "next_focus": self.reflect_output.next_focus,
            }

        return {
            "iteration_number": self.iteration_number,
            "status": self.status.value,
            "phases_completed": sorted(phase.value for phase in self.phases_completed),
            "action": action_payload,
            "observation": observation_payload,
            "tool_result": tool_result_payload,
            "reflection": reflect_payload,
            "phase_tokens": {
                "plan": self.plan_output.tokens_used
                if self.plan_output and self.plan_output.tokens_used is not None
                else None,
                "think": self.think_output.reasoning_tokens
                if self.think_output and self.think_output.reasoning_tokens is not None
                else None,
                "validate": self.validate_output.tokens_used
                if self.validate_output and self.validate_output.tokens_used is not None
                else None,
                "reflect": self.reflect_output.tokens_used
                if self.reflect_output and self.reflect_output.tokens_used is not None
                else None,
            },
            "total_tokens_used": self.total_tokens_used,
            "total_prompt_tokens": self.total_prompt_tokens,
            "total_completion_tokens": self.total_completion_tokens,
            "total_cached_tokens": self.total_cached_tokens,
            "total_cache_write_tokens": self.total_cache_write_tokens,
            "total_cost": self.total_cost,
            "duration_ms": self.duration_ms,
            "error": self.error,
        }


# =============================================================================
# ENHANCED AGENT STATE
# =============================================================================


class EnhancedAgentState(AgentState):
    """
    Enhanced agent state with support for 8-phase cognitive cycle.

    Extends llmcore's base AgentState with additional fields for:
    - Iteration history tracking
    - Working memory
    - Confidence tracking
    - Validation state
    - Progress estimation

    Example:
        >>> state = EnhancedAgentState(
        ...     goal="Calculate factorial of 10",
        ...     session_id="session-123"
        ... )
        >>>
        >>> # Add iteration
        >>> iteration = CycleIteration(iteration_number=1)
        >>> state.add_iteration(iteration)
        >>>
        >>> # Update progress
        >>> state.progress_estimate = 0.5
    """

    # Session tracking
    session_id: str = Field(default="", description="Session identifier for this agent execution")
    context: str = Field(default="", description="Initial context for the task")

    # Iteration tracking
    iterations: list[CycleIteration] = Field(
        default_factory=list, description="Complete history of all iterations"
    )
    current_iteration: CycleIteration | None = Field(
        default=None, description="Currently executing iteration"
    )
    typed_history_arguments: bool = Field(
        default=False,
        strict=True,
        exclude=True,
        description="Keep bounded JSON argument types when projecting Darwin iteration history",
    )
    preserve_snapshot_history: bool = Field(
        default=False,
        strict=True,
        exclude=True,
        description="Restore iteration summaries using the checkpoint's recorded history bounds",
    )
    markdown_plan_steps: bool = Field(
        default=False,
        strict=True,
        exclude=True,
        description="Keep blank-separated numbered PLAN steps and their indented notes",
    )
    plan_action_budget: bool = Field(
        default=False,
        strict=True,
        exclude=True,
        description="Tell PLAN how many ordinary action iterations are available",
    )
    plan_tool_guidance: bool = Field(
        default=False,
        strict=True,
        exclude=True,
        description="Give PLAN the host's guidance for currently admitted tools",
    )
    plan_repair_evidence: bool = Field(
        default=False,
        strict=True,
        exclude=True,
        description="Give later PLAN phases the bounded execution history used by THINK",
    )
    single_native_proposal: bool = Field(
        default=False,
        strict=True,
        exclude=True,
        description="Ask supporting providers for one native proposal per decision",
    )

    # Working memory (ephemeral within task)
    working_memory: dict[str, Any] = Field(
        default_factory=dict, description="Ephemeral working memory for this task"
    )

    # Progress tracking
    progress_estimate: float = Field(
        default=0.0, ge=0.0, le=1.0, description="Estimated progress toward goal (0.0 to 1.0)"
    )

    # Confidence tracking
    overall_confidence: ConfidenceLevel = Field(
        default=ConfidenceLevel.MEDIUM, description="Overall confidence in current approach"
    )

    # Validation state
    pending_validation: ValidateInput | None = Field(
        default=None, description="Action awaiting validation"
    )
    validation_history: list[ValidateOutput] = Field(
        default_factory=list, description="History of validation decisions"
    )

    # Enhanced plan tracking
    plan_created_at: datetime | None = Field(default=None, description="When the plan was created")
    plan_updated_at: datetime | None = Field(
        default=None, description="When the plan was last updated"
    )
    plan_version: int = Field(default=0, description="Plan version number")

    # Metrics
    total_tokens_used: int = Field(default=0, description="Total tokens used across all iterations")
    total_cost: float = Field(
        default=0.0, description="Total provider cost (USD) across all iterations (2.7)"
    )
    total_cached_tokens: int = Field(
        default=0,
        description="Prompt tokens served from cache across all iterations",
    )
    total_cache_write_tokens: int = Field(
        default=0,
        description="Tokens written to the prompt cache across all iterations",
    )
    total_tool_calls: int = Field(default=0, description="Total number of tool calls made")

    # Metadata for extensibility
    metadata: dict[str, Any] = Field(
        default_factory=dict, description="Arbitrary metadata for extensibility and goal tracking"
    )
    # Termination tracking (see TerminationReason)
    termination_reason: str | None = Field(
        default=None,
        description="Why the run stopped (TerminationReason value), stamped at stop sites",
    )

    # === P0 FIX: Added missing fields ===
    # Fix #1: Final answer storage when task completes
    final_answer: str | None = Field(default=None, description="Final answer when task is complete")

    # Fix #2: Tool call pending execution from THINK phase
    pending_tool_call: ToolCall | None = None

    # Fix #4: Flag indicating agent is waiting for human approval
    awaiting_human_approval: bool = False

    # Fix #5: Prompt to show user when human approval is required
    pending_approval_prompt: str | None = Field(
        default=None, description="Prompt to display when awaiting human approval"
    )

    # Fix #3: Private field for explicit is_finished setting
    _is_finished_override: bool = PrivateAttr(default=False)
    _require_final_answer: bool = PrivateAttr(default=False)
    _resume_iteration_count_offset: int = PrivateAttr(default=0)
    _resume_successful_iterations_offset: int = PrivateAttr(default=0)
    _resume_failed_iterations_offset: int = PrivateAttr(default=0)
    _resume_iteration_time_ms_total: float = PrivateAttr(default=0.0)
    # === END P0 FIX ===

    @property
    def is_finished(self) -> bool:
        """
        Check if the agent has finished its task.

        When configured to require a final answer, plan progress is advisory.

        Returns True if:
        - All plan steps are completed, OR
        - The goal has been marked as achieved in metadata

        Returns:
            True if the agent's task is complete, False otherwise.
        """
        if self._require_final_answer:
            return bool(self.final_answer and self.final_answer.strip())

        # P0 Fix #3: Check explicit override first
        if getattr(self, "_is_finished_override", False):
            return True

        # Check if all plan steps are completed
        if self.plan_steps_status:
            all_completed = all(status == "completed" for status in self.plan_steps_status)
            if all_completed:
                return True

        # Check metadata for goal achieved flag
        if self.metadata.get("goal_achieved", False):
            return True

        return False

    @is_finished.setter
    def is_finished(self, value: bool) -> None:
        """Allow explicit setting of finished state (P0 Fix #3)."""
        object.__setattr__(self, "_is_finished_override", value)

    def set_completion_policy(self, *, require_final_answer: bool) -> None:
        """Bind how the current engine run interprets completion."""
        self._require_final_answer = require_final_answer

    def to_resume_snapshot(
        self,
        *,
        max_iterations: int = 5,
        max_string_chars: int = 2000,
        max_observation_chars: int = 1000,
        max_items: int = 50,
    ) -> dict[str, Any]:
        """Return a bounded, JSON-safe snapshot for checkpoint/resume surfaces."""
        history_bounds = None
        if self.preserve_snapshot_history:
            history_bounds = _SnapshotHistoryBounds(
                max_iterations=max_iterations, max_observation_chars=max_observation_chars, max_items=max_items,
            )
        plan = [_truncate_text(step, max_string_chars)[0] for step in self.plan[:max_items]]
        statuses = [str(status) for status in self.plan_steps_status[:max_items]]
        current_index = self.current_plan_step_index
        current_step = plan[current_index] if 0 <= current_index < len(plan) else ""
        recent_iteration_summaries = self.recent_history_summaries(
            max_iterations=max_iterations,
            max_observation_chars=max_observation_chars,
            max_tool_result_chars=max_observation_chars,
            max_items=max_items,
        )
        metadata = dict(self.metadata)
        metadata.pop("_resume_snapshot_iterations", None)
        metadata.pop("_resume_snapshot_schema_version", None)

        return {
            "schema_version": STATE_SNAPSHOT_VERSION,
            **({"typed_history_arguments": True} if self.typed_history_arguments else {}),
            **({"preserve_snapshot_history": True, "history_bounds": history_bounds.model_dump()}
               if history_bounds is not None else {}),
            **({"markdown_plan_steps": True} if self.markdown_plan_steps else {}),
            **({"plan_action_budget": True} if self.plan_action_budget else {}),
            **({"plan_tool_guidance": True} if self.plan_tool_guidance else {}),
            **({"plan_repair_evidence": True} if self.plan_repair_evidence else {}),
            **({"single_native_proposal": True} if self.single_native_proposal else {}),
            "session_id": self.session_id,
            "goal": _truncate_text(self.goal, max_string_chars)[0],
            "context": _truncate_text(self.context, max_string_chars)[0],
            "plan": plan,
            "plan_steps_status": statuses,
            "current_plan_step_index": current_index,
            "current_plan_step": current_step,
            "plan_version": self.plan_version,
            "progress_estimate": self.progress_estimate,
            "overall_confidence": self.overall_confidence.value,
            "is_finished": self.is_finished,
            "termination_reason": self.termination_reason,
            "final_answer": _truncate_text(self.final_answer, max_string_chars)[0]
            if self.final_answer
            else None,
            "awaiting_human_approval": self.awaiting_human_approval,
            "pending_approval_prompt": _truncate_text(
                self.pending_approval_prompt,
                max_string_chars,
            )[0]
            if self.pending_approval_prompt
            else None,
            "pending_tool_call": _json_safe(
                self.pending_tool_call,
                max_string_chars=max_string_chars,
                max_items=max_items,
            ),
            "pending_validation": _json_safe(
                self.pending_validation,
                max_string_chars=max_string_chars,
                max_items=max_items,
            ),
            "working_memory": _json_safe(
                self.working_memory,
                max_string_chars=max_string_chars,
                max_items=max_items,
            ),
            "metadata": _json_safe(
                metadata,
                max_string_chars=max_string_chars,
                max_items=max_items,
            ),
            "history_of_thoughts": _json_safe(
                self.history_of_thoughts[-max_items:],
                max_string_chars=max_string_chars,
                max_items=max_items,
            ),
            "observations": _json_safe(
                self.observations,
                max_string_chars=max_observation_chars,
                max_items=max_items,
            ),
            "iterations": recent_iteration_summaries,
            "current_iteration": self.current_iteration.to_history_summary(
                max_observation_chars=max_observation_chars
            )
            if self.current_iteration
            else None,
            "metrics": {
                "iteration_count": self.iteration_count,
                "successful_iterations": self.successful_iterations,
                "failed_iterations": self.failed_iterations,
                "total_tokens_used": self.total_tokens_used,
                "total_cost": self.total_cost,
                "total_tool_calls": self.total_tool_calls,
                "average_iteration_time_ms": self.average_iteration_time_ms,
            },
        }

    @classmethod
    def from_resume_snapshot(cls, snapshot: dict[str, Any]) -> "EnhancedAgentState":
        """Rehydrate core resumable state from ``to_resume_snapshot`` output."""
        state = cls(
            goal=str(snapshot.get("goal") or ""),
            session_id=str(snapshot.get("session_id") or ""),
            context=str(snapshot.get("context") or ""),
            typed_history_arguments=snapshot.get("typed_history_arguments", False),
            preserve_snapshot_history=snapshot.get("preserve_snapshot_history", False),
            markdown_plan_steps=snapshot.get("markdown_plan_steps", False),
            plan_action_budget=snapshot.get("plan_action_budget", False),
            plan_tool_guidance=snapshot.get("plan_tool_guidance", False),
            plan_repair_evidence=snapshot.get("plan_repair_evidence", False),
            single_native_proposal=snapshot.get("single_native_proposal", False),
        )
        state.plan = [str(item) for item in snapshot.get("plan") or []]
        state.plan_steps_status = [str(item) for item in snapshot.get("plan_steps_status") or []]
        state.current_plan_step_index = int(snapshot.get("current_plan_step_index") or 0)
        state.plan_version = int(snapshot.get("plan_version") or 0)
        state.progress_estimate = float(snapshot.get("progress_estimate") or 0.0)
        try:
            state.overall_confidence = ConfidenceLevel(
                snapshot.get("overall_confidence") or ConfidenceLevel.MEDIUM.value
            )
        except ValueError:
            state.overall_confidence = ConfidenceLevel.MEDIUM

        state.final_answer = snapshot.get("final_answer")
        raw_termination_reason = snapshot.get("termination_reason")
        state.termination_reason = (
            str(raw_termination_reason) if raw_termination_reason else None
        )
        state.awaiting_human_approval = bool(snapshot.get("awaiting_human_approval", False))
        state.pending_approval_prompt = snapshot.get("pending_approval_prompt")
        pending_tool_call = snapshot.get("pending_tool_call")
        pending_tool_call_fallback = None
        if isinstance(pending_tool_call, dict):
            try:
                state.pending_tool_call = ToolCall.model_validate(pending_tool_call)
            except Exception:
                pending_tool_call_fallback = pending_tool_call

        pending_validation = snapshot.get("pending_validation")
        pending_validation_fallback = None
        if isinstance(pending_validation, dict):
            try:
                state.pending_validation = ValidateInput.model_validate(pending_validation)
            except Exception:
                pending_validation_fallback = pending_validation

        state.working_memory = dict(snapshot.get("working_memory") or {})
        state.metadata = dict(snapshot.get("metadata") or {})
        if pending_tool_call_fallback is not None:
            state.metadata["_resume_pending_tool_call"] = pending_tool_call_fallback
        if pending_validation_fallback is not None:
            state.metadata["_resume_pending_validation"] = pending_validation_fallback
        state.history_of_thoughts = [str(item) for item in snapshot.get("history_of_thoughts") or []]
        observations = snapshot.get("observations") or {}
        state.observations = observations if isinstance(observations, dict) else {}
        metrics = snapshot.get("metrics") or {}
        state._resume_iteration_count_offset = _coerce_nonnegative_int(
            metrics.get("iteration_count")
        )
        state._resume_successful_iterations_offset = _coerce_nonnegative_int(
            metrics.get("successful_iterations")
        )
        state._resume_failed_iterations_offset = _coerce_nonnegative_int(
            metrics.get("failed_iterations")
        )
        state._resume_iteration_time_ms_total = (
            _coerce_nonnegative_float(metrics.get("average_iteration_time_ms"))
            * state._resume_iteration_count_offset
        )
        state.total_tokens_used = int(metrics.get("total_tokens_used") or 0)
        state.total_cost = _coerce_nonnegative_float(metrics.get("total_cost"))
        state.total_tool_calls = int(metrics.get("total_tool_calls") or 0)
        prior_resume_iterations = state.metadata.get("_resume_snapshot_iterations")
        state.metadata["_resume_snapshot_schema_version"] = snapshot.get("schema_version")
        saved_iterations = snapshot.get("iterations")
        history_options: dict[str, Any] = {}
        if state.preserve_snapshot_history:
            bounds = _SnapshotHistoryBounds.model_validate(snapshot.get("history_bounds"))
            prior_resume_iterations = None  # The writer keeps canonical history in the iterations field.
            history_options = {
                "max_iterations": bounds.max_iterations,
                "max_string_chars": max(bounds.max_observation_chars, _HISTORY_ARGUMENT_CHARS),
                "max_items": max(bounds.max_items, _history_native_positions(saved_iterations)),
                "content_limits": {"observation": bounds.max_observation_chars, "tool_result": bounds.max_observation_chars},
            }
        state.metadata["_resume_snapshot_iterations"] = _merge_history_summaries(
            prior_resume_iterations,
            saved_iterations,
            typed_history_arguments=state.typed_history_arguments,
            **history_options,
        )
        state.is_finished = bool(snapshot.get("is_finished", False))
        return state

    def recent_history_summaries(
        self,
        *,
        max_iterations: int = 5,
        max_observation_chars: int = 1000,
        max_tool_result_chars: int = 1000,
        max_argument_chars: int = _HISTORY_ARGUMENT_CHARS,
        max_items: int = 50,
    ) -> list[dict[str, Any]]:
        """Return bounded history summaries from restored and in-memory iterations."""
        max_iterations = max(0, max_iterations)
        if max_iterations == 0:
            return []

        recent = [
            iteration.to_history_summary(
                max_observation_chars=max_observation_chars,
                max_tool_result_chars=max_tool_result_chars,
                max_argument_chars=max_argument_chars,
            )
            for iteration in self.iterations[-max_iterations:]
        ]
        # Content can be clipped, but every native batch position must
        # remain addressable in the next model request.
        restored = self.metadata.get("_resume_snapshot_iterations")
        native_positions = _history_native_positions(recent)
        if self.preserve_snapshot_history:
            native_positions = max(native_positions, _history_native_positions(restored))
        summaries = _merge_history_summaries(
            restored, recent,
            max_iterations=max_iterations,
            max_string_chars=max(max_observation_chars, max_tool_result_chars, max_argument_chars),
            max_items=max(max_items, native_positions),
            typed_history_arguments=self.typed_history_arguments,
            content_limits=({"observation": max_observation_chars, "tool_result": max_tool_result_chars}
                            if self.preserve_snapshot_history else None),
        )
        return summaries[-max_iterations:]

    def mark_context_compressed(
        self,
        *,
        reason: str,
        tokens_before: int | None = None,
        tokens_after: int | None = None,
    ) -> dict[str, Any]:
        """Record a context compression event and cooldown marker."""
        previous = self.working_memory.get(_CONTEXT_COMPRESSION_KEY)
        if not isinstance(previous, dict):
            previous = {}
        metadata = {
            "compression_count": int(previous.get("compression_count") or 0) + 1,
            "last_iteration_count": self.iteration_count,
            "last_reason": reason,
            "tokens_before": tokens_before,
            "tokens_after": tokens_after,
            "last_compressed_at": datetime.now(timezone.utc).replace(tzinfo=None).isoformat(),
        }
        self.working_memory[_CONTEXT_COMPRESSION_KEY] = metadata
        return metadata

    def should_compress_context(self, *, min_iterations_between: int = 2) -> bool:
        """Return False during the compression cooldown window."""
        marker = self.working_memory.get(_CONTEXT_COMPRESSION_KEY)
        if not isinstance(marker, dict):
            return True
        try:
            last_iteration = int(marker.get("last_iteration_count", -min_iterations_between))
        except (TypeError, ValueError):
            return True
        return (self.iteration_count - last_iteration) >= max(0, min_iterations_between)

    def account_act_output(self, output: ActOutput, count: int = 1) -> ActOutput:
        """Account for logical calls once across ACT and iteration completion."""
        if not output._tool_calls_accounted:
            self.total_tool_calls += count
            output._tool_calls_accounted = True
        return output

    def add_iteration(self, iteration: CycleIteration) -> None:
        """
        Add a completed iteration to history.

        Args:
            iteration: The iteration to add
        """
        self.iterations.append(iteration)

        # Update metrics: iteration token AND cost totals roll into the
        # state totals here (complete_iteration routes through this).
        self.total_tokens_used += iteration.total_tokens_used
        self.total_cost += float(iteration.total_cost or 0.0)
        self.total_cached_tokens += iteration.total_cached_tokens
        self.total_cache_write_tokens += iteration.total_cache_write_tokens
        if iteration.act_output:
            self.account_act_output(iteration.act_output)

    def start_iteration(self, iteration_number: int) -> CycleIteration:
        """
        Start a new iteration.

        Args:
            iteration_number: The iteration number

        Returns:
            The new iteration
        """
        iteration = CycleIteration(iteration_number=iteration_number)
        self.current_iteration = iteration
        return iteration

    def complete_iteration(self, success: bool = True) -> None:
        """
        Complete the current iteration and add to history.

        Args:
            success: Whether the iteration was successful
        """
        if self.current_iteration:
            self.current_iteration.mark_completed(success)
            self.add_iteration(self.current_iteration)
            self.current_iteration = None

    def update_plan(self, new_plan: list[str], reasoning: str = "") -> None:
        """
        Update the agent's plan.

        Args:
            new_plan: The new plan steps
            reasoning: Reasoning for the update
        """
        self.plan = new_plan
        self.plan_steps_status = ["pending"] * len(new_plan)
        self.current_plan_step_index = 0
        self.plan_version += 1
        self.plan_updated_at = datetime.now(timezone.utc).replace(tzinfo=None)

    @property
    def iteration_count(self) -> int:
        """Get total number of iterations."""
        return self._resume_iteration_count_offset + len(self.iterations)

    @property
    def successful_iterations(self) -> int:
        """Get count of successful iterations."""
        return self._resume_successful_iterations_offset + sum(
            1 for it in self.iterations if it.status == IterationStatus.COMPLETED
        )

    @property
    def failed_iterations(self) -> int:
        """Get count of failed iterations."""
        return self._resume_failed_iterations_offset + sum(
            1 for it in self.iterations if it.status == IterationStatus.FAILED
        )

    @property
    def average_iteration_time_ms(self) -> float:
        """Get average iteration time in milliseconds."""
        if self.iteration_count == 0:
            return 0.0

        total_time = self._resume_iteration_time_ms_total + sum(
            it.duration_ms for it in self.iterations
        )
        return total_time / self.iteration_count

    @staticmethod
    def compute_action_signature(tool_call: ToolCall) -> str:
        """Return the canonical sha256 signature for a tool call.

        The signature covers the tool NAME and its ARGUMENTS only (never the
        call id): arguments are serialized with ``sort_keys=True`` so two
        semantically identical calls hash identically regardless of dict key
        order. Non-JSON-serializable argument values stringify (``default=str``).
        """
        arguments = tool_call.arguments if isinstance(tool_call.arguments, dict) else {}
        payload = f"{tool_call.name}:{json.dumps(arguments, sort_keys=True, default=str)}"
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()

    def record_action_signature(
        self, tool_call: ToolCall, *, result_preview: str | None = None
    ) -> int:
        """Record an action signature in working memory (redundancy, 2.4).

        Entries live under ``working_memory["action_signatures"]`` as
        ``{signature: {count, iteration, result_preview}}`` — plain JSON-safe
        values, so they survive ``to_resume_snapshot`` round-trips.

        Args:
            tool_call: The proposed/executed tool call.
            result_preview: Optional short excerpt of the action's observed
                result. ``None`` keeps any previously recorded preview.

        Returns:
            How many times this signature has now been recorded.
        """
        signatures = self.working_memory.get(ACTION_SIGNATURES_KEY)
        if not isinstance(signatures, dict):
            signatures = {}
            self.working_memory[ACTION_SIGNATURES_KEY] = signatures

        iteration_number = (
            self.current_iteration.iteration_number
            if self.current_iteration is not None
            else self.iteration_count + 1
        )
        signature = self.action_cache_key(tool_call)
        entry = signatures.get(signature)
        if not isinstance(entry, dict):
            entry = {"count": 0, "iteration": iteration_number, "result_preview": None}
            signatures[signature] = entry

        entry["count"] = _coerce_nonnegative_int(entry.get("count")) + 1
        entry["iteration"] = iteration_number
        if result_preview is not None:
            entry["result_preview"] = str(result_preview)
        return int(entry["count"])

    def action_cache_key(self, tool_call: ToolCall) -> str:
        """Get the redundancy key. Hosts can include the observed state that an action depends on."""
        return self.compute_action_signature(tool_call)

    def lookup_action_signature(self, tool_call: ToolCall) -> dict[str, Any] | None:
        """Return the recorded entry for this tool call's signature, if any."""
        signatures = self.working_memory.get(ACTION_SIGNATURES_KEY)
        if not isinstance(signatures, dict):
            return None
        entry = signatures.get(self.action_cache_key(tool_call))
        return entry if isinstance(entry, dict) else None

    def get_working_memory(self, key: str, default: Any = None) -> Any:
        """Get value from working memory."""
        return self.working_memory.get(key, default)

    def set_working_memory(self, key: str, value: Any) -> None:
        """Set value in working memory."""
        self.working_memory[key] = value

    def clear_working_memory(self) -> None:
        """Clear all working memory."""
        self.working_memory.clear()


# =============================================================================
# EXPORTS
# =============================================================================

__all__ = [
    "ActInput",
    "ActOutput",
    "CognitivePhase",
    "ConfidenceLevel",
    "CycleIteration",
    "EnhancedAgentState",
    "IterationStatus",
    "ObserveInput",
    "ObserveOutput",
    "PerceiveInput",
    "PerceiveOutput",
    "PhaseUsage",
    "PlanInput",
    "PlanOutput",
    "PlanStepSpec",
    "ReflectInput",
    "ReflectOutput",
    "TerminationReason",
    "ThinkInput",
    "ThinkOutput",
    "UpdateInput",
    "UpdateOutput",
    "ValidateInput",
    "ValidateOutput",
    "ValidationResult",
]
