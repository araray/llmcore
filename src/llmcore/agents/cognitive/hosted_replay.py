"""Portable progress from hosted Darwin phases without raw model reasoning."""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_serializer, model_validator

from ...models import ToolCall, ToolResult
from .hosted_advice import _StopAdvice
from .models import PlanInput
from .phases.plan import _parse_plan_response
from .phases.reflect import _parse_reflection_json, _parse_reflection_response

if TYPE_CHECKING:
    from .hosted_tools import HostedToolRequest


HOSTED_PROPOSAL_DIAGNOSTIC_LIMIT = 2048


class HostedProposalRejection(BaseModel):
    """Host-generated feedback with no rejected argument values or reasoning."""

    model_config = ConfigDict(extra="forbid", strict=True, frozen=True)

    status: Literal["invalid_model_reply", "invalid_tool_arguments", "unadmitted_tool_call",
                    "unsupported_tool_batch", "tool_attempt_limit", "redundant_read", "required_edit_pending"]
    detail: str = Field(min_length=1, max_length=HOSTED_PROPOSAL_DIAGNOSTIC_LIMIT)
    allowed_tools: tuple[str, ...] = ()

    @field_validator("detail")
    @classmethod
    def require_safe_line(cls, value):
        if not value.strip() or not value.isprintable():
            raise ValueError("Hosted proposal feedback needs one printable diagnostic")
        return value

    @field_validator("allowed_tools")
    @classmethod
    def require_distinct_tool_names(cls, value):
        if len(set(value)) != len(value) or any(not re.fullmatch(r"[a-zA-Z0-9_-]+", name) for name in value):
            raise ValueError("Hosted proposal corrections require distinct native tool names")
        return tuple(sorted(value))

    @model_serializer(mode="wrap")
    def serialize(self, handler):
        data = handler(self)
        if not self.allowed_tools:
            data.pop("allowed_tools", None)
        return data


class HostedPhaseReceipt(BaseModel):
    """A normalized model result bound to one exact portable request."""

    model_config = ConfigDict(extra="forbid", strict=True, frozen=True)

    request_id: str
    input_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    operation: Literal["cognitive.plan", "cognitive.think", "cognitive.reflect", "cognitive.finalize"]
    text: str
    prompt_tokens: int = Field(ge=0)
    completion_tokens: int = Field(ge=0)
    tool_calls: tuple[ToolCall, ...] = ()
    proposal_rejection: HostedProposalRejection | None = None
    reused_call_ids: tuple[str, ...] = ()

    @model_validator(mode="after")
    def check_reused_calls(self):
        if self.reused_call_ids and (
            self.operation != "cognitive.think" or self.proposal_rejection is not None
            or not valid_reused_calls(self.reused_call_ids, self.tool_calls)
        ):
            raise ValueError("Reused positions must identify admitted native calls in proposal order")
        return self

    @model_serializer(mode="wrap")
    def serialize(self, handler):
        data = handler(self)
        if not self.reused_call_ids:
            data.pop("reused_call_ids", None)
        return data


def valid_reused_calls(ids, calls):
    if not isinstance(ids, tuple) or any(not isinstance(item, str) or not item.strip() for item in ids):
        return False
    selected = set(ids)
    return len(selected) == len(ids) and ids == tuple(call.id for call in calls if call.id in selected)


@dataclass(frozen=True)
class HostedReplay:
    """The host's proven model prefix and its effect reconciliation boundary."""

    record_model: Callable[[HostedPhaseReceipt], Awaitable[None]]
    receipts: tuple[HostedPhaseReceipt, ...] = ()
    reconcile_effect: Callable[[HostedToolRequest], Awaitable[ToolResult]] | None = None
    record_skipped: Callable[[HostedToolRequest, str], Awaitable[None]] | None = None
    finish_batch: Callable[
        [tuple[HostedToolRequest, ...], tuple[ToolResult | None, ...]],
        Awaitable[tuple[ToolResult | None, ...]],
    ] | None = None
    reuse_effect: Callable[[HostedToolRequest], Awaitable[ToolResult]] | None = None
    max_rejected_tool_retries: int = 0
    retry_rejected_tool: Callable[[HostedToolRequest], bool] | None = None
    direct_rejected_tool_retry: bool = False


def _canonical_json(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False)


def _fingerprint(value):
    return hashlib.sha256(_canonical_json(value).encode()).hexdigest()


def _portable_text(operation, text, goal, has_call):
    if operation == "cognitive.plan":
        plan = _parse_plan_response(text, PlanInput(goal=goal))
        steps = [" ".join(step.split()) for step in plan.step_descriptions]
        return "PLAN:\n" + "\n".join(f"{n}. {step}" for n, step in enumerate(steps, 1))
    if operation == "cognitive.reflect":
        reflection = _parse_reflection_json(text) or _parse_reflection_response(text)
        return _canonical_json({
            "evaluation": "Recorded reflection",
            "progress": reflection.progress_estimate * 100,
            "step_completed": reflection.step_completed,
            "plan_needs_update": reflection.plan_needs_update,
            "updated_plan": reflection.updated_plan,
        })
    if has_call:
        return ""
    answer = re.search(r"(?:^|\n)Final Answer:\s*(.+)", text, re.IGNORECASE | re.DOTALL)
    if answer and answer.group(1).strip():
        final = answer.group(1).strip()
        return final if operation == "cognitive.finalize" else f"Final Answer: {final}"
    if operation == "cognitive.finalize":
        # A Markdown heading can explicitly label a public report, too.
        # Keep the leading boundary so unmarked deliberation stays private.
        report = re.fullmatch(
            r"[ \t]*#{1,6}[ \t]+Final (?:Answer|Report)[ \t]*(?::[^\r\n]*)?\r?\n(?P<body>.+)",
            text.strip(), re.IGNORECASE | re.DOTALL,
        )
        if report and report["body"].strip():
            return text.strip()
        raise _StopAdvice("invalid_model_reply")
    if re.search(r"(?:^|\n)Action\s*:", text, re.IGNORECASE):
        raise _StopAdvice("unadmitted_tool_call")
    return "No native action or final answer."
