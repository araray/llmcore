"""Reconcile a native feedback turn with the assistant request saved before execution."""

from __future__ import annotations

import json
import re
from collections.abc import Callable
from copy import deepcopy
from dataclasses import dataclass
from enum import StrEnum
from typing import Any, Literal

from llmcore.context.messages import tool_exchange_spans
from llmcore.exceptions import ContextError
from llmcore.models import Message, Tool

TOOL_PROPOSAL_REJECTION = "llmcore_tool_proposal_rejection"
TOOL_PROPOSAL_ISSUE = "llmcore_tool_proposal_issue"


class ToolProposalIssueCode(StrEnum):
    EXCLUSIVE_TOOL = "exclusive_tool"
    UNADVERTISED_TOOL = "unadvertised_tool"
    ARGUMENT_SCHEMA = "argument_schema"
    OUTPUT_LIMIT = "output_limit"


_ISSUE_CODES = frozenset(code.value for code in ToolProposalIssueCode)
_TOOL_NAME = re.compile(r"[A-Za-z_][A-Za-z0-9_.-]{0,63}")
_PROPERTY_NAME = re.compile(r"[A-Za-z_][A-Za-z0-9_-]{0,63}")
_BOUND_RULES = ("minimum", "maximum")
_LENGTH_RULES = ("minLength", "maxLength")
_TYPE_RULES = ("type", "additional_type")
_ENUM_SCALARS = (str, int, float, bool, type(None))
_FIXED_FORMAT = re.compile(r"\^[A-Za-z0-9_:-]*(?:\[[A-Za-z0-9-]+\]\{[1-9][0-9]{0,2}\})+\$")
_JSON_TYPES = {
    "array": (list,), "boolean": (bool,), "integer": (int,), "null": (type(None),),
    "number": (int, float), "object": (dict,), "string": (str,),
}
MAX_TOOL_SCHEMA_VIOLATIONS = 4


def valid_tool_proposal_issue(issue: Any) -> bool:
    if (not isinstance(issue, dict) or not {"code", "call"} <= issue.keys()
            or type(issue["code"]) is not str or issue["code"] not in _ISSUE_CODES
            or type(issue["call"]) is not int or not 1 <= issue["call"] <= 128):
        return False
    if issue.keys() == {"code", "call"}:
        return True
    if (issue.keys() != {"code", "call", "tool", "violations"}
            or issue["code"] != ToolProposalIssueCode.ARGUMENT_SCHEMA
            or not isinstance(issue["tool"], str) or not _TOOL_NAME.fullmatch(issue["tool"])
            or not isinstance(violations := issue["violations"], list)
            or not 1 <= len(violations) <= MAX_TOOL_SCHEMA_VIOLATIONS):
        return False
    seen = set()
    for violation in violations:
        if not _valid_schema_violation(violation):
            return False
        key = (tuple(violation["path"]), violation["rule"])
        if key in seen:
            return False
        seen.add(key)
    return True


def _valid_schema_violation(violation: Any) -> bool:
    if not isinstance(violation, dict) or not {"path", "rule"} <= violation.keys():
        return False
    rule, path = violation["rule"], violation["path"]
    if type(rule) is not str:
        return False
    if not _valid_schema_path(path) and not (rule == "additional_type" and path == []):
        return False
    if rule in (*_BOUND_RULES, *_LENGTH_RULES):
        return (violation.keys() == {"path", "rule", "bound"} and type(violation["bound"]) is int
                and (0 if rule in _LENGTH_RULES else -(2**63)) <= violation["bound"] < 2**63)
    if rule in _TYPE_RULES:
        return (violation.keys() == {"path", "rule", "expected"} and type(violation["expected"]) is str
                and violation["expected"] in _JSON_TYPES)
    return violation.keys() == {"path", "rule"} and (
        rule in ("pattern", "enum") or rule == "required" and isinstance(path[-1], str)
    )


def supports_schema_issue_pattern(pattern: Any) -> bool:
    """Limit independent verification to anchored fixed-width string formats."""
    return isinstance(pattern, str) and len(pattern) <= 128 and _FIXED_FORMAT.fullmatch(pattern) is not None


def supports_schema_issue_enum(options: Any) -> bool:
    """Support only declared scalar choices in a value-free diagnosis."""
    return isinstance(options, list) and bool(options) and all(type(value) in _ENUM_SCALARS for value in options)


def _valid_schema_path(path: Any) -> bool:
    return (
        isinstance(path, list) and 1 <= len(path) <= 8 and isinstance(path[0], str)
        and all(
            (isinstance(segment, str) and _PROPERTY_NAME.fullmatch(segment))
            or (type(segment) is int and 0 <= segment < 1024)
            for segment in path
        )
    )


@dataclass(frozen=True, slots=True)
class ToolProposalIssue:
    """A rejection diagnostic at a one-based position in a native group."""

    code: ToolProposalIssueCode
    call: int


@dataclass(frozen=True, slots=True)
class ToolSchemaViolation:
    """A declared schema constraint at a path in the proposed arguments."""

    path: tuple[str | int, ...]
    rule: Literal["minimum", "maximum", "type", "additional_type", "required", "minLength", "maxLength", "pattern", "enum"]
    bound: int | None = None
    expected: str | None = None

    def packet(self) -> dict[str, Any]:
        return {
            "path": list(self.path), "rule": self.rule,
            **({"bound": self.bound} if self.bound is not None else {}),
            **({"expected": self.expected} if self.expected is not None else {}),
        }


@dataclass(frozen=True, slots=True)
class ToolProposalSchemaIssue(ToolProposalIssue):
    """A schema rejection with a bounded diagnosis derived from an advertised tool."""

    tool: str
    violations: tuple[ToolSchemaViolation, ...]


@dataclass(frozen=True, slots=True)
class ToolProposalRejection:
    reason: Literal["malformed", "rejected"]
    issue: ToolProposalIssue | None = None

    def metadata(self) -> dict[str, Any]:
        result: dict[str, Any] = {TOOL_PROPOSAL_REJECTION: self.reason}
        if self.issue is not None:
            issue: dict[str, Any] = {"code": self.issue.code.value, "call": self.issue.call}
            if isinstance(self.issue, ToolProposalSchemaIssue):
                issue.update(tool=self.issue.tool, violations=[item.packet() for item in self.issue.violations])
            result[TOOL_PROPOSAL_ISSUE] = issue
        return result


ToolProposalValidator = Callable[[list[dict]], bool | ToolProposalIssue]


def tool_proposal_rejection(
    raw, calls, validate: ToolProposalValidator | None, *, tools: list[Tool] | None = None,
) -> ToolProposalRejection | None:
    if validate is None or raw is None or raw == []:
        return None
    if calls is None:
        return ToolProposalRejection("malformed")
    decision = validate(deepcopy(calls))
    if decision is True:
        return None
    if (type(decision) in (ToolProposalIssue, ToolProposalSchemaIssue) and isinstance(decision.code, ToolProposalIssueCode)
            and type(decision.call) is int and 1 <= decision.call <= min(128, len(calls))):
        if type(decision) is ToolProposalSchemaIssue:
            function = calls[decision.call - 1]["function"]
            if not _verified_schema_issue(decision, function, tools or []):
                decision = ToolProposalIssue(decision.code, decision.call)
        return ToolProposalRejection("rejected", decision)
    return ToolProposalRejection("rejected")


def _verified_schema_issue(issue: ToolProposalSchemaIssue, function: dict, tools: list[Tool]) -> bool:
    schemas = [tool.parameters for tool in tools if tool.name == issue.tool]
    if (issue.tool != function["name"] or len(schemas) != 1
            or type(issue.violations) is not tuple or not 1 <= len(issue.violations) <= MAX_TOOL_SCHEMA_VIOLATIONS
            or any(type(item) is not ToolSchemaViolation or type(item.path) is not tuple or len(item.path) > 8
                   for item in issue.violations)):
        return False
    packet = ToolProposalRejection("rejected", issue).metadata()[TOOL_PROPOSAL_ISSUE]
    if not valid_tool_proposal_issue(packet):
        return False
    arguments = json.loads(function["arguments"])
    return all(_violates_constraint(item, schemas[0], arguments) for item in issue.violations)


def _schema_subject(path: tuple[str | int, ...], schema: dict, value: Any) -> tuple[dict, Any] | None:
    for segment in path:
        if not isinstance(schema, dict):
            return None
        if isinstance(segment, str):
            properties = schema.get("properties")
            if not isinstance(properties, dict) or not isinstance(value, dict) or segment not in value:
                return None
            schema, value = properties.get(segment), value[segment]
        else:
            if "prefixItems" in schema or not isinstance(value, list) or segment >= len(value):
                return None
            schema, value = schema.get("items"), value[segment]
    return (schema, value) if isinstance(schema, dict) else None


def _matches_type(value: Any, expected: str) -> bool:
    return (
        type(value) in _JSON_TYPES[expected]
        or (expected == "integer" and type(value) is float and value.is_integer())
    )


def _violates_scalar_enum(options: Any, argument: Any) -> bool:
    if not supports_schema_issue_enum(options):
        return False
    # JSON Schema treats booleans separately from numbers and 1 and 1.0 as equal.
    return not any(
        argument == value and (type(argument) is type(value) or type(argument) in (int, float) and type(value) in (int, float))
        for value in options
    )


def _violates_constraint(violation: ToolSchemaViolation, schema: dict, value: Any) -> bool:
    rule, path = violation.rule, violation.path
    subject = _schema_subject(path[:-1] if rule == "required" else path, schema, value)
    if subject is None:
        return False
    declared, argument = subject
    if rule == "required":
        # Only a declared property may be named in a diagnosis.
        properties, required = declared.get("properties"), declared.get("required")
        return (isinstance(properties, dict) and isinstance(required, list) and isinstance(argument, dict)
                and path[-1] in properties and path[-1] in required and path[-1] not in argument)
    if rule == "type":
        expected = violation.expected
        return expected is not None and declared.get("type") == expected and not _matches_type(argument, expected)
    if rule == "enum":
        return _violates_scalar_enum(declared.get("enum"), argument)
    if rule == "additional_type":
        expected = violation.expected
        properties = declared.get("properties", {})
        additional = declared.get("additionalProperties")
        return (expected is not None and isinstance(properties, dict) and isinstance(additional, dict)
                and not declared.get("patternProperties") and additional.get("type") == expected
                and isinstance(argument, dict)
                and any(key not in properties and not _matches_type(item, expected)
                        for key, item in argument.items()))
    if rule == "pattern":
        pattern = declared.get("pattern")
        if not isinstance(argument, str) or not supports_schema_issue_pattern(pattern):
            return False
        try:
            return re.search(pattern, argument) is None
        except re.error:
            return False
    bound = declared.get(rule)
    if type(bound) is not int or bound != violation.bound:
        return False
    if rule in _LENGTH_RULES:
        return isinstance(argument, str) and (len(argument) < bound if rule == "minLength" else len(argument) > bound)
    return type(argument) in (int, float) and (argument < bound if rule == "minimum" else argument > bound)


def _unique_fields(pairs: list[tuple[str, Any]]) -> dict:
    fields = dict(pairs)
    if len(fields) != len(pairs):
        raise ValueError("Repeated tool argument field")
    return fields


def _canonical_calls(raw: Any) -> list[dict] | None:
    """Recognize complete native function groups with provider-issued IDs."""
    if not isinstance(raw, list) or not raw:
        return None
    seen = set()
    calls = []
    for call in raw:
        if not isinstance(call, dict) or call.get("type", "function") != "function":
            return None
        call_id, function = call.get("id"), call.get("function")
        if not isinstance(call_id, str) or not call_id.strip() or call_id in seen:
            return None
        if not isinstance(function, dict):
            return None
        name, arguments = function.get("name"), function.get("arguments")
        if not isinstance(name, str) or not name.strip():
            return None
        try:
            if isinstance(arguments, str):
                arguments = json.loads(arguments, object_pairs_hook=_unique_fields)
            if not isinstance(arguments, dict):
                return None
            encoded = json.dumps(arguments, sort_keys=True, separators=(",", ":"), allow_nan=False)
        except (TypeError, ValueError, RecursionError):
            return None
        calls.append(
            {"id": call_id, "type": "function", "function": {"name": name, "arguments": encoded}}
        )
        seen.add(call_id)
    return calls


def response_message(response: Any) -> dict:
    """Return the assistant envelope as received, including malformed tool groups."""
    if not isinstance(response, dict):
        return {}
    message = response.get("message")
    if not isinstance(message, dict) or not message:
        choices = response.get("choices")
        if isinstance(choices, list) and choices and isinstance(choices[0], dict):
            message = choices[0].get("message")
    return message if isinstance(message, dict) else {}


def response_tool_calls(response: Any) -> list[dict] | None:
    """Read the ordinary function envelope. Other response formats use caller-built feedback."""
    message = response_message(response)
    if message.get("role", "assistant") != "assistant":
        return None
    raw = message.get("tool_calls")
    normalized = _canonical_calls(raw)
    if normalized is None:
        return None
    # Keep the provider's argument bytes and any native function annotations.
    # Adapters that return a parsed argument object need the wire string.
    saved = deepcopy(raw)
    for call, canonical in zip(saved, normalized, strict=True):
        call.setdefault("type", "function")
        if not isinstance(call["function"]["arguments"], str):
            call["function"]["arguments"] = canonical["function"]["arguments"]
    return saved


def reconcile_feedback(history: list[Message], extras: list[Message]) -> list[Message]:
    """Acknowledge a persisted request exactly once, preserving its text, identity and usage."""
    if not extras:
        return extras
    first = extras[0]
    request = history[-1] if history else None
    if not request or request.role != "assistant" or not request.tool_calls:
        if first.role == "tool":
            raise ValueError("Feedback has no pending native tool request")
        return extras
    if first.role != "tool" and not (first.role == "assistant" and first.tool_calls):
        return extras
    calls = _canonical_calls(request.tool_calls)
    if calls is None:
        raise ValueError("Feedback references an invalid saved native tool request")
    replies = extras
    if first.role == "assistant":
        if calls != _canonical_calls(first.tool_calls):
            raise ValueError("Feedback differs from the saved native tool request")
        if (first.content and first.content != request.content) or first.metadata:
            raise ValueError("Feedback echo must preserve the saved assistant message")
        replies = extras[1:]
    expected = {call["id"] for call in calls}
    received = {reply.tool_call_id for reply in replies if reply.role == "tool"}
    if len(replies) != len(expected) or received != expected:
        raise ValueError("Feedback requires one result for each saved native tool call")
    return replies


def required_tool_exchange(messages: list[Message], result_ids: tuple[str, ...]) -> tuple[Message, ...]:
    """Locate one complete exchange by its result-message occurrences."""
    if not result_ids:
        return ()
    if not isinstance(result_ids, tuple) or any(not isinstance(key, str) or not key for key in result_ids):
        raise ContextError("Required feedback needs a tuple of result message IDs")
    required = set(result_ids)
    if len(required) != len(result_ids) or sum(message.id in required for message in messages) != len(required):
        raise ContextError("Required feedback messages are absent or ambiguous")
    for start, end in tool_exchange_spans(messages):
        request, *replies = messages[start:end]
        if {reply.id for reply in replies} != required:
            continue
        calls = _canonical_calls(request.tool_calls)
        if (
            request.role == "assistant" and calls and len(calls) == len(replies)
            and sum(message.id == request.id for message in messages) == 1
            and {reply.tool_call_id for reply in replies if reply.role == "tool"} == {call["id"] for call in calls}
        ):
            return tuple(messages[start:end])
        break
    raise ContextError("Required feedback does not identify a complete native exchange")
