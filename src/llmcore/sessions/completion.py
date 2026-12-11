"""Verify a completion saved with its persistent chat session."""

import json
import re
from dataclasses import asdict, dataclass, field
from uuid import NAMESPACE_URL, uuid5

from ..context.tool_feedback import (
    TOOL_PROPOSAL_ISSUE,
    TOOL_PROPOSAL_REJECTION,
    ToolProposalIssue,
    ToolProposalIssueCode,
    ToolProposalRejection,
    ToolProposalValidator,
    response_tool_calls,
    tool_proposal_rejection,
    valid_tool_proposal_issue,
)
from ..exceptions import SessionInputChanged, StreamCompletionUnconfirmed
from ..models import ChatSession, Message, Role, Tool
from ..tokens import estimate_generated_tool_tokens
from ..usage import ChatUsage, ObservedToolResult
from .input_pin import SessionInputPin, session_digest

_METADATA_KEY = "llmcore_saved_completion"
TRUNCATED_NATIVE_TOOL_STREAM = "llmcore_truncated_native_tool_stream"


@dataclass(frozen=True, slots=True)
class SavedChatCompletion:
    """A verified session head, its completing assistant and usage."""

    output_pin: SessionInputPin
    assistant: Message
    usage: ChatUsage
    stream_finish_reason: str | None = None
    spend_attempt_id: str | None = None
    pool: str | None = None


@dataclass(slots=True)
class _StreamCall:
    call_id: str | None = None
    name: str | None = None
    arguments: list[str] = field(default_factory=list)

    def append(self, fragment: dict) -> bool:
        provided_id = fragment.get("id")
        function = fragment.get("function", {})
        if (
            fragment.get("type", "function") != "function" or not isinstance(function, dict)
            or (provided_id is not None and (
                not isinstance(provided_id, str) or not provided_id.strip()
                or (self.call_id is not None and provided_id != self.call_id)
            ))
        ):
            return False
        name, piece = function.get("name"), function.get("arguments")
        if (
            (name is not None and (
                not isinstance(name, str) or not name.strip() or (self.name is not None and name != self.name)
            ))
            or (piece is not None and not isinstance(piece, str))
        ):
            return False
        self.call_id = provided_id or self.call_id
        self.name = name or self.name
        if piece:
            self.arguments.append(piece)
        return True


class NativeStreamEvidence:
    """Verify the terminal choice and assemble native function calls by index."""

    def __init__(
        self, *, allow_tools: bool, allow_usage_trailer: bool = False,
        accept_tools_disabled_stream_rejection: bool = False, named_tool_stop: str | None = None,
    ) -> None:
        self._allow_tools = allow_tools
        self._accept_tools_disabled_rejection = accept_tools_disabled_stream_rejection
        self._allow_usage_trailer = allow_usage_trailer
        self._named_tool_stop = named_tool_stop
        self._saw_text = False
        self._terminal: tuple | None = None
        self._usage_trailer_seen = False
        self._calls: dict[int, _StreamCall] = {}
        self.finish_reason: str | None = None
        self.reported_model: str | None = None
        self.response_id: str | None = None
        self.invalid = False
        self.tool_rejection: ToolProposalRejection | None = None
        self.truncated_tools = False

    def observe(self, chunk: dict, text: str, *, reported_usage: bool = False) -> bool:
        """Return true at a recognized terminal frame."""
        self._saw_text = self._saw_text or bool(text)
        ident = chunk.get("id")
        if isinstance(ident, str) and ident:
            if self.response_id is not None and self.response_id != ident:
                self.invalid = True
            self.response_id = ident
        model = chunk.get("model")
        if isinstance(model, str) and model.strip():
            if self.reported_model is not None and self.reported_model != model:
                self.invalid = True
            self.reported_model = model
        if chunk.get("error") or (self.finish_reason is not None and text):
            self.invalid = True
        choices = chunk.get("choices")
        if choices is None or choices == []:
            return False
        if not isinstance(choices, list) or len(choices) != 1 or not isinstance(choices[0], dict):
            self.invalid = True
            return False
        choice = choices[0]
        delta = choice.get("delta") or {}
        if (
            choice.get("index", 0) != 0 or choice.get("message") or not isinstance(delta, dict)
            or delta.get("role") not in (None, "assistant")
            or delta.get("function_call") or delta.get("refusal")
        ):
            self.invalid = True
            return False
        fragments = delta.get("tool_calls")
        if fragments is not None and fragments != []:
            if self.finish_reason is not None or not self._append_calls(fragments):
                self.invalid = True
        reason = choice.get("finish_reason")
        if self.finish_reason is not None:
            if reason is None and not any(value for key, value in delta.items() if key != "role"):
                return False
            if reported_usage and self._usage_trailer(delta, text, reason, ident, model):
                self._usage_trailer_seen = True
            else:
                self.invalid = True
            return False
        if reason is None:
            return False
        if reason not in ("stop", "length", "tool_calls"):
            self.invalid = True
            return False
        self.finish_reason = reason
        if self._allow_usage_trailer:
            self._terminal = (ident, model, delta.get("replay_reasoning_content"), delta.get("replay_reasoning_details"))
        return True

    def _usage_trailer(self, delta, text, reason, ident, model):
        # Some adapters copy terminal replay metadata to a choice-less usage
        # frame. OpenRouter can also echo the finish reason.
        replay = (
            delta.get("replay_reasoning_content"), delta.get("replay_reasoning_details"),
        )
        return (
            self._terminal is not None and not self._usage_trailer_seen
            and isinstance(ident, str) and bool(ident) and isinstance(model, str) and bool(model)
            and reason in (None, self.finish_reason) and (ident, model, *replay) == self._terminal
            and not text and not any(
                value for key, value in delta.items()
                if key not in ("role", "replay_reasoning_content", "replay_reasoning_details")
            )
        )

    def _append_calls(self, fragments: object) -> bool:
        if not self._allow_tools and not (
            self._accept_tools_disabled_rejection and self.finish_reason is None
        ):
            return False
        if not isinstance(fragments, list):
            return False
        seen = set()
        for fragment in fragments:
            index = fragment.get("index") if isinstance(fragment, dict) else None
            if type(index) is not int or index < 0 or index in seen:
                return False
            seen.add(index)
            if not self._calls.setdefault(index, _StreamCall()).append(fragment):
                return False
        return True

    def _received_calls(self) -> list[dict]:
        return [
            {"id": call.call_id, "type": "function",
             "function": {"name": call.name, "arguments": "".join(call.arguments)}}
            for _, call in sorted(self._calls.items())
        ]

    def estimate_tool_tokens(self) -> int:
        """Account for the accumulated proposal, including rejected or incomplete arguments."""
        return estimate_generated_tool_tokens(self._received_calls())

    def require_terminal(
        self, validate: ToolProposalValidator | None = None, *, allow_rejection: bool = False,
        accept_truncated_tools: bool = False, proposal_tools: list[Tool] | None = None,
    ) -> tuple[str, list[dict] | None]:
        reason = self.finish_reason
        if not self.invalid and reason is not None:
            if (
                reason == "stop" and self._named_tool_stop and not self._saw_text
                and list(self._calls) == [0] and self._calls[0].name == self._named_tool_stop
            ):
                reason = "tool_calls"
            if reason in ("stop", "length") and not self._calls:
                return reason, None
            if reason == "length" and accept_truncated_tools and sorted(self._calls) == list(range(len(self._calls))):
                identifiers = [call.call_id for call in self._calls.values() if call.call_id is not None]
                if len(identifiers) == len(set(identifiers)):
                    self.truncated_tools = True
                    return reason, None
            if reason == "tool_calls" and sorted(self._calls) == list(range(len(self._calls))):
                calls = self._received_calls()
                verified = response_tool_calls({"message": {"tool_calls": calls}})
                if self._accept_tools_disabled_rejection and validate is None and not proposal_tools:
                    # A recorded stream sent without a catalog may still propose a
                    # function call. A canonical envelope seals the reply as an
                    # unadvertised-tool rejection; anything malformed stays
                    # unconfirmed below.
                    if verified:
                        self.tool_rejection = ToolProposalRejection(
                            "rejected", ToolProposalIssue(ToolProposalIssueCode.UNADVERTISED_TOOL, 1),
                        )
                        return reason, None
                self.tool_rejection = tool_proposal_rejection(calls, verified, validate, tools=proposal_tools)
                if calls and verified is None and allow_rejection:
                    self.tool_rejection = ToolProposalRejection("malformed")
                if self.tool_rejection:
                    return reason, None
                if verified:
                    return reason, verified
        raise StreamCompletionUnconfirmed("The stream ended without a verified text or tool completion")


def validate_completion_key(key: str) -> None:
    if not isinstance(key, str) or len(key) != 32 or any(char not in "0123456789abcdef" for char in key):
        raise ValueError("A saved chat completion key must contain 32 lowercase hex characters")


def pooled_spend_attempt(key: str, pool: str, instance: str, model: str) -> str:
    """Derive the charge ID for one exact member of a saved pooled request."""
    return uuid5(NAMESPACE_URL, json.dumps(["llmcore:pool", key, pool, instance, model])).hex


def _output_digest(session: ChatSession) -> str:
    payload = session.model_dump(mode="json")
    payload["messages"][-1]["metadata"][_METADATA_KEY].pop("output_digest", None)
    return session_digest(payload)


def buffered_finish_reason(response: object) -> str | None:
    """Read a text terminal from one unambiguous buffered choice."""
    choices = response.get("choices") if isinstance(response, dict) else None
    if not isinstance(choices, list) or len(choices) != 1 or not isinstance(choices[0], dict):
        return None
    reason = choices[0].get("finish_reason")
    return reason if reason in ("stop", "length") else None


def seal_completion(
    session: ChatSession, pin: SessionInputPin, key: str, adapter: str,
    *, stream_finish_reason: str | None = None, guarded: bool = False,
    buffered_reason: str | None = None,
    tool_results: tuple[ObservedToolResult, ...] | None = None,
    pool: str | None = None,
    openrouter_spend: dict[str, str] | None = None,
) -> None:
    """Bind the loaded input and final assistant to the same save operation."""
    marker = {"version": 1, "key": key, "input_digest": pin.digest, "adapter_provider": adapter}
    if stream_finish_reason is not None:
        marker["stream_finish_reason"] = stream_finish_reason
    if buffered_reason is not None:
        marker["buffered_finish_reason"] = buffered_reason
    if guarded:
        marker.update(version=2, spend_attempt_id=key)
        if tool_results is not None:
            marker.update(version=3, tool_results=[asdict(result) for result in tool_results])
    elif tool_results is not None:
        marker.update(version=5 if stream_finish_reason is None else 6,
                      tool_results=[asdict(result) for result in tool_results])
    context = session.messages[-1].metadata
    if pool is not None:
        marker.update(
            version=4, pool=pool,
            spend_attempt_id=pooled_spend_attempt(key, pool, context["configured_instance"], context["model"]),
            tool_results=[asdict(result) for result in tool_results or ()],
        )
    if openrouter_spend is not None:
        marker.update(version=7, openrouter_spend=dict(openrouter_spend),
                      tool_results=[asdict(result) for result in tool_results or ()])
    context[_METADATA_KEY] = marker
    marker["output_digest"] = _output_digest(session)


def read_completion(
    session: ChatSession | None, pin: SessionInputPin, key: str,
) -> SavedChatCompletion | None:
    from .usage_observation import PROVIDER_USAGE_METADATA

    validate_completion_key(key)
    output = SessionInputPin.from_session(pin.session_id, session)
    if output == pin:
        return None
    if session is not None and session.id == pin.session_id and session.messages:
        assistant = session.messages[-1]
        metadata = assistant.metadata
        marker = metadata.get(_METADATA_KEY)
        rejection = metadata.get(TOOL_PROPOSAL_REJECTION)
        destination = metadata.get("destination_revision")
        tool_results = _read_tool_results(marker) if isinstance(marker, dict) else None
        if (
            assistant.role == Role.ASSISTANT and assistant.session_id == session.id
            and isinstance(marker, dict) and _valid_spending_marker(marker, metadata, key)
            and marker.get("key") == key and "input_digest" in marker and marker["input_digest"] == pin.digest
            and isinstance(marker.get("adapter_provider"), str)
            and marker.get("stream_finish_reason") in (None, "stop", "length", "tool_calls")
            and ("buffered_finish_reason" not in marker or (
                marker["buffered_finish_reason"] in ("stop", "length") and "stream_finish_reason" not in marker
            ))
            and (
                rejection is None
                or (
                    rejection in ("malformed", "rejected") and not assistant.tool_calls
                    and marker.get("stream_finish_reason") in (None, "tool_calls")
                )
            )
            and (TOOL_PROPOSAL_ISSUE not in metadata or
                 (rejection == "rejected" and valid_tool_proposal_issue(metadata[TOOL_PROPOSAL_ISSUE])))
            and (marker.get("stream_finish_reason") is None
                 or (marker.get("stream_finish_reason") == "tool_calls") == bool(assistant.tool_calls or rejection))
            and (TRUNCATED_NATIVE_TOOL_STREAM not in metadata or (
                metadata[TRUNCATED_NATIVE_TOOL_STREAM] is True and marker.get("stream_finish_reason") == "length"
            ))
            and tool_results is not None
            and (destination is None or isinstance(destination, str) and re.fullmatch(r"[0-9a-f]{64}", destination))
            and marker.get("output_digest") == _output_digest(session)
        ):
            observed_usage = metadata.get(PROVIDER_USAGE_METADATA)
            usage = ChatUsage(
                assistant_message_id=assistant.id, adapter_provider=marker["adapter_provider"],
                tool_results=tool_results, destination_revision=destination,
                finish_reason=marker.get("buffered_finish_reason"),
                provider_usage=dict(observed_usage) if isinstance(observed_usage, dict) else None,
                **({"pool": marker["pool"], "spend_attempt_id": marker["spend_attempt_id"]}
                   if marker.get("version") == 4 else {}),
                **({"openrouter_spend": dict(marker["openrouter_spend"]), "spend_attempt_id": marker["spend_attempt_id"]}
                   if marker.get("version") == 7 else {}),
                **{key: metadata.get(key) for key in (
                    "provider", "model", "configured_instance", "reported_model",
                    "prompt_tokens", "completion_tokens", "total_tokens",
                )},
            )
            return SavedChatCompletion(
                output, assistant, usage, marker.get("stream_finish_reason"), marker.get("spend_attempt_id"),
                marker.get("pool"),
            )
    raise SessionInputChanged()


def _valid_spending_marker(marker: dict, metadata: dict, key: str) -> bool:
    version = marker.get("version")
    if "openrouter_spend" in marker and version != 7:
        return False
    if marker.get("version") == 1:
        return "spend_attempt_id" not in marker and "pool" not in marker
    if marker.get("version") == 5:
        return not {"spend_attempt_id", "pool", "stream_finish_reason"}.intersection(marker)
    if marker.get("version") == 6:
        return (
            not {"spend_attempt_id", "pool"}.intersection(marker)
            and marker.get("stream_finish_reason") in ("stop", "length", "tool_calls")
        )
    prompt, completion = metadata.get("prompt_tokens"), metadata.get("completion_tokens")
    total = metadata.get("total_tokens")
    model = metadata.get("model")
    instance = metadata.get("configured_instance")
    if not (
        version in (2, 3, 4, 7)
        and marker.get("stream_finish_reason") in ("stop", "length", "tool_calls")
        and metadata.get("token_usage_source") == "provider"
        and isinstance(model, str) and bool(model)
        and isinstance(instance, str) and bool(instance)
        and all(type(value) is int and value >= 0 for value in (prompt, completion, total))
        and prompt + completion == total
    ):
        return False
    if version == 7:
        return _valid_managed_marker(marker, metadata, key)
    if metadata.get("reported_model") != model:
        return False
    if marker["version"] == 4:
        pool = marker.get("pool")
        return isinstance(pool, str) and bool(pool) and marker.get("spend_attempt_id") == pooled_spend_attempt(
            key, pool, instance, model,
        )
    return "pool" not in marker and marker.get("spend_attempt_id") == key


def _valid_managed_marker(marker: dict, metadata: dict, key: str) -> bool:
    from ..providers.openrouter_spending import OPENROUTER_MANAGED_BILLING

    proof = marker.get("openrouter_spend")
    fields = {"attempt", "openrouter_generation_sha256", "reported_fee_usd", "charge_basis"}
    if (
        not isinstance(proof, dict) or proof.keys() not in (fields, fields | {"billed_model"})
        or any(not isinstance(value, str) or not value for value in proof.values())
        or marker.get("adapter_provider") != "openrouter" or "pool" in marker
        or marker.get("spend_attempt_id") != key or proof["attempt"] != key
        or proof["charge_basis"] != OPENROUTER_MANAGED_BILLING
        or not re.fullmatch(r"[0-9a-f]{64}", proof["openrouter_generation_sha256"])
        or not re.fullmatch(r"(0|[1-9][0-9]{0,23})(\.[0-9]{0,23}[1-9])?", proof["reported_fee_usd"])
        or not isinstance(metadata.get("destination_revision"), str)
    ):
        return False
    return metadata.get("reported_model") in (metadata["model"], proof.get("billed_model", metadata["model"]))


def _read_tool_results(marker: dict) -> tuple[ObservedToolResult, ...] | None:
    if marker.get("version") not in (3, 4, 5, 6, 7):
        return () if "tool_results" not in marker else None
    entries = marker.get("tool_results")
    if not isinstance(entries, list):
        return None
    results = {}
    for entry in entries:
        if (
            not isinstance(entry, dict) or set(entry) != {"message_id", "request_id", "call_id", "content_sha256"}
            or any(not isinstance(value, str) or not value for value in entry.values())
            or len(entry["content_sha256"]) != 64 or any(char not in "0123456789abcdef" for char in entry["content_sha256"])
            or entry["message_id"] in results
        ):
            return None
        results[entry["message_id"]] = ObservedToolResult(**entry)
    return tuple(results.values())
