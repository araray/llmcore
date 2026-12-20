"""Prepared local input for a privately retained OpenAI operation identity."""

from dataclasses import asdict, replace

from ..exceptions import ConfigError, StreamCompletionUnconfirmed
from ..models import ContextPreparationDetails, Tool
from ..providers.openai_stored_response import StoredOpenAIResponse
from ..routing.models import Target
from ..usage import ObservedToolResult
from .pending_reply import restore_session, session_delta


def admit_stored_response(record, *, target, stream, save_session, completion_key, session_input_pin,
                          expected_destinations, incompatible):
    if record is None:
        return False
    if (not callable(record) or not all((target, stream, save_session, completion_key, session_input_pin,
                                         expected_destinations)) or any(value is not None for value in incompatible)):
        raise ConfigError("Stored OpenAI responses require a saved stream at a pinned direct Responses destination")
    return True


def admit_stored_openai_text(record, *, target, stream, save_session, session_id, expected_destinations,
                            incompatible, has_tools):
    if record is None:
        return
    if (not callable(record) or not stream or save_session or session_id is not None or has_tools
            or not target or not expected_destinations or any(value is not None for value in incompatible)):
        raise ConfigError("Stored OpenAI text requires a fresh ephemeral stream at a pinned direct Responses destination")


def openai_text_checkpoint_options(record, *, target, destination, scheduled):
    if record is None:
        return {}

    async def checkpoint(operation):
        if operation.destination != destination:
            raise StreamCompletionUnconfirmed("OpenAI accepted the request at a different destination")
        await record({"version": 1, "target": Target.parse(target).spec(), "operation": asdict(operation),
                      "scheduled": scheduled})

    return {"_record_stored_response": checkpoint}


def stored_response_options(record, *, session, prior, pin, key, target, destination, context,
                            tools, retain, accept_truncated, accept_disabled, scheduled, tool_result_capture):
    if record is None:
        return {}

    async def retain_checkpoint(receipt):
        if receipt.destination != destination:
            raise StreamCompletionUnconfirmed("OpenAI accepted the request at a different destination")
        if tool_result_capture is not None and tool_result_capture.results is None:
            raise StreamCompletionUnconfirmed("The stored OpenAI response has no native request evidence")
        checkpoint = {
            "version": 1,
            "target": replace(Target.parse(target), params={}).spec(),
            "pin": asdict(pin),
            "key": key,
            "operation": asdict(receipt),
            "delta": session_delta(session, prior),
            "context": context.model_dump(mode="json", exclude={"prepared_messages", "preparation_evidence"}),
            "tools": [tool.model_dump(mode="json") for tool in tools or ()],
            "retain": retain,
            "accept_truncated": accept_truncated,
            "accept_disabled": accept_disabled,
            **({"scheduled": True} if scheduled else {}),
            **({"tool_results": [asdict(item) for item in tool_result_capture.results]}
               if tool_result_capture is not None else {}),
        }
        await record(checkpoint)

    return {"_record_stored_response": retain_checkpoint}


def restore_stored_response(checkpoint, *, prior, pin, key, target, destination, model):
    if (checkpoint["version"] != 1 or checkpoint["pin"] != asdict(pin) or checkpoint["key"] != key
            or checkpoint["target"] != target):
        raise StreamCompletionUnconfirmed("The stored OpenAI response differs from its recorded route or session input")
    operation = StoredOpenAIResponse(**checkpoint["operation"])
    if (operation.destination, operation.requested_model) != (destination, model):
        raise StreamCompletionUnconfirmed("The stored OpenAI response differs from its recorded destination")
    session = restore_session(checkpoint["delta"], prior, pin)
    if session.id != pin.session_id:
        raise StreamCompletionUnconfirmed("The stored OpenAI response belongs to a different session")
    context = ContextPreparationDetails.model_validate(checkpoint["context"])
    tools = [Tool.model_validate(tool) for tool in checkpoint["tools"]]
    tool_results = checkpoint.get("tool_results")
    observed = tuple(ObservedToolResult(**item) for item in tool_results) if tool_results is not None else None
    return operation, session, context, tools, observed
