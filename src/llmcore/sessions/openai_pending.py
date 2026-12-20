"""Prepared local input for a privately retained OpenAI operation identity."""

from dataclasses import asdict

from ..exceptions import ConfigError, StreamCompletionUnconfirmed
from ..models import ContextPreparationDetails, Tool
from ..providers.openai_stored_response import StoredOpenAIResponse
from .pending_reply import restore_session, session_delta


def admit_stored_response(record, *, target, stream, save_session, completion_key, session_input_pin,
                          expected_destinations, incompatible):
    if record is None:
        return False
    if (not callable(record) or not all((target, stream, save_session, completion_key, session_input_pin,
                                         expected_destinations)) or any(value is not None for value in incompatible)):
        raise ConfigError("Stored OpenAI responses require a saved stream at a pinned direct Responses destination")
    return True


def stored_response_options(record, *, session, prior, pin, key, target, destination, context,
                            tools, retain, accept_truncated, accept_disabled):
    if record is None:
        return {}

    async def retain_checkpoint(receipt):
        if receipt.destination != destination:
            raise StreamCompletionUnconfirmed("OpenAI accepted the request at a different destination")
        checkpoint = {
            "version": 1,
            "target": target,
            "pin": asdict(pin),
            "key": key,
            "operation": asdict(receipt),
            "delta": session_delta(session, prior),
            "context": context.model_dump(mode="json", exclude={"prepared_messages", "preparation_evidence"}),
            "tools": [tool.model_dump(mode="json") for tool in tools or ()],
            "retain": retain,
            "accept_truncated": accept_truncated,
            "accept_disabled": accept_disabled,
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
    return operation, session, context, tools
