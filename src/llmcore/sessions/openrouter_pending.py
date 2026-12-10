"""Private staging for a native reply that awaits OpenRouter accounting."""

from dataclasses import asdict, dataclass
from typing import Any

from ..exceptions import SessionInputChanged
from ..models import ChatSession, Role
from ..providers.openrouter_spending import generation_fingerprint
from ..routing.reservations import SpendUnconfirmed
from ..usage import ObservedToolResult
from .input_pin import SessionInputPin
from .usage_observation import PROVIDER_USAGE_METADATA, observed_provider_usage


@dataclass(slots=True)
class OpenRouterStreamTerminal:
    """Internal stream boundary after validation and before the accounting GET."""

    generation_id: str
    staged: bool = False


def stage_payload(session, prior, pin, key, quote, terminal, finish_reason, tool_results):
    if SessionInputPin.from_session(pin.session_id, prior) != pin:
        raise SessionInputChanged()
    base = prior.model_dump(mode="json") if prior is not None else {}
    result = session.model_dump(mode="json")
    original_messages = base.pop("messages", [])
    messages = result.pop("messages")
    prefix = 0
    for old, new in zip(original_messages, messages):
        if old != new:
            break
        prefix += 1
    return {
        "version": 1,
        "pin": asdict(pin),
        "key": key,
        "generation": generation_fingerprint(terminal.generation_id),
        "quote": quote.record(),
        "destination": session.messages[-1].metadata["destination_revision"],
        "fields": {name: value for name, value in result.items() if name not in base or base[name] != value},
        "prefix": prefix,
        "suffix": messages[prefix:],
        "finish_reason": finish_reason,
        "tool_results": [asdict(row) for row in tool_results or ()],
    }


def restore_payload(pending: dict[str, Any], prior, pin, key, quote, destination, receipt):
    """Restore the staged reply and its usage before the host seals the session."""
    if (
        pending.get("version") != 1 or pending.get("pin") != asdict(pin) or pending.get("key") != key
        or pending.get("quote") != quote.record() or pending.get("destination") != destination
        or pending.get("generation") != receipt.get("openrouter_generation_sha256")
    ):
        raise SpendUnconfirmed("The pending OpenRouter reply no longer matches the settled attempt")
    if SessionInputPin.from_session(pin.session_id, prior) != pin:
        raise SessionInputChanged()
    base = prior.model_dump(mode="json") if prior is not None else {}
    messages = base.pop("messages", [])
    prefix = pending["prefix"]
    if type(prefix) is not int or not 0 <= prefix <= len(messages) or not pending["suffix"]:
        raise SessionInputChanged()
    session = ChatSession.model_validate({**base, **pending["fields"], "messages": messages[:prefix] + pending["suffix"]})
    assistant = session.messages[-1]
    if (
        session.id != pin.session_id or assistant.role != Role.ASSISTANT
        or assistant.metadata.get("destination_revision") != destination
        or assistant.metadata.get("model") != quote.model
        or assistant.metadata.get("configured_instance") != quote.configured_instance
        or assistant.metadata.get("reported_model") not in (quote.model, quote.canonical_model or quote.model)
    ):
        raise SessionInputChanged()
    usage = receipt["usage"]
    assistant.metadata.update(**usage, total_tokens=sum(usage.values()), token_usage_source="provider")
    observation = observed_provider_usage({"usage": usage, "provider": quote.serving_provider}, "openrouter")
    if observation is None:
        raise SpendUnconfirmed("The settled OpenRouter reply has invalid usage counters")
    assistant.metadata[PROVIDER_USAGE_METADATA] = observation
    return session, tuple(ObservedToolResult(**row) for row in pending["tool_results"])
