"""Verify a buffered completion saved with its persistent chat session."""

from dataclasses import dataclass

from ..exceptions import SessionInputChanged
from ..models import ChatSession, Message, Role
from ..usage import ChatUsage
from .input_pin import SessionInputPin, session_digest

_METADATA_KEY = "llmcore_saved_completion"


@dataclass(frozen=True, slots=True)
class SavedChatCompletion:
    """A verified session head, its completing assistant and buffered usage."""

    output_pin: SessionInputPin
    assistant: Message
    usage: ChatUsage


def validate_completion_key(key: str) -> None:
    if not isinstance(key, str) or len(key) != 32 or any(char not in "0123456789abcdef" for char in key):
        raise ValueError("A saved chat completion key must contain 32 lowercase hex characters")


def _output_digest(session: ChatSession) -> str:
    payload = session.model_dump(mode="json")
    payload["messages"][-1]["metadata"][_METADATA_KEY].pop("output_digest", None)
    return session_digest(payload)


def seal_completion(session: ChatSession, pin: SessionInputPin, key: str, adapter: str) -> None:
    """Bind the loaded input and final assistant to the same save operation."""
    marker = {"version": 1, "key": key, "input_digest": pin.digest, "adapter_provider": adapter}
    context = session.messages[-1].metadata
    context[_METADATA_KEY] = marker
    marker["output_digest"] = _output_digest(session)


def read_completion(
    session: ChatSession | None, pin: SessionInputPin, key: str,
) -> SavedChatCompletion | None:
    validate_completion_key(key)
    output = SessionInputPin.from_session(pin.session_id, session)
    if output == pin:
        return None
    if session is not None and session.id == pin.session_id and session.messages:
        assistant = session.messages[-1]
        metadata = assistant.metadata
        marker = metadata.get(_METADATA_KEY)
        if (
            assistant.role == Role.ASSISTANT and assistant.session_id == session.id
            and isinstance(marker, dict) and marker.get("version") == 1
            and marker.get("key") == key and "input_digest" in marker and marker["input_digest"] == pin.digest
            and isinstance(marker.get("adapter_provider"), str)
            and marker.get("output_digest") == _output_digest(session)
        ):
            usage = ChatUsage(
                assistant_message_id=assistant.id, adapter_provider=marker["adapter_provider"],
                **{key: metadata.get(key) for key in (
                    "provider", "model", "configured_instance", "reported_model",
                    "prompt_tokens", "completion_tokens", "total_tokens",
                )},
            )
            return SavedChatCompletion(output, assistant, usage)
    raise SessionInputChanged()
