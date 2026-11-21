"""Verify a completion saved with its persistent chat session."""

from dataclasses import dataclass

from ..exceptions import SessionInputChanged, StreamCompletionUnconfirmed
from ..models import ChatSession, Message, Role
from ..usage import ChatUsage
from .input_pin import SessionInputPin, session_digest

_METADATA_KEY = "llmcore_saved_completion"


@dataclass(frozen=True, slots=True)
class SavedChatCompletion:
    """A verified session head, its completing assistant and usage."""

    output_pin: SessionInputPin
    assistant: Message
    usage: ChatUsage
    stream_finish_reason: str | None = None


class TextStreamEvidence:
    """Check one terminal provider choice and retain safe stream metadata."""

    _TERMINAL = frozenset({"stop", "length"})

    def __init__(self) -> None:
        self.finish_reason: str | None = None
        self.reported_model: str | None = None
        self.response_id: str | None = None
        self.invalid = False

    def observe(self, chunk: dict, text: str) -> None:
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
            return
        if not isinstance(choices, list) or len(choices) != 1 or not isinstance(choices[0], dict):
            self.invalid = True
            return
        choice = choices[0]
        delta = choice.get("delta") or {}
        if (
            choice.get("index", 0) != 0 or choice.get("message") or not isinstance(delta, dict)
            or delta.get("tool_calls") or delta.get("function_call") or delta.get("refusal")
        ):
            self.invalid = True
            return
        reason = choice.get("finish_reason")
        if reason is None:
            return
        if self.finish_reason is not None or not isinstance(reason, str) or reason not in self._TERMINAL:
            self.invalid = True
        else:
            self.finish_reason = reason

    def require_terminal(self) -> str:
        if self.invalid or self.finish_reason is None:
            raise StreamCompletionUnconfirmed("The stream ended without a verified text completion")
        return self.finish_reason


def validate_completion_key(key: str) -> None:
    if not isinstance(key, str) or len(key) != 32 or any(char not in "0123456789abcdef" for char in key):
        raise ValueError("A saved chat completion key must contain 32 lowercase hex characters")


def _output_digest(session: ChatSession) -> str:
    payload = session.model_dump(mode="json")
    payload["messages"][-1]["metadata"][_METADATA_KEY].pop("output_digest", None)
    return session_digest(payload)


def seal_completion(
    session: ChatSession, pin: SessionInputPin, key: str, adapter: str,
    *, stream_finish_reason: str | None = None,
) -> None:
    """Bind the loaded input and final assistant to the same save operation."""
    marker = {"version": 1, "key": key, "input_digest": pin.digest, "adapter_provider": adapter}
    if stream_finish_reason is not None:
        marker["stream_finish_reason"] = stream_finish_reason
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
            and marker.get("stream_finish_reason") in (None, "stop", "length")
            and marker.get("output_digest") == _output_digest(session)
        ):
            usage = ChatUsage(
                assistant_message_id=assistant.id, adapter_provider=marker["adapter_provider"],
                **{key: metadata.get(key) for key in (
                    "provider", "model", "configured_instance", "reported_model",
                    "prompt_tokens", "completion_tokens", "total_tokens",
                )},
            )
            return SavedChatCompletion(output, assistant, usage, marker.get("stream_finish_reason"))
    raise SessionInputChanged()
