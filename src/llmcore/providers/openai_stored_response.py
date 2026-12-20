"""Private checkpoint for the first event of an opt-in OpenAI background stream."""

import hashlib
import json
import re
from collections.abc import Awaitable, Callable, Mapping
from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class StoredOpenAIResponse:
    """Provider identity and the cursor immediately before any output.

    Store this receipt privately. The public attempt trace can record that
    the checkpoint exists without exposing its contents.
    """

    destination: str
    credential_scope: str
    requested_model: str
    reported_model: str
    response_id: str
    sequence: int

    def __post_init__(self) -> None:
        if (not isinstance(self.response_id, str) or not re.fullmatch(r"resp_[A-Za-z0-9_-]+", self.response_id)
                or len(self.response_id) > 256 or type(self.sequence) is not int or self.sequence < 0):
            raise ValueError("The stored OpenAI response identity or cursor is invalid")
        if not all(isinstance(model, str) and model.strip() for model in (self.requested_model, self.reported_model)):
            raise ValueError("The stored OpenAI response has no model identity")


StoredResponseRecorder = Callable[[StoredOpenAIResponse], Awaitable[None]]


def credential_scope(headers: Mapping) -> str | None:
    """Bind a receipt to the official SDK client's effective bearer and account headers."""
    lower = {name.lower(): value for name, value in headers.items()}
    auth = lower.get("authorization")
    if not isinstance(auth, str) or not auth.startswith("Bearer ") or not auth[7:]:
        return None
    account = [lower.get(name) for name in ("openai-organization", "openai-project")]
    if any(value is not None and not isinstance(value, str) for value in account):
        return None
    material = json.dumps(["openai-stored-response-v1", auth, *account], separators=(",", ":"))
    return hashlib.sha256(material.encode()).hexdigest()


def confirms_queued_response(event: Mapping, normalizer) -> bool:
    """Allow a repeated queue notification only for the same empty operation."""
    response = event.get("response")
    return (
        event.get("type") == "response.queued" and isinstance(response, Mapping)
        and response.get("status") == "queued" and response.get("output") == [] and response.get("usage") is None
        and (response.get("id"), response.get("model")) == (normalizer.response_id, normalizer.model)
    )
