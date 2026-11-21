"""An equality precondition for the persisted input to a chat request."""

import hashlib
import json
from dataclasses import dataclass

from ..models import ChatSession


def session_digest(payload: dict) -> str:
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(encoded.encode()).hexdigest()


@dataclass(frozen=True, slots=True)
class SessionInputPin:
    """Bind one session ID and its stored state. An absent session has no digest."""

    session_id: str
    digest: str | None

    def __post_init__(self) -> None:
        if not isinstance(self.session_id, str) or not self.session_id:
            raise ValueError("A session input pin requires a session ID")
        if self.digest is not None and (
            not isinstance(self.digest, str) or len(self.digest) != 64
            or any(character not in "0123456789abcdef" for character in self.digest)
        ):
            raise ValueError("Invalid session input digest")

    @classmethod
    def from_session(cls, session_id: str, session: ChatSession | None) -> "SessionInputPin":
        if session is None:
            return cls(session_id, None)
        return cls(session_id, session_digest(session.model_dump(mode="json")))
