"""Keep a private reply as a delta against its exact saved input."""

from ..exceptions import SessionInputChanged
from ..models import ChatSession
from .input_pin import SessionInputPin


def snapshot_reply_input(session: ChatSession, pin: SessionInputPin, *, retain: bool) -> dict | None:
    """Detach the admitted snapshot before chat preparation modifies it."""
    if not retain:
        return None
    return session.model_dump(mode="json") if pin.digest is not None else {}


def session_delta(session: ChatSession, base: dict) -> dict:
    """Build a delta from the detached snapshot of an already verified input."""
    result = session.model_dump(mode="json")
    original_messages = base.get("messages", [])
    messages = result.pop("messages")
    prefix = 0
    for old, new in zip(original_messages, messages):
        if old != new:
            break
        prefix += 1
    return {
        "fields": {name: value for name, value in result.items() if name not in base or base[name] != value},
        "prefix": prefix,
        "suffix": messages[prefix:],
    }


def restore_session(delta: dict, prior: ChatSession | None, pin: SessionInputPin) -> ChatSession:
    if SessionInputPin.from_session(pin.session_id, prior) != pin:
        raise SessionInputChanged()
    base = prior.model_dump(mode="json") if prior is not None else {}
    messages = base.pop("messages", [])
    prefix = delta["prefix"]
    if type(prefix) is not int or not 0 <= prefix <= len(messages) or not delta["suffix"]:
        raise SessionInputChanged()
    return ChatSession.model_validate({**base, **delta["fields"], "messages": messages[:prefix] + delta["suffix"]})
