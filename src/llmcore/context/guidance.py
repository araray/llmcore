"""Bounded, request-local guidance carried in the prepared user query."""

from ..exceptions import ContextError

MAX_REQUEST_GUIDANCE_BYTES = 65_536


def validate_request_guidance(text: str | None) -> None:
    if text is None:
        return
    if not isinstance(text, str) or not text.strip() or len(text) > MAX_REQUEST_GUIDANCE_BYTES:
        raise ContextError("Request guidance must be bounded, nonempty UTF-8 text")
    try:
        length = len(text.encode("utf-8"))
    except UnicodeError:
        raise ContextError("Request guidance must be valid UTF-8") from None
    if length > MAX_REQUEST_GUIDANCE_BYTES:
        raise ContextError("Request guidance exceeds its byte limit")
