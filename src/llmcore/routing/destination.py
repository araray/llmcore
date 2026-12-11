"""Opaque identity of a configured native chat destination."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from typing import Literal
from urllib.parse import parse_qsl, urlsplit

from llmcore.context.native_input import ANTHROPIC_MESSAGES_API, CHAT_COMPLETIONS_API, RESPONSES_API

# These query parameters carry authentication rather than a deployment selection.
# A provider URL with any other query parameter has no supported revision.
_AUTH_QUERY_KEYS = frozenset({"api-key", "api_key", "access_token", "token", "key", "signature", "sig"})
_NATIVE_ENDPOINTS = {
    CHAT_COMPLETIONS_API: ("native-chat-completions-v1", "chat/completions"),
    ANTHROPIC_MESSAGES_API: ("native-anthropic-messages-v1", "v1/messages"),
    RESPONSES_API: ("native-openai-responses-v1", "responses"),
}


@dataclass(frozen=True, slots=True)
class ChatDestination:
    provider: str
    instance: str | None
    model: str
    status: Literal["resolved", "unsupported"]
    revision: str | None


def native_chat_revision(client, *, api: str = CHAT_COMPLETIONS_API) -> str | None:
    """Fingerprint the effective SDK base path without URL credentials or auth query values."""
    url = getattr(client, "base_url", None)
    if url is None:
        return None
    return _chat_revision(str(url), base=True, api=api)


def native_chat_request_revision(url: str, *, api: str = CHAT_COMPLETIONS_API) -> str | None:
    """Check an observed native HTTP request against an admitted deployment."""
    return _chat_revision(url, base=False, api=api)


def _chat_revision(url: str, *, base: bool, api: str) -> str | None:
    protocol, suffix = _NATIVE_ENDPOINTS[api]
    try:
        parts = urlsplit(url)
        if parts.scheme not in {"http", "https"} or not parts.hostname or parts.fragment:
            return None
        if any(key.lower() not in _AUTH_QUERY_KEYS for key, _ in parse_qsl(
            parts.query, keep_blank_values=True, strict_parsing=True, max_num_fields=32,
        )):
            return None
        port = parts.port
        if port is None:
            port = 443 if parts.scheme == "https" else 80
    except ValueError:
        return None
    path = parts.path
    if base:
        path += ("" if path.endswith("/") else "/") + suffix
    identity = [protocol, parts.scheme, parts.hostname, port, path]
    return hashlib.sha256(json.dumps(identity, separators=(",", ":")).encode()).hexdigest()
