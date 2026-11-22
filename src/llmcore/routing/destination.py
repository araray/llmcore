"""Opaque identity of a configured native Chat Completions destination."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from typing import Literal
from urllib.parse import parse_qsl, urlsplit

# These query parameters carry authentication rather than a deployment selection.
# A provider URL with any other query parameter has no supported revision.
_AUTH_QUERY_KEYS = frozenset({"api-key", "api_key", "access_token", "token", "key", "signature", "sig"})


@dataclass(frozen=True, slots=True)
class ChatDestination:
    provider: str
    instance: str | None
    model: str
    status: Literal["resolved", "unsupported"]
    revision: str | None


def native_chat_revision(client) -> str | None:
    """Fingerprint the effective SDK base path without URL credentials or auth query values."""
    url = getattr(client, "base_url", None)
    if url is None:
        return None
    try:
        parts = urlsplit(str(url))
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
    if not path.endswith("/"):
        path += "/"
    identity = ["native-chat-completions-v1", parts.scheme, parts.hostname, port, path + "chat/completions"]
    return hashlib.sha256(json.dumps(identity, separators=(",", ":")).encode()).hexdigest()
