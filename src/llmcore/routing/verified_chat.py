"""Retain a verified native chat reply before settling its provider charge."""

import json
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from hashlib import sha256

from llmcore.context.tool_feedback import response_tool_calls
from llmcore.usage import reported_cache_read_tokens, reported_reasoning_tokens


def _encode(value: dict) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


@dataclass(frozen=True, slots=True)
class VerifiedChatReply:
    """Private evidence for one exact provider request and terminal reply."""

    request_sha256: str
    destination_revision: str
    response_json: str = field(repr=False)

    def response(self) -> dict:
        return json.loads(self.response_json)


@dataclass(frozen=True, slots=True)
class VerifiedChatCapture:
    """A host-owned durable sink. A successful return acknowledges persistence."""

    max_bytes: int
    save: Callable[[str, VerifiedChatReply], Awaitable[None]]

    def __post_init__(self):
        if type(self.max_bytes) is not int or self.max_bytes <= 0 or not callable(self.save):
            raise ValueError("Verified chat capture needs a positive byte limit and an async sink")

    @staticmethod
    def prepare(body: dict) -> str:
        for tool in body.get("tools", ()):
            definition = tool.get("function")
            if not isinstance(definition, dict) or not isinstance(definition.get("name"), str) or not definition["name"]:
                raise ValueError("A retained local tool needs a named function schema")
        return sha256(_encode(body).encode()).hexdigest()

    def verify(self, body, digest, destination, raw, usage) -> VerifiedChatReply | None:
        ident = raw.get("id")
        choices = raw.get("choices")
        if (raw.get("error") or not isinstance(ident, str) or not ident.strip()
                or not isinstance(choices, list) or len(choices) != 1):
            return None
        message, reason = self._choice(body, choices[0])
        if message is None:
            return None
        original_usage = raw["usage"]
        counts = {**usage, "total_tokens": sum(usage.values())}
        if (cached := reported_cache_read_tokens(original_usage)) is not None and cached <= counts["prompt_tokens"]:
            counts["prompt_tokens_details"] = {"cached_tokens": cached}
        if (reasoning := reported_reasoning_tokens(original_usage, counts["completion_tokens"])) is not None:
            counts["completion_tokens_details"] = {"reasoning_tokens": reasoning}
        response = {"id": ident, "model": body["model"], "usage": counts,
                    "choices": [{"index": 0, "finish_reason": reason, "message": message}]}
        encoded = _encode(response)
        if len(encoded) > self.max_bytes:
            return None
        return VerifiedChatReply(digest, destination, encoded)

    @staticmethod
    def _choice(body, choice):
        if not isinstance(choice, dict) or type(choice.get("index", 0)) is not int or choice.get("index", 0) != 0:
            return None, None
        message, reason = choice.get("message"), choice.get("finish_reason")
        if (not isinstance(message, dict) or message.get("role") != "assistant"
                or message.get("function_call") or message.get("refusal")):
            return None, None
        content = message.get("content")
        if content is not None and not isinstance(content, str):
            return None, None
        saved = {"role": "assistant", "content": content}
        if reason == "tool_calls":
            if not (calls := response_tool_calls({"message": message})):
                return None, None
            advertised = {tool["function"]["name"] for tool in body.get("tools", ())}
            if any(call["function"]["name"] not in advertised for call in calls):
                return None, None
            saved["tool_calls"] = [{"id": call["id"], "type": "function", "function": {
                "name": call["function"]["name"], "arguments": call["function"]["arguments"],
            }} for call in calls]
        elif reason not in ("stop", "length") or message.get("tool_calls") or content is None:
            return None, None
        return saved, reason
