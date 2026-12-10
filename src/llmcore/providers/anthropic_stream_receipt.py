"""Verify a Messages API stream before emitting a saved completion."""

from __future__ import annotations

import json
from collections.abc import AsyncGenerator, AsyncIterator, Callable
from contextlib import aclosing
from dataclasses import dataclass, field

from ..exceptions import StreamCompletionUnconfirmed

_INPUT_BLOCKS = frozenset({"tool_use", "server_tool_use", "mcp_tool_use"})
_TEXT_FIELDS = {"text": ("text_delta", "text"), "thinking": ("thinking_delta", "thinking")}
_STOP_REASONS = {
    "end_turn": "stop",
    "stop_sequence": "stop",
    "max_tokens": "length",
    "model_context_window_exceeded": "length",
    "tool_use": "tool_calls",
}


def _unconfirmed(reason: str) -> StreamCompletionUnconfirmed:
    return StreamCompletionUnconfirmed(f"Anthropic stream {reason}")


def _nonempty_string(value: object) -> bool:
    return isinstance(value, str) and bool(value.strip())


@dataclass
class _ContentBlock:
    body: dict
    fragments: list[str] = field(default_factory=list)
    arguments: str = ""
    incomplete_input: bool = False

    @property
    def kind(self) -> str:
        return self.body["type"]

    def delta(self, change: dict) -> str:
        kind = change.get("type")
        shape = _TEXT_FIELDS.get(self.kind)
        if shape is not None and kind == shape[0] and isinstance(piece := change.get(shape[1]), str):
            if self.kind == "thinking" and self.body.get("signature"):
                raise _unconfirmed("changed thinking after its signature")
            self.fragments.append(piece)
            return piece if self.kind == "text" else ""
        if (kind == "signature_delta" and self.kind == "thinking" and not self.body.get("signature")
                and _nonempty_string(signature := change.get("signature"))):
            self.body["signature"] = signature
            return ""
        if (kind == "input_json_delta" and self.kind in _INPUT_BLOCKS
                and isinstance(piece := change.get("partial_json"), str)):
            self.fragments.append(piece)
            return ""
        if kind == "citations_delta" and self.kind == "text" and isinstance(citation := change.get("citation"), dict):
            citations = self.body.get("citations")
            if citations is None:
                self.body["citations"] = [citation]
            elif isinstance(citations, list):
                self.body["citations"] = [*citations, citation]
            else:
                raise _unconfirmed("has invalid citations")
            return ""
        raise _unconfirmed("has a delta that does not match its content block")

    def seal(self, *, accept_truncated_tools: bool) -> None:
        if self.kind in _TEXT_FIELDS:
            _, text_key = _TEXT_FIELDS[self.kind]
            self.body[text_key] += "".join(self.fragments)
        if self.kind == "thinking" and not _nonempty_string(self.body.get("signature")):
            raise _unconfirmed("closed a thinking block without a signature")
        if self.kind in _INPUT_BLOCKS:
            initial = self.body.get("input")
            partial = "".join(self.fragments)
            if not isinstance(initial, dict) or (initial and partial):
                raise _unconfirmed("has conflicting tool input")
            try:
                try:
                    decoded = json.loads(partial) if partial else initial
                except json.JSONDecodeError:
                    if not accept_truncated_tools or self.kind != "tool_use":
                        raise
                    # Keep the fragments for cutoff accounting. Only a matching
                    # message-level stop may turn them into a discard receipt.
                    self.incomplete_input = True
                    self.arguments = partial
                    self.fragments.clear()
                    return
                if not isinstance(decoded, dict):
                    raise ValueError
                encoded = json.dumps(decoded, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
                self.arguments = partial or encoded
            except (TypeError, ValueError, RecursionError) as exc:
                raise _unconfirmed("has incomplete tool input") from exc
            self.body["input"] = decoded
        self.fragments.clear()


class _MessageEvidence:
    def __init__(self, *, accept_truncated_tools: bool) -> None:
        self.accept_truncated_tools = accept_truncated_tools
        self.message = None
        self.blocks: list[_ContentBlock] = []
        self.open_blocks: set[int] = set()
        self.usage: dict = {}
        self.updated_output = False
        self.message_delta = False
        self.reason = None
        self.stopped = False

    def _read_usage(self, usage: object, *, update: bool = False) -> None:
        if isinstance(usage, dict):
            self.usage.update((key, value) for key, value in usage.items() if value is not None)
            self.updated_output |= update and usage.get("output_tokens") is not None

    def observe(self, event: dict) -> str:
        kind = event.get("type")
        if kind == "ping":
            return ""
        if self.stopped or kind == "error":
            raise _unconfirmed("failed or emitted data after message_stop")
        if kind == "message_start":
            message = event.get("message")
            if (self.message is not None or not isinstance(message, dict)
                    or not _nonempty_string(message.get("id")) or not _nonempty_string(message.get("model"))
                    or message.get("role") != "assistant" or message.get("content") != []
                    or message.get("stop_reason") is not None):
                raise _unconfirmed("has an invalid message_start")
            self.message = message
            self._read_usage(message.get("usage"))
            return ""
        if self.message is None:
            raise _unconfirmed("has data before message_start")
        if kind == "message_delta":
            delta = event.get("delta")
            if self.open_blocks or not isinstance(delta, dict):
                raise _unconfirmed("changed the message before its content blocks closed")
            reason = delta.get("stop_reason")
            if reason is not None:
                if (not isinstance(reason, str) or reason not in _STOP_REASONS
                        or (self.reason is not None and reason != self.reason)):
                    raise _unconfirmed("has an unsupported or conflicting stop reason")
                self.reason = reason
            self._read_usage(event.get("usage"), update=True)
            self.message_delta = True
            return ""
        if kind == "message_stop":
            if self.reason is None or self.open_blocks:
                raise _unconfirmed("stopped before the message was complete")
            self.stopped = True
            return ""
        if self.message_delta:
            raise _unconfirmed("changed content after the message delta")
        index = event.get("index")
        if type(index) is not int or index < 0:
            raise _unconfirmed("has an invalid content block index")
        if kind == "content_block_start":
            return self._start_block(index, event.get("content_block"))
        if index not in self.open_blocks:
            raise _unconfirmed("references a missing or already closed content block")
        if kind == "content_block_delta" and isinstance(delta := event.get("delta"), dict):
            return self.blocks[index].delta(delta)
        if kind == "content_block_stop":
            self.blocks[index].seal(accept_truncated_tools=self.accept_truncated_tools)
            self.open_blocks.remove(index)
            return ""
        raise _unconfirmed("has an unsupported content block event")

    def _start_block(self, index: int, body: object) -> str:
        if (index != len(self.blocks) or not isinstance(body, dict)
                or not _nonempty_string(kind := body.get("type"))):
            raise _unconfirmed("has an invalid content block start")
        if kind in _TEXT_FIELDS and not isinstance(body.get(_TEXT_FIELDS[kind][1]), str):
            raise _unconfirmed("has an invalid text or thinking block")
        if kind == "tool_use" and not all(_nonempty_string(body.get(key)) for key in ("id", "name")):
            raise _unconfirmed("has a tool block without its native ID and name")
        if kind == "redacted_thinking" and not _nonempty_string(body.get("data")):
            raise _unconfirmed("has an incomplete redacted thinking block")
        self.blocks.append(_ContentBlock(dict(body)))
        self.open_blocks.add(index)
        return body["text"] if kind == "text" else ""

    def terminal(self, normalize_usage: Callable[[dict], dict]) -> dict:
        if not self.stopped or self.message is None or self.reason is None:
            raise _unconfirmed("ended without message_stop")
        incomplete = [index for index, block in enumerate(self.blocks) if block.incomplete_input]
        if incomplete and (self.reason != "max_tokens" or incomplete != [len(self.blocks) - 1]):
            raise _unconfirmed("did not confirm an output limit for the final partial tool block")
        calls = []
        for block in self.blocks:
            if block.kind == "tool_use":
                calls.append({
                    "index": len(calls), "id": block.body["id"], "type": "function",
                    "function": {"name": block.body["name"], "arguments": block.arguments},
                })
        if calls and self.accept_truncated_tools and self.reason == "model_context_window_exceeded":
            raise _unconfirmed("reached the context window during tool use")
        cut_tools = calls and self.accept_truncated_tools and self.reason == "max_tokens"
        delta: dict = {}
        if calls:
            delta["tool_calls"] = calls
        if not cut_tools and (calls or any(block.kind != "text" or block.body.get("citations") for block in self.blocks)):
            delta["anthropic_content"] = [block.body for block in self.blocks]
        result = {
            "id": self.message["id"], "model": self.message["model"],
            "choices": [{"index": 0, "delta": delta, "finish_reason": _STOP_REASONS[self.reason]}],
        }
        if self.updated_output and all(
            type(count := self.usage.get(key)) is int and count >= 0 for key in ("input_tokens", "output_tokens")
        ):
            result["usage"] = normalize_usage(self.usage)
        return result


async def verified_message_chunks(
    events: AsyncGenerator[dict, None], normalize_usage: Callable[[dict], dict],
    *, accept_truncated_tools: bool = False,
) -> AsyncGenerator[dict, None]:
    evidence = _MessageEvidence(accept_truncated_tools=accept_truncated_tools)
    async with aclosing(events):
        async for event in events:
            if not isinstance(event, dict):
                raise _unconfirmed("has an invalid event")
            if text := evidence.observe(event):
                yield {"choices": [{"delta": {"content": text}}]}
    yield evidence.terminal(normalize_usage)


async def verified_sse_events(lines: AsyncIterator[str]) -> AsyncGenerator[dict, None]:
    """Require complete SSE frames and keep native JSON values intact."""
    name = None
    data: list[str] = []
    async for line in lines:
        if not line:
            if data:
                try:
                    event = json.loads("\n".join(data))
                except (ValueError, RecursionError) as exc:
                    raise _unconfirmed("has an invalid SSE payload") from exc
                if not isinstance(event, dict) or (name and event.get("type") != name):
                    raise _unconfirmed("has an inconsistent SSE event name")
                yield event
            name = None
            data.clear()
            continue
        field, _, value = line.partition(":")
        value = value.removeprefix(" ")
        if field == "event":
            name = value
        elif field == "data":
            data.append(value)
    if name or data:
        raise _unconfirmed("ended with an unfinished SSE frame")
