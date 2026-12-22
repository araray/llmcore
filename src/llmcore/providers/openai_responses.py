# src/llmcore/providers/openai_responses.py
"""OpenAI Responses API wire format, as pure functions.

``POST /responses`` is OpenAI's newer API and the native one for its reasoning
models. llmcore's providers parse the Chat Completions shape everywhere: every
``extract_*`` method, the session layer and the streaming wrappers. So this
module converts in both directions, and nothing downstream has to learn a
second shape:

- :func:`build_responses_request` turns llmcore messages, tools and parameters
  into a Responses request body.
- :func:`normalize_response` turns a Responses response into a Chat
  Completions dict.
- :class:`ResponsesStreamNormalizer` turns Responses stream events into Chat
  Completions chunks.

The module holds no client and no transport, so any provider that speaks
Responses can use it. Command Code's gateway is the first.

Conventions it adds on top of the Chat Completions shape:

- ``message["reasoning"]``: the reasoning summary text, when the model gave one.
- ``message["reasoning_items"]``: the raw ``reasoning`` output items, including
  ``encrypted_content``. Put them in the next assistant message's
  ``metadata["reasoning_items"]`` and they are sent back ahead of that turn,
  which keeps a reasoning model's chain intact across a tool loop without
  server-side state (``store: false``).
"""

from __future__ import annotations

import json
from collections.abc import AsyncGenerator, Callable, Iterable, Mapping
from contextlib import contextmanager
from dataclasses import dataclass, replace
from typing import Any

from ..context.native_input import RESPONSES_API
from ..context.recovery import ContextRecoveryDispatch, send_pinned_responses
from ..exceptions import ProviderError, StreamCompletionUnconfirmed
from ..models import Message, Tool
from ..routing.destination import native_chat_revision
from ..routing.http_observation import has_scheduled_chat_request
from ..routing.reservations import GuardedAttempt, SpendError, SpendUnconfirmed

#: Chat-style keyword -> Responses field, for parameters that only differ by name.
_RENAMED: dict[str, str] = {
    "max_tokens": "max_output_tokens",
    "max_completion_tokens": "max_output_tokens",
}

#: Parameters passed through unchanged.
PASSTHROUGH_PARAMS: tuple[str, ...] = (
    "max_output_tokens",
    "temperature",
    "top_p",
    "parallel_tool_calls",
    "store",
    "include",
    "metadata",
    "user",
    "service_tier",
    "truncation",
    "prompt_cache_key",
    "prompt_cache_retention",
    "previous_response_id",
    "max_tool_calls",
    "top_logprobs",
    "safety_identifier",
    "access_programs",
    "background",
    "background_options",
    "context_management",
    "conversation",
    "image",
    "moderation",
    "prompt",
    "prompt_cache_options",
    "storage_routing",
    "stream_options",
)


class ResponsesFailed(Exception):
    """A response failed or did not establish a consistent terminal result.

    Carries the payload's ``error`` object, so the provider can map it onto its
    own exception type.
    """

    def __init__(self, error: Mapping[str, Any] | None, partial: str | None = None) -> None:
        self.error = dict(error or {})
        self.partial = partial
        super().__init__(self.error.get("message") or "response failed")


# ---------------------------------------------------------------------------
# Requests
# ---------------------------------------------------------------------------


def _image_part(img: Any) -> dict[str, Any] | None:
    """One ``inline_images`` entry (URL string, or dict) as an ``input_image`` part."""
    if isinstance(img, str):
        return {"type": "input_image", "image_url": img}
    if not isinstance(img, Mapping):
        return None
    if img.get("url"):
        part: dict[str, Any] = {"type": "input_image", "image_url": str(img["url"])}
    elif img.get("data"):
        media = img.get("media_type") or img.get("mime_type") or "image/png"
        part = {"type": "input_image", "image_url": f"data:{media};base64,{img['data']}"}
    elif img.get("file_id"):
        part = {"type": "input_image", "file_id": str(img["file_id"])}
    else:
        return None
    if img.get("detail"):
        part["detail"] = img["detail"]
    return part


def _user_content(msg: Message) -> Any:
    metadata = msg.metadata or {}
    if "content_parts" in metadata:
        return list(metadata["content_parts"])
    images = [p for p in (_image_part(i) for i in metadata.get("inline_images", [])) if p]
    if not images:
        return msg.content
    parts: list[dict[str, Any]] = []
    if msg.content:
        parts.append({"type": "input_text", "text": msg.content})
    return parts + images


def _call_arguments(raw: Any) -> str:
    if isinstance(raw, str):
        return raw
    return json.dumps(raw if raw is not None else {})


def _assistant_items(msg: Message) -> list[dict[str, Any]]:
    """An assistant turn as Responses input items: reasoning, text, calls."""
    metadata = msg.metadata or {}
    items: list[dict[str, Any]] = [
        dict(item) for item in metadata.get("reasoning_items") or [] if isinstance(item, Mapping)
    ]
    if msg.content:
        items.append({"role": "assistant", "content": msg.content})
    for call in getattr(msg, "tool_calls", None) or metadata.get("tool_calls") or []:
        if not isinstance(call, Mapping):
            continue
        func = call.get("function") if isinstance(call.get("function"), Mapping) else call
        items.append(
            {
                "type": "function_call",
                "call_id": str(call.get("id") or call.get("call_id") or ""),
                "name": str(func.get("name") or ""),
                "arguments": _call_arguments(func.get("arguments")),
            }
        )
    return items


def messages_to_input(
    messages: Iterable[Message], *, input_indices: list[int] | None = None,
) -> tuple[str | None, list[dict[str, Any]]]:
    """Split llmcore messages into Responses ``instructions`` and ``input`` items.

    System messages become ``instructions`` (joined in order). Tool results
    become ``function_call_output`` items keyed by their ``tool_call_id``.
    When requested, record the originating message index beside each item.
    """
    instructions: list[str] = []
    items: list[dict[str, Any]] = []
    for index, msg in enumerate(messages):
        first_item = len(items)
        role = msg.role.value if hasattr(msg.role, "value") else str(msg.role)
        if role == "system":
            if msg.content:
                instructions.append(msg.content)
        elif role == "user":
            items.append({"role": "user", "content": _user_content(msg)})
        elif role == "assistant":
            items.extend(_assistant_items(msg))
        elif role == "tool":
            items.append(
                {
                    "type": "function_call_output",
                    "call_id": str(msg.tool_call_id or ""),
                    "output": msg.content or "",
                }
            )
        if input_indices is not None:
            input_indices.extend([index] * (len(items) - first_item))
    return ("\n\n".join(instructions) or None), items


def retains_user_media(original: Message, item: Mapping[str, Any]) -> bool:
    """Verify an admitted attachment against the exact Responses item."""
    role = original.role.value if hasattr(original.role, "value") else str(original.role)
    if role != "user" or item.get("role") != role:
        return False
    metadata = original.metadata or {}
    if any(key.startswith("inline_") and key != "inline_images" and value for key, value in metadata.items()):
        return False
    content = item.get("content")
    if not isinstance(content, list):
        return False
    if "content_parts" in metadata:
        return content == metadata["content_parts"] and all(
            isinstance(part, dict) and part.get("type") in {"input_text", "input_image", "input_file"}
            for part in content
        )
    images = metadata.get("inline_images")
    if not isinstance(images, (list, tuple)) or not images:
        return False
    expected = [_image_part(image) for image in images]
    if any(part is None for part in expected):
        return False
    caption = [{"type": "input_text", "text": original.content}] if original.content else []
    return content == [*caption, *expected]


def tools_to_responses(tools: Iterable[Tool], *, preserve_schema: bool = False) -> list[dict[str, Any]]:
    """Flatten function tools and optionally disable server-side schema normalization."""
    out: list[dict[str, Any]] = []
    for tool in tools:
        spec = tool.model_dump() if hasattr(tool, "model_dump") else dict(tool)
        out.append(
            {
                "type": "function",
                "name": spec.get("name"),
                "description": spec.get("description") or "",
                "parameters": spec.get("parameters") or {"type": "object", "properties": {}},
                **({"strict": False} if preserve_schema else {}),
            }
        )
    return out


def tool_choice_to_responses(choice: Any) -> Any:
    """Chat-style ``tool_choice`` (string, tool name, or dict) for Responses."""
    if choice is None:
        return None
    if isinstance(choice, Mapping):
        func = choice.get("function")
        if isinstance(func, Mapping) and func.get("name"):
            return {"type": "function", "name": func["name"]}
        return dict(choice)
    value = str(choice)
    if value in ("auto", "none", "required"):
        return value
    if value == "any":
        return "required"
    return {"type": "function", "name": value}


def response_format_to_text(fmt: Mapping[str, Any]) -> dict[str, Any] | None:
    """Chat ``response_format`` as the Responses ``text.format`` object."""
    kind = fmt.get("type")
    if kind == "json_schema":
        schema = fmt.get("json_schema") or {}
        out: dict[str, Any] = {
            "type": "json_schema",
            "name": schema.get("name") or "response",
            "schema": schema.get("schema") or {},
        }
        if "strict" in schema:
            out["strict"] = schema["strict"]
        if schema.get("description"):
            out["description"] = schema["description"]
        return {"format": out}
    if kind in ("json_object", "text"):
        return {"format": {"type": kind}}
    return None


def build_responses_request(
    model: str,
    messages: Iterable[Message],
    *,
    stream: bool = False,
    tools: Iterable[Tool] | None = None,
    tool_choice: Any = None,
    extra_tools: Iterable[Mapping[str, Any]] | None = None,
    preserve_tool_schemas: bool = False,
    input_indices: list[int] | None = None,
    **params: Any,
) -> dict[str, Any]:
    """A complete ``POST /responses`` body.

    ``params`` accepts Chat Completions spellings where they differ
    (``max_tokens``, ``response_format``, ``reasoning_effort``), llmcore's
    canonical ``effort``, and the Responses fields themselves (``reasoning``,
    ``text``, ``include``, …), which win when both are given.

    Defaults: ``store`` is false, so nothing is kept server-side, and encrypted
    reasoning is requested whenever reasoning is in play, so the chain can be
    sent back on the next turn.
    """
    instructions, items = messages_to_input(messages, input_indices=input_indices)
    body: dict[str, Any] = {"model": model, "input": items, "stream": stream}
    if instructions:
        body["instructions"] = params.pop("instructions", None) or instructions
    elif params.get("instructions"):
        body["instructions"] = params.pop("instructions")

    all_tools = tools_to_responses(tools or [], preserve_schema=preserve_tool_schemas) + [dict(t) for t in extra_tools or []]
    if all_tools:
        body["tools"] = all_tools
    choice = tool_choice_to_responses(tool_choice)
    if choice is not None:
        body["tool_choice"] = choice

    for old, new in _RENAMED.items():
        if old in params:
            value = params.pop(old)
            body.setdefault(new, value)

    reasoning = dict(params.pop("reasoning", None) or {})
    effort = params.pop("effort", None)
    reasoning_effort = params.pop("reasoning_effort", None)
    effort = effort or reasoning_effort
    if effort and "effort" not in reasoning:
        reasoning["effort"] = str(effort).strip().lower()
    summary = params.pop("reasoning_summary", None)
    if summary and "summary" not in reasoning:
        reasoning["summary"] = summary
    if reasoning:
        body["reasoning"] = reasoning

    text = dict(params.pop("text", None) or {})
    fmt = params.pop("response_format", None)
    if isinstance(fmt, Mapping) and "format" not in text:
        converted = response_format_to_text(fmt)
        if converted:
            text.update(converted)
    verbosity = params.pop("verbosity", None)
    if verbosity and "verbosity" not in text:
        text["verbosity"] = verbosity
    if text:
        body["text"] = text

    for key in PASSTHROUGH_PARAMS:
        if key in params:
            body[key] = params.pop(key)
    # extra_body is the SDK's "merge into the JSON body" channel. A raw HTTP
    # body has no such field, so flatten it; posted as-is it was ignored, and
    # servers that tolerate unknown fields (vLLM) answered 200 without the
    # vendor parameters inside it (structured_outputs, chat_template_kwargs).
    extra_body = params.pop("extra_body", None)
    body.update(params)  # anything else is the caller's business
    if isinstance(extra_body, Mapping):
        body.update(extra_body)

    body.setdefault("store", False)
    if body.get("store") is False and "reasoning" in body:
        include = list(body.get("include") or [])
        if "reasoning.encrypted_content" not in include:
            include.append("reasoning.encrypted_content")
        body["include"] = include
    return body


# ---------------------------------------------------------------------------
# Responses -> Chat Completions shape
# ---------------------------------------------------------------------------


def _cache_write_details(details: Mapping[str, Any], remaining_input: int) -> dict[str, Any]:
    written = details.get("cache_write_tokens")
    breakdown = details.get("cache_write_tokens_details")
    short = breakdown.get("ttl_30m_tokens") if isinstance(breakdown, Mapping) else None
    extended = breakdown.get("ttl_12h_tokens") if isinstance(breakdown, Mapping) else None
    complete = all(type(value) is int and value >= 0 for value in (short, extended))
    if written is None and complete:
        written = short + extended
    if type(written) is not int or written < 0:
        return {}
    result: dict[str, Any] = {"cache_write_tokens": written}
    if written <= remaining_input and (breakdown is None or (complete and short + extended == written)):
        result["cache_write_in_prompt"] = True
        if complete:
            result["cache_write_12h_tokens"] = extended
    return result


def normalize_usage(usage: Mapping[str, Any] | None) -> dict[str, Any]:
    """Responses usage, with the Chat Completions keys llmcore reads added."""
    if not usage:
        return {}
    out = dict(usage)
    inp, outp = usage.get("input_tokens"), usage.get("output_tokens")
    valid_input = type(inp) is int and inp >= 0
    valid_output = type(outp) is int and outp >= 0
    if valid_input:
        out["prompt_tokens"] = inp
    if valid_output:
        out["completion_tokens"] = outp
    if valid_input and valid_output and "total_tokens" not in out:
        out["total_tokens"] = inp + outp
    in_details = usage.get("input_tokens_details") or {}
    out_details = usage.get("output_tokens_details") or {}
    if isinstance(in_details, Mapping):
        cached = in_details.get("cached_tokens")
        valid_cached = type(cached) is int and cached >= 0
        details = _cache_write_details(in_details, inp - (cached if valid_cached else 0) if valid_input else -1)
        if valid_cached:
            details["cached_tokens"] = cached
        if details:
            out["prompt_tokens_details"] = details
    reasoning = out_details.get("reasoning_tokens") if isinstance(out_details, Mapping) else None
    if type(reasoning) is int and reasoning >= 0:
        out["completion_tokens_details"] = {"reasoning_tokens": reasoning}
    return out


def _reasoning_text(item: Mapping[str, Any]) -> str:
    parts = [p.get("text", "") for p in item.get("summary") or [] if isinstance(p, Mapping)]
    if not any(parts):
        # Open models on /responses return raw reasoning as `content`.
        parts = [p.get("text", "") for p in item.get("content") or [] if isinstance(p, Mapping)]
    return "".join(parts)


def _finish_reason(response: Mapping[str, Any], has_calls: bool) -> str:
    status = response.get("status")
    if status == "incomplete":
        reason = (response.get("incomplete_details") or {}).get("reason")
        return "content_filter" if reason == "content_filter" else "length"
    return "tool_calls" if has_calls else "stop"


def _normalize_function_calls(
    items: list[Mapping[str, Any]], status: str | None, partial: str | None,
) -> list[dict[str, Any]]:
    calls = []
    for item in items:
        arguments = item.get("arguments")
        if status != "incomplete" and (
            item.get("status") not in (None, "completed") or not isinstance(arguments, str) or not arguments.strip()
        ):
            raise ResponsesFailed({"message": "Responses tool group contained an unfinished function"}, partial=partial)
        calls.append({
            "id": item.get("call_id") or item.get("id"),
            "type": "function",
            "function": {"name": item.get("name"), "arguments": arguments if isinstance(arguments, str) else ""},
        })
    return calls


def normalize_response(response: Mapping[str, Any]) -> dict[str, Any]:
    """A Responses response as a Chat Completions dict.

    Raises:
        ResponsesFailed: If the response failed or its functions did not finish.
    """
    texts: list[str] = []
    refusals: list[str] = []
    annotations: list[Any] = []
    reasoning_texts: list[str] = []
    reasoning_items: list[dict[str, Any]] = []
    function_items: list[Mapping[str, Any]] = []
    other_items: list[dict[str, Any]] = []
    unfinished_message = False

    for item in response.get("output") or []:
        if not isinstance(item, Mapping):
            continue
        kind = item.get("type")
        if kind == "message":
            unfinished_message |= item.get("status") not in (None, "completed")
            for part in item.get("content") or []:
                if part.get("type") == "output_text":
                    texts.append(part.get("text") or "")
                    annotations.extend(part.get("annotations") or [])
                elif part.get("type") == "refusal":
                    refusals.append(part.get("refusal") or "")
        elif kind == "reasoning":
            reasoning_items.append(dict(item))
            text = _reasoning_text(item)
            if text:
                reasoning_texts.append(text)
        elif kind == "function_call":
            function_items.append(item)
        else:
            other_items.append(dict(item))

    status = response.get("status")
    text = "".join(texts) or None
    if status == "failed":
        raise ResponsesFailed(response.get("error"), partial=text)
    if status not in (None, "completed", "incomplete"):
        raise ResponsesFailed({"message": "Responses reply came from an unfinished response"}, partial=text)
    if status != "incomplete" and unfinished_message:
        raise ResponsesFailed({"message": "Responses reply contained an unfinished message"}, partial=text)
    tool_calls = _normalize_function_calls(function_items, status, text)

    message: dict[str, Any] = {"role": "assistant", "content": text}
    if not tool_calls and message["content"] is None:
        message["content"] = ""
    if tool_calls:
        message["tool_calls"] = tool_calls
    if refusals:
        message["refusal"] = "".join(refusals)
    if reasoning_texts:
        message["reasoning"] = "\n\n".join(reasoning_texts)
    if reasoning_items:
        message["reasoning_items"] = reasoning_items
    if annotations:
        message["annotations"] = annotations
    if other_items:
        message["output_items"] = other_items

    return {
        "id": response.get("id"),
        "object": "chat.completion",
        "created": response.get("created_at"),
        "model": response.get("model"),
        "choices": [
            {"index": 0, "message": message, "finish_reason": _finish_reason(response, bool(tool_calls))}
        ],
        "usage": normalize_usage(response.get("usage")),
        "response_id": response.get("id"),
        "status": status,
        "native_response": dict(response),
    }


@dataclass
class _StreamedFunction:
    item_id: str
    call_id: str
    name: str
    arguments: list[str]
    finalized: bool = False
    status: str | None = None

    def confirms(self, item: Mapping[str, Any], *, complete: bool = False) -> bool:
        status = item.get("status")
        return (
            (item.get("id"), item.get("call_id"), item.get("name"), item.get("arguments"))
            == (self.item_id, self.call_id, self.name, "".join(self.arguments))
            and status in (None, "completed", "incomplete")
            and (status is None or self.status is None or status == self.status)
            and (not complete or "incomplete" not in (status, self.status))
        )


@dataclass
class _StreamedText:
    item_id: str
    fragments: list[str]
    finalized: bool = False


def _text_parts(item: Mapping[str, Any]) -> dict[int, Any]:
    content = item.get("content")
    return {
        index: part.get("text") for index, part in enumerate(content if isinstance(content, list) else ())
        if isinstance(part, Mapping) and part.get("type") == "output_text"
    }


class ResponsesStreamNormalizer:
    """Turns Responses stream events into Chat Completions chunks.

    Feed each decoded event to :meth:`feed`. It returns zero or more chunks.
    Text and reasoning arrive as ``delta.content`` / ``delta.reasoning``. Function
    calls arrive as ``delta.tool_calls`` with a stable ``index`` per call. The
    final chunk carries ``finish_reason``, ``usage`` and, under
    ``delta.reasoning_items``, the reasoning items to send back next turn.

    Raises:
        ResponsesFailed: On ``response.failed`` or an ``error`` event.
    """

    def __init__(self, *, verify_terminal: bool = False, accept_truncated_tools: bool = False,
                 require_reported_usage: bool = False) -> None:
        self.response_id: str | None = None
        self.model: str | None = None
        self._tool_index: dict[int, int] = {}
        self._text: list[str] = []
        self.verify_terminal = verify_terminal
        self._accept_truncated_tools = accept_truncated_tools
        self._require_reported_usage = require_reported_usage
        self._finished = False
        self._calls: list[_StreamedFunction] = []
        self._function_item_ids: set[str] = set()
        self._text_parts: dict[tuple[int, int], _StreamedText] = {}
        self._message_items_done: dict[int, tuple[str, str | None, dict[int, Any]]] = {}

    def _unconfirmed(self, message: str) -> ResponsesFailed:
        return ResponsesFailed({"message": message}, partial="".join(self._text) or None)

    @property
    def finished(self) -> bool:
        """Whether terminal verification confirmed a complete stream snapshot."""
        return self._finished

    def _verify_identity(self, response: Mapping[str, Any]) -> None:
        for key, previous in (("id", self.response_id), ("model", self.model)):
            value = response.get(key)
            if not isinstance(value, str) or not value or (previous is not None and value != previous):
                raise self._unconfirmed("Responses stream identity changed or was missing")

    def _verify_function_finalization(self, kind: str, event: Mapping[str, Any]) -> None:
        output_index = event.get("output_index")
        index = self._tool_index.get(output_index) if type(output_index) is int else None
        item = event.get("item")
        function_item = isinstance(item, Mapping) and item.get("type") == "function_call"
        if kind == "response.output_item.done" and index is None and not function_item:
            return
        if index is None:
            raise self._unconfirmed("Responses stream had an unmatched function finalization")
        call = self._calls[index]
        if kind == "response.function_call_arguments.done":
            if (event.get("item_id") != call.item_id or event.get("arguments") != "".join(call.arguments)):
                raise self._unconfirmed("Responses stream finalized different function arguments")
        else:
            if not function_item or not call.confirms(item):
                raise self._unconfirmed("Responses stream finalized a different function item")
            if (status := item.get("status")) is not None:
                call.status = status
        call.finalized = True

    def _verify_text_part(self, event: Mapping[str, Any], text: Any, *, done: bool = False) -> None:
        if not isinstance(text, str):
            raise self._unconfirmed("Responses stream supplied invalid text")
        keys = ("item_id", "output_index", "content_index")
        if not done and not any(key in event for key in keys):
            return
        item_id, output_index, content_index = (event.get(key) for key in keys)
        if (not isinstance(item_id, str) or not item_id or type(output_index) is not int or output_index < 0
                or type(content_index) is not int or content_index < 0):
            raise self._unconfirmed("Responses stream had invalid text coordinates")
        part = self._text_parts.setdefault((output_index, content_index), _StreamedText(item_id, []))
        if part.item_id != item_id or part.finalized or output_index in self._message_items_done:
            raise self._unconfirmed("Responses stream changed or reopened a text part")
        if done:
            if text != "".join(part.fragments):
                raise self._unconfirmed("Responses stream finalized different text")
            part.finalized = True
        else:
            part.fragments.append(text)

    def _record_message_done(self, event: Mapping[str, Any], item: Mapping[str, Any]) -> None:
        output_index, item_id, status = event.get("output_index"), item.get("id"), item.get("status")
        if (type(output_index) is not int or output_index < 0 or output_index in self._tool_index
                or not isinstance(item_id, str) or not item_id or status not in (None, "completed", "incomplete")):
            raise self._unconfirmed("Responses stream finalized an invalid message item")
        snapshot = item_id, status, _text_parts(item)
        if self._message_items_done.setdefault(output_index, snapshot) != snapshot:
            raise self._unconfirmed("Responses stream changed a finalized message item")

    def _verify_terminal_text(self, output: list[Any], *, complete: bool) -> None:
        def message(index: int, item_id: str) -> Mapping[str, Any]:
            item = output[index] if index < len(output) else None
            if not isinstance(item, Mapping) or item.get("type") != "message" or item.get("id") != item_id:
                raise self._unconfirmed("Responses terminal message did not match its streamed identity")
            return item

        for (output_index, content_index), part in self._text_parts.items():
            item = message(output_index, part.item_id)
            if _text_parts(item).get(content_index) != "".join(part.fragments):
                raise self._unconfirmed("Responses terminal text part did not match the streamed text")
        for output_index, (item_id, status, texts) in self._message_items_done.items():
            item = message(output_index, item_id)
            terminal_status = item.get("status")
            if ((status is not None and terminal_status is not None and status != terminal_status)
                    or (complete and status == "incomplete") or texts != _text_parts(item)):
                raise self._unconfirmed("Responses terminal message disagreed with its finalization")

    def _verify_output(self, kind: str, response: Mapping[str, Any], message: Mapping[str, Any]) -> None:
        self._verify_identity(response)
        status = "completed" if kind == "response.completed" else "incomplete"
        if response.get("status") != status or not isinstance(response.get("output"), list):
            raise self._unconfirmed("Responses stream had an invalid terminal snapshot")
        if self._require_reported_usage and not _valid_terminal_usage(response.get("usage")):
            raise self._unconfirmed("Responses stream did not supply consistent terminal token counts")
        calls = [
            item for item in response["output"] if isinstance(item, Mapping) and item.get("type") == "function_call"
        ]
        details = response.get("incomplete_details")
        confirmed_tool_cutoff = (
            self._accept_truncated_tools and isinstance(details, Mapping)
            and details.get("reason") == "max_output_tokens"
        )
        if (
            (message.get("content") or "") != "".join(self._text)
            or len(calls) != len(self._calls)
            or any(not call.confirms(item, complete=status == "completed") for call, item in zip(self._calls, calls))
            or message.get("refusal")
            or (status == "incomplete" and calls and not confirmed_tool_cutoff)
        ):
            raise self._unconfirmed("Responses terminal output did not verify the streamed reply")
        self._verify_terminal_text(response["output"], complete=status == "completed")
        self.response_id = response["id"]
        self.model = response["model"]
        self._finished = True

    def _chunk(self, delta: dict[str, Any], finish: str | None = None, **extra: Any) -> dict[str, Any]:
        chunk: dict[str, Any] = {
            "id": self.response_id,
            "object": "chat.completion.chunk",
            "model": self.model,
            "choices": [{"index": 0, "delta": delta, "finish_reason": finish}],
        }
        chunk.update(extra)
        return chunk

    def feed(self, event: Mapping[str, Any]) -> list[dict[str, Any]]:
        kind = event.get("type")
        if self.verify_terminal and self._finished:
            raise self._unconfirmed("Responses stream contained an event after its terminal snapshot")
        if self.verify_terminal and kind == "response.output_text.done":
            self._verify_text_part(event, event.get("text"), done=True)
            return []
        if self.verify_terminal and kind in ("response.function_call_arguments.done", "response.output_item.done"):
            item = event.get("item")
            if kind == "response.output_item.done" and isinstance(item, Mapping) and item.get("type") == "message":
                self._record_message_done(event, item)
            else:
                self._verify_function_finalization(kind, event)
            return []
        if kind in ("response.created", "response.in_progress"):
            resp = event.get("response") or {}
            if self.verify_terminal:
                self._verify_identity(resp)
            self.response_id = resp.get("id") or self.response_id
            self.model = resp.get("model") or self.model
            return []
        if kind == "response.output_text.delta":
            text = event.get("delta", "")
            if self.verify_terminal:
                self._verify_text_part(event, text)
            text = text or ""
            self._text.append(text)
            return [self._chunk({"role": "assistant", "content": text})] if text else []
        if kind in ("response.reasoning_summary_text.delta", "response.reasoning_text.delta"):
            text = event.get("delta") or ""
            return [self._chunk({"role": "assistant", "reasoning": text})] if text else []
        if kind == "response.refusal.delta":
            return [self._chunk({"role": "assistant", "refusal": event.get("delta") or ""})]
        if kind == "response.output_item.added":
            item = event.get("item") or {}
            if item.get("type") != "function_call":
                return []
            index = len(self._tool_index)
            output_index = event.get("output_index", index)
            call_id, name = item.get("call_id") or item.get("id"), item.get("name")
            arguments = ""
            if self.verify_terminal:
                arguments = item.get("arguments", "")
                item_id = item.get("id")
                if (
                    type(output_index) is not int or output_index < 0 or output_index in self._tool_index
                    or not isinstance(item_id, str) or not item_id or item_id in self._function_item_ids
                    or not isinstance(item.get("call_id"), str) or not call_id
                    or not isinstance(name, str) or not name or not isinstance(arguments, str)
                ):
                    raise self._unconfirmed("Responses stream had an invalid function call")
                self._calls.append(_StreamedFunction(item_id, call_id, name, [arguments]))
                self._function_item_ids.add(item_id)
            self._tool_index[int(output_index)] = index
            return [
                self._chunk(
                    {
                        "role": "assistant",
                        "tool_calls": [
                            {
                                "index": index,
                                "id": call_id,
                                "type": "function",
                                "function": {"name": name, "arguments": arguments},
                            }
                        ],
                    }
                )
            ]
        if kind == "response.function_call_arguments.delta":
            output_index = event.get("output_index", -1)
            if self.verify_terminal and type(output_index) is not int:
                raise self._unconfirmed("Responses stream had an invalid function output index")
            index = self._tool_index.get(int(output_index))
            arguments = event.get("delta", "")
            if self.verify_terminal:
                if index is None or event.get("item_id") != self._calls[index].item_id or not isinstance(arguments, str):
                    raise self._unconfirmed("Responses stream had an unmatched function argument delta")
                call = self._calls[index]
                if call.finalized:
                    raise self._unconfirmed("Responses stream sent function arguments after finalization")
                call.arguments.append(arguments)
            else:
                arguments = arguments or ""
            if index is None:
                return []
            return [
                self._chunk(
                    {
                        "role": "assistant",
                        "tool_calls": [{"index": index, "function": {"arguments": arguments}}],
                    }
                )
            ]
        if kind in ("response.completed", "response.incomplete"):
            resp = event.get("response") or {}
            final = normalize_response(resp)
            message = final["choices"][0]["message"]
            if self.verify_terminal:
                self._verify_output(kind, resp, message)
            delta: dict[str, Any] = {"role": "assistant", "content": ""}
            for name in ("reasoning_items", "annotations", "output_items"):
                if message.get(name):
                    delta[name] = message[name]
            return [
                self._chunk(
                    delta,
                    final["choices"][0]["finish_reason"],
                    usage=final["usage"],
                    response_id=resp.get("id"),
                    native_response=final["native_response"],
                )
            ]
        if kind == "response.failed":
            resp = event.get("response") or {}
            raise ResponsesFailed(resp.get("error"), partial="".join(self._text) or None)
        if kind == "error":
            raise ResponsesFailed(
                {"message": event.get("message"), "code": event.get("code")},
                partial="".join(self._text) or None,
            )
        return []


def _valid_terminal_usage(usage: object) -> bool:
    if not isinstance(usage, Mapping):
        return False
    inp, out, total = (usage.get(key) for key in ("input_tokens", "output_tokens", "total_tokens"))
    if any(type(value) is not int or value < 0 for value in (inp, out, total)) or inp + out != total:
        return False
    for key, field, limit in (("input_tokens_details", "cached_tokens", inp),
                              ("output_tokens_details", "reasoning_tokens", out)):
        if (details := usage.get(key)) is not None:
            if not isinstance(details, Mapping):
                return False
            if field in details and (type(details[field]) is not int or not 0 <= details[field] <= limit):
                return False
    return True


def guarded_response_usage(response: Any, model: str) -> dict[str, Any] | None:
    """Read raw counts only from an identified terminal Responses envelope."""
    if (not isinstance(response, dict) or response.get("object") != "response"
            or not isinstance(response.get("id"), str) or not response["id"].strip()
            or response.get("model") != model or response.get("status") not in ("completed", "incomplete")
            or response.get("error") is not None or not _valid_terminal_usage(response.get("usage"))):
        return None
    return normalize_usage(response["usage"])


def _guarded_text_item(item: Any, *, capped: bool) -> bool:
    if not isinstance(item, dict):
        return False
    if item.get("type") == "reasoning":
        return True
    content = item.get("content")
    return (item.get("type") == "message" and item.get("role") == "assistant"
            and item.get("status") in ((None, "completed", "incomplete") if capped else (None, "completed"))
            and isinstance(content, list) and all(
                isinstance(part, dict) and part.get("type") == "output_text" and isinstance(part.get("text"), str)
                for part in content
            ))


def normalize_guarded_response_text(response: dict[str, Any]) -> dict[str, Any]:
    """Normalize a terminal, tool-free reply whose native usage was already verified."""
    capped = response["status"] == "incomplete"
    details, output = response.get("incomplete_details"), response.get("output")
    if ((capped and (not isinstance(details, dict) or details.get("reason") != "max_output_tokens"))
            or not isinstance(output, list) or not all(_guarded_text_item(item, capped=capped) for item in output)):
        raise SpendUnconfirmed("Responses did not return a verified text reply")
    try:
        raw = normalize_response(response)
    except (AttributeError, TypeError, ValueError, ResponsesFailed) as exc:
        raise SpendUnconfirmed("Responses did not return a verified text reply") from exc
    if not capped and not raw["choices"][0]["message"]["content"]:
        raise SpendUnconfirmed("Completed Responses reply contained no visible text")
    return raw


# ---------------------------------------------------------------------------
# Calling /responses through an OpenAI-SDK client (OpenAI, DeepSeek, Kimi)
# ---------------------------------------------------------------------------

#: ``responses.create`` keywords the OpenAI SDK knows; anything else rides in
#: ``extra_body`` (an unknown keyword is a TypeError in the SDK).
SDK_RESPONSES_KWARGS: frozenset[str] = frozenset(
    {
        "model", "input", "instructions", "tools", "tool_choice", "stream",
        "reasoning", "text", *PASSTHROUGH_PARAMS,
    }
)


def sdk_kwargs(body: Mapping[str, Any]) -> dict[str, Any]:
    """A wire body as ``responses.create`` keywords (+ ``extra_body``)."""
    kwargs = {k: v for k, v in body.items() if k in SDK_RESPONSES_KWARGS}
    extra = {k: v for k, v in body.items() if k not in SDK_RESPONSES_KWARGS}
    if extra:
        kwargs["extra_body"] = extra
    return kwargs


async def sdk_create(
    client: Any, body: dict[str, Any], *, stream: bool, provider: str,
    map_error: Callable[[Exception, str], ProviderError], verify_terminal: bool = False,
    context_recovery: ContextRecoveryDispatch | None = None, input_indices: tuple[int, ...] = (),
    guarded_attempt: GuardedAttempt | None = None,
    extract_text: Callable[[dict[str, Any]], str] | None = None,
) -> dict[str, Any] | AsyncGenerator[dict[str, Any], None]:
    """``client.responses.create`` normalised to the Chat Completions shape.

    Keep the request eager so SDK errors during dispatch can be routed before
    a stream is returned. Closing the returned generator releases that stream.
    """
    from openai import OpenAIError

    model = body["model"]
    require_terminal = verify_terminal or guarded_attempt is not None
    accept_truncated_tools = bool(
        guarded_attempt and guarded_attempt.accept_truncated_tool_stream and guarded_attempt.expected_destination_revision
    )

    @contextmanager
    def mapped_errors():
        try:
            yield
        except OpenAIError as exc:
            raise map_error(exc, model) from exc
        except ResponsesFailed as exc:
            raise ProviderError(provider, f"Response failed: {exc}", model_name=model) from None

    async def read_chunks(events: Any, *, arm_close: bool = False) -> AsyncGenerator[dict[str, Any], None]:
        try:
            # Arm the close handler before the caller can close an unread stream.
            if arm_close:
                yield {}
            normalizer = ResponsesStreamNormalizer(
                verify_terminal=require_terminal, require_reported_usage=require_terminal,
                accept_truncated_tools=accept_truncated_tools,
            )
            with mapped_errors():
                async for event in events:
                    data = event.model_dump(exclude_none=True)
                    if data.get("type") == "keepalive":
                        continue
                    for chunk in normalizer.feed(data):
                        yield chunk
                if require_terminal and not normalizer.finished:
                    raise StreamCompletionUnconfirmed("The Responses stream ended without a verified terminal reply")
        finally:
            await events.close()

    if guarded_attempt is not None:
        if not guarded_attempt.expected_destination_revision:
            guarded_attempt = replace(guarded_attempt, expected_destination_revision=native_chat_revision(client, api=RESPONSES_API))
        if not stream:
            return await guarded_attempt.create_responses(client, body, map_error=map_error,
                                                          context_recovery=context_recovery)
        if extract_text is None:
            raise SpendError("Guarded Responses requires a native text extractor")
        return guarded_attempt.stream_responses(
            client, body, chunks=read_chunks, extract_text=extract_text, map_error=map_error,
            context_recovery=context_recovery,
        )

    with mapped_errors():
        if context_recovery is not None:
            result = await context_recovery.send_responses(client, body, stream=stream, input_indices=input_indices)
        elif has_scheduled_chat_request():
            result = await send_pinned_responses(client, body, stream=stream)
        else:
            result = await client.responses.create(**sdk_kwargs(body))
        if not stream:
            return normalize_response(result.model_dump(exclude_none=True))

    chunks = read_chunks(result, arm_close=True)
    await anext(chunks)
    return chunks
