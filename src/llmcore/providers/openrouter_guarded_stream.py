"""Read OpenRouter's native SSE terminator before confirming a charged reply."""

from __future__ import annotations

import json
from collections.abc import AsyncGenerator, AsyncIterator

from ..routing.reservations import SpendUnconfirmed

_MAX_STREAM_CHARS = 8 * 1024 * 1024


async def guarded_chat_frames(lines: AsyncIterator[str]) -> AsyncGenerator[dict, None]:
    """Decode complete SSE events, requiring the provider's explicit end marker."""
    fields: list[str] = []
    seen = 0
    async for line in lines:
        seen += len(line) + 1
        if seen > _MAX_STREAM_CHARS:
            raise SpendUnconfirmed("OpenRouter stream exceeded its response limit")
        if line.startswith("data:"):
            fields.append(line[5:].removeprefix(" "))
        elif not line and fields:
            data = "\n".join(fields)
            fields.clear()
            if data == "[DONE]":
                return
            try:
                frame = json.loads(data)
            except (ValueError, RecursionError):
                raise SpendUnconfirmed("OpenRouter sent an invalid stream event") from None
            if not isinstance(frame, dict):
                raise SpendUnconfirmed("OpenRouter sent an invalid stream event")
            yield frame
    raise SpendUnconfirmed("OpenRouter stream ended without its terminal marker")
