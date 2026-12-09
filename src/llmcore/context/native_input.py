"""Size serialized model input without retaining its content."""

import json
from dataclasses import dataclass

from llmcore.tokens import EstimateCounter

CHAT_COMPLETIONS_API = "chat_completions"
RESPONSES_API = "responses"
_INPUT_FIELDS = {
    CHAT_COMPLETIONS_API: ("messages", "tools", "response_format"),
    RESPONSES_API: ("input", "instructions", "tools", "text"),
}


@dataclass(frozen=True, slots=True)
class PreparedNativeInput:
    """Counts for one serialized Chat Completions exchange before dispatch."""

    exchange: int
    input_tokens: int
    input_bytes: int
    version: int = 1


def measure_native_input(body: dict, *, api: str = CHAT_COMPLETIONS_API) -> tuple[int, int]:
    """Return the character-ratio estimate and canonical input bytes."""
    encoded = json.dumps(
        {key: body[key] for key in _INPUT_FIELDS[api] if key in body},
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    )
    return EstimateCounter().count(encoded), len(encoded.encode("utf-8"))
