"""Size the final Chat Completions input without retaining its content."""

import json
from dataclasses import dataclass

from llmcore.tokens import EstimateCounter


@dataclass(frozen=True, slots=True)
class PreparedNativeInput:
    """Counts for one serialized Chat Completions exchange before dispatch."""

    exchange: int
    input_tokens: int
    input_bytes: int
    version: int = 1


def measure_native_input(body: dict) -> tuple[int, int]:
    """Return the character-ratio estimate and canonical input bytes."""
    encoded = json.dumps(
        {key: body[key] for key in ("messages", "tools", "response_format") if key in body},
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    )
    return EstimateCounter().count(encoded), len(encoded.encode("utf-8"))
