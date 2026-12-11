"""Finish owned resource cleanup before reporting cancellation."""

import asyncio
from collections.abc import Coroutine
from typing import Any, TypeVar

_Result = TypeVar("_Result")


async def finish_cleanup(
    operation: Coroutine[Any, Any, _Result], *, cancellation: asyncio.CancelledError | None = None,
) -> _Result:
    """Keep cleanup running and preserve the first cancellation request."""
    cleanup = asyncio.create_task(operation)
    try:
        while not cleanup.done():
            try:
                await asyncio.shield(cleanup)
            except asyncio.CancelledError as request:
                if cancellation is None:
                    cancellation = request
        return cleanup.result()
    finally:
        if cancellation is not None:
            raise cancellation
