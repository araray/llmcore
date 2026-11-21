from contextlib import asynccontextmanager

import pytest

from llmcore.routing.observations import ObservationRequest
from llmcore.routing.scheduling import RequestScheduleError, call_provider


@pytest.mark.asyncio
async def test_resolved_slot_observes_adapter_error_and_disables_internal_retries():
    events = []

    class Schedule:
        @asynccontextmanager
        async def slot(self, provider, model):
            events.append(("enter", provider, model))
            try:
                yield
            except Exception as exc:
                events.append(("error", exc))
                raise

    class Adapter:
        def get_name(self):
            return "configured-account"

        async def chat_completion(self, *, model, disable_sdk_retries=False):
            events.append(("send", model, disable_sdk_retries))
            raise problem

    problem = RuntimeError("throttled")
    with pytest.raises(RuntimeError) as caught:
        await call_provider(Adapter(), schedule=Schedule(), model="resolved-model")
    assert caught.value is problem
    assert events == [
        ("enter", "configured-account", "resolved-model"),
        ("send", "resolved-model", True),
        ("error", problem),
    ]


@pytest.mark.asyncio
async def test_schedule_denial_precedes_adapter_entry():
    events = []
    class Schedule:
        @asynccontextmanager
        async def slot(self, provider, model):
            raise TimeoutError("no time for this route")
            yield

    class Adapter:
        def get_name(self):
            return "fixture"

        async def chat_completion(self, *, model):
            pytest.fail("unadmitted call")

    with pytest.raises(RequestScheduleError, match="no time") as caught:
        await call_provider(
            Adapter(), schedule=Schedule(), model="fixture", observations=ObservationRequest(events.append, None),
        )
    assert isinstance(caught.value.__cause__, TimeoutError)
    assert [e.phase for e in events] == ["resolved", "finished"]
    assert events[-1].outcome == "schedule_denied"
