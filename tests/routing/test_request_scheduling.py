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


@pytest.mark.asyncio
@pytest.mark.parametrize("release_fails", [False, True])
async def test_buffered_schedule_observes_release_boundary(release_fails):
    observations = []
    reply = {"content": "normalized result"}

    class Schedule:
        @asynccontextmanager
        async def slot(self, provider, model):
            yield
            assert [event.phase for event in observations] == [
                "resolved", "adapter_entered", "schedule_releasing",
            ]
            if release_fails:
                raise RuntimeError("release failed")

    class Adapter:
        def get_name(self):
            return "fixture"

        async def chat_completion(self, *, model):
            return reply

    call = call_provider(
        Adapter(), schedule=Schedule(), model="fixture",
        observations=ObservationRequest(observations.append, None),
    )
    if release_fails:
        with pytest.raises(RequestScheduleError, match="release failed") as caught:
            await call
        assert caught.value.during_release
    else:
        assert await call is reply
    boundary, terminal = observations[-2:]
    assert boundary.phase == "schedule_releasing" and terminal.phase == "finished"
    assert boundary.attempt_id == terminal.attempt_id
    assert boundary.elapsed_ns <= terminal.elapsed_ns
    assert terminal.outcome == ("schedule_release_failed" if release_fails else "returned")
