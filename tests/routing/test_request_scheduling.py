from contextlib import asynccontextmanager

import pytest

from llmcore.exceptions import ProviderError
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


@pytest.mark.asyncio
@pytest.mark.parametrize("client", ["httpx", "httpx2"])
@pytest.mark.parametrize(("stream", "exception", "kind", "timeout_scope", "connection_scope"), [
    (False, "ConnectError", "connection", None, "connect"),
    (False, "ReadError", "connection", None, "read"),
    (False, "WriteError", "connection", None, "write"),
    (False, "CloseError", "connection", None, "close"),
    (True, "RemoteProtocolError", "connection", None, "protocol"),
    (False, "ProxyError", "connection", None, "proxy"),
    (True, "ReadTimeout", "timeout", "read", None),
    (False, "PoolTimeout", "timeout", "pool", None),
    (False, "WriteTimeout", "timeout", "write", None),
    (False, "ConnectTimeout", "timeout", "connect", None),
])
async def test_failure_diagnosis_stays_on_the_first_route_after_retry(client, stream, exception, kind,
                                                                     timeout_scope, connection_scope):
    http = pytest.importorskip(client)
    observations, calls = [], []
    active = ObservationRequest(observations.append, None)
    failure = ProviderError("fixture", "private provider message", original_exception=getattr(http, exception)("private"))
    reply = {"content": "provider reply"}

    class Adapter:
        def get_name(self):
            return "fixture"

        async def chat_completion(self, *, model, stream):
            calls.append(model)

            async def send():
                if model == "primary":
                    raise failure
                return reply

            async def chunks():
                yield await send()

            return chunks() if stream else await send()

    async def invoke(model):
        result = await call_provider(Adapter(), schedule=None, model=model, stream=stream, observations=active)
        if not stream:
            return result
        with active.latest.consume_stream():
            [chunk] = [item async for item in result]
        return chunk

    with pytest.raises(ProviderError) as caught:
        await invoke("primary")
    assert caught.value is failure
    assert await invoke("fallback") is reply
    assert calls == ["primary", "fallback"]
    first, second = (event for event in observations if event.phase == "finished")
    assert first.request_id == second.request_id and first.attempt_id != second.attempt_id
    assert (first.ordinal, first.outcome) == (1, "failed")
    assert first.transport_failure.kind == kind and first.transport_failure.timeout_scope == timeout_scope
    assert getattr(first.transport_failure, "connection_scope", None) == connection_scope
    assert (second.ordinal, second.outcome, second.transport_failure) == (2, "returned", None)
    assert "private" not in repr(first)


def test_transport_diagnosis_does_not_replace_http_rejection_or_stop_disposition():
    events = []
    active = ObservationRequest(events.append, None)
    error = ProviderError("fixture", status_code=503, original_exception=TimeoutError())
    active.begin("fixture", "fixture", "fixture", streaming=False).finish("failed", error)
    assert events[-1].status_code == 503 and events[-1].transport_failure is None
    active.begin("fixture", "fixture", "fixture", streaming=True).finish("cancelled")
    assert events[-1].outcome == "cancelled" and events[-1].transport_failure is None
