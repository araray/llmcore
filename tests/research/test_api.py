"""Exercise discovery, retrieval, and citation receipts as a single research job."""

import asyncio
import sqlite3
from contextlib import closing

import httpx
import pytest
import respx

from llmcore.research import FetchBroker, FetchRequest, ResearchClient, TaskSpec
from llmcore.research.errors import ResearchIntegrityError, SearchRouteNotPermitted
from llmcore.research.transport import TransportRequest, TransportResponse

HOST = "source.example"
SITE = f"https://{HOST}"
ENDPOINT = "http://discovery.example/search"
BODY = b"# Research fixture\nThe default concurrency is four.\n"


class ResearchSite:
    def __init__(self):
        self.requests: list[str] = []

    async def resolve(self, hostname: str, port: int) -> tuple[str, ...]:
        assert hostname == HOST and port == 443
        return ("93.184.216.34",)

    async def request(self, request: TransportRequest) -> TransportResponse:
        self.requests.append(request.url.path)
        if request.url.path == "/robots.txt":
            return TransportResponse(404, ())
        assert request.url.path in {"/guide", "/guide2"}
        return TransportResponse(200, (("content-type", "text/markdown"),), BODY)


def _config(endpoint=ENDPOINT):
    return {
        "research": {
            "search_provider": "discovery",
            "search_result_limit": 7,
            "task_limit": 2,
            "fetch": {"allowed_hosts": [HOST], "min_origin_interval_s": 0},
        },
        "search_providers": {"discovery": {"type": "searxng", "endpoint": endpoint}},
    }


@respx.mock
async def test_job_routes_search_and_reopens_verified_citation(tmp_path):
    search = respx.get(host="discovery.example", path="/search").mock(
        return_value=httpx.Response(
            200,
            json={
                "results": [
                    {"url": "https://127.0.0.1/"},
                    {"url": "https://outside.example/"},
                    {"url": SITE + "/guide#sample", "title": "Guide", "content": "Relevant guide"},
                    {"url": SITE + "/guide2", "title": "Second"},
                ]
            },
        ),
    )
    transport = ResearchSite()
    client = ResearchClient.from_config(tmp_path, _config(), transport=transport)
    job = client.create_job((TaskSpec("search", "concurrency"),))
    assert await client.run(job) == "completed"
    assert search.call_count == 1
    assert transport.requests == ["/robots.txt", "/guide"]
    events = client.ledger.events(job)
    names = tuple(event.kind for event in events)
    assert names.index("disclosure.recorded") < names.index("search.attempted")
    assert names.count("fetch.result") == 1
    disclosure = next(event.payload for event in events if event.kind == "disclosure.recorded")
    assert disclosure["origin"] == "http://discovery.example"
    result = next(event.payload["outcome"] for event in events if event.kind == "fetch.result")

    reopened = ResearchClient.from_config(tmp_path, _config(), transport=ResearchSite())
    assert await reopened.run(job) == "completed"
    assert search.call_count == 1
    ids = result["snapshot_id"], result["extraction_id"]
    (citation,) = await reopened.find_in_snapshot(*ids, "The default concurrency is four.")
    assert citation.exact == "The default concurrency is four."
    assert await reopened.verify_citation(citation)
    assert citation == await reopened.read_passage(*ids, citation.text_start, citation.text_end)
    with closing(sqlite3.connect(client.store.path)) as db, db:
        db.execute(
            "UPDATE research_extraction SET text='altered' WHERE id=?", (citation.extraction_id,)
        )
    with pytest.raises(ResearchIntegrityError):
        await reopened.verify_citation(citation)


@respx.mock
async def test_endpoint_change_fails_before_the_query_is_sent(tmp_path):
    client = ResearchClient.from_config(tmp_path, _config(), transport=ResearchSite())
    job = client.create_job((TaskSpec("search", "private query"),))
    changed = ResearchClient.from_config(
        tmp_path,
        _config("http://changed.example/search"),
        transport=ResearchSite(),
    )
    with pytest.raises(SearchRouteNotPermitted, match="differs"):
        await changed.run(job)
    assert len(respx.calls) == 0
    assert "search.attempted" not in [event.kind for event in changed.ledger.events(job)]


async def test_recovered_lease_reuses_the_archived_snapshot(tmp_path):
    transport = ResearchSite()
    client = ResearchClient.from_config(tmp_path, _config(), transport=transport)
    url = SITE + "/guide"
    job = client.create_job((TaskSpec("fetch", url),))
    lease = client.ledger.claim(job, "original")
    client.ledger.begin(lease)
    broker = FetchBroker(client.fetch_policy, store=client.store, transport=transport)
    record = await broker.fetch(FetchRequest(url), effect_id=f"{job}:{lease.ordinal}")
    # Simulate worker loss after the snapshot commits and before it can finish the lease.
    with closing(sqlite3.connect(client.ledger.path)) as db, db:
        db.execute("UPDATE task SET expires_at=0 WHERE job_id=?", (job,))

    reopened_site = ResearchSite()
    reopened = ResearchClient.from_config(tmp_path, _config(), transport=reopened_site)
    assert await reopened.run(job) == "completed"
    assert reopened_site.requests == []
    events = reopened.ledger.events(job)
    outcomes = [event.payload["outcome"] for event in events if event.kind == "fetch.result"]
    assert len(outcomes) == 1
    assert outcomes[0]["snapshot_id"] == record.snapshot.snapshot_id
    with closing(sqlite3.connect(client.store.path)) as db:
        assert db.execute("SELECT COUNT(*) FROM research_snapshot").fetchone() == (1,)


@pytest.mark.parametrize("external", [False, True])
async def test_cancel_aborts_inflight_fetch_and_prevents_the_next_one(tmp_path, external):
    class SlowSite(ResearchSite):
        def __init__(self):
            super().__init__()
            self.started = asyncio.Event()
            self.stopped = asyncio.Event()

        async def request(self, request: TransportRequest) -> TransportResponse:
            if request.url.path == "/robots.txt":
                return await super().request(request)
            self.requests.append(request.url.path)
            self.started.set()
            try:
                await asyncio.Event().wait()
            finally:
                self.stopped.set()

    transport = SlowSite()
    config = {
        "research": {
            "parallelism": 1,
            "cancel_poll_s": 0.01,
            "fetch": {"allowed_hosts": [HOST], "min_origin_interval_s": 0},
        }
    }
    client = ResearchClient.from_config(tmp_path, config, transport=transport)
    job = client.create_job(
        (TaskSpec("fetch", SITE + "/guide"), TaskSpec("fetch", SITE + "/guide2"))
    )
    run = asyncio.create_task(client.run(job))
    await asyncio.wait_for(transport.started.wait(), timeout=2)
    control = (
        ResearchClient.from_config(tmp_path, config, transport=ResearchSite())
        if external
        else client
    )
    await control.cancel(job)
    assert await asyncio.wait_for(run, timeout=2) == "cancelled"
    assert transport.stopped.is_set()
    assert transport.requests == ["/robots.txt", "/guide"]
    assert [event.kind for event in client.ledger.events(job)].count("fetch.attempted") == 1
