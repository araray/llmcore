"""Exercise discovery, retrieval, and citation receipts as a single research job."""

import asyncio
import json
import sqlite3
import sys
from contextlib import closing
from datetime import datetime, timedelta
from threading import Event
from unittest.mock import AsyncMock

import httpx
import pytest
import respx

from llmcore.research import (
    REPORT_SECTIONS,
    ClaimDraft,
    ClaimEvidence,
    EntityBinding,
    FetchBroker,
    FetchPolicy,
    FetchRequest,
    ReportApproval,
    ResearchClient,
    TaskSpec,
    render_report_markdown,
)
from llmcore.research.errors import ResearchIntegrityError, SearchRouteNotPermitted
from llmcore.research.ledger import JobStateError, ResearchLedger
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


async def test_keyed_job_creation_reopens_the_same_admission_after_policy_change(tmp_path):
    transport = ResearchSite()
    left = ResearchClient.from_config(tmp_path, _config(), transport=transport)
    right = ResearchClient.from_config(tmp_path, _config(), transport=transport)
    narrowed = ResearchClient.from_config(tmp_path, {}, transport=transport)
    tasks = (TaskSpec("search", "query"), TaskSpec("fetch", SITE + "/guide"))
    key = "architecture-sources.1"
    try:
        job_id, concurrent = await asyncio.gather(
            asyncio.to_thread(left.create_job, tasks, request_id=key),
            asyncio.to_thread(right.create_job, tasks, request_id=key),
        )
        assert concurrent == job_id == narrowed.create_job(tasks, request_id=key)
        with pytest.raises(JobStateError, match="different inputs"):
            narrowed.create_job(tasks[::-1], request_id=key)
        with pytest.raises(JobStateError, match="different inputs"):
            left.create_job(tasks, request_id=key, search_result_limit=1)
        with pytest.raises(ValueError, match="research request id"):
            left.create_job(tasks, request_id="invalid request id")
        with closing(sqlite3.connect(left.ledger.path)) as db:
            assert db.execute("SELECT count(*) FROM job").fetchone()[0] == 1
            assert key not in repr(db.execute("SELECT * FROM job_submission").fetchone())
        assert (await narrowed.job_progress(job_id)).task_counts["pending"] == 2
        await left.pause(job_id)
        with pytest.raises(SearchRouteNotPermitted):
            await narrowed.resume(job_id)
        assert (await narrowed.job_progress(job_id)).job_status == "paused"
        assert [event.kind for event in left.ledger.events(job_id)] == ["job.created", "policy.bound", "job.paused"]
        assert transport.requests == []
    finally:
        await asyncio.gather(left.aclose(), right.aclose(), narrowed.aclose())


async def test_resumed_job_reports_existing_leases_and_reclaims_after_expiry(tmp_path, monkeypatch):
    now = 10.0
    site = ResearchSite()
    client = ResearchClient.from_config(tmp_path, _config(), transport=site)
    reopened = ResearchClient.from_config(tmp_path, _config(), transport=site)
    for current in (client, reopened):
        monkeypatch.setattr(current.ledger, "_clock", lambda: now)
    try:
        job = client.create_job((TaskSpec("fetch", SITE + "/guide"),), request_id="recover-guide")
        first = client.ledger.claim(job, "interrupted-owner")
        client.ledger.begin(first)
        await client.pause(job)
        assert (await reopened.job_progress(job)).job_status == "paused"
        held = await reopened.resume(job)
        assert held.job_status == "running"
        assert held.task_counts["active_leases"] == 1 and held.next_lease_expiry == first.expires_at
        assert not site.requests

        now = first.expires_at + 1
        elapsed = await reopened.job_progress(job)
        assert elapsed.task_counts["expired_leases"] == 1 and elapsed.next_lease_expiry is None
        finished = await reopened.resume(job)
        assert finished.job_status == "completed" and finished.task_counts["succeeded"] == 1
        assert await reopened.resume(job) == finished
        assert site.requests == ["/robots.txt", "/guide"]
        assert sum(event.kind == "fetch.result" for event in reopened.ledger.events(job)) == 1

        cancelled = client.create_job((TaskSpec("fetch", SITE + "/guide2"),))
        await client.cancel(cancelled)
        assert (await reopened.resume(cancelled)).task_counts["cancelled"] == 1
        assert site.requests == ["/robots.txt", "/guide"]
    finally:
        await asyncio.gather(client.aclose(), reopened.aclose())


async def test_verified_passages_page_unicode_after_client_reopen(tmp_path, monkeypatch):
    text = "Título 😀\nSecond café line.\nTail."
    monkeypatch.setattr(sys.modules[__name__], "BODY", text.encode())
    config = _config()
    config["research"]["passage_limit"] = 7
    transport = ResearchSite()
    client = ResearchClient.from_config(tmp_path, config, transport=transport)
    retained = await client.fetch(FetchRequest(SITE + "/guide"))
    assert retained.extraction is not None
    ids = retained.snapshot.snapshot_id, retained.extraction.extraction.extraction_id
    await client.aclose()

    offline = ResearchSite()
    reopened = ResearchClient.from_config(tmp_path, config, transport=offline)
    try:
        start = 0
        chunks = []
        while start is not None:
            page = await reopened.read_verified_passage(*ids, start=start, limit=100)
            assert page.anchor.text_start == start
            assert len(page.anchor.exact) <= 7
            assert page.text_chars == len(text)
            assert page.text_sha256 == retained.extraction.extraction.text_sha256
            assert page.body_sha256 == retained.snapshot.body_sha256
            assert page.source_truncated is False
            assert await reopened.verify_citation(page.anchor)
            chunks.append(page.anchor.exact)
            start = page.next_start
        assert "".join(chunks) == text
        assert offline.requests == []
        with pytest.raises(ValueError, match="nonnegative integer"):
            await reopened.read_verified_passage(*ids, start=True)
        with pytest.raises(ValueError, match="anchor offsets"):
            await reopened.read_verified_passage(*ids, start=len(text))
        with closing(sqlite3.connect(reopened.store.path)) as db, db:
            db.execute("UPDATE research_extraction SET text='altered' WHERE id=?", (ids[1],))
        with pytest.raises(ResearchIntegrityError):
            await reopened.read_verified_passage(*ids)
    finally:
        await reopened.aclose()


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
    leads = (await client.report(job))["leads"]
    assert [lead["url"] for lead in leads] == [SITE + "/guide", SITE + "/guide2"]
    assert {lead["provenance"] for lead in leads} == {"search_lead"}

    reopened = ResearchClient.from_config(tmp_path, _config(), transport=ResearchSite())
    assert await reopened.run(job) == "completed"
    assert search.call_count == 1
    ids = result["snapshot_id"], result["extraction_id"]
    (citation,) = await reopened.find_in_snapshot(*ids, "The default concurrency is four.")
    assert citation.exact == "The default concurrency is four."
    assert await reopened.verify_citation(citation)
    assert await reopened.find_verified_citations(*ids, citation.exact) == [citation]
    assert citation == await reopened.read_passage(*ids, citation.text_start, citation.text_end)
    with closing(sqlite3.connect(client.store.path)) as db, db:
        db.execute(
            "UPDATE research_extraction SET text='altered' WHERE id=?", (citation.extraction_id,)
        )
    with pytest.raises(ResearchIntegrityError):
        await reopened.verify_citation(citation)


async def test_reopen_html_source_and_verify_persisted_byte_segments(tmp_path):
    body = "<p>Olá <em>world</em>!</p>".encode()

    class HtmlSite(ResearchSite):
        async def request(self, request):
            if request.url.path == "/robots.txt":
                return await super().request(request)
            self.requests.append(request.url.path)
            return TransportResponse(200, (("Content-Type", "text/html"),), body)

    site = HtmlSite()
    original = ResearchClient.from_config(tmp_path, _config(), transport=site)
    try:
        job = original.create_job((TaskSpec("fetch", SITE + "/guide"),))
        assert await original.run(job) == "completed"
        [source] = (await original.report(job))["sources"]
    finally:
        await original.aclose()

    offline = ResearchSite()
    reopened = ResearchClient.from_config(tmp_path, _config(), transport=offline)
    try:
        ids = source["snapshot_id"], source["extraction_id"]
        [anchor] = await reopened.find_in_snapshot(*ids, "Olá world!")
        assert len(anchor.byte_spans) == 3
        assert b"".join(body[start:end] for start, end in anchor.byte_spans).decode() == "Olá world!"
        assert await reopened.verify_citation(anchor)
        page = await reopened.read_verified_passage(*ids, start=0, limit=10)
        assert page.anchor.byte_spans == anchor.byte_spans
        assert offline.requests == [] and site.requests == ["/robots.txt", "/guide"]

        with closing(sqlite3.connect(reopened.store.path)) as db, db:
            db.execute("UPDATE research_extraction_byte_map SET segments='[]' WHERE extraction_id=?", (ids[1],))
        with pytest.raises(ResearchIntegrityError, match="invalid HTML byte map"):
            await reopened.verify_citation(anchor)
    finally:
        await reopened.aclose()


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


def _serper_config(attempts):
    config = _config()
    config["research"]["search_max_metered_attempts"] = attempts
    config["search_providers"]["discovery"] = {
        "type": "serper",
        "api_key": "offline-fixture-only",
        "max_retries": 1,
        "max_response_bytes": 1_048_576,
        "trust_env": False,
    }
    return config


@respx.mock
async def test_serper_requires_a_positive_attempt_allowance(tmp_path):
    client = ResearchClient.from_config(tmp_path, _serper_config(0), transport=ResearchSite())
    with pytest.raises(SearchRouteNotPermitted, match="explicit admission"):
        client.create_job((TaskSpec("search", "public query"),))
    assert len(respx.calls) == 0


@respx.mock
async def test_metered_admission_caps_parallel_dispatch(tmp_path):
    route = respx.post("https://google.serper.dev/search").mock(
        return_value=httpx.Response(200, json={"organic": [], "credits": 1}),
    )
    client = ResearchClient.from_config(tmp_path, _serper_config(1), transport=ResearchSite())
    try:
        job = client.create_job((TaskSpec("search", "first"), TaskSpec("search", "second")))
        assert await client.run(job) == "failed"
        assert route.call_count == 1
        events = client.ledger.events(job)
        assert sum(event.kind == "budget.reserved" for event in events) == 1
        assert sum(event.kind == "search.not_admitted" for event in events) == 1
        assert (
            next(event.payload for event in events if event.kind == "budget.settled")[
                "reported_credits"
            ]
            == 1
        )
    finally:
        await client.aclose()


@respx.mock
async def test_metered_store_cap_survives_reopening_and_new_jobs(tmp_path):
    route = respx.post("https://google.serper.dev/search").mock(
        return_value=httpx.Response(200, json={"organic": [], "credits": 1}),
    )
    config = _serper_config(2)
    config["research"]["store_metered_limit"] = 1
    first = ResearchClient.from_config(tmp_path, config, transport=ResearchSite())
    try:
        assert (await first.search("one"))["job_status"] == "completed"
    finally:
        await first.aclose()
    reopened = ResearchClient.from_config(tmp_path, config, transport=ResearchSite())
    try:
        denied = await reopened.search("two")
        assert denied["error"] == "budget_exhausted"
        assert route.call_count == 1
    finally:
        await reopened.aclose()


@respx.mock
async def test_ambiguous_metered_attempt_is_not_replayed(tmp_path):
    route = respx.post("https://google.serper.dev/search").mock(
        side_effect=httpx.ReadTimeout("untrusted transport detail"),
    )
    client = ResearchClient.from_config(tmp_path, _serper_config(2), transport=ResearchSite())
    try:
        timed_out = client.create_job((TaskSpec("search", "paid search"),))
        assert await client.run(timed_out) == "failed"
        assert await client.run(timed_out) == "failed"
        assert route.call_count == 1
        events = client.ledger.events(timed_out)
        assert sum(event.kind == "budget.assumed_billed" for event in events) == 1
        assert "untrusted transport detail" not in str(events)

        abandoned = client.create_job((TaskSpec("search", "other paid search"),))
        lease = client.ledger.claim(abandoned, "disappeared-worker")
        assert client.ledger.begin(lease)
        with closing(sqlite3.connect(client.ledger.path)) as db, db:
            db.execute("UPDATE task SET expires_at=0 WHERE job_id=?", (abandoned,))
        assert (await client.job_progress(abandoned)).task_counts["expired_leases"] == 1
        assert (await client.resume(abandoned)).job_status == "failed"
        assert route.call_count == 1
        outcomes = [
            event.payload
            for event in client.ledger.events(abandoned)
            if event.kind == "budget.assumed_billed"
        ]
        assert len(outcomes) == 1 and outcomes[0]["reason"] == "lease_expired"
    finally:
        await client.aclose()


@pytest.mark.parametrize("outcome", ["completed", "failed", "cancelled", "cancelled-behind-writer", "expired"])
@respx.mock
async def test_metered_search_settles_once_through_a_real_sqlite_write_lock(
    tmp_path, monkeypatch, outcome,
):
    config = _serper_config(2)
    config["research"].update(
        parallelism=1, lease_s=10.0, sqlite_timeout_s=0.025, cancel_poll_s=0.02,
    )
    site = ResearchSite()
    client = ResearchClient.from_config(tmp_path, config, transport=site)
    control = ResearchLedger(tmp_path)
    job = client.create_job((TaskSpec("search", "public query"),))
    now = 100.0
    for ledger in (client.ledger, control):
        monkeypatch.setattr(ledger, "_clock", lambda: now)
    cancelled = outcome.startswith("cancelled")
    observed_busy = asyncio.Event()
    retry_allowed = Event()
    if not cancelled:
        retry_allowed.set()
    loop = asyncio.get_running_loop()
    errors = []
    finish = client.ledger.finish

    def observe_finish(lease, *args, **kwargs):
        if lease.task.kind == "search" and errors:
            assert retry_allowed.wait(timeout=5)
        try:
            finish(lease, *args, **kwargs)
        except sqlite3.OperationalError as error:
            errors.append(error.sqlite_errorcode)
            loop.call_soon_threadsafe(observed_busy.set)
            raise

    monkeypatch.setattr(client.ledger, "finish", observe_finish)
    try:
        with closing(sqlite3.connect(client.ledger.path)) as lock:
            def respond(request):
                # WAL readers keep working. A different writer holds the result transaction.
                lock.execute("BEGIN IMMEDIATE")
                if outcome == "failed":
                    return httpx.Response(400, json={"message": "untrusted response detail"})
                return httpx.Response(200, json={
                    "organic": [{"link": SITE + "/guide", "title": "Guide", "snippet": "Source"}],
                    "credits": 2,
                })

            route = respx.post("https://google.serper.dev/search").mock(side_effect=respond)
            run = asyncio.create_task(client.run(job))
            try:
                await asyncio.wait_for(observed_busy.wait(), 15)
                assert errors[0] & 0xFF == sqlite3.SQLITE_BUSY
                assert route.call_count == 1
                assert [event.kind for event in control.events(job)].count("search.result") == 0
                if outcome == "expired":
                    now += 11.0
                    # The terminal read stays possible even with the write lock held.
                    assert await asyncio.wait_for(run, 5) == "running"
                lock.rollback()
                if cancelled:
                    await asyncio.to_thread(control.cancel, job)
                    if outcome == "cancelled-behind-writer":
                        # The cancellation is committed, but another writer has the lock.
                        lock.execute("BEGIN IMMEDIATE")
                    retry_allowed.set()
                expected = {"cancelled-behind-writer": "cancelled", "expired": "running"}.get(outcome, outcome)
                timeout = 5 if outcome == "cancelled-behind-writer" else 10
                assert await asyncio.wait_for(run, timeout) == expected
                if outcome == "cancelled-behind-writer":
                    assert lock.in_transaction
            finally:
                lock.rollback()
                retry_allowed.set()
                if not run.done():
                    run.cancel()
                await asyncio.gather(run, return_exceptions=True)

        if outcome == "expired":
            assert (await client.resume(job)).job_status == "failed"
        events = control.events(job)
        attempts = [event.payload for event in events if event.kind == "search.attempted"]
        [attempt] = attempts
        [reservation] = [event.payload for event in events if event.kind == "budget.reserved"]
        assert reservation["attempt_id"] == attempt["attempt_id"]
        [charge] = [event for event in events if event.kind in {"budget.settled", "budget.assumed_billed"}]
        assert charge.payload["attempt_id"] == attempt["attempt_id"]
        assert charge.kind == ("budget.settled" if outcome == "completed" else "budget.assumed_billed")
        results = [event.payload for event in events if event.kind == "search.result"]
        if outcome == "completed":
            [result] = results
            assert result["attempt_id"] == attempt["attempt_id"]
            assert result["outcome"]["reported_credits"] == charge.payload["reported_credits"] == 2
            assert site.requests == ["/robots.txt", "/guide"]
        elif outcome == "failed":
            [result] = results
            assert result["status"] == "failed" and result["attempt_id"] == attempt["attempt_id"]
            assert result["outcome"]["message"] == "Search provider request failed"
            assert site.requests == []
        else:
            assert not results
            assert site.requests == []
        assert route.call_count == 1
    finally:
        await client.aclose()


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


async def test_draft_reports_revalidate_evidence_from_this_job(tmp_path):
    client = ResearchClient.from_config(tmp_path, _config(), transport=ResearchSite())
    job = client.create_job((TaskSpec("fetch", SITE + "/guide"),))
    assert await client.run(job) == "completed"
    source = (await client.report(job))["sources"][0]
    ids = source["snapshot_id"], source["extraction_id"]
    (finding,) = await client.find_in_snapshot(*ids, "The default concurrency is four.")
    (name,) = await client.find_in_snapshot(*ids, "Research fixture")
    draft = ClaimDraft("research-fixture", "default-concurrency", "Defaults to four", (finding,))
    binding = EntityBinding(draft.entity_id, (name,))
    claim, check = await client.propose_claim(job, draft, binding)
    assert check.verified
    assert (await client.propose_claim(job, draft, binding))[0] == claim
    report = await client.report(job)
    assert report["report_status"] == "draft"
    assert len(report["claims"]) == 1 and report["claims"][0]["evidence"]

    separate = client.create_job((TaskSpec("fetch", SITE + "/guide2"),))
    _, isolated = await client.propose_claim(separate, draft, binding)
    assert not isolated.verified
    with closing(sqlite3.connect(client.store.path)) as db, db:
        db.execute("UPDATE research_extraction SET text='altered' WHERE id=?", (ids[1],))
    (downgraded,) = (await client.report(job))["claims"]
    assert downgraded["status"] == "unverified"
    assert downgraded["evidence"] == []
    damaged = await client.report(job)
    with pytest.raises(ResearchIntegrityError, match="damaged evidence"):
        await client.validate_report(job, draft_sha256=damaged["report_sha256"])


async def test_keyed_claim_reuses_the_original_verdict_after_evidence_expires(tmp_path, monkeypatch):
    from llmcore.research import api

    config = _config()
    config["research"]["max_source_age_s"] = 30
    client = ResearchClient.from_config(tmp_path, config, transport=ResearchSite())
    second = ResearchClient.from_config(tmp_path, config, transport=ResearchSite())
    try:
        job = client.create_job((TaskSpec("fetch", SITE + "/guide"),))
        assert await client.run(job) == "completed"
        [source] = (await client.report(job))["sources"]
        fetched = datetime.fromisoformat(source["fetched_at"])
        now = fetched + timedelta(seconds=1)

        class Clock(datetime):
            @classmethod
            def now(cls, tz):
                return now.astimezone(tz)

        monkeypatch.setattr(api, "datetime", Clock)
        ids = source["snapshot_id"], source["extraction_id"]
        [quote] = await client.find_in_snapshot(*ids, "The default concurrency is four.")
        [name] = await client.find_in_snapshot(*ids, "Research fixture")
        draft = ClaimDraft("fixture", "concurrency", "Defaults to four", (quote,))
        binding = EntityBinding(draft.entity_id, (name,))
        request = "claim-operator-1"
        left, right = await asyncio.gather(
            client.propose_claim(job, draft, binding, request_id=request),
            second.propose_claim(job, draft, binding, request_id=request),
        )
        assert left == right and left[1].verified
        saved = client.ledger.events(job)
        assert [event.kind for event in saved].count("claim.checked") == 1
        assert [event.kind for event in saved].count("claim.submitted") == 1

        now = fetched + timedelta(seconds=31)
        assert (await second.read_claim(job, left[0]))["claim"]["status"] == "unverified"
        assert await second.claim_submission(job, request) == left
        assert await second.propose_claim(job, draft, binding, request_id=request) == left
        changed = ClaimDraft(draft.entity_id, draft.feature_key, "Defaults to five", draft.evidence)
        with pytest.raises(JobStateError, match="different inputs"):
            await second.propose_claim(job, changed, binding, request_id=request)
        assert client.ledger.events(job) == saved
    finally:
        await client.aclose()
        await second.aclose()


async def test_contested_claim_survives_publication_and_downgrades_when_one_source_changes(tmp_path):
    class OpposingSources(ResearchSite):
        other_body = BODY.replace(b"four", b"five")

        async def request(self, request):
            response = await super().request(request)
            if request.url.path == "/guide2":
                return TransportResponse(200, response.headers, self.other_body)
            return response

    site = OpposingSources()
    client = ResearchClient.from_config(tmp_path, _config(), transport=site)
    try:
        job = client.create_job(tuple(TaskSpec("fetch", SITE + path) for path in ("/guide", "/guide2")))
        assert await client.run(job) == "completed"
        report = await client.report(job)
        sources = {row["url"]: (row["snapshot_id"], row["extraction_id"]) for row in report["sources"]}
        left, right = sources[SITE + "/guide"], sources[SITE + "/guide2"]
        [affirmative] = await client.find_in_snapshot(*left, "concurrency is four")
        [opposition] = await client.find_in_snapshot(*right, "concurrency is five")
        [left_name] = await client.find_in_snapshot(*left, "Research fixture")
        [right_name] = await client.find_in_snapshot(*right, "Research fixture")
        entity = EntityBinding("research-fixture", (left_name, right_name))
        draft = ClaimDraft(
            entity.entity_id, "concurrency", "Concurrency defaults to four",
            (ClaimEvidence(affirmative, "supports"), ClaimEvidence(opposition, "contradicts")),
            status="contested",
        )
        claim_id, check = await client.propose_claim(job, draft, entity)
        assert check.status == "contested" and check.issues == ()
        page = await client.read_report_page(job, "claims", limit=1)
        [claim] = page.items
        assert [row["stance"] for row in claim["evidence"]] == ["supports", "contradicts"]
        assert [row["anchor"]["snapshot_id"] for row in claim["evidence"]] == [left[0], right[0]]
        assert (await client.read_claim(job, claim_id)) == {
            "job_id": job, "job_status": "completed", "claim": claim,
        }
        different_job = client.create_job((TaskSpec("fetch", SITE + "/guide"),))
        with pytest.raises(JobStateError, match="claim does not exist for this job"):
            await client.read_claim(different_job, claim_id)
        digest = (await client.report(job))["report_sha256"]
        await client.validate_report(job, draft_sha256=digest)
        publication = await client.publish_report(job, approval=ReportApproval(digest, "fixture-operator"))
        assert publication["report"]["claims"][0]["status"] == "contested"
        markdown = render_report_markdown(publication)
        assert "> concurrency is four" in markdown and "> concurrency is five" in markdown

        await client.propose_claim(job, ClaimDraft("fixture", "other", "Unverified finding", (), "unverified"), None)
        assert (await client.read_claim(job, claim_id))["claim"] == claim

        site.other_body = BODY.replace(b"four", b"six")
        await client.revalidate_source(right[0])
        live = (await client.read_claim(job, claim_id))["claim"]
        assert live["status"] == "unverified"
        assert any(issue["code"] == "stale_source" for issue in live["issues"])
        assert live["evidence"] == []
        saved = await client.read_published_report(job, digest)
        assert saved == publication
        assert render_report_markdown(saved) == markdown
    finally:
        await client.aclose()


async def test_validate_report_retains_the_reviewed_draft_across_reopen(tmp_path):
    transport = ResearchSite()
    client = ResearchClient.from_config(tmp_path, _config(), transport=transport)
    reader = ResearchClient.from_config(tmp_path, _config(), transport=transport)
    job = client.create_job((TaskSpec("fetch", SITE + "/guide"),))
    try:
        assert await client.run(job) == "completed"
        [source] = (await client.report(job))["sources"]
        sid = source["snapshot_id"]
        [quote] = await client.find_in_snapshot(sid, source["extraction_id"], "concurrency is four")
        [name] = await client.find_in_snapshot(sid, source["extraction_id"], "Research fixture")
        binding = EntityBinding("fixture", (name,))
        await client.propose_claim(job, ClaimDraft("fixture", "concurrency", "Four", (quote,)), binding)
        await client.propose_claim(job, ClaimDraft("fixture", "retry", "Retry limit unknown", (), "unverified"), None)
        await client.propose_claim(
            job, ClaimDraft("fixture", "streaming", "Streaming unseen", (), "not_observed", (sid,)), None,
        )

        draft = await client.report(job)
        digest = draft.pop("report_sha256")
        receipt, retried = await asyncio.gather(
            client.validate_report(job, draft_sha256=digest), reader.validate_report(job, draft_sha256=digest),
        )
        assert receipt == retried
        assert receipt["report_status"] == "validated"
        assert receipt["report_sha256"] == digest
        assert receipt["report"] == json.loads(json.dumps(draft))
        support, uncertain, scoped = receipt["report"]["claims"]
        assert support["evidence"][0]["exact"] == "concurrency is four"
        assert uncertain["status"] == "unverified" and uncertain["evidence"] == []
        assert scoped["status"] == "not_observed" and scoped["examined_source_ids"] == [sid]
        assert receipt["report"]["disclosure_summary"]["source_fetchers"] == ["host_direct"]
        assert receipt["report"]["usage"]["metered_attempts"] == 0

        await client.propose_claim(job, ClaimDraft("fixture", "more", "Unknown", (), "unverified"), None)
        with pytest.raises(JobStateError, match="Review the latest draft"):
            await reader.validate_report(job, draft_sha256=digest)
        other = client.create_job((TaskSpec("fetch", SITE + "/guide2"),))
        with pytest.raises(JobStateError, match="does not exist for this job"):
            await reader.read_validated_report(other, digest)
        assert await reader.read_validated_report(job, digest) == receipt
        assert transport.requests == ["/robots.txt", "/guide"]
        with closing(sqlite3.connect(client.ledger.path)) as db, db:
            db.execute("UPDATE report_validation SET report='{}' WHERE job_id=?", (job,))
        with pytest.raises(ResearchIntegrityError, match="does not match"):
            await reader.read_validated_report(job, digest)
    finally:
        await client.aclose()
        await reader.aclose()


async def test_validate_report_fences_cancelled_jobs_and_concurrent_claims(tmp_path, monkeypatch):
    client = ResearchClient.from_config(tmp_path, _config(), transport=ResearchSite())
    try:
        cancelled = client.create_job((TaskSpec("fetch", SITE + "/guide"),))
        await client.cancel(cancelled)
        draft = await client.report(cancelled)
        with pytest.raises(JobStateError, match="Only a completed research job"):
            await client.validate_report(cancelled, draft_sha256=draft["report_sha256"])

        job = client.create_job((TaskSpec("fetch", SITE + "/guide"),))
        assert await client.run(job) == "completed"
        draft = await client.report(job)
        materialize = client._materialize_report_rows

        async def add_claim(section, *args):
            if section == "claims":
                await client.propose_claim(
                    job, ClaimDraft("fixture", "added", "Unknown", (), "unverified"), None,
                )
            return await materialize(section, *args)

        monkeypatch.setattr(client, "_materialize_report_rows", add_claim)
        with pytest.raises(JobStateError, match="Review the latest draft"):
            await client.validate_report(job, draft_sha256=draft["report_sha256"])
        with pytest.raises(JobStateError, match="does not exist for this job"):
            await client.read_validated_report(job, draft["report_sha256"])
    finally:
        await client.aclose()


async def test_publish_report_requires_validation_and_retains_the_first_approval(tmp_path):
    transport = ResearchSite()
    config = _config()
    config["research"]["max_quote_chars"] = 12
    client = ResearchClient.from_config(tmp_path, config, transport=transport)
    reader = ResearchClient.from_config(tmp_path, config, transport=transport)
    try:
        job = client.create_job((TaskSpec("fetch", SITE + "/guide"),))
        assert await client.run(job) == "completed"
        [source] = (await client.report(job))["sources"]
        ids = source["snapshot_id"], source["extraction_id"]
        [quote] = await client.find_in_snapshot(*ids, "four")
        [name] = await client.find_in_snapshot(*ids, "Research fixture")
        _, claim_check = await client.propose_claim(
            job, ClaimDraft("fixture", "concurrency", "Defaults to four", (quote,)),
            EntityBinding("fixture", (name,)),
        )
        assert claim_check.verified
        draft = await client.report(job)
        digest = draft["report_sha256"]
        approval = ReportApproval(digest, "operator")
        with pytest.raises(ValueError, match="operator name"):
            ReportApproval(digest, " ")
        with pytest.raises(JobStateError, match="Validated research report does not exist"):
            await client.publish_report(job, approval=approval)
        validation = await client.validate_report(job, draft_sha256=digest)
        with pytest.raises(JobStateError, match="Published research report does not exist"):
            await reader.read_published_report(job, digest)
        publication, concurrent = await asyncio.gather(
            client.publish_report(job, approval=approval),
            reader.publish_report(job, approval=ReportApproval(digest, "reviewer")),
        )
        assert publication == concurrent
        assert publication["report_status"] == "published"
        assert publication["approval"]["approved_by"] in {"operator", "reviewer"}
        assert publication["approval"]["report_sha256"] == digest
        assert publication["report"] == validation["report"]
        assert (await client.report(job))["report_sha256"] == digest
        [exported_quote] = publication["report"]["claims"][0]["evidence"]
        assert exported_quote["exact"] == quote.exact
        assert exported_quote["quote_sha256"] == quote.quote_sha256
        assert len(quote.prefix) > len(exported_quote["prefix"])
        assert len(exported_quote["prefix"] + exported_quote["exact"] + exported_quote["suffix"]) == 12
        assert "The default concurrency is four." not in json.dumps(publication)

        await client.propose_claim(job, ClaimDraft("fixture", "more", "Unknown", (), "unverified"), None)
        reopened = await reader.read_published_report(job, digest)
        assert json.dumps(reopened) == json.dumps(publication)
        assert await reader.publish_report(job, approval=approval) == publication
        assert transport.requests == ["/robots.txt", "/guide"]
        with closing(sqlite3.connect(client.ledger.path)) as db, db:
            db.execute("UPDATE report_publication SET approval='{}' WHERE job_id=?", (job,))
        with pytest.raises(ResearchIntegrityError, match="approval does not match"):
            await reader.read_published_report(job, digest)
    finally:
        await client.aclose()
        await reader.aclose()


async def test_publish_report_fences_superseded_drafts_and_concurrent_claims(tmp_path, monkeypatch):
    client = ResearchClient.from_config(tmp_path, _config(), transport=ResearchSite())
    try:
        job = client.create_job((TaskSpec("fetch", SITE + "/guide"),))
        assert await client.run(job) == "completed"
        digest = (await client.report(job))["report_sha256"]
        await client.validate_report(job, draft_sha256=digest)
        await client.propose_claim(job, ClaimDraft("fixture", "added", "Unknown", (), "unverified"), None)
        with pytest.raises(JobStateError, match="before publishing"):
            await client.publish_report(job, approval=ReportApproval(digest, "operator"))

        digest = (await client.report(job))["report_sha256"]
        await client.validate_report(job, draft_sha256=digest)
        materialize = client._materialize_report_rows

        async def add_claim(section, *args):
            if section == "claims":
                await client.propose_claim(
                    job, ClaimDraft("fixture", "concurrent", "Unknown", (), "unverified"), None,
                )
            return await materialize(section, *args)

        monkeypatch.setattr(client, "_materialize_report_rows", add_claim)
        with pytest.raises(JobStateError, match="Review the latest draft"):
            await client.publish_report(job, approval=ReportApproval(digest, "operator"))
        with pytest.raises(JobStateError, match="Published research report does not exist"):
            await client.read_published_report(job, digest)
    finally:
        await client.aclose()


async def test_source_change_downgrades_live_report_but_preserves_archived_quote(tmp_path):
    class Changed(ResearchSite):
        async def request(self, request):
            if request.url.path == "/robots.txt":
                return TransportResponse(404, ())
            return TransportResponse(200, (("Content-Type", "text/markdown"),), BODY.replace(b"four.", b"five."))

    client = ResearchClient.from_config(tmp_path, _config(), transport=ResearchSite())
    job = client.create_job((TaskSpec("fetch", SITE + "/guide"),))
    assert await client.run(job) == "completed"
    [source] = (await client.report(job))["sources"]
    ids = source["snapshot_id"], source["extraction_id"]
    [finding] = await client.find_in_snapshot(*ids, "The default concurrency is four.")
    [name] = await client.find_in_snapshot(*ids, "Research fixture")
    draft = ClaimDraft("research-fixture", "concurrency", "Defaults to four", (finding,))
    _, verdict = await client.propose_claim(job, draft, EntityBinding(draft.entity_id, (name,)))
    assert verdict.verified
    original_page = await client.read_report_page(job, "sources", limit=1)

    reopened = ResearchClient.from_config(tmp_path, _config(), transport=Changed())
    checked = await reopened.revalidate_source(ids[0])
    assert checked.receipt.outcome == "changed"
    assert checked.current is not None and "five." in checked.current.extraction.text
    assert await reopened.verify_citation(finding)
    with pytest.raises(JobStateError, match="Research report changed"):
        await client.read_report_page(job, "sources", limit=1, revision=original_page.revision)
    report = await client.report(job)
    [reported] = report["sources"]
    assert reported["snapshot_id"] == ids[0] and reported["revalidation"]["outcome"] == "changed"
    [claim] = report["claims"]
    assert claim["status"] == "unverified" and not claim["evidence"]

    current_ids = checked.receipt.new_snapshot_id, checked.current.extraction.extraction.extraction_id
    [replacement] = await reopened.find_in_snapshot(*current_ids, "The default concurrency is five.")
    [current_name] = await reopened.find_in_snapshot(*current_ids, "Research fixture")
    new_draft = ClaimDraft(draft.entity_id, draft.feature_key, "Defaults to five", (replacement,))
    new_entity = EntityBinding(draft.entity_id, (current_name,))
    _, premature = await reopened.propose_claim(job, new_draft, new_entity)
    assert not premature.verified

    receipt_id = checked.receipt.revalidation_id
    another_job = reopened.create_job((TaskSpec("fetch", SITE + "/guide2"),))
    with pytest.raises(JobStateError, match="original snapshot was not admitted"):
        await reopened.admit_revalidated_source(another_job, ids[0], receipt_id)
    with pytest.raises(JobStateError, match="latest complete revalidation"):
        await reopened.admit_revalidated_source(job, ids[0], "0" * 64)

    stricter_config = _config()
    stricter_config["research"]["fetch"]["max_bytes"] = 10
    restricted = ResearchClient.from_config(tmp_path, stricter_config, transport=Changed())
    try:
        with pytest.raises(JobStateError, match="current fetch policy"):
            await restricted.admit_revalidated_source(job, ids[0], receipt_id)
    finally:
        await restricted.aclose()

    admitted, repeated = await asyncio.gather(
        reopened.admit_revalidated_source(job, ids[0], receipt_id),
        reopened.admit_revalidated_source(job, ids[0], receipt_id),
    )
    assert admitted == repeated
    assert admitted["snapshot_id"] == current_ids[0] and admitted["revalidated_from"] == ids[0]
    assert sum(event.kind == "source.readmitted" for event in reopened.ledger.events(job)) == 1
    _, current_verdict = await reopened.propose_claim(job, new_draft, new_entity)
    assert current_verdict.verified
    revised = await reopened.report(job)
    assert {row["snapshot_id"] for row in revised["sources"]} == {ids[0], current_ids[0]}
    verified = [row for row in revised["claims"] if row["status"] == "supported"]
    assert verified and all(row["evidence"][0]["snapshot_id"] == current_ids[0] for row in verified)
    assert await reopened.verify_citation(finding)


@pytest.mark.parametrize(("case", "outcome"), [
    ("same_offset", "still_present"), ("moved", "moved"), ("duplicate", "ambiguous"),
    ("changed_quote", "gone"), ("gone_source", "gone"), ("partial", "unconfirmed"),
    ("unsupported", "unconfirmed"), ("validated", "still_present"),
])
async def test_recheck_citation_uses_exact_archived_revalidation(tmp_path, case, outcome):
    quote = "The default concurrency is four."
    old = f"# 🧭 Guide\n{quote}\n".encode()
    headers = (("Content-Type", "text/markdown"), ("ETag", '"original"'))

    class Versions(ResearchSite):
        response = TransportResponse(200, headers, old)

        async def request(self, request):
            self.requests.append(request.url.path)
            return TransportResponse(404, ()) if request.url.path == "/robots.txt" else self.response

    site = Versions()
    client = ResearchClient.from_config(tmp_path, _config(), transport=site)
    source = await client.fetch(FetchRequest(SITE + "/guide"))
    sid, eid = source.snapshot.snapshot_id, source.extraction.extraction.extraction_id
    [anchor] = await client.find_verified_citations(sid, eid, quote)
    changed = (("Content-Type", "text/markdown"), ("ETag", '"changed"'))
    site.response = {
        "same_offset": TransportResponse(200, changed, old + b"Appendix\n"),
        "moved": TransportResponse(200, changed, b"# New introduction\n\n" + old),
        "duplicate": TransportResponse(200, changed, old + quote.encode()),
        "changed_quote": TransportResponse(200, changed, old.replace(b"four", b"five")),
        "gone_source": TransportResponse(410, ()),
        "partial": TransportResponse(200, changed, old, truncated=True),
        "unsupported": TransportResponse(200, (("Content-Type", "application/pdf"),), b"%PDF"),
        "validated": TransportResponse(304, (("ETag", '"original"'),)),
    }[case]
    receipt = (await client.revalidate_source(sid)).receipt
    args = (sid, eid, anchor.text_start, anchor.text_end, anchor.quote_sha256, receipt.revalidation_id)
    if case == "moved":
        site.response = TransportResponse(404, ())
        newer = (await client.revalidate_source(sid)).receipt
        assert newer.outcome == "gone"
    before = list(site.requests)
    reopened = ResearchClient.from_config(tmp_path, _config(), transport=site)
    result = await reopened.recheck_citation(*args)
    assert result.revalidation_id == receipt.revalidation_id and result.outcome == outcome
    assert result.original.exact == quote and result.original.snapshot_id == sid
    assert await reopened.verify_citation(anchor)
    if outcome in {"still_present", "moved"}:
        assert result.citation is not None and await reopened.verify_citation(result.citation)
        assert result.citation.snapshot_id == (receipt.new_snapshot_id or sid)
        assert (result.citation.text_start != anchor.text_start) is (outcome == "moved")
        assert result.citation.byte_spans[0][0] > result.citation.text_start
    else:
        assert result.citation is None
    if case == "moved":
        with pytest.raises(ValueError, match="quote digest"):
            await reopened.recheck_citation(*args[:4], "0" * 64, args[-1])
        with pytest.raises(JobStateError, match="No matching revalidation"):
            await reopened.recheck_citation(receipt.new_snapshot_id, *args[1:])
    assert before == site.requests


async def test_report_pages_reopen_one_verified_source_at_a_time(tmp_path, monkeypatch):
    config = _config()
    client = ResearchClient.from_config(tmp_path, config, transport=ResearchSite())
    job = client.create_job((TaskSpec("fetch", SITE + "/guide"), TaskSpec("fetch", SITE + "/guide2")))
    assert await client.run(job) == "completed"
    expected = await client.report(job)
    first = await client.read_report_page(job, "sources", limit=1)
    assert first.total == 2 and first.next_start == 1
    await client.aclose()

    transport = ResearchSite()
    reopened = ResearchClient.from_config(tmp_path, config, transport=transport)
    get_snapshot = AsyncMock(wraps=reopened.store.get)
    monkeypatch.setattr(reopened.store, "get", get_snapshot)
    try:
        second = await reopened.read_report_page(job, "sources", limit=1, start=1, revision=first.revision)
        assert second.job_status == "completed" and second.revision == first.revision
        assert second.next_start is None and list(first.items + second.items) == expected["sources"]
        get_snapshot.assert_awaited_once_with(expected["sources"][1]["snapshot_id"])
        for section in REPORT_SECTIONS[1:]:
            page = await reopened.read_report_page(job, section, limit=50, revision=first.revision)
            assert list(page.items) == expected[section] and page.next_start is None
        assert not transport.requests

        with pytest.raises(ValueError, match="requires the previous page"):
            await reopened.read_report_page(job, "sources", start=1, limit=1)
        with pytest.raises(ValueError, match="outside the section"):
            await reopened.read_report_page(job, "sources", start=2, limit=1, revision=first.revision)
        with pytest.raises(ValueError, match="both integers"):
            await reopened.read_report_page(job, "sources", start=True, limit=1)
        await reopened.propose_claim(job, ClaimDraft("fixture", "new", "New finding", (), status="unverified"), None)
        with pytest.raises(JobStateError, match="Research report changed"):
            await reopened.read_report_page(job, "sources", start=1, limit=1, revision=first.revision)
        fresh = await reopened.read_report_page(job, "claims", limit=1)
        assert fresh.revision != first.revision and fresh.total == 1
        assert fresh.items[0]["status"] == "unverified"

        with closing(sqlite3.connect(reopened.ledger.path)) as db, db:
            db.execute("UPDATE event SET payload='{}' WHERE job_id=? AND sequence=1", (job,))
        with pytest.raises(ResearchIntegrityError):
            await reopened.read_report_page(job, "leads", limit=1)
    finally:
        await reopened.aclose()


@pytest.mark.parametrize("change", ["expiry", "profile", "expiry_during_page"])
async def test_report_revision_tracks_claim_freshness_and_verification_policy(tmp_path, monkeypatch, change):
    from llmcore.research import api

    config = _config()
    config["research"]["max_source_age_s"] = 30
    site = ResearchSite()
    client = ResearchClient.from_config(tmp_path, config, transport=site)
    job = client.create_job((TaskSpec("fetch", SITE + "/guide"),))
    assert await client.run(job) == "completed"
    [source] = (await client.report(job))["sources"]
    fetched = datetime.fromisoformat(source["fetched_at"])
    now = fetched + timedelta(seconds=1)

    class Clock(datetime):
        @classmethod
        def now(cls, tz):
            return now.astimezone(tz)

    monkeypatch.setattr(api, "datetime", Clock)
    ids = source["snapshot_id"], source["extraction_id"]
    [quote] = await client.find_in_snapshot(*ids, "The default concurrency is four.")
    [name] = await client.find_in_snapshot(*ids, "Research fixture")
    binding = EntityBinding("fixture", (name,))
    for key in ("first", "second"):
        _, check = await client.propose_claim(job, ClaimDraft("fixture", key, key, (quote,)), binding)
        assert check.verified
    first = await client.read_report_page(job, "claims", limit=1)
    assert first.next_start == 1 and first.items[0]["status"] == "supported"
    now = fetched + timedelta(seconds=15)
    still_fresh = await client.read_report_page(job, "claims", start=1, limit=1, revision=first.revision)
    assert still_fresh.items[0]["status"] == "supported" and still_fresh.revision == first.revision

    reader = client
    if change == "expiry":
        approved_digest = (await client.report(job))["report_sha256"]
        await client.validate_report(job, draft_sha256=approved_digest)
    if change == "profile":
        config["research"]["max_quote_chars"] = 5
        reader = ResearchClient.from_config(tmp_path, config, transport=site)
    elif change == "expiry_during_page":
        materialize = client._materialize_report_rows

        async def expire(*args, **kwargs):
            nonlocal now
            now = fetched + timedelta(seconds=31)
            return await materialize(*args, **kwargs)

        monkeypatch.setattr(client, "_materialize_report_rows", expire)
    else:
        now = fetched + timedelta(seconds=31)
    try:
        with pytest.raises(JobStateError, match="Research report changed"):
            await reader.read_report_page(job, "claims", start=1, limit=1, revision=first.revision)
        if change == "expiry_during_page":
            now = fetched + timedelta(seconds=15)
            render_claim = reader._report_claim

            async def expire_claim(*args):
                nonlocal now
                claim = await render_claim(*args)
                now = fetched + timedelta(seconds=31)
                return claim

            monkeypatch.setattr(reader, "_report_claim", expire_claim)
            with pytest.raises(JobStateError, match="claim evidence changed while reading"):
                await reader.read_claim(job, first.items[0]["claim_id"])
        if change == "expiry":
            with pytest.raises(JobStateError, match="before publishing"):
                await reader.publish_report(job, approval=ReportApproval(approved_digest, "operator"))
        changed = await reader.read_report_page(job, "claims", limit=2)
        assert changed.revision != first.revision
        assert [item["status"] for item in changed.items] == ["unverified", "unverified"]
        assert all(not item["evidence"] for item in changed.items)
        assert site.requests == ["/robots.txt", "/guide"]
    finally:
        await reader.aclose()
        if reader is not client:
            await client.aclose()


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
    await asyncio.wait_for(transport.started.wait(), timeout=10)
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


@pytest.mark.parametrize("outcome", ["complete", "renew", "cancel", "expire"])
async def test_research_lease_observation_survives_a_real_sqlite_lock(tmp_path, monkeypatch, outcome):
    class HeldSite(ResearchSite):
        def __init__(self):
            super().__init__()
            self.started, self.release, self.stopped = asyncio.Event(), asyncio.Event(), asyncio.Event()

        async def request(self, request: TransportRequest) -> TransportResponse:
            if request.url.path == "/robots.txt":
                return await super().request(request)
            self.started.set()
            try:
                await self.release.wait()
                return await super().request(request)
            finally:
                self.stopped.set()

    transport = HeldSite()
    lease_s = 0.18 if outcome == "renew" else 10.0
    client = ResearchClient(
        tmp_path, transport=transport, parallelism=1,
        fetch_policy=FetchPolicy(allowed_hosts=(HOST,), min_origin_interval_s=0),
        lease_s=lease_s, cancel_poll_s=0.02, sqlite_timeout_s=0.025,
    )
    control = ResearchLedger(tmp_path) if outcome == "cancel" else None
    now = 100.0
    monkeypatch.setattr(client.ledger, "_clock", lambda: now)
    observed_busy, verified_again = asyncio.Event(), asyncio.Event()
    renewal_busy, renewed = asyncio.Event(), asyncio.Event()
    errors = []
    loop = asyncio.get_running_loop()
    check = client.ledger.check_lease
    heartbeat = client.ledger.heartbeat

    def observe(lease):
        try:
            check(lease)
        except sqlite3.OperationalError as exc:
            errors.append(exc.sqlite_errorcode)
            loop.call_soon_threadsafe(observed_busy.set)
            raise
        else:
            if errors:
                loop.call_soon_threadsafe(verified_again.set)

    monkeypatch.setattr(client.ledger, "check_lease", observe)

    def renew(lease):
        try:
            expires_at = heartbeat(lease)
        except sqlite3.OperationalError as exc:
            errors.append(exc.sqlite_errorcode)
            loop.call_soon_threadsafe(observed_busy.set)
            loop.call_soon_threadsafe(renewal_busy.set)
            raise
        loop.call_soon_threadsafe(renewed.set)
        return expires_at

    monkeypatch.setattr(client.ledger, "heartbeat", renew)
    job = client.create_job((TaskSpec("fetch", SITE + "/guide"),))
    run = asyncio.create_task(client.run(job))
    try:
        await asyncio.wait_for(transport.started.wait(), 15)
        with closing(sqlite3.connect(client.ledger.path)) as lock:
            lock.execute("PRAGMA locking_mode=EXCLUSIVE").fetchone()
            lock.execute("BEGIN EXCLUSIVE")
            await asyncio.wait_for(observed_busy.wait(), 5)
            assert errors[0] & 0xFF == sqlite3.SQLITE_BUSY
            if outcome == "expire":
                now += 11.0
                await asyncio.wait_for(transport.stopped.wait(), 5)
            elif outcome == "renew":
                await asyncio.wait_for(renewal_busy.wait(), 5)
                renewed.clear()
                now += lease_s / 2
        if outcome == "complete":
            confirmed = asyncio.create_task(verified_again.wait())
            try:
                done, _ = await asyncio.wait((run, confirmed), timeout=5, return_when=asyncio.FIRST_COMPLETED)
                if run in done:
                    await run
                assert confirmed in done
            finally:
                confirmed.cancel()
                await asyncio.gather(confirmed, return_exceptions=True)
            transport.release.set()
        elif outcome == "renew":
            await asyncio.wait_for(renewed.wait(), 5)
            now += 0.75 * lease_s
            transport.release.set()
        elif outcome == "cancel":
            await asyncio.to_thread(control.cancel, job)
        state = await asyncio.wait_for(run, 15)
        assert state == {"complete": "completed", "renew": "completed", "cancel": "cancelled", "expire": "running"}[outcome]
        assert transport.stopped.is_set()
        expected = ["/robots.txt", "/guide"] if outcome in {"complete", "renew"} else ["/robots.txt"]
        assert transport.requests == expected
        events = [event.kind for event in client.ledger.events(job)]
        assert events.count("fetch.attempted") == 1
        if outcome == "expire":
            assert (await client.job_progress(job)).task_counts["expired_leases"] == 1
    finally:
        transport.release.set()
        await asyncio.gather(run, return_exceptions=True)
        await client.aclose()


@pytest.mark.parametrize("cancel_initiator", [False, True])
async def test_concurrent_research_jobs_share_a_fetch_and_keep_separate_effects(tmp_path, monkeypatch, cancel_initiator):
    class SharedSource(ResearchSite):
        def __init__(self):
            super().__init__()
            self.started, self.release = asyncio.Event(), asyncio.Event()
            self.interrupted = 0

        async def request(self, request):
            if request.url.path == "/guide":
                self.started.set()
                try:
                    await self.release.wait()
                except asyncio.CancelledError:
                    self.interrupted += 1
                    raise
            return await super().request(request)

    site = SharedSource()
    config = _config()
    client = ResearchClient.from_config(tmp_path, config, transport=site)
    job_a = client.create_job((TaskSpec("fetch", SITE + "/guide"),))
    job_b = client.create_job((TaskSpec("fetch", SITE + "/guide#section"),))
    joined = asyncio.Event()
    original_lookup = client.store.get_fetch_effect

    async def observe_lookup(effect_id):
        record = await original_lookup(effect_id)
        if effect_id == f"{job_b}:0":
            joined.set()
        return record

    monkeypatch.setattr(client.store, "get_fetch_effect", observe_lookup)
    left = asyncio.create_task(client.run(job_a))
    right = None
    try:
        await asyncio.wait_for(site.started.wait(), 10)
        right = asyncio.create_task(client.run(job_b))
        await asyncio.wait_for(joined.wait(), 10)
        if cancel_initiator:
            await client.cancel(job_a)
            assert await asyncio.wait_for(left, 10) == "cancelled"
        site.release.set()
        assert await asyncio.wait_for(right, 10) == "completed"
        if not cancel_initiator:
            assert await asyncio.wait_for(left, 10) == "completed"
        assert site.requests == ["/robots.txt", "/guide"] and site.interrupted == 0

        [right_source] = (await client.report(job_b))["sources"]
        right_effect = await client.store.get_fetch_effect(f"{job_b}:0")
        assert right_effect.snapshot.snapshot_id == right_source["snapshot_id"]
        left_effect = await client.store.get_fetch_effect(f"{job_a}:0")
        if cancel_initiator:
            assert left_effect is None and (await client.report(job_a))["sources"] == []
        else:
            [left_source] = (await client.report(job_a))["sources"]
            assert left_effect == right_effect and left_source == right_source

        later = client.create_job((TaskSpec("fetch", SITE + "/guide"),))
        assert await client.run(later) == "completed"
        assert site.requests == ["/robots.txt", "/guide", "/guide"]
    finally:
        site.release.set()
        await asyncio.gather(left, *((right,) if right is not None else ()), return_exceptions=True)
        await client.aclose()


@respx.mock
@pytest.mark.parametrize("stop", ["complete", "pause", "cancel"])
async def test_research_refills_a_slot_with_discovered_sources_before_slow_fetch_finishes(
    tmp_path, monkeypatch, stop,
):
    slow = "slow.source.example"
    fast = "fast.source.example"
    search = respx.get(host="discovery.example", path="/search").mock(
        return_value=httpx.Response(200, json={"results": [
            {"url": f"https://{fast}/one"},
            {"url": f"https://{fast}/two"},
            {"url": f"https://{fast}/two#duplicate"},
            {"url": f"https://{fast}/three"},
        ]}),
    )

    class SplitOrigin:
        def __init__(self):
            self.requests = []
            self.active = set()
            self.held = {name: asyncio.Event() for name in ("/slow", "/two")}
            self.started = {name: asyncio.Event() for name in ("/slow", "/two", "/three")}

        async def resolve(self, hostname, port):
            assert hostname in {slow, fast} and port == 443
            return ("93.184.216.34",)

        async def request(self, request):
            name = request.url.path
            if name == "/robots.txt":
                return TransportResponse(404, ())
            assert name not in self.requests
            self.requests.append(name)
            self.active.add(name)
            try:
                assert len(self.active) <= 2
                if name in self.started:
                    self.started[name].set()
                if name in self.held:
                    await self.held[name].wait()
                return TransportResponse(200, (("Content-Type", "text/markdown"),), BODY)
            finally:
                self.active.remove(name)

    transport = SplitOrigin()
    config = _config()
    config["research"].update(task_limit=5, parallelism=2)
    config["research"]["fetch"].update(
        allowed_hosts=[slow, fast], global_concurrency=2, deadline_s=90,
    )
    checkpoint_timeout = 25
    client = ResearchClient.from_config(tmp_path, config, transport=transport)
    loop = asyncio.get_running_loop()
    last_source_settled = asyncio.Event()
    finish = client.ledger.finish

    def observe_finish(lease, *args, **kwargs):
        finish(lease, *args, **kwargs)
        if lease.ordinal == 4:
            loop.call_soon_threadsafe(last_source_settled.set)

    monkeypatch.setattr(client.ledger, "finish", observe_finish)
    job = client.create_job((TaskSpec("fetch", f"https://{slow}/slow"), TaskSpec("search", "sources")))
    run = asyncio.create_task(client.run(job))
    try:
        await asyncio.wait_for(transport.started["/slow"].wait(), timeout=checkpoint_timeout)
        await asyncio.wait_for(transport.started["/two"].wait(), timeout=checkpoint_timeout)
        assert transport.active == {"/slow", "/two"}
        assert (await client.job_progress(job)).task_counts == {
            "succeeded": 2, "active_leases": 2, "pending": 1, "expired_leases": 0,
            "failed": 0, "cancelled": 0,
        }
        if stop == "cancel":
            await client.cancel(job)
            assert await asyncio.wait_for(run, timeout=checkpoint_timeout) == "cancelled"
            assert not transport.active and "/three" not in transport.requests
        elif stop == "pause":
            await client.pause(job)
            for release in transport.held.values():
                release.set()
            assert await asyncio.wait_for(run, timeout=checkpoint_timeout) == "paused"
            assert "/three" not in transport.requests
            assert (await client.resume(job)).job_status == "completed"
        else:
            transport.held["/two"].set()
            await asyncio.wait_for(transport.started["/three"].wait(), timeout=checkpoint_timeout)
            await asyncio.wait_for(last_source_settled.wait(), timeout=checkpoint_timeout)
            assert (await client.job_progress(job)).task_counts["succeeded"] == 4
            assert "/slow" in transport.active
            transport.held["/slow"].set()
            assert await asyncio.wait_for(run, timeout=checkpoint_timeout) == "completed"
        assert search.call_count == 1
        events = [event for event in client.ledger.events(job) if event.kind == "fetch.attempted"]
        assert sorted(event.payload["ordinal"] for event in events) == ([0, 2, 3] if stop == "cancel" else [0, 2, 3, 4])
    finally:
        for release in transport.held.values():
            release.set()
        try:
            await asyncio.wait_for(run, timeout=checkpoint_timeout)
        finally:
            await client.aclose()
