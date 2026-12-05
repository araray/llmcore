"""Check recovery and ownership fencing for research jobs."""

import sqlite3
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing

import pytest

from llmcore.research.errors import ResearchIntegrityError
from llmcore.research.ledger import JobStateError, ResearchLedger, TaskSpec
from llmcore.research.policy import FetchPolicy


def test_expired_free_attempt_can_restart_with_a_new_lease(tmp_path):
    now = 5.0
    ledger = ResearchLedger(tmp_path, lease_s=2, clock=lambda: now)
    policy = FetchPolicy(allowed_hosts=("PUBLIC.example",), max_bytes=100)
    job = ledger.create(
        (TaskSpec("fetch", "https://public.example/"), TaskSpec("search", "second")),
        policy=policy,
    )
    first = ledger.claim(job, "worker-1")
    ledger.begin(first)
    now = 6.0
    assert ledger.heartbeat(first) == 8.0
    ledger.pause(job)
    assert ledger.claim(job, "worker-2") is None
    ledger.resume(job)
    second = ledger.claim(job, "worker-2")
    assert second.ordinal == 1
    ledger.begin(second)
    ledger.finish(second, {"hits": ["https://public.example/"]})
    now = 8.5

    reopened = ResearchLedger(tmp_path, lease_s=2, clock=lambda: now)
    assert reopened.policy(job) == policy
    retry = reopened.claim(job, "worker-3")
    assert retry.task == first.task
    assert retry.token != first.token
    with pytest.raises(JobStateError, match="no longer owned"):
        ledger.finish(first, {"snapshot_id": "unconfirmed"})
    reopened.begin(retry)
    reopened.finish(retry, {"snapshot_id": "confirmed"})
    assert reopened.status(job) == "completed"
    assert reopened.claim(job, "worker-4") is None
    events = reopened.events(job)
    assert len([event for event in events if event.kind == "fetch.attempted"]) == 2
    assert len([event for event in events if event.kind == "fetch.result"]) == 1
    assert len([event for event in events if event.kind == "search.attempted"]) == 1
    assert events[-1].kind == "job.completed"
    assert reopened.events(job, after=events[-2].sequence) == events[-1:]


def test_cancel_fences_pending_and_active_attempts_but_keeps_completed_results(tmp_path):
    ledger = ResearchLedger(tmp_path)
    job = ledger.create(
        (TaskSpec("search", "first"), TaskSpec("search", "second"), TaskSpec("search", "third")),
        policy=FetchPolicy(),
    )
    done = ledger.claim(job, "done")
    ledger.begin(done)
    ledger.finish(done, {"hits": ["https://public.example/"]})
    active = ledger.claim(job, "active")
    ledger.begin(active)
    leased = ledger.claim(job, "leased")
    ledger.cancel(job)
    ledger.cancel(job)
    assert ledger.status(job) == "cancelled"
    assert ledger.claim(job, "new") is None
    with pytest.raises(JobStateError, match="admit"):
        ledger.begin(leased)
    with pytest.raises(JobStateError, match="owned"):
        ledger.finish(active, {})
    events = ledger.events(job)
    assert sum(event.kind == "job.cancelled" for event in events) == 1
    results = [event.payload["outcome"] for event in events if event.kind == "search.result"]
    assert results == [{"hits": ["https://public.example/"]}]
    with pytest.raises(JobStateError, match="active"):
        ledger.resume(job)


def test_only_one_worker_can_lease_a_task_and_event_edits_are_detected(tmp_path):
    ledger = ResearchLedger(tmp_path)
    job = ledger.create((TaskSpec("search", "work"),), policy=FetchPolicy())
    with ThreadPoolExecutor(max_workers=4) as workers:
        leases = list(workers.map(lambda number: ledger.claim(job, str(number)), range(4)))
    (lease,) = [lease for lease in leases if lease is not None]
    ledger.pause(job)
    with pytest.raises(JobStateError, match="admit"):
        ledger.begin(lease)
    ledger.resume(job)
    ledger.begin(lease)
    with pytest.raises(JobStateError, match="already"):
        ledger.begin(lease)
    ledger.finish(lease, {"reason": "fixture failure"}, success=False)
    assert ledger.status(job) == "failed"
    with closing(sqlite3.connect(ledger.path)) as connection, connection:
        connection.execute(
            "UPDATE event SET payload='{}' WHERE job_id=? AND kind='policy.bound'", (job,)
        )
    with pytest.raises(ResearchIntegrityError, match="chain"):
        ledger.events(job, after=800)
