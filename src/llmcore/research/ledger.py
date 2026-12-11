"""Durable leasing and event history for free research operations."""

from __future__ import annotations

import hashlib
import json
import math
import os
import sqlite3
import threading
import time
from collections.abc import Callable, Iterator
from contextlib import closing, contextmanager
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Literal
from uuid import uuid4

from .errors import ResearchError, ResearchIntegrityError
from .policy import FetchPolicy

_SCHEMA = """
BEGIN IMMEDIATE;
CREATE TABLE IF NOT EXISTS job (
    id TEXT PRIMARY KEY,
    spec TEXT NOT NULL,
    status TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS job_submission (
    key_sha256 TEXT PRIMARY KEY,
    input_sha256 TEXT NOT NULL,
    job_id TEXT NOT NULL UNIQUE REFERENCES job(id)
);
CREATE TABLE IF NOT EXISTS task (
    job_id TEXT NOT NULL REFERENCES job(id),
    ordinal INTEGER NOT NULL,
    kind TEXT NOT NULL,
    input TEXT NOT NULL,
    status TEXT NOT NULL,
    worker TEXT,
    token TEXT,
    expires_at REAL,
    outcome TEXT,
    PRIMARY KEY (job_id, ordinal)
);
CREATE TABLE IF NOT EXISTS event (
    job_id TEXT NOT NULL REFERENCES job(id),
    sequence INTEGER NOT NULL,
    recorded_at REAL NOT NULL,
    kind TEXT NOT NULL,
    payload TEXT NOT NULL,
    previous_digest TEXT NOT NULL,
    digest TEXT NOT NULL,
    PRIMARY KEY (job_id, sequence)
);
CREATE TABLE IF NOT EXISTS report_validation (
    job_id TEXT NOT NULL REFERENCES job(id),
    digest TEXT NOT NULL,
    recorded_at REAL NOT NULL,
    report TEXT NOT NULL,
    PRIMARY KEY (job_id, digest)
);
CREATE TABLE IF NOT EXISTS report_publication (
    job_id TEXT NOT NULL,
    digest TEXT NOT NULL,
    approval TEXT NOT NULL,
    approval_sha256 TEXT NOT NULL,
    PRIMARY KEY (job_id, digest),
    FOREIGN KEY (job_id, digest) REFERENCES report_validation(job_id, digest)
);
CREATE INDEX IF NOT EXISTS task_pending ON task(job_id, status, ordinal);
CREATE INDEX IF NOT EXISTS event_kind ON event(kind);
CREATE UNIQUE INDEX IF NOT EXISTS claim_submission_key ON event(job_id, json_extract(payload, '$.key_sha256'))
    WHERE kind='claim.submitted';
COMMIT;
"""
_GENESIS = "0" * 64
_ACTIVE_STATES = {"running", "paused"}

JobStatus = Literal["running", "paused", "completed", "failed", "cancelled"]


class JobStateError(ResearchError):
    """The job or lease cannot make the requested transition."""


class LeaseLostError(JobStateError):
    """A worker no longer owns the attempt it is serving."""


@dataclass(frozen=True, slots=True)
class TaskSpec:
    kind: Literal["fetch", "search"]
    input: str

    def __post_init__(self) -> None:
        if self.kind not in {"fetch", "search"} or not self.input.strip():
            raise ValueError("A research task needs an allowed kind and a nonempty input")


@dataclass(frozen=True, slots=True)
class TaskLease:
    job_id: str
    ordinal: int
    task: TaskSpec
    worker: str
    token: str
    expires_at: float


@dataclass(frozen=True, slots=True)
class JobProgress:
    job_id: str
    job_status: JobStatus
    task_counts: dict[str, int]
    next_lease_expiry: float | None


@dataclass(frozen=True, slots=True)
class LedgerEvent:
    job_id: str
    sequence: int
    recorded_at: float
    kind: str
    payload: dict
    previous_digest: str
    digest: str


@dataclass(frozen=True, slots=True)
class SearchBinding:
    provider: str
    result_limit: int
    fingerprint: str | None = None
    disclosure_origin: str | None = None
    max_metered_attempts: int = 0
    metered: bool = False

    def __post_init__(self) -> None:
        if not self.provider.strip() or type(self.result_limit) is not int or self.result_limit < 1:
            raise ValueError("Search binding needs a named provider and a positive result limit")
        if type(self.max_metered_attempts) is not int or self.max_metered_attempts < 0:
            raise ValueError("Metered attempt limit must be a nonnegative integer")


def _json(value: object) -> str:
    return json.dumps(
        value, sort_keys=True, separators=(",", ":"), ensure_ascii=True, allow_nan=False
    )


def _digest(job_id: str, seq: int, at: float, kind: str, payload: str, previous: str) -> str:
    return hashlib.sha256(_json([job_id, seq, at, kind, payload, previous]).encode()).hexdigest()


def report_digest(report: dict) -> str:
    return hashlib.sha256(_json(report).encode()).hexdigest()


class ResearchLedger:
    """Commit each state change and its receipt in the same SQLite transaction."""

    def __init__(
        self,
        directory: Path,
        *,
        lease_s: float = 120.0,
        sqlite_timeout_s: float = 5.0,
        clock: Callable[[], float] = time.time,
    ):
        if any(not math.isfinite(value) or value <= 0 for value in (lease_s, sqlite_timeout_s)):
            raise ValueError("Lease and SQLite timeouts must be positive and finite")
        self.lease_s = lease_s
        self._clock = clock
        self._timeout = sqlite_timeout_s
        self._write_lock = threading.Lock()
        directory = Path(directory)
        directory.mkdir(mode=0o700, parents=True, exist_ok=True)
        self.path = directory / "research-jobs.sqlite3"
        try:
            fd = os.open(self.path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        except FileExistsError:
            pass
        else:
            os.close(fd)
        with closing(self._connect()) as db:
            db.execute("PRAGMA journal_mode=WAL").fetchone()
            db.executescript(_SCHEMA)

    def _connect(self) -> sqlite3.Connection:
        db = sqlite3.connect(self.path, timeout=self._timeout)
        db.execute("PRAGMA foreign_keys=ON")
        db.row_factory = sqlite3.Row
        return db

    @contextmanager
    def _write(self) -> Iterator[sqlite3.Connection]:
        with self._write_lock, closing(self._connect()) as db, db:
            db.execute("BEGIN IMMEDIATE")
            yield db

    def create(
        self,
        tasks: tuple[TaskSpec, ...],
        *,
        policy: FetchPolicy,
        search: SearchBinding | None = None,
        task_limit: int | None = None,
        submission: tuple[str, str] | None = None,
    ) -> str:
        if not tasks:
            raise ValueError("Supply at least one research task")
        if task_limit is None:
            task_limit = len(tasks)
        if type(task_limit) is not int or task_limit < len(tasks):
            raise ValueError("The task limit must cover the initial research tasks")
        job_id = uuid4().hex
        bound = {
            "fetch": asdict(policy),
            "search": asdict(search) if search else None,
            "task_limit": task_limit,
        }
        with self._write() as db:
            if submission is not None:
                existing = self._submitted_job(db, *submission)
                if existing is not None:
                    return existing
            db.execute("INSERT INTO job VALUES (?, ?, 'running')", (job_id, _json(bound)))
            self._append(db, job_id, "job.created", {"tasks": len(tasks)})
            self._append(db, job_id, "policy.bound", {"policy": bound})
            db.executemany(
                "INSERT INTO task(job_id, ordinal, kind, input, status) VALUES (?, ?, ?, ?, 'pending')",
                ((job_id, index, task.kind, task.input) for index, task in enumerate(tasks)),
            )
            if submission is not None:
                db.execute("INSERT INTO job_submission VALUES (?, ?, ?)", (*submission, job_id))
        return job_id

    def submitted_job(self, key_sha256: str, input_sha256: str) -> str | None:
        with closing(self._connect()) as db:
            return self._submitted_job(db, key_sha256, input_sha256)

    @staticmethod
    def _submitted_job(db: sqlite3.Connection, key_sha256: str, input_sha256: str) -> str | None:
        record = db.execute(
            "SELECT job_id, input_sha256 FROM job_submission WHERE key_sha256=?", (key_sha256,)
        ).fetchone()
        if record is None:
            return None
        if record["input_sha256"] != input_sha256:
            raise JobStateError("This research request id is already bound to different inputs")
        return record["job_id"]

    def status(self, job_id: str) -> JobStatus:
        with closing(self._connect()) as db:
            return self._job(db, job_id)["status"]

    def progress(self, job_id: str) -> JobProgress:
        """Read task counts and the soonest live lease from one database view."""
        with closing(self._connect()) as db:
            db.execute("BEGIN")
            status = self._job(db, job_id)["status"]
            rows = db.execute(
                """SELECT CASE
                          WHEN status IN ('leased','running') AND expires_at <= ? THEN 'expired_leases'
                          WHEN status IN ('leased','running') THEN 'active_leases'
                          ELSE status END AS bucket,
                          COUNT(*) AS count, MIN(expires_at) AS earliest
                   FROM task WHERE job_id=? GROUP BY bucket""",
                (self._clock(), job_id),
            ).fetchall()
        counts = dict.fromkeys(("pending", "active_leases", "expired_leases", "succeeded", "failed", "cancelled"), 0)
        next_expiry = None
        for row in rows:
            counts[row["bucket"]] = row["count"]
            if row["bucket"] == "active_leases":
                next_expiry = row["earliest"]
        return JobProgress(job_id, status, counts, next_expiry)

    def policy(self, job_id: str) -> FetchPolicy:
        with closing(self._connect()) as db:
            spec = json.loads(self._job(db, job_id)["spec"])
            return FetchPolicy(**spec.get("fetch", spec))

    def search_binding(self, job_id: str) -> SearchBinding | None:
        with closing(self._connect()) as db:
            search = json.loads(self._job(db, job_id)["spec"]).get("search")
            return SearchBinding(**search) if search is not None else None

    def runnable_count(self, job_id: str) -> int:
        with closing(self._connect()) as db:
            (count,) = db.execute(
                """SELECT COUNT(*) FROM task JOIN job ON job.id = task.job_id
                   WHERE task.job_id=? AND job.status='running'
                   AND (task.status='pending' OR (task.status IN ('leased','running') AND expires_at <= ?))""",
                (job_id, self._clock()),
            ).fetchone()
            return count

    def claim(self, job_id: str, worker: str) -> TaskLease | None:
        if not worker.strip():
            raise ValueError("Supply a nonempty worker identity")
        with self._write() as db:
            job = self._job(db, job_id)
            if job["status"] != "running":
                return None
            now = float(self._clock())
            if self._metered(job):
                self._expire_metered(db, job_id, now)
            row = db.execute(
                "SELECT * FROM task WHERE job_id = ? AND "
                "(status = 'pending' OR (status IN ('leased', 'running') AND expires_at <= ?)) "
                "ORDER BY ordinal LIMIT 1",
                (job_id, now),
            ).fetchone()
            if row is None:
                self._settle(db, job_id)
                return None
            ordinal, expires_at, token = row["ordinal"], now + self.lease_s, uuid4().hex
            if row["status"] != "pending":
                self._append(
                    db, job_id, "task.lease_expired", {"ordinal": ordinal, "worker": row["worker"]}
                )
            db.execute(
                "UPDATE task SET status='leased', worker=?, token=?, expires_at=? WHERE job_id=? AND ordinal=?",
                (worker, token, expires_at, job_id, ordinal),
            )
            self._append(
                db,
                job_id,
                "task.leased",
                {"ordinal": ordinal, "worker": worker, "expires_at": expires_at},
            )
            return TaskLease(
                job_id, ordinal, TaskSpec(row["kind"], row["input"]), worker, token, expires_at
            )

    def begin(
        self,
        lease: TaskLease,
        *,
        disclosure: dict | None = None,
        metered_ceiling: int | None = None,
        store_metered_ceiling: int | None = None,
    ) -> bool:
        """Reserve and record an operation before dispatch, fencing stale lease holders."""
        with self._write() as db:
            job = self._job(db, lease.job_id)
            if job["status"] != "running":
                raise JobStateError("Job does not admit new attempts")
            row = self._check_lease(db, lease)
            if row["status"] != "leased":
                raise JobStateError("Lease already started an attempt")
            if row["kind"] == "search" and (metered := self._metered(job)):
                if not self._reserve(db, lease, metered, metered_ceiling, store_metered_ceiling):
                    return False
            db.execute(
                "UPDATE task SET status='running' WHERE job_id=? AND ordinal=?",
                (lease.job_id, lease.ordinal),
            )
            if disclosure is not None:
                self._append(
                    db,
                    lease.job_id,
                    "disclosure.recorded",
                    {
                        "ordinal": lease.ordinal,
                        "attempt_id": lease.token,
                        **disclosure,
                    },
                )
            self._append(
                db,
                lease.job_id,
                f"{row['kind']}.attempted",
                {
                    "ordinal": lease.ordinal,
                    "worker": lease.worker,
                    "attempt_id": lease.token,
                },
            )

            return True

    def heartbeat(self, lease: TaskLease) -> float:
        with self._write() as db:
            row = self._check_lease(db, lease)
            expires_at = max(row["expires_at"], self._clock() + self.lease_s)
            db.execute(
                "UPDATE task SET expires_at=? WHERE job_id=? AND ordinal=?",
                (expires_at, lease.job_id, lease.ordinal),
            )
            return expires_at

    def check_lease(self, lease: TaskLease) -> None:
        with closing(self._connect()) as db:
            self._check_lease(db, lease)

    def _lease_time_left(self, expires_at: float) -> float:
        return max(0.0, expires_at - self._clock())

    def finish(
        self,
        lease: TaskLease,
        result: dict,
        *,
        success: bool = True,
        followups: tuple[TaskSpec, ...] = (),
    ) -> None:
        with self._write() as db:
            row = self._check_lease(db, lease)
            if row["status"] != "running":
                raise JobStateError("Lease has no active attempt")
            status = "succeeded" if success else "failed"
            self._finish_task(db, lease.job_id, lease.ordinal, status, result)
            if row["kind"] == "search" and self._metered(self._job(db, lease.job_id)):
                outcome = "settled" if success else "assumed_billed"
                self._append(
                    db,
                    lease.job_id,
                    f"budget.{outcome}",
                    {
                        "ordinal": lease.ordinal,
                        "attempt_id": lease.token,
                        "reported_credits": result.get("reported_credits"),
                    },
                )
            self._append(
                db,
                lease.job_id,
                f"{row['kind']}.result",
                {
                    "ordinal": lease.ordinal,
                    "attempt_id": lease.token,
                    "status": status,
                    "outcome": result,
                },
            )
            if success and followups:
                self._schedule(db, lease.job_id, followups)
            self._settle(db, lease.job_id)

    def _schedule(self, db: sqlite3.Connection, job_id: str, tasks: tuple[TaskSpec, ...]) -> None:
        spec = json.loads(self._job(db, job_id)["spec"])
        if "task_limit" not in spec:
            return
        present = db.execute(
            "SELECT kind, input FROM task WHERE job_id=? ORDER BY ordinal",
            (job_id,),
        ).fetchall()
        seen = {tuple(row) for row in present}
        ordinal = len(present)
        added: list[int] = []
        for task in tasks:
            if ordinal >= spec["task_limit"]:
                break
            key = task.kind, task.input
            if key in seen:
                continue
            db.execute(
                "INSERT INTO task(job_id, ordinal, kind, input, status) VALUES (?, ?, ?, ?, 'pending')",
                (job_id, ordinal, *key),
            )
            seen.add(key)
            added.append(ordinal)
            ordinal += 1
        if added:
            self._append(db, job_id, "task.scheduled", {"ordinals": added})

    def pause(self, job_id: str) -> None:
        with self._write() as db:
            status = self._job(db, job_id)["status"]
            if status == "running":
                self._set_status(db, job_id, "paused")
            elif status != "paused":
                raise JobStateError("Only an active job can be paused")

    def resume(self, job_id: str, *, allow_terminal: bool = False) -> None:
        with self._write() as db:
            status = self._job(db, job_id)["status"]
            if status == "paused":
                self._set_status(db, job_id, "running")
                self._settle(db, job_id)
            elif status != "running" and not allow_terminal:
                raise JobStateError("Only an active job can be resumed")

    def cancel(self, job_id: str) -> None:
        with self._write() as db:
            job = self._job(db, job_id)
            status = job["status"]
            if status in _ACTIVE_STATES:
                if self._metered(job):
                    self._expire_metered(db, job_id, None)
                db.execute(
                    "UPDATE task SET status='cancelled', expires_at=NULL "
                    "WHERE job_id=? AND status IN ('pending', 'leased', 'running')",
                    (job_id,),
                )
                self._set_status(db, job_id, "cancelled")
            elif status != "cancelled":
                raise JobStateError("Only an active job can be cancelled")

    @staticmethod
    def _metered(job: sqlite3.Row) -> dict | None:
        binding = json.loads(job["spec"]).get("search")
        return binding if binding and binding.get("metered") else None

    @staticmethod
    def _finish_task(
        db: sqlite3.Connection,
        job_id: str,
        ordinal: int,
        status: str,
        result: dict,
    ) -> None:
        db.execute(
            "UPDATE task SET status=?, outcome=?, expires_at=NULL WHERE job_id=? AND ordinal=?",
            (status, _json(result), job_id, ordinal),
        )

    def _reserve(
        self,
        db: sqlite3.Connection,
        lease: TaskLease,
        metered: dict,
        ceiling: int | None,
        store_ceiling: int | None,
    ) -> bool:
        bound = metered["max_metered_attempts"]
        limit = bound if ceiling is None else min(bound, ceiling)
        (used,) = db.execute(
            "SELECT COUNT(*) FROM event WHERE job_id=? AND kind='budget.reserved'",
            (lease.job_id,),
        ).fetchone()
        store_exhausted = False
        if store_ceiling is not None:
            (store_used,) = db.execute(
                "SELECT COUNT(*) FROM event WHERE kind='budget.reserved'"
            ).fetchone()
            store_exhausted = store_used >= store_ceiling
        if used >= limit or store_exhausted:
            reason = "store_budget_exhausted" if store_exhausted else "budget_exhausted"
            self._finish_task(db, lease.job_id, lease.ordinal, "failed", {"error": reason})
            self._append(
                db,
                lease.job_id,
                "search.not_admitted",
                {
                    "ordinal": lease.ordinal,
                    "reason": reason,
                },
            )
            self._settle(db, lease.job_id)
            return False
        self._append(
            db,
            lease.job_id,
            "budget.reserved",
            {
                "ordinal": lease.ordinal,
                "attempt_id": lease.token,
                "provider": metered["provider"],
                "requests": 1,
            },
        )
        return True

    def _expire_metered(
        self,
        db: sqlite3.Connection,
        job_id: str,
        before: float | None,
    ) -> None:
        rows = db.execute(
            "SELECT ordinal, token FROM task WHERE job_id=? AND kind='search' AND status='running' "
            "AND (? IS NULL OR expires_at <= ?)",
            (job_id, before, before),
        ).fetchall()
        for row in rows:
            self._append(
                db,
                job_id,
                "budget.assumed_billed",
                {
                    "ordinal": row["ordinal"],
                    "attempt_id": row["token"],
                    "reason": "job_cancelled" if before is None else "lease_expired",
                },
            )
            if before is not None:
                self._finish_task(
                    db,
                    job_id,
                    row["ordinal"],
                    "failed",
                    {"error": "unsettled_metered_attempt"},
                )

    def events(self, job_id: str, *, after: int = 0) -> tuple[LedgerEvent, ...]:
        return self.snapshot(job_id, after=after)[1]

    def snapshot(self, job_id: str, *, after: int = 0) -> tuple[JobStatus, tuple[LedgerEvent, ...]]:
        """Read job status and its verified events from the same SQLite view."""
        with closing(self._connect()) as db:
            db.execute("BEGIN")
            status = self._job(db, job_id)["status"]
            rows = db.execute(
                "SELECT * FROM event WHERE job_id=? ORDER BY sequence", (job_id,)
            ).fetchall()
        chain: list[LedgerEvent] = []
        previous = _GENESIS
        if not rows:
            raise ResearchIntegrityError("Research ledger has no genesis event")
        for seq, row in enumerate(rows, start=1):
            at, kind, payload = row["recorded_at"], row["kind"], row["payload"]
            digest = _digest(job_id, seq, at, kind, payload, previous)
            if (row["sequence"], row["previous_digest"], row["digest"]) != (seq, previous, digest):
                raise ResearchIntegrityError(f"Research event {seq} failed its chain check")
            if seq > after:
                chain.append(
                    LedgerEvent(job_id, seq, at, kind, json.loads(payload), previous, digest)
                )
            previous = digest
        return status, tuple(chain)

    def save_report_validation(self, job_id: str, ledger_digest: str, report: dict) -> dict:
        """Save the checked report only while the job still has the checked ledger tail."""
        serialized = _json(report)
        digest = hashlib.sha256(serialized.encode()).hexdigest()
        with self._write() as db:
            self._check_report_tail(db, job_id, ledger_digest)
            db.execute(
                "INSERT INTO report_validation VALUES (?, ?, ?, ?) ON CONFLICT(job_id, digest) DO NOTHING",
                (job_id, digest, float(self._clock()), serialized),
            )
            return self._read_report_validation(db, job_id, digest)

    def read_report_validation(self, job_id: str, digest: str) -> dict:
        with closing(self._connect()) as db:
            return self._read_report_validation(db, job_id, digest)

    @staticmethod
    def _read_report_validation(db: sqlite3.Connection, job_id: str, digest: str) -> dict:
        row = db.execute(
            "SELECT recorded_at, report FROM report_validation WHERE job_id=? AND digest=?",
            (job_id, digest),
        ).fetchone()
        if row is None:
            raise JobStateError("Validated research report does not exist for this job")
        if hashlib.sha256(row["report"].encode()).hexdigest() != digest:
            raise ResearchIntegrityError("Saved research report does not match its validation digest")
        report = json.loads(row["report"])
        if report["job_id"] != job_id:
            raise ResearchIntegrityError("Saved research report belongs to a different job")
        return {
            "report_status": "validated",
            "report_sha256": digest,
            "validated_at_unix": row["recorded_at"],
            "report": report,
        }

    def save_report_publication(
        self, job_id: str, ledger_digest: str, digest: str, approved_by: str,
    ) -> dict:
        """Bind explicit approval to a validated digest in one local transaction."""
        with self._write() as db:
            existing = self._read_report_publication(db, job_id, digest)
            if existing is not None:
                return existing
            self._check_report_tail(db, job_id, ledger_digest)
            validation = self._read_report_validation(db, job_id, digest)
            serialized = _json({
                "job_id": job_id,
                "report_sha256": digest,
                "approved_by": approved_by,
                "approved_at_unix": float(self._clock()),
            })
            approval_sha256 = hashlib.sha256(serialized.encode()).hexdigest()
            db.execute(
                "INSERT INTO report_publication VALUES (?, ?, ?, ?)",
                (job_id, digest, serialized, approval_sha256),
            )
            return {
                **validation,
                "report_status": "published",
                "approval": json.loads(serialized),
                "approval_sha256": approval_sha256,
            }

    def find_report_publication(self, job_id: str, digest: str) -> dict | None:
        with closing(self._connect()) as db:
            return self._read_report_publication(db, job_id, digest)

    @classmethod
    def _read_report_publication(cls, db: sqlite3.Connection, job_id: str, digest: str) -> dict | None:
        row = db.execute(
            "SELECT approval, approval_sha256 FROM report_publication WHERE job_id=? AND digest=?",
            (job_id, digest),
        ).fetchone()
        if row is None:
            return None
        if hashlib.sha256(row["approval"].encode()).hexdigest() != row["approval_sha256"]:
            raise ResearchIntegrityError("Saved publication approval does not match its digest")
        approval = json.loads(row["approval"])
        if (approval["job_id"], approval["report_sha256"]) != (job_id, digest):
            raise ResearchIntegrityError("Saved publication approval belongs to a different report")
        validation = cls._read_report_validation(db, job_id, digest)
        return {
            **validation,
            "report_status": "published",
            "approval": approval,
            "approval_sha256": row["approval_sha256"],
        }

    def _check_report_tail(self, db: sqlite3.Connection, job_id: str, ledger_digest: str) -> None:
        job = self._job(db, job_id)
        tail = db.execute(
            "SELECT digest FROM event WHERE job_id=? ORDER BY sequence DESC LIMIT 1", (job_id,),
        ).fetchone()
        if job["status"] != "completed" or tail is None or tail["digest"] != ledger_digest:
            raise JobStateError("Research report changed. Review the latest draft")

    def record_claim(self, job_id: str, claim: dict, *, submission: tuple[str, str] | None = None) -> str:
        claim_id = hashlib.sha256(_json(claim).encode()).hexdigest()
        payload = {"claim_id": claim_id, **claim}
        with self._write() as db:
            self._job(db, job_id)
            if submission is not None:
                key, intent = submission
                prior = db.execute(
                    "SELECT payload FROM event WHERE job_id=? AND kind='claim.submitted' "
                    "AND json_extract(payload, '$.key_sha256')=?",
                    (job_id, key),
                ).fetchone()
                if prior is not None:
                    receipt = json.loads(prior["payload"])
                    if receipt["input_sha256"] != intent:
                        raise JobStateError("This claim request id is already bound to different inputs")
                    return receipt["claim_id"]
            exists = db.execute(
                "SELECT 1 FROM event WHERE job_id=? AND kind='claim.checked' AND payload=?",
                (job_id, _json(payload)),
            ).fetchone()
            if exists is None:
                self._append(db, job_id, "claim.checked", payload)
            if submission is not None:
                self._append(db, job_id, "claim.submitted", {
                    "key_sha256": key, "input_sha256": intent, "claim_id": claim_id,
                })
        return claim_id

    def record_source_admission(self, job_id: str, source: dict) -> None:
        with self._write() as db:
            self._job(db, job_id)
            exists = db.execute(
                """SELECT 1 FROM event WHERE job_id=? AND (
                    (kind='source.readmitted' AND json_extract(payload, '$.snapshot_id')=?) OR
                    (kind='fetch.result' AND json_extract(payload, '$.status')='succeeded'
                     AND json_extract(payload, '$.outcome.snapshot_id')=?)
                ) LIMIT 1""",
                (job_id, source["snapshot_id"], source["snapshot_id"]),
            ).fetchone()
            if exists is None:
                self._append(db, job_id, "source.readmitted", source)

    @staticmethod
    def _job(db: sqlite3.Connection, job_id: str) -> sqlite3.Row:
        row = db.execute("SELECT * FROM job WHERE id=?", (job_id,)).fetchone()
        if row is None:
            raise JobStateError("Research job does not exist")
        return row

    def _check_lease(self, db: sqlite3.Connection, lease: TaskLease) -> sqlite3.Row:
        row = db.execute(
            "SELECT * FROM task WHERE job_id=? AND ordinal=?",
            (lease.job_id, lease.ordinal),
        ).fetchone()
        if (
            row is None
            or row["status"] not in {"leased", "running"}
            or row["token"] != lease.token
            or row["worker"] != lease.worker
            or row["expires_at"] <= self._clock()
        ):
            raise LeaseLostError("Research lease is missing, expired, or no longer owned")
        return row

    def _settle(self, db: sqlite3.Connection, job_id: str) -> None:
        if self._job(db, job_id)["status"] != "running":
            return
        states = {
            row[0]
            for row in db.execute("SELECT DISTINCT status FROM task WHERE job_id=?", (job_id,))
        }
        if states <= {"succeeded", "failed"}:
            self._set_status(db, job_id, "failed" if "failed" in states else "completed")

    def _set_status(self, db: sqlite3.Connection, job_id: str, status: JobStatus) -> None:
        db.execute("UPDATE job SET status=? WHERE id=?", (status, job_id))
        self._append(db, job_id, f"job.{status}", {})

    def _append(self, db: sqlite3.Connection, job_id: str, kind: str, payload: dict) -> None:
        tail = db.execute(
            "SELECT sequence, digest FROM event WHERE job_id=? ORDER BY sequence DESC LIMIT 1",
            (job_id,),
        ).fetchone()
        seq, previous = (
            (tail["sequence"] + 1, tail["digest"]) if tail is not None else (1, _GENESIS)
        )
        at, serialized = float(self._clock()), _json(payload)
        digest = _digest(job_id, seq, at, kind, serialized, previous)
        db.execute(
            "INSERT INTO event VALUES (?, ?, ?, ?, ?, ?, ?)",
            (job_id, seq, at, kind, serialized, previous, digest),
        )
