"""Transactional, content-addressed storage for immutable fetch receipts."""

import asyncio
import hashlib
import json
import os
import sqlite3
from contextlib import closing
from dataclasses import asdict, dataclass, replace
from datetime import datetime
from pathlib import Path

from .errors import ResearchIntegrityError
from .types import Snapshot

_SCHEMA = """
CREATE TABLE IF NOT EXISTS research_body (
    sha256 TEXT PRIMARY KEY,
    body BLOB NOT NULL
);
CREATE TABLE IF NOT EXISTS research_snapshot (
    id TEXT PRIMARY KEY,
    body_sha256 TEXT NOT NULL REFERENCES research_body(sha256),
    metadata TEXT NOT NULL
);
"""


@dataclass(frozen=True, slots=True)
class StoredSnapshot:
    snapshot: Snapshot
    body: bytes


def _metadata(snapshot: Snapshot) -> str:
    payload = asdict(snapshot)
    del payload["snapshot_id"]
    payload["fetched_at"] = snapshot.fetched_at.isoformat()
    return json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True)


def identify_snapshot(snapshot: Snapshot) -> Snapshot:
    return replace(snapshot, snapshot_id=hashlib.sha256(_metadata(snapshot).encode()).hexdigest())


def _verify(record: StoredSnapshot) -> None:
    snapshot, body = record.snapshot, record.body
    if len(body) != snapshot.body_len or hashlib.sha256(body).hexdigest() != snapshot.body_sha256:
        raise ResearchIntegrityError("Snapshot body differs from its content address")
    if identify_snapshot(snapshot).snapshot_id != snapshot.snapshot_id:
        raise ResearchIntegrityError("Snapshot metadata differs from its content address")


class SnapshotStore:
    """Store a single copy of each body and one receipt for every distinct fetch."""

    def __init__(self, directory: Path):
        self._directory = Path(directory)
        self.path = self._directory / "snapshots.sqlite3"

    def _connect(self) -> sqlite3.Connection:
        self._directory.mkdir(mode=0o700, parents=True, exist_ok=True)
        flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL
        try:
            fd = os.open(self.path, flags, 0o600)
        except FileExistsError:
            pass
        else:
            os.close(fd)
        connection = sqlite3.connect(self.path)
        try:
            connection.execute("PRAGMA foreign_keys = ON")
            connection.executescript(_SCHEMA)
        except BaseException:
            connection.close()
            raise
        return connection

    async def put(self, record: StoredSnapshot) -> None:
        await asyncio.to_thread(self._put, record)

    def _put(self, record: StoredSnapshot) -> None:
        _verify(record)
        snapshot = record.snapshot
        metadata = _metadata(snapshot)
        with closing(self._connect()) as connection, connection:
            connection.execute(
                "INSERT INTO research_body VALUES (?, ?) ON CONFLICT DO NOTHING",
                (snapshot.body_sha256, record.body),
            )
            (body,) = connection.execute(
                "SELECT body FROM research_body WHERE sha256 = ?",
                (snapshot.body_sha256,),
            ).fetchone()
            if body != record.body:
                raise ResearchIntegrityError("Stored body differs from its content address")
            connection.execute(
                "INSERT INTO research_snapshot VALUES (?, ?, ?) ON CONFLICT DO NOTHING",
                (snapshot.snapshot_id, snapshot.body_sha256, metadata),
            )
            saved = connection.execute(
                "SELECT body_sha256, metadata FROM research_snapshot WHERE id = ?",
                (snapshot.snapshot_id,),
            ).fetchone()
            if saved != (snapshot.body_sha256, metadata):
                raise ResearchIntegrityError("Stored metadata differs from its content address")

    async def get(self, snapshot_id: str) -> StoredSnapshot | None:
        return await asyncio.to_thread(self._get, snapshot_id)

    def _get(self, snapshot_id: str) -> StoredSnapshot | None:
        with closing(self._connect()) as connection:
            row = connection.execute(
                "SELECT metadata, body FROM research_snapshot "
                "LEFT JOIN research_body ON research_snapshot.body_sha256 = research_body.sha256 "
                "WHERE id = ?",
                (snapshot_id,),
            ).fetchone()
        if row is None:
            return None
        serialized, body = row
        try:
            metadata = json.loads(serialized)
            metadata["fetched_at"] = datetime.fromisoformat(metadata["fetched_at"])
            metadata["redirect_chain"] = tuple(metadata["redirect_chain"])
            snapshot = Snapshot(snapshot_id=snapshot_id, **metadata)
        except (TypeError, ValueError, KeyError):
            raise ResearchIntegrityError("Stored snapshot metadata is invalid") from None
        if not isinstance(body, bytes):
            raise ResearchIntegrityError("Stored snapshot is missing its body")
        record = StoredSnapshot(snapshot, body)
        _verify(record)
        return record
