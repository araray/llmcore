"""Transactional, content-addressed storage for immutable fetch receipts."""

import asyncio
import hashlib
import json
import os
import sqlite3
import threading
from contextlib import closing
from dataclasses import asdict, dataclass, replace
from datetime import UTC, datetime
from pathlib import Path

from .errors import ResearchIntegrityError
from .evidence import ExtractedPage, verify_extraction
from .types import Extraction, Snapshot, SourceRevalidation

_SCHEMA = """
BEGIN IMMEDIATE;
CREATE TABLE IF NOT EXISTS research_body (
    sha256 TEXT PRIMARY KEY,
    body BLOB NOT NULL
);
CREATE TABLE IF NOT EXISTS research_snapshot (
    id TEXT PRIMARY KEY,
    body_sha256 TEXT NOT NULL REFERENCES research_body(sha256),
    metadata TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS research_fetch_effect (
    id TEXT PRIMARY KEY,
    snapshot_id TEXT NOT NULL REFERENCES research_snapshot(id)
);
CREATE TABLE IF NOT EXISTS research_extraction (
    id TEXT PRIMARY KEY,
    snapshot_id TEXT NOT NULL REFERENCES research_snapshot(id),
    metadata TEXT NOT NULL,
    text TEXT NOT NULL,
    limitations TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS research_extraction_byte_map (
    extraction_id TEXT PRIMARY KEY REFERENCES research_extraction(id),
    segments TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS research_source_revalidation (
    id TEXT PRIMARY KEY,
    snapshot_id TEXT NOT NULL REFERENCES research_snapshot(id),
    checked_at TEXT NOT NULL,
    metadata TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS research_source_revalidation_time
    ON research_source_revalidation(snapshot_id, checked_at DESC);
COMMIT;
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


def _revalidation_metadata(record: SourceRevalidation) -> str:
    payload = asdict(record)
    del payload["revalidation_id"]
    payload["checked_at"] = record.checked_at.isoformat()
    return json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True)


def _verify(record: StoredSnapshot) -> None:
    snapshot, body = record.snapshot, record.body
    if len(body) != snapshot.body_len or hashlib.sha256(body).hexdigest() != snapshot.body_sha256:
        raise ResearchIntegrityError("Snapshot body differs from its content address")
    if identify_snapshot(snapshot).snapshot_id != snapshot.snapshot_id:
        raise ResearchIntegrityError("Snapshot metadata differs from its content address")


def _decode_snapshot(snapshot_id: str, serialized: str) -> Snapshot:
    try:
        metadata = json.loads(serialized)
        metadata["fetched_at"] = datetime.fromisoformat(metadata["fetched_at"])
        metadata["redirect_chain"] = tuple(metadata["redirect_chain"])
        return Snapshot(snapshot_id=snapshot_id, **metadata)
    except (TypeError, ValueError, KeyError):
        raise ResearchIntegrityError("Stored snapshot metadata is invalid") from None


class SnapshotStore:
    """Store a single copy of each body and one receipt for every distinct fetch."""

    def __init__(self, directory: Path, *, sqlite_timeout_s: float = 5.0):
        self._directory = Path(directory)
        self.path = self._directory / "snapshots.sqlite3"
        self._sqlite_timeout = sqlite_timeout_s
        self._schema_ready = False
        self._schema_lock = threading.Lock()

    def _connect(self) -> sqlite3.Connection:
        self._directory.mkdir(mode=0o700, parents=True, exist_ok=True)
        flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL
        try:
            fd = os.open(self.path, flags, 0o600)
        except FileExistsError:
            pass
        else:
            os.close(fd)
        connection = sqlite3.connect(self.path, timeout=self._sqlite_timeout)
        try:
            connection.execute("PRAGMA foreign_keys = ON")
            if not self._schema_ready:
                with self._schema_lock:
                    if not self._schema_ready:
                        connection.executescript(_SCHEMA)
                        self._schema_ready = True
        except BaseException:
            connection.close()
            raise
        return connection

    async def put(self, record: StoredSnapshot, *, effect_id: str | None = None) -> StoredSnapshot:
        return await asyncio.to_thread(self._put, record, effect_id)

    def _put(self, record: StoredSnapshot, effect_id: str | None) -> StoredSnapshot:
        _verify(record)
        snapshot = record.snapshot
        metadata = _metadata(snapshot)
        with closing(self._connect()) as connection, connection:
            if effect_id is not None:
                connection.execute("BEGIN IMMEDIATE")
                retained = self._read_effect(connection, effect_id)
                if retained is not None:
                    return retained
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
            if effect_id is not None:
                connection.execute(
                    "INSERT INTO research_fetch_effect VALUES (?, ?)",
                    (effect_id, snapshot.snapshot_id),
                )
        return record

    async def get(self, snapshot_id: str) -> StoredSnapshot | None:
        return await asyncio.to_thread(self._get, snapshot_id)

    async def put_revalidation(self, record: SourceRevalidation) -> SourceRevalidation:
        return await asyncio.to_thread(self._put_revalidation, record)

    def _put_revalidation(self, record: SourceRevalidation) -> SourceRevalidation:
        if record.checked_at.utcoffset() is None:
            raise ValueError("Source revalidation requires a timezone-aware observation")
        record = replace(record, checked_at=record.checked_at.astimezone(UTC))
        metadata = _revalidation_metadata(record)
        record = replace(record, revalidation_id=hashlib.sha256(metadata.encode()).hexdigest())
        with closing(self._connect()) as connection, connection:
            if record.new_snapshot_id and not connection.execute(
                "SELECT 1 FROM research_snapshot WHERE id = ?", (record.new_snapshot_id,),
            ).fetchone():
                raise ResearchIntegrityError("Revalidated source is missing its new snapshot")
            connection.execute(
                "INSERT INTO research_source_revalidation VALUES (?, ?, ?, ?) ON CONFLICT DO NOTHING",
                (record.revalidation_id, record.snapshot_id, record.checked_at.isoformat(), metadata),
            )
        return record

    async def latest_revalidation(self, snapshot_id: str) -> SourceRevalidation | None:
        return await asyncio.to_thread(self._read_revalidation, snapshot_id, None)

    async def get_revalidation(self, snapshot_id: str, revalidation_id: str) -> SourceRevalidation | None:
        """Read one exact observation for the original archived snapshot."""
        return await asyncio.to_thread(self._read_revalidation, snapshot_id, revalidation_id)

    def _read_revalidation(self, snapshot_id: str, revalidation_id: str | None) -> SourceRevalidation | None:
        with closing(self._connect()) as connection:
            query = "SELECT id, checked_at, metadata FROM research_source_revalidation WHERE snapshot_id = ?"
            if revalidation_id is None:
                row = connection.execute(query + " ORDER BY checked_at DESC, rowid DESC LIMIT 1", (snapshot_id,)).fetchone()
            else:
                row = connection.execute(query + " AND id = ?", (snapshot_id, revalidation_id)).fetchone()
        if row is None:
            return None
        return self._decode_revalidation(snapshot_id, row)

    @staticmethod
    def _decode_revalidation(snapshot_id: str, row: tuple[str, str, str]) -> SourceRevalidation:
        ident, checked_at, metadata = row
        try:
            data = json.loads(metadata)
            record = SourceRevalidation(
                **{**data, "revalidation_id": ident, "checked_at": datetime.fromisoformat(data["checked_at"]),
                   "redirect_chain": tuple(data["redirect_chain"])},
            )
            if (checked_at != record.checked_at.isoformat() or record.snapshot_id != snapshot_id
                    or metadata != _revalidation_metadata(record) or ident != hashlib.sha256(metadata.encode()).hexdigest()):
                raise ValueError("Source revalidation metadata changed")
        except (ValueError, AttributeError, TypeError, KeyError):
            raise ResearchIntegrityError("Source revalidation differs from its content address") from None
        return record

    async def report_source_versions(
        self, snapshot_ids: frozenset[str],
    ) -> tuple[tuple[str, Snapshot | None, SourceRevalidation | None], ...]:
        """Read metadata and latest revalidation together, without opening source bodies."""
        if not snapshot_ids:
            return ()
        return await asyncio.to_thread(self._report_source_versions, snapshot_ids)

    def _report_source_versions(
        self, snapshot_ids: frozenset[str],
    ) -> tuple[tuple[str, Snapshot | None, SourceRevalidation | None], ...]:
        with closing(self._connect()) as connection:
            rows = connection.execute(
                """
                SELECT requested.value, source.metadata, observed.id, observed.checked_at, observed.metadata
                FROM json_each(?) requested
                LEFT JOIN research_snapshot source ON source.id = requested.value
                LEFT JOIN research_source_revalidation observed ON observed.id = (
                    SELECT id FROM research_source_revalidation WHERE snapshot_id = requested.value
                    ORDER BY checked_at DESC, rowid DESC LIMIT 1
                )
                ORDER BY requested.key
                """,
                (json.dumps(sorted(snapshot_ids)),),
            ).fetchall()
        versions = []
        for snapshot_id, metadata, observation_id, checked_at, observation in rows:
            snapshot = _decode_snapshot(snapshot_id, metadata) if metadata is not None else None
            if snapshot is not None and identify_snapshot(snapshot).snapshot_id != snapshot_id:
                raise ResearchIntegrityError("Snapshot metadata differs from its content address")
            checked = (
                self._decode_revalidation(snapshot_id, (observation_id, checked_at, observation))
                if observation_id is not None else None
            )
            versions.append((snapshot_id, snapshot, checked))
        return tuple(versions)

    async def get_fetch_effect(self, effect_id: str) -> StoredSnapshot | None:
        return await asyncio.to_thread(self._get_fetch_effect, effect_id)

    def _get_fetch_effect(self, effect_id: str) -> StoredSnapshot | None:
        with closing(self._connect()) as connection:
            return self._read_effect(connection, effect_id)

    def _read_effect(self, connection: sqlite3.Connection, effect_id: str) -> StoredSnapshot | None:
        row = connection.execute(
            "SELECT snapshot_id FROM research_fetch_effect WHERE id=?",
            (effect_id,),
        ).fetchone()
        if row is None:
            return None
        record = self._read_snapshot(connection, row[0])
        if record is None:
            raise ResearchIntegrityError("Fetch effect is missing its snapshot")
        return record

    async def put_extraction(self, page: ExtractedPage) -> None:
        await asyncio.to_thread(self._put_extraction, page)

    def _put_extraction(self, page: ExtractedPage) -> None:
        verify_extraction(page)
        extraction = page.extraction
        metadata = json.dumps(asdict(extraction), sort_keys=True, separators=(",", ":"))
        limitations = json.dumps(page.limitations, separators=(",", ":"))
        with closing(self._connect()) as connection, connection:
            connection.execute(
                "INSERT INTO research_extraction VALUES (?, ?, ?, ?, ?) ON CONFLICT DO NOTHING",
                (
                    extraction.extraction_id,
                    extraction.snapshot_id,
                    metadata,
                    page.text,
                    limitations,
                ),
            )
            existing = connection.execute(
                "SELECT snapshot_id, metadata, text, limitations FROM research_extraction WHERE id=?",
                (extraction.extraction_id,),
            ).fetchone()
            if existing != (extraction.snapshot_id, metadata, page.text, limitations):
                raise ResearchIntegrityError("Stored extraction differs from its verified artifact")
            if page.byte_segments:
                segments = json.dumps(page.byte_segments, separators=(",", ":"))
                connection.execute(
                    "INSERT INTO research_extraction_byte_map VALUES (?, ?) ON CONFLICT DO NOTHING",
                    (extraction.extraction_id, segments),
                )
                saved = connection.execute(
                    "SELECT segments FROM research_extraction_byte_map WHERE extraction_id=?",
                    (extraction.extraction_id,),
                ).fetchone()
                if saved != (segments,):
                    raise ResearchIntegrityError("Stored extraction byte map differs from its verified artifact")

    async def get_extraction(self, snapshot_id: str, extraction_id: str) -> ExtractedPage | None:
        return await asyncio.to_thread(self._get_extraction, snapshot_id, extraction_id)

    def _get_extraction(self, snapshot_id: str, extraction_id: str) -> ExtractedPage | None:
        with closing(self._connect()) as connection:
            row = connection.execute(
                """SELECT metadata, text, limitations, segments FROM research_extraction
                   LEFT JOIN research_extraction_byte_map ON extraction_id=id
                   WHERE id=? AND snapshot_id=?""",
                (extraction_id, snapshot_id),
            ).fetchone()
        if row is None:
            return None
        metadata, text, limitations, segments = row
        try:
            extraction = Extraction(**json.loads(metadata))
            limits = json.loads(limitations)
            if not isinstance(limits, list) or not all(isinstance(value, str) for value in limits):
                raise TypeError("Invalid extraction limitations")
            byte_segments = tuple(tuple(item) for item in json.loads(segments)) if segments is not None else ()
        except (TypeError, ValueError):
            raise ResearchIntegrityError("Stored extraction metadata is invalid") from None
        if (extraction.snapshot_id, extraction.extraction_id) != (snapshot_id, extraction_id):
            raise ResearchIntegrityError("Stored extraction has a different identity")
        page = ExtractedPage(extraction, text, tuple(limits), byte_segments)
        verify_extraction(page)
        return page

    def _get(self, snapshot_id: str) -> StoredSnapshot | None:
        with closing(self._connect()) as connection:
            return self._read_snapshot(connection, snapshot_id)

    @staticmethod
    def _read_snapshot(connection: sqlite3.Connection, snapshot_id: str) -> StoredSnapshot | None:
        row = connection.execute(
            "SELECT metadata, body FROM research_snapshot "
            "LEFT JOIN research_body ON research_snapshot.body_sha256 = research_body.sha256 "
            "WHERE id = ?",
            (snapshot_id,),
        ).fetchone()
        if row is None:
            return None
        serialized, body = row
        snapshot = _decode_snapshot(snapshot_id, serialized)
        if not isinstance(body, bytes):
            raise ResearchIntegrityError("Stored snapshot is missing its body")
        record = StoredSnapshot(snapshot, body)
        _verify(record)
        return record
