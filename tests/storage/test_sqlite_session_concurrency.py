"""Shared SQLite session storage under overlapping worker operations."""

import asyncio
import sqlite3
from contextlib import asynccontextmanager, closing
from datetime import UTC, datetime, timedelta

import pytest

from llmcore.exceptions import ConfigError, SessionInputChanged, SessionStorageError
from llmcore.models import ChatSession, ContextItem, Episode, Message
from llmcore.sessions.input_pin import SessionInputPin
from llmcore.storage.config_validator import StorageConfigValidator
from llmcore.storage.sqlite_session import SqliteSessionStorage

pytest.importorskip("aiosqlite")


def _session(name, reply):
    return ChatSession(id=name, messages=[Message(role="assistant", content=reply)])


async def test_snapshot_read_stays_consistent_when_another_connection_saves(tmp_path, monkeypatch):
    profile = {"path": str(tmp_path / "sessions.db"), "journal_mode": "wal"}
    reader, writer = SqliteSessionStorage(), SqliteSessionStorage()
    await reader.initialize(profile)
    await writer.initialize(profile)
    original = _session("worker", "original reply")
    original.name = "original"
    original.context_items.append(ContextItem(type="user_text", content="original context"))
    successor = original.model_copy(deep=True)
    successor.name = "published"
    successor.messages[0].content = "published reply"
    successor.context_items[0].content = "published context"
    execute = reader._conn.execute
    published = False

    @asynccontextmanager
    async def read_messages(sql, *args, **kwargs):
        nonlocal published
        if not published:
            await writer.save_session(successor)
            published = True
        async with execute(sql, *args, **kwargs) as cursor:
            yield cursor

    def interleave(sql, *args, **kwargs):
        if sql.startswith("SELECT * FROM messages WHERE"):
            return read_messages(sql, *args, **kwargs)
        return execute(sql, *args, **kwargs)

    try:
        await writer.save_session(original)
        before = await reader.get_session(original.id)
        monkeypatch.setattr(reader._conn, "execute", interleave)

        assert await reader.get_session(original.id) == before
        assert published and not reader._conn.in_transaction
        current = await reader.get_session(original.id)
        assert current.name == "published"
        assert current.messages[0].content == "published reply"
        assert current.context_items[0].content == "published context"
    finally:
        await asyncio.gather(reader.close(), writer.close())


async def test_snapshot_save_reserves_the_writer_before_the_first_upsert(tmp_path, monkeypatch):
    path = tmp_path / "sessions.db"
    storage = SqliteSessionStorage()
    await storage.initialize({"path": str(path), "journal_mode": "wal"})
    execute = storage._conn.execute
    saw_upsert = False

    def check_before_upsert(sql, *args, **kwargs):
        nonlocal saw_upsert
        if sql.lstrip().startswith("INSERT INTO sessions"):
            with closing(sqlite3.connect(path, timeout=0)) as competing_writer:
                with pytest.raises(sqlite3.OperationalError) as error:
                    competing_writer.execute("BEGIN IMMEDIATE")
                assert error.value.sqlite_errorcode == sqlite3.SQLITE_BUSY
            saw_upsert = True
        return execute(sql, *args, **kwargs)

    try:
        with monkeypatch.context() as patch:
            patch.setattr(storage._conn, "execute", check_before_upsert)
            await storage.save_session(_session("worker", "saved reply"))
        assert saw_upsert
        assert (await storage.get_session("worker")).messages[0].content == "saved reply"
    finally:
        await storage.close()


@pytest.mark.asyncio
async def test_existing_database_can_switch_modes_and_open_concurrently(tmp_path):
    path = tmp_path / "sessions.db"
    storage = SqliteSessionStorage()
    profile = {"path": str(path)}
    await storage.initialize(profile)
    try:
        await storage.save_session(_session("original", "kept"))
    finally:
        await storage.close()

    writers = [SqliteSessionStorage() for _ in range(3)]
    try:
        await asyncio.gather(*(writer.initialize({**profile, "journal_mode": "wal"}) for writer in writers))
        for writer in writers:
            async with writer._conn.execute("PRAGMA journal_mode") as cursor:
                assert (await cursor.fetchone())[0] == "wal"
            async with writer._conn.execute("PRAGMA synchronous") as cursor:
                assert (await cursor.fetchone())[0] == 2
            assert (await writer.get_session("original")).messages[0].content == "kept"
        await asyncio.gather(*(writer.save_session(_session(f"seat-{i}", str(i))) for i, writer in enumerate(writers)))
    finally:
        await asyncio.gather(*(writer.close() for writer in writers))

    for options, expected in ((profile, "wal"), ({**profile, "journal_mode": "delete"}, "delete")):
        await storage.initialize(options)
        try:
            async with storage._conn.execute("PRAGMA journal_mode") as cursor:
                assert (await cursor.fetchone())[0] == expected
            assert (await storage.get_session("original")).messages[0].content == "kept"
            for index in range(len(writers)):
                assert (await storage.get_session(f"seat-{index}")).messages[0].content == str(index)
        finally:
            await storage.close()


@pytest.mark.asyncio
async def test_explicit_wal_refuses_a_store_that_cannot_enter_wal():
    storage = SqliteSessionStorage()
    with pytest.raises(SessionStorageError, match="SQLite kept journal mode memory"):
        await storage.initialize({"path": ":memory:", "journal_mode": "wal"})
    assert storage._conn is None


def test_invalid_sqlite_journal_mode_reports_its_configuration_path(tmp_path):
    result = StorageConfigValidator().validate({
        "storage": {"session": {"type": "sqlite", "path": str(tmp_path / "sessions.db")},
                    "sqlite": {"journal_mode": "bad"}},
    })
    assert not result.valid
    assert [issue.field for issue in result.errors] == ["storage.sqlite.journal_mode"]


@pytest.mark.parametrize("timeout_ms", [0, 1234])
async def test_sqlite_busy_timeout_environment_override_reaches_connection(tmp_path, monkeypatch, timeout_ms):
    from confy.loader import Config

    from llmcore.storage.manager import StorageManager

    monkeypatch.setenv("LLMCORE_STORAGE__SQLITE__BUSY_TIMEOUT_MS", str(timeout_ms))
    config = Config(prefix="LLMCORE", load_dotenv_file=False, defaults={"storage": {
        "session": {"type": "sqlite", "path": str(tmp_path / "sessions.db")},
        "sqlite": {"busy_timeout_ms": 5000},
    }})
    manager = StorageManager(config)
    try:
        await manager.initialize_storages(
            enable_health_monitoring=False, run_initial_health_check=False, enable_observability=False,
        )
        async with manager.session_storage._conn.execute("PRAGMA busy_timeout") as cursor:
            assert tuple(await cursor.fetchone()) == (timeout_ms,)
    finally:
        await manager.close_storages()


@pytest.mark.parametrize("invalid", [-1, True, 10.5, 2**31])
async def test_invalid_sqlite_timeout_is_rejected_before_connecting(tmp_path, invalid):
    path = tmp_path / "sessions.db"
    result = StorageConfigValidator().validate({"storage": {
        "session": {"type": "sqlite", "path": str(path)},
        "sqlite": {"busy_timeout_ms": invalid},
    }})
    assert [issue.field for issue in result.errors] == ["storage.sqlite.busy_timeout_ms"]
    with pytest.raises(ConfigError, match="milliseconds"):
        await SqliteSessionStorage().initialize({"path": str(path), "busy_timeout_ms": invalid})
    assert not path.exists()


@pytest.mark.asyncio
async def test_failed_schema_setup_keeps_only_preexisting_tables(tmp_path):
    path = tmp_path / "sessions.db"
    with closing(sqlite3.connect(path)) as database:
        database.execute("CREATE TABLE messages (id TEXT PRIMARY KEY)")

    storage = SqliteSessionStorage()
    try:
        with pytest.raises(SessionStorageError, match="no such column: session_id"):
            await storage.initialize({"path": str(path)})
        with closing(sqlite3.connect(path)) as database:
            tables = database.execute("SELECT name FROM sqlite_schema WHERE type = 'table'").fetchall()
            assert tables == [("messages",)]
    finally:
        await storage.close()


@pytest.mark.asyncio
async def test_saved_session_reuses_unchanged_rows_and_keeps_episodes(tmp_path):
    storage = SqliteSessionStorage()
    profile = {"path": str(tmp_path / "existing.db"), "sessions_table_name": "chat_snapshots"}
    await storage.initialize(profile)
    try:
        session = _session("worker", "first reply")
        session.context_items.append(ContextItem(type="user_text", content="pinned evidence"))
        episode = Episode(session_id=session.id, event_type="observation", data={"file": "a.py"})
        await storage.save_session(session)
        await storage.add_episode(episode)
        await storage.close()
        await storage.initialize(profile)

        before = storage._conn.total_changes
        await storage.save_session(session)
        assert await storage.get_episodes(session.id) == [episode]
        assert storage._conn.total_changes == before

        session.name = "renamed"
        await storage.save_session(session)
        assert storage._conn.total_changes == before + 1

        reply = Message(role="tool", content="file contents", tool_call_id="read-1")
        session.messages.append(reply)
        await storage.save_session(session)
        assert storage._conn.total_changes == before + 2
        await storage.close()
        await storage.initialize(profile)
        restored = await storage.get_session(session.id)
        assert restored.name == "renamed"
        assert [message.id for message in restored.messages] == [session.messages[0].id, reply.id]
        assert restored.messages[-1].tool_call_id == "read-1"
        assert restored.context_items == session.context_items
        assert await storage.get_episodes(session.id) == [episode]

        assert await storage.delete_session(session.id)
        assert await storage.get_episodes(session.id) == []
    finally:
        await storage.close()


@pytest.mark.asyncio
async def test_replace_snapshot_preserves_timestamp_ties_and_updates_payloads(tmp_path):
    storage = SqliteSessionStorage()
    await storage.initialize({"path": str(tmp_path / "sessions.db")})
    try:
        start = datetime(2025, 1, 1, tzinfo=UTC)
        later = start + timedelta(seconds=1)
        first = Message(role="user", content="question", timestamp=start)
        second = Message(role="assistant", content="answer", timestamp=start)
        third = Message(role="user", content="discarded", timestamp=later)
        context = ContextItem(type="user_text", content="original", timestamp=start)
        other = ContextItem(type="user_text", content="discarded", timestamp=start)
        session = ChatSession(messages=[first, second, third], context_items=[context, other])
        await storage.save_session(session)

        second.timestamp = later
        second.tool_calls = [
            {
                "id": "check",
                "type": "function",
                "function": {"name": "read_file", "arguments": "{}"},
            }
        ]
        second.metadata = {"source": "revised"}
        reply = Message(role="tool", content="ok", tool_call_id="check", timestamp=later)
        context.content = "revised"
        context.tokens = 4
        context.original_tokens = 8
        context.is_truncated = True
        session.messages = [second, reply, first]  # Sorted by time, then by snapshot order.
        session.context_items = [context]
        await storage.save_session(session)

        extra = Message(role="assistant", content="next", timestamp=later)
        session.messages = [reply, extra, second, first]  # Reorder the existing timestamp tie.
        await storage.save_session(session)
        restored = await storage.get_session(session.id)
        assert [message.id for message in restored.messages] == [
            first.id,
            reply.id,
            extra.id,
            second.id,
        ]
        assert restored.messages[-1].tool_calls == second.tool_calls
        assert restored.messages[-1].metadata == {"source": "revised"}
        assert restored.messages[1].tool_call_id == "check"
        assert restored.context_items == [context]

        session.messages.clear()
        session.context_items.clear()
        await storage.save_session(session)
        restored = await storage.get_session(session.id)
        assert restored.messages == []
        assert restored.context_items == []
    finally:
        await storage.close()


@pytest.mark.asyncio
async def test_failed_snapshot_replacement_rolls_back_parent_and_children(tmp_path):
    storage = SqliteSessionStorage()
    await storage.initialize({"path": str(tmp_path / "sessions.db")})
    try:
        original = _session("target", "retained")
        sibling = _session("sibling", "separately owned")
        await storage.save_session(original)
        await storage.save_session(sibling)
        candidate = original.model_copy(deep=True)
        candidate.name = "uncommitted"
        for invalid in [sibling.messages[0], candidate.messages[0]]:
            candidate.messages = [original.messages[0], invalid]
            with pytest.raises(SessionStorageError, match="UNIQUE constraint failed"):
                await storage.save_session(candidate)
            restored = await storage.get_session(original.id)
            assert restored.name == original.name
            assert [message.id for message in restored.messages] == [original.messages[0].id]
            assert (await storage.get_session(sibling.id)).messages[0].content == "separately owned"
    finally:
        await storage.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("journal_mode", ["preserve", "wal"])
async def test_parallel_saves_keep_every_worker_reply(tmp_path, monkeypatch, journal_mode):
    storage = SqliteSessionStorage()
    profile = {"path": str(tmp_path / "sessions.db"), "journal_mode": journal_mode}
    await storage.initialize(profile)
    started, release = asyncio.Event(), asyncio.Event()
    commit = storage._conn.commit

    async def hold_first_commit():
        if not started.is_set():
            started.set()
            await release.wait()
        await commit()

    monkeypatch.setattr(storage._conn, "commit", hold_first_commit)
    sessions = [_session(f"worker-{n}", f"receipt-{n}") for n in range(60)]
    pending = [asyncio.create_task(storage.save_session(sessions[0]))]
    try:
        await asyncio.wait_for(started.wait(), 5)
        pending.extend(
            asyncio.create_task(storage.save_session(session)) for session in sessions[1:]
        )
        await asyncio.sleep(0)  # Put the remaining operations on the shared connection.
        release.set()
        await asyncio.wait_for(asyncio.gather(*pending), 60)
        await storage.close()
        await storage.initialize(profile)
        restored = await asyncio.gather(*(storage.get_session(session.id) for session in sessions))
        assert [session.messages[0].content for session in restored] == [
            session.messages[0].content for session in sessions
        ]
    finally:
        release.set()
        await asyncio.gather(*pending, return_exceptions=True)
        await storage.close()


@pytest.mark.asyncio
async def test_cancelled_write_rolls_back_before_next_operation(tmp_path, monkeypatch):
    storage = SqliteSessionStorage()
    await storage.initialize({"path": str(tmp_path / "sessions.db")})
    await storage.save_session(_session("worker", "published"))
    started = asyncio.Event()
    commit = storage._conn.commit

    async def stop_before_commit():
        started.set()
        await asyncio.Future()

    monkeypatch.setattr(storage._conn, "commit", stop_before_commit)
    writer = asyncio.create_task(storage.save_session(_session("worker", "discarded")))
    try:
        await asyncio.wait_for(started.wait(), 5)
        reader = asyncio.create_task(storage.get_session("worker"))
        await asyncio.sleep(0)
        writer.cancel()
        with pytest.raises(asyncio.CancelledError):
            await writer
        original = await asyncio.wait_for(reader, 5)
        assert original.messages[0].content == "published"
        monkeypatch.setattr(storage._conn, "commit", commit)
        await storage.save_session(_session("replacement", "receipt"))
        assert (await storage.get_session("replacement")).messages[0].content == "receipt"
    finally:
        if not writer.done():
            writer.cancel()
            await asyncio.gather(writer, return_exceptions=True)
        await storage.close()


async def test_pinned_publication_excludes_other_writers_until_commit(tmp_path, monkeypatch):
    path = tmp_path / "sessions.db"
    storage = SqliteSessionStorage()
    await storage.initialize({"path": str(path), "journal_mode": "wal"})
    write_rows = storage._save_session_rows
    observed_transaction = False

    async def check_transaction(*args, **kwargs):
        nonlocal observed_transaction
        if not observed_transaction:
            def second_writer():
                with closing(sqlite3.connect(path, timeout=0)) as connection:
                    with pytest.raises(sqlite3.OperationalError, match="locked"):
                        connection.execute("BEGIN IMMEDIATE")

            await asyncio.to_thread(second_writer)
            observed_transaction = True
        return await write_rows(*args, **kwargs)

    try:
        await storage.save_session(_session("worker", "original"))
        prior = await storage.get_session("worker")
        pin = SessionInputPin.from_session(prior.id, prior)
        reply = prior.model_copy(deep=True)
        reply.name = "Published"
        monkeypatch.setattr(storage, "_save_session_rows", check_transaction)
        await storage.save_session_if_input(reply, pin)
        assert observed_transaction
        with pytest.raises(SessionInputChanged):
            await storage.save_session_if_input(prior, pin)
        assert not storage._conn.in_transaction
        assert (await storage.get_session("worker")).name == "Published"
    finally:
        await storage.close()
