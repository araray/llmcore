"""Shared SQLite session storage under overlapping worker operations."""

import asyncio

import pytest

from llmcore.models import ChatSession, Message
from llmcore.storage.sqlite_session import SqliteSessionStorage

pytest.importorskip("aiosqlite")


def _session(name, reply):
    return ChatSession(id=name, messages=[Message(role="assistant", content=reply)])


@pytest.mark.asyncio
async def test_parallel_saves_keep_every_worker_reply(tmp_path, monkeypatch):
    storage = SqliteSessionStorage()
    profile = {"path": str(tmp_path / "sessions.db")}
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
        pending.extend(asyncio.create_task(storage.save_session(session)) for session in sessions[1:])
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
