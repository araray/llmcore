"""Round-trip provider-native tool history through the public facade and real stores."""

from uuid import uuid4

import pytest

from llmcore.api import LLMCore
from llmcore.context.messages import sanitize_tool_message_pairs
from llmcore.exceptions import SessionNotFoundError, SessionStorageError
from llmcore.models import ChatSession, Message
from llmcore.sessions.manager import SessionManager
from llmcore.storage.json_session import JsonSessionStorage
from llmcore.storage.sqlite_session import SqliteSessionStorage


@pytest.mark.asyncio
@pytest.mark.parametrize("backend", ["json", "sqlite"])
async def test_reserved_import_only_publishes_a_valid_new_session(tmp_path, backend):
    store = JsonSessionStorage() if backend == "json" else SqliteSessionStorage()
    await store.initialize({"path": str(tmp_path / "sessions")})
    client = LLMCore.__new__(LLMCore)
    client._session_manager = SessionManager(store)
    destination = str(uuid4())
    payload = {"session": {"metadata": {"untrusted": True}}, "messages": [{"content": "Transferred"}]}
    trusted = {"archive_digest": "reviewed"}
    options = {"format": "dict", "destination_id": destination, "destination_metadata": trusted}
    try:
        with pytest.raises(ValueError):
            await client.import_session({"messages": [*payload["messages"], {"timestamp": "invalid"}]}, **options)
        with pytest.raises(SessionNotFoundError):
            await client.get_session(destination)
        assert await client.import_session(payload, **options) == destination
        session = await client.get_session(destination)
        assert session.metadata == trusted and [row.content for row in session.messages] == ["Transferred"]
        pin = await client.get_session_input_pin(destination)
        prepared = client._with_initial_system_message(session, "Destination instructions")
        assert prepared.messages[:-1] == session.messages
        assert prepared.messages[-1].role == "system"
        assert prepared.messages[-1].content == "Destination instructions"
        assert client._with_initial_system_message(prepared, "Other instructions") is prepared
        assert await client.get_session_input_pin(destination) == pin
        with pytest.raises(ValueError, match="already exists"):
            await client.import_session(payload, **options)
        with pytest.raises(ValueError, match="require a new session"):
            await client.import_session(payload, merge_into=destination, **options)
        assert await client.get_session(destination) == session
    finally:
        await store.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("backend", ["json", "sqlite"])
async def test_reserved_fork_publishes_only_a_complete_copy(tmp_path, monkeypatch, backend):
    store = JsonSessionStorage() if backend == "json" else SqliteSessionStorage()
    await store.initialize({"path": str(tmp_path / "sessions")})
    client = LLMCore.__new__(LLMCore)
    client._session_manager = SessionManager(store)
    try:
        source = ChatSession(name="Parent")
        source.messages.append(Message(session_id=source.id, role="user", content="Reviewed"))
        await client._session_manager.save_session(source)
        destination_id = str(uuid4())
        options = {
            "destination_id": destination_id,
            "message_ids": [source.messages[0].id],
            "include_context_items": False,
        }
        if backend == "json":
            def interrupted_replace(*args):
                raise OSError("interrupted before publication")

            with monkeypatch.context() as patch:
                patch.setattr("llmcore.storage.json_session.os.replace", interrupted_replace)
                with pytest.raises(SessionStorageError, match="interrupted"):
                    await client.fork_session(source.id, **options)
            with pytest.raises(SessionNotFoundError):
                await client.get_session(destination_id)

        assert await client.fork_session(source.id, **options) == destination_id
        fork = await client.get_session(destination_id)
        assert fork.metadata["forked_from"] == source.id
        assert fork.messages[0].id != source.messages[0].id
        assert fork.messages[0].content == "Reviewed"
        with pytest.raises(ValueError, match="already exists"):
            await client.fork_session(source.id, **options)
        assert (await client.get_session(destination_id)) == fork
    finally:
        await store.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("backend", ["json", "sqlite"])
async def test_tool_archive_remains_paired_through_fresh_import_and_merge(tmp_path, backend):
    store = JsonSessionStorage() if backend == "json" else SqliteSessionStorage()
    await store.initialize(
        {"path": str(tmp_path / ("archive.db" if backend == "sqlite" else "files"))}
    )
    client = LLMCore.__new__(LLMCore)
    client._session_manager = SessionManager(store)
    try:
        source = ChatSession(name="Review")
        request = Message(
            session_id=source.id,
            role="assistant",
            content="",
            tokens=0,
            tool_calls=[
                {
                    "id": "call-1",
                    "type": "function",
                    "function": {"name": "read_file", "arguments": "{}"},
                }
            ],
        )
        result = Message(
            session_id=source.id, role="tool", content="approved evidence", tool_call_id="call-1"
        )
        source.messages.extend([request, result])
        await client._session_manager.save_session(source)
        archive = await client.export_session(source.id)
        copied_id = await client.import_session(archive)
        copied = await client.get_session(copied_id)
        assert copied.name == source.name and copied_id != source.id
        assert [m.id for m in copied.messages] != [request.id, result.id]
        assert copied.messages[0].tokens == 0
        assert copied.messages[0].tool_calls == request.tool_calls
        assert copied.messages[0].timestamp == request.timestamp
        assert copied.messages[1].tool_call_id == "call-1"

        assert await client.import_session(archive, merge_into=copied_id) == copied_id
        merged = await client.get_session(copied_id)
        assert len(merged.messages) == 4 and merged.messages == sanitize_tool_message_pairs(
            merged.messages
        )
        first, first_reply, second, second_reply = merged.messages
        assert first.tool_calls[0]["id"] == first_reply.tool_call_id == "call-1"
        assert second.tool_calls[0]["id"] == second_reply.tool_call_id != "call-1"
        assert second.timestamp > first_reply.timestamp
        assert second.metadata["llmcore_archive_timestamp"] == request.timestamp.isoformat()
        assert (await client.get_session(source.id)).messages[0].tool_calls == request.tool_calls

        with pytest.raises(ValueError):
            await client.import_session(
                {"messages": [{"role": "user", "content": "partial"}, {"timestamp": "invalid"}]},
                format="dict",
                merge_into=copied_id,
            )
        assert (await client.get_session(copied_id)).messages == merged.messages
    finally:
        await store.close()
