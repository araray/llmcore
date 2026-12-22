# src/llmcore/storage/sqlite_session.py
"""
SQLite database storage for ChatSession objects and related data.

This module implements the BaseSessionStorage interface using the aiosqlite
library. It acts as an orchestrator, managing the database connection and
delegating specific data domain operations (Context Presets, Episodes) to
specialized helper modules.

REFACTORED: This class has been streamlined to focus on ChatSession management.
The logic for Context Presets and Episodes has been moved to
`sqlite_preset_helpers.py` and `sqlite_episode_helpers.py` respectively.
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import pathlib
import sqlite3
from collections import defaultdict
from contextlib import suppress
from datetime import UTC, datetime
from functools import wraps
from typing import TYPE_CHECKING, Any, Optional

try:
    import aiosqlite

    aiosqlite_available = True
except ImportError:
    aiosqlite_available = False
    aiosqlite = None

from .._cleanup import finish_cleanup
from ..exceptions import ConfigError, SessionInputChanged, SessionStorageError, StorageError
from ..models import (
    ChatSession,
    ContextItem,
    ContextItemType,
    ContextPreset,
    Episode,
    Message,
    Role,
)
from . import sqlite_episode_helpers, sqlite_preset_helpers
from .base_session import (
    BaseSessionStorage,
    embed_tool_fields_in_metadata,
    extract_tool_fields_from_metadata,
)
from .config_validator import (
    SQLITE_BUSY_TIMEOUT_ERROR,
    SQLITE_DEFAULT_BUSY_TIMEOUT_MS,
    SQLITE_JOURNAL_MODES,
    valid_sqlite_busy_timeout_ms,
)

if TYPE_CHECKING:
    from ..sessions.input_pin import SessionInputPin

logger = logging.getLogger(__name__)

# Default table names
DEFAULT_SESSIONS_TABLE = "sessions"
DEFAULT_MESSAGES_TABLE = "messages"
DEFAULT_SESSION_CONTEXT_ITEMS_TABLE = "session_context_items"
DEFAULT_CONTEXT_PRESETS_TABLE = "context_presets"
DEFAULT_CONTEXT_PRESET_ITEMS_TABLE = "context_preset_items"
DEFAULT_EPISODES_TABLE = "episodes"


def _connection_operation(method):
    """Keep an entire operation exclusive on the shared SQLite connection."""
    @wraps(method)
    async def run(self, *args, **kwargs):
        async with self._connection_lock:
            try:
                return await method(self, *args, **kwargs)
            except BaseException:
                # aiosqlite queues individual statements. Even if the caller
                # was cancelled, rollback must queue after its last statement
                # and before the next operation is allowed on the connection.
                if self._conn is not None:
                    try:
                        await self._conn.rollback()
                    except Exception:
                        logger.exception("Could not roll back SQLite session operation")
                raise

    return run


class SqliteSessionStorage(BaseSessionStorage):
    """
    Manages persistence of ChatSession, ContextPreset, and Episode objects in a
    SQLite database, delegating preset and episode logic to helper modules.
    """

    _db_path: pathlib.Path
    _conn: Optional["aiosqlite.Connection"] = None
    _sessions_table_name: str
    _messages_table_name: str
    _session_context_items_table_name: str
    _context_presets_table_name: str
    _context_preset_items_table_name: str
    _episodes_table_name: str

    def __init__(self) -> None:
        self._connection_lock = asyncio.Lock()

    @_connection_operation
    async def initialize(self, config: dict[str, Any]) -> None:
        """
        Initialize the SQLite database and create all necessary tables.

        Args:
            config: Configuration dictionary with database path and table names.

        Raises:
            ConfigError: If 'path' is not provided or aiosqlite is not installed.
            SessionStorageError: If the database cannot be initialized.
        """
        if not aiosqlite_available:
            raise ConfigError(
                "aiosqlite library is not installed. Please install `namandu-llmcore[sqlite]`."
            )

        db_path_str = config.get("path")
        if not db_path_str:
            raise ConfigError("SQLite session storage 'path' not specified in configuration.")
        journal_mode = config.get("journal_mode", "preserve")
        if journal_mode not in SQLITE_JOURNAL_MODES:
            raise ConfigError("Choose preserve, wal, or delete", fields=("storage.sqlite.journal_mode",))
        busy_timeout_ms = config.get("busy_timeout_ms", SQLITE_DEFAULT_BUSY_TIMEOUT_MS)
        if not valid_sqlite_busy_timeout_ms(busy_timeout_ms):
            raise ConfigError(SQLITE_BUSY_TIMEOUT_ERROR, fields=("storage.sqlite.busy_timeout_ms",))

        self._db_path = pathlib.Path(os.path.expanduser(db_path_str))
        self._sessions_table_name = config.get("sessions_table_name", DEFAULT_SESSIONS_TABLE)
        self._messages_table_name = config.get("messages_table_name", DEFAULT_MESSAGES_TABLE)
        self._session_context_items_table_name = config.get(
            "session_context_items_table_name", DEFAULT_SESSION_CONTEXT_ITEMS_TABLE
        )
        self._context_presets_table_name = config.get(
            "context_presets_table_name", DEFAULT_CONTEXT_PRESETS_TABLE
        )
        self._context_preset_items_table_name = config.get(
            "context_preset_items_table_name", DEFAULT_CONTEXT_PRESET_ITEMS_TABLE
        )
        self._episodes_table_name = config.get("episodes_table_name", DEFAULT_EPISODES_TABLE)

        try:
            self._db_path.parent.mkdir(parents=True, exist_ok=True)
            self._conn = await aiosqlite.connect(self._db_path)
            self._conn.row_factory = aiosqlite.Row
            async with self._conn.execute(f"PRAGMA busy_timeout = {busy_timeout_ms};"):
                pass
            await self._conn.execute("PRAGMA foreign_keys = ON;")
            if journal_mode != "preserve":
                await self._select_journal_mode(journal_mode)
            # SQLite autocommits standalone DDL. Publish the whole schema in one commit.
            await self._conn.execute("BEGIN IMMEDIATE;")
            await self._create_tables_if_not_exist()
            await self._conn.commit()
            logger.debug(f"SQLite storage initialized at: {self._db_path.resolve()}")
        except BaseException as exc:
            connection, self._conn = self._conn, None
            if connection is not None:
                with suppress(Exception):
                    await finish_cleanup(connection.close())
            if isinstance(exc, aiosqlite.Error):
                raise SessionStorageError(f"Could not initialize SQLite database: {exc}") from exc
            raise

    async def _select_journal_mode(self, requested: str) -> None:
        # The mode-changing PRAGMA can return SQLITE_BUSY immediately while
        # another connection opens the store, bypassing SQLite's busy handler.
        async with self._conn.execute("PRAGMA busy_timeout;") as cursor:
            (busy_ms,) = await cursor.fetchone()
        clock = asyncio.get_running_loop().time
        deadline = clock() + busy_ms / 1000
        while True:
            try:
                async with self._conn.execute(f"PRAGMA journal_mode = {requested};") as cursor:
                    (mode,) = await cursor.fetchone()
                break
            except aiosqlite.OperationalError as exc:
                code = getattr(exc, "sqlite_errorcode", 0)
                remaining = deadline - clock()
                if (code & 0xFF) != sqlite3.SQLITE_BUSY or remaining <= 0:
                    raise
                await asyncio.sleep(min(0.05, remaining))
        if mode != requested:
            raise SessionStorageError(f"SQLite kept journal mode {mode} while opening a {requested} session store.")
        if mode == "wal":
            await self._conn.execute("PRAGMA synchronous = FULL;")

    async def _create_tables_if_not_exist(self) -> None:
        """Creates all required tables in the SQLite database."""
        # Sessions table
        await self._conn.execute(f"""
            CREATE TABLE IF NOT EXISTS {self._sessions_table_name} (
                id TEXT PRIMARY KEY, name TEXT, created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL, metadata TEXT
            )
        """)
        # Messages table
        await self._conn.execute(f"""
            CREATE TABLE IF NOT EXISTS {self._messages_table_name} (
                id TEXT PRIMARY KEY, session_id TEXT NOT NULL, role TEXT NOT NULL,
                content TEXT NOT NULL, timestamp TEXT NOT NULL, tokens INTEGER, metadata TEXT,
                FOREIGN KEY (session_id) REFERENCES {self._sessions_table_name}(id) ON DELETE CASCADE
            )
        """)
        await self._conn.execute(
            f"CREATE INDEX IF NOT EXISTS idx_messages_session_timestamp ON {self._messages_table_name} (session_id, timestamp);"
        )

        # Session ContextItems table
        await self._conn.execute(f"""
            CREATE TABLE IF NOT EXISTS {self._session_context_items_table_name} (
                id TEXT NOT NULL, session_id TEXT NOT NULL, item_type TEXT NOT NULL,
                source_id TEXT, content TEXT NOT NULL, tokens INTEGER, metadata TEXT,
                timestamp TEXT NOT NULL, is_truncated INTEGER DEFAULT 0, original_tokens INTEGER,
                PRIMARY KEY (session_id, id),
                FOREIGN KEY (session_id) REFERENCES {self._sessions_table_name}(id) ON DELETE CASCADE
            )
        """)
        # ContextPresets table
        await self._conn.execute(f"""
            CREATE TABLE IF NOT EXISTS {self._context_presets_table_name} (
                name TEXT PRIMARY KEY, description TEXT, created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL, metadata TEXT
            )
        """)
        # ContextPresetItems table
        await self._conn.execute(f"""
            CREATE TABLE IF NOT EXISTS {self._context_preset_items_table_name} (
                item_id TEXT NOT NULL, preset_name TEXT NOT NULL, type TEXT NOT NULL,
                content TEXT, source_identifier TEXT, metadata TEXT,
                PRIMARY KEY (preset_name, item_id),
                FOREIGN KEY (preset_name) REFERENCES {self._context_presets_table_name}(name) ON DELETE CASCADE
            )
        """)
        # Episodes table
        await self._conn.execute(f"""
            CREATE TABLE IF NOT EXISTS {self._episodes_table_name} (
                episode_id TEXT PRIMARY KEY, session_id TEXT NOT NULL,
                timestamp TEXT NOT NULL, event_type TEXT NOT NULL, data TEXT NOT NULL,
                FOREIGN KEY (session_id) REFERENCES {self._sessions_table_name}(id) ON DELETE CASCADE
            )
        """)
        await self._conn.execute(
            f"CREATE INDEX IF NOT EXISTS idx_episodes_session_timestamp ON {self._episodes_table_name} (session_id, timestamp);"
        )

    # --- Session Management ---

    @_connection_operation
    async def save_session(self, session: ChatSession) -> None:
        """Saves or updates a session, its messages, and context items."""
        await self._save_session(session)

    @_connection_operation
    async def save_session_if_input(self, session: ChatSession, input_pin: SessionInputPin) -> None:
        """Check the input and publish its successor in one write transaction."""
        if input_pin.session_id != session.id:
            raise ValueError("The input pin must name the saved session")
        await self._save_session(session, input_pin=input_pin)

    async def _save_session(self, session: ChatSession, *, input_pin: SessionInputPin | None = None) -> None:
        from ..sessions.input_pin import SessionInputPin

        if not self._conn:
            raise SessionStorageError("Database connection not initialized.")
        try:
            await self._conn.execute("BEGIN IMMEDIATE;")
            if input_pin is not None:
                current = await self._get_session(session.id)
                if SessionInputPin.from_session(session.id, current) != input_pin:
                    raise SessionInputChanged()
            await self._conn.execute(
                f"""
                INSERT INTO {self._sessions_table_name} (id, name, created_at, updated_at, metadata)
                VALUES (?, ?, ?, ?, ?)
                ON CONFLICT (id) DO UPDATE SET
                    name = excluded.name,
                    created_at = excluded.created_at,
                    updated_at = excluded.updated_at,
                    metadata = excluded.metadata
                WHERE name IS NOT excluded.name
                   OR created_at IS NOT excluded.created_at
                   OR updated_at IS NOT excluded.updated_at
                   OR metadata IS NOT excluded.metadata
            """,
                (
                    session.id,
                    session.name,
                    session.created_at.isoformat(),
                    session.updated_at.isoformat(),
                    json.dumps(session.metadata or {}),
                ),
            )

            await self._save_session_rows(
                self._messages_table_name,
                ("role", "content", "tokens", "metadata"),
                session.id,
                [
                    (
                        message.id,
                        message.timestamp.isoformat(),
                        str(message.role),
                        message.content,
                        message.tokens,
                        # The SQLite schema stores tool protocol fields in metadata.
                        json.dumps(embed_tool_fields_in_metadata(message)),
                    )
                    for message in session.messages
                ],
            )
            await self._save_session_rows(
                self._session_context_items_table_name,
                (
                    "item_type",
                    "source_id",
                    "content",
                    "tokens",
                    "metadata",
                    "is_truncated",
                    "original_tokens",
                ),
                session.id,
                [
                    (
                        item.id,
                        item.timestamp.isoformat(),
                        str(item.type),
                        item.source_id,
                        item.content,
                        item.tokens,
                        json.dumps(item.metadata or {}),
                        int(item.is_truncated),
                        item.original_tokens,
                    )
                    for item in session.context_items
                ],
            )
            await self._conn.commit()
        except aiosqlite.Error as e:
            raise SessionStorageError(f"Database error saving session '{session.id}': {e}")

    async def _save_session_rows(
        self,
        table: str,
        payload_columns: tuple[str, ...],
        session_id: str,
        rows: list[tuple[Any, ...]],
    ) -> None:
        """Apply changed timestamp groups in the caller's transaction.

        Reading a snapshot orders rows by timestamp and breaks ties in snapshot
        order. Replacing just the changed groups preserves that order without
        modifying identical rows. Delete first so a row can move between groups.
        """
        columns = ", ".join(("id", "timestamp", *payload_columns))
        saved = defaultdict(list)
        async with self._conn.execute(
            f"SELECT {columns} FROM {table} WHERE session_id = ? ORDER BY timestamp, rowid",
            (session_id,),
        ) as cursor:
            for row in await cursor.fetchall():
                saved[row["timestamp"]].append(tuple(row))

        desired = defaultdict(list)
        for row in rows:
            desired[row[1]].append(row)
        changed = [
            timestamp
            for timestamp in saved.keys() | desired.keys()
            if saved.get(timestamp) != desired.get(timestamp)
        ]
        if not changed:
            return

        await self._conn.executemany(
            f"DELETE FROM {table} WHERE session_id = ? AND id = ?",
            [(session_id, row[0]) for timestamp in changed for row in saved.get(timestamp, ())],
        )
        placeholders = ", ".join("?" for _ in range(len(payload_columns) + 3))
        await self._conn.executemany(
            f"INSERT INTO {table} (session_id, {columns}) VALUES ({placeholders})",
            [(session_id, *row) for timestamp in changed for row in desired.get(timestamp, ())],
        )

    @_connection_operation
    async def get_session(self, session_id: str) -> ChatSession | None:
        """Read the parent, messages and context from one SQLite snapshot."""
        if not self._conn:
            raise SessionStorageError("Database connection not initialized.")
        try:
            await self._conn.execute("BEGIN;")
            session = await self._get_session(session_id)
            await self._conn.rollback()
            return session
        except aiosqlite.Error as exc:
            raise SessionStorageError(f"Database error retrieving session '{session_id}': {exc}") from exc

    async def _get_session(self, session_id: str) -> ChatSession | None:
        if not self._conn:
            raise SessionStorageError("Database connection not initialized.")
        try:
            async with self._conn.execute(
                f"SELECT * FROM {self._sessions_table_name} WHERE id = ?", (session_id,)
            ) as cursor:
                session_row = await cursor.fetchone()
            if not session_row:
                return None

            session_data = dict(session_row)
            session_data["metadata"] = json.loads(session_data.get("metadata") or "{}")
            session_data["created_at"] = datetime.fromisoformat(
                session_data["created_at"].replace("Z", "+00:00")
            )
            session_data["updated_at"] = datetime.fromisoformat(
                session_data["updated_at"].replace("Z", "+00:00")
            )

            messages: list[Message] = []
            async with self._conn.execute(
                f"SELECT * FROM {self._messages_table_name} WHERE session_id = ? ORDER BY timestamp, rowid",
                (session_id,),
            ) as cursor:
                async for row in cursor:
                    msg_dict = dict(row)
                    msg_dict["metadata"] = json.loads(msg_dict.get("metadata") or "{}")
                    extract_tool_fields_from_metadata(msg_dict)
                    msg_dict["role"] = Role(msg_dict["role"])
                    msg_dict["timestamp"] = datetime.fromisoformat(
                        msg_dict["timestamp"].replace("Z", "+00:00")
                    )
                    messages.append(Message.model_validate(msg_dict))
            session_data["messages"] = messages

            context_items: list[ContextItem] = []
            async with self._conn.execute(
                f"SELECT * FROM {self._session_context_items_table_name} WHERE session_id = ? ORDER BY timestamp, rowid",
                (session_id,),
            ) as cursor:
                async for row in cursor:
                    item_dict = dict(row)
                    item_dict["metadata"] = json.loads(item_dict.get("metadata") or "{}")
                    item_dict["type"] = ContextItemType(item_dict.pop("item_type"))
                    item_dict["timestamp"] = datetime.fromisoformat(
                        item_dict["timestamp"].replace("Z", "+00:00")
                    )
                    item_dict["is_truncated"] = bool(item_dict.get("is_truncated", 0))
                    context_items.append(ContextItem.model_validate(item_dict))
            session_data["context_items"] = context_items

            return ChatSession.model_validate(session_data)
        except aiosqlite.Error as e:
            raise SessionStorageError(f"Database error retrieving session '{session_id}': {e}")

    @_connection_operation
    async def list_sessions(self) -> list[dict[str, Any]]:
        """Lists session metadata from SQLite."""
        if not self._conn:
            raise SessionStorageError("Database connection not initialized.")
        try:
            async with self._conn.execute(f"""
                SELECT s.id, s.name, s.created_at, s.updated_at, s.metadata,
                       (SELECT COUNT(*) FROM {self._messages_table_name} m WHERE m.session_id = s.id) as message_count,
                       (SELECT COUNT(*) FROM {self._session_context_items_table_name} ci WHERE ci.session_id = s.id) as context_item_count
                FROM {self._sessions_table_name} s ORDER BY s.updated_at DESC
            """) as cursor:
                rows = await cursor.fetchall()

            return [dict(row) for row in rows]
        except aiosqlite.Error as e:
            raise SessionStorageError(f"Database error listing sessions: {e}")

    @_connection_operation
    async def delete_session(self, session_id: str) -> bool:
        """Deletes a session and its associated data from SQLite."""
        if not self._conn:
            raise SessionStorageError("Database connection not initialized.")
        try:
            cursor = await self._conn.execute(
                f"DELETE FROM {self._sessions_table_name} WHERE id = ?", (session_id,)
            )
            await self._conn.commit()
            return cursor.rowcount > 0
        except aiosqlite.Error as e:
            raise SessionStorageError(f"Database error deleting session '{session_id}': {e}")

    @_connection_operation
    async def update_session_name(self, session_id: str, new_name: str) -> bool:
        """Updates the name for a specific session in SQLite."""
        if not self._conn:
            raise SessionStorageError("Database connection not initialized.")
        try:
            cursor = await self._conn.execute(
                f"UPDATE {self._sessions_table_name} SET name = ?, updated_at = ? WHERE id = ?",
                (new_name, datetime.now(UTC).isoformat(), session_id),
            )
            await self._conn.commit()
            return cursor.rowcount > 0
        except aiosqlite.Error as e:
            raise SessionStorageError(
                f"Database error updating session name for '{session_id}': {e}"
            )

    # --- Context Preset Management (Delegated) ---

    @_connection_operation
    async def save_context_preset(self, preset: ContextPreset) -> None:
        if not self._conn:
            raise StorageError("Database connection not initialized.")
        await sqlite_preset_helpers.save_context_preset(
            self._conn,
            preset,
            self._context_presets_table_name,
            self._context_preset_items_table_name,
        )

    @_connection_operation
    async def get_context_preset(self, preset_name: str) -> ContextPreset | None:
        if not self._conn:
            raise StorageError("Database connection not initialized.")
        return await sqlite_preset_helpers.get_context_preset(
            self._conn,
            preset_name,
            self._context_presets_table_name,
            self._context_preset_items_table_name,
        )

    @_connection_operation
    async def list_context_presets(self) -> list[dict[str, Any]]:
        if not self._conn:
            raise StorageError("Database connection not initialized.")
        return await sqlite_preset_helpers.list_context_presets(
            self._conn, self._context_presets_table_name, self._context_preset_items_table_name
        )

    @_connection_operation
    async def delete_context_preset(self, preset_name: str) -> bool:
        if not self._conn:
            raise StorageError("Database connection not initialized.")
        return await sqlite_preset_helpers.delete_context_preset(
            self._conn, preset_name, self._context_presets_table_name
        )

    @_connection_operation
    async def rename_context_preset(self, old_name: str, new_name: str) -> bool:
        if not self._conn:
            raise StorageError("Database connection not initialized.")
        return await sqlite_preset_helpers.rename_context_preset(
            self._conn,
            old_name,
            new_name,
            self._context_presets_table_name,
            self._context_preset_items_table_name,
        )

    # --- Episodic Memory Management (Delegated) ---

    @_connection_operation
    async def add_episode(self, episode: Episode) -> None:
        if not self._conn:
            raise StorageError("Database connection not initialized.")
        await sqlite_episode_helpers.add_episode(self._conn, episode, self._episodes_table_name)

    @_connection_operation
    async def get_episodes(
        self, session_id: str, limit: int = 100, offset: int = 0
    ) -> list[Episode]:
        if not self._conn:
            raise StorageError("Database connection not initialized.")
        return await sqlite_episode_helpers.get_episodes(
            self._conn, session_id, self._episodes_table_name, limit, offset
        )

    async def close(self) -> None:
        """Close the database connection."""
        async with self._connection_lock:
            if self._conn:
                await self._conn.close()
                self._conn = None
                logger.info("aiosqlite storage connection closed.")
