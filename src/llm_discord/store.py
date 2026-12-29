"""The SQLite file that holds the messages, and who agreed or refused to be in it."""

import os
import sqlite3
from collections.abc import Iterable
from dataclasses import dataclass
from operator import attrgetter
from pathlib import Path

from . import UserError


@dataclass(slots=True)
class Message:
    id: str
    channel_id: str  # tells two channels called "general" apart
    channel: str
    author_id: str
    author: str
    content: str
    sent_at: float  # Unix seconds, UTC
    reply_to: str | None = None
    source: str = "import"  # "discord" when it came through the Discord API: the bot, or an exporter


_message_row = attrgetter(*Message.__slots__)


SCHEMA = """
CREATE TABLE IF NOT EXISTS messages (
    id         TEXT PRIMARY KEY,
    channel_id TEXT NOT NULL,
    channel    TEXT NOT NULL,
    author_id  TEXT NOT NULL,
    author     TEXT NOT NULL,
    content    TEXT NOT NULL,
    sent_at    REAL NOT NULL,
    reply_to   TEXT,
    source     TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS messages_by_time ON messages (channel_id, sent_at);
CREATE TABLE IF NOT EXISTS optins (
    author_id TEXT NOT NULL,
    guild_id  TEXT NOT NULL,
    PRIMARY KEY (author_id, guild_id)
);
CREATE TABLE IF NOT EXISTS refusals (
    author_id TEXT PRIMARY KEY,
    voice     TEXT -- set by `llm-discord forget NAME`: the name the bot must not speak as
);
"""


class Store:
    def __init__(self, path: str | Path):
        try:
            if str(path) != ":memory:":
                os.close(os.open(path, os.O_CREAT, 0o600))  # private messages: readable by the owner only
            self.db = sqlite3.connect(path)
            # WAL + NORMAL: a commit per message without an fsync per message.
            self.db.execute("PRAGMA journal_mode=WAL")
        except (OSError, sqlite3.Error) as error:
            raise UserError(f"{path} cannot be used as a message database: {error}.") from error
        self.db.execute("PRAGMA synchronous=NORMAL")
        self.db.execute("PRAGMA secure_delete=ON")  # overwrite deleted text
        self._migrate_v0()
        self.db.executescript(SCHEMA)

    def _migrate_v0(self) -> None:
        """Before 1.0 the table was (author, content): no ids, channels or times."""
        columns = [row[1] for row in self.db.execute("PRAGMA table_info(messages)")]
        if columns != ["author", "content"]:
            return
        with self.db:
            self.db.execute("ALTER TABLE messages RENAME TO messages_v0")
            for statement in SCHEMA.split(";"):
                self.db.execute(statement)
            # One second apart keeps the original order.
            self.db.execute(
                "INSERT INTO messages SELECT 'v0-' || rowid, 'v0', 'unknown', author, author, content, rowid,"
                " NULL, 'discord' FROM messages_v0 WHERE content != ''"
            )
            self.db.execute("DROP TABLE messages_v0")

    def add(self, messages: Iterable[Message]) -> int:
        """Insert messages, except known ids and people who refused. Returns how many were new."""
        before = self.db.total_changes
        with self.db:
            self.db.executemany(
                "INSERT OR IGNORE INTO messages SELECT ?, ?, ?, ?, ?, ?, ?, ?, ?"
                " WHERE NOT EXISTS (SELECT 1 FROM refusals WHERE author_id = ?)",
                ((row := _message_row(m)) + (m.author_id,) for m in messages),
            )
        return self.db.total_changes - before

    def edit(self, message_id: str, content: str) -> None:
        with self.db:
            self.db.execute("UPDATE messages SET content = ? WHERE id = ?", (content, message_id))

    def delete(self, message_ids: Iterable[str]) -> None:
        with self.db:
            self.db.executemany("DELETE FROM messages WHERE id = ?", ((i,) for i in message_ids))

    def messages(self) -> list[Message]:
        """Every message, oldest first within each channel."""
        rows = self.db.execute("SELECT * FROM messages ORDER BY channel_id, sent_at, rowid")
        return [Message(*row) for row in rows]

    def opt_in(self, author_id: str, guild_id: str) -> None:
        with self.db:
            self.db.execute("DELETE FROM refusals WHERE author_id = ?", (author_id,))
            self.db.execute("INSERT OR IGNORE INTO optins VALUES (?, ?)", (author_id, guild_id))

    def opted_in(self, author_id: str, guild_id: str) -> bool:
        query = "SELECT 1 FROM optins WHERE author_id = ? AND guild_id = ?"
        return self.db.execute(query, (author_id, guild_id)).fetchone() is not None

    def refuse(self, author_id: str, username: str | None = None, voice: str | None = None) -> int:
        """Remember a refusal and erase what we have, everywhere. Returns how many messages that was.

        `username` finds rows from before 1.0, which have no author id.
        """
        with self.db:
            self.db.execute("INSERT OR REPLACE INTO refusals VALUES (?, ?)", (author_id, voice))
            self.db.execute("DELETE FROM optins WHERE author_id = ?", (author_id,))
            deleted = self.db.execute(
                "DELETE FROM messages WHERE author_id = ? OR (channel_id = 'v0' AND author = ?)",
                (author_id, username),
            ).rowcount
        self.db.execute("PRAGMA wal_checkpoint(TRUNCATE)")  # the log file still holds the text
        return deleted

    def refusals(self) -> dict[str, str | None]:
        """Who refused: author id, and the voice to silence when the owner named one."""
        return dict(self.db.execute("SELECT author_id, voice FROM refusals").fetchall())

    def close(self) -> None:
        self.db.close()
