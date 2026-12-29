"""The SQLite file that holds the messages, and who agreed to be in it."""

import sqlite3
from collections.abc import Iterable
from dataclasses import astuple, dataclass
from pathlib import Path

from . import UserError


@dataclass(slots=True)
class Message:
    id: str
    channel: str
    author_id: str
    author: str
    content: str
    sent_at: float  # Unix seconds, UTC
    reply_to: str | None = None
    source: str = "import"  # "bot" when it was logged live through the Discord API


SCHEMA = """
CREATE TABLE IF NOT EXISTS messages (
    id        TEXT PRIMARY KEY,
    channel   TEXT NOT NULL,
    author_id TEXT NOT NULL,
    author    TEXT NOT NULL,
    content   TEXT NOT NULL,
    sent_at   REAL NOT NULL,
    reply_to  TEXT,
    source    TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS messages_by_time ON messages (channel, sent_at);
CREATE TABLE IF NOT EXISTS consent (
    author_id TEXT PRIMARY KEY,
    author    TEXT NOT NULL,
    opted_in  INTEGER NOT NULL
);
"""


class Store:
    def __init__(self, path: str | Path):
        self.db = sqlite3.connect(path)
        try:
            # WAL + NORMAL: a commit per message without an fsync per message.
            self.db.execute("PRAGMA journal_mode=WAL")
        except sqlite3.DatabaseError as error:
            raise UserError(f"{path} cannot be used as a message database: {error}.") from error
        self.db.execute("PRAGMA synchronous=NORMAL")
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
                "INSERT INTO messages SELECT 'v0-' || rowid, 'unknown', author, author, content, rowid, NULL,"
                " 'bot' FROM messages_v0 WHERE content != ''"
            )
            self.db.execute("DROP TABLE messages_v0")

    def add(self, messages: Iterable[Message]) -> int:
        """Insert messages, skipping ids that are already there. Returns how many were new."""
        before = self.db.total_changes
        with self.db:
            self.db.executemany(
                "INSERT OR IGNORE INTO messages VALUES (?, ?, ?, ?, ?, ?, ?, ?)", map(astuple, messages)
            )
        return self.db.total_changes - before

    def edit(self, message_id: str, content: str) -> None:
        with self.db:
            self.db.execute("UPDATE messages SET content = ? WHERE id = ?", (content, message_id))

    def delete(self, message_ids: Iterable[str]) -> None:
        with self.db:
            self.db.executemany("DELETE FROM messages WHERE id = ?", ((i,) for i in message_ids))

    def messages(self) -> list[Message]:
        """Every message from people who have not opted out, oldest first within each channel."""
        rows = self.db.execute(
            "SELECT * FROM messages WHERE NOT EXISTS (SELECT 1 FROM consent WHERE opted_in = 0"
            " AND (consent.author_id = messages.author_id OR consent.author = messages.author))"
            " ORDER BY channel, sent_at, rowid"
        )
        return [Message(*row) for row in rows]

    def opt_in(self, author_id: str, author: str) -> None:
        self._set_consent(author_id, author, True)

    def opt_out(self, author_id: str, author: str) -> int:
        """Remember the refusal and delete what we have. Returns how many messages were deleted."""
        self._set_consent(author_id, author, False)
        with self.db:
            return self.db.execute("DELETE FROM messages WHERE author_id = ?", (author_id,)).rowcount

    def _set_consent(self, author_id: str, author: str, opted_in: bool) -> None:
        with self.db:
            self.db.execute("INSERT OR REPLACE INTO consent VALUES (?, ?, ?)", (author_id, author, opted_in))

    def opted_in(self, author_id: str) -> bool:
        row = self.db.execute("SELECT opted_in FROM consent WHERE author_id = ?", (author_id,)).fetchone()
        return bool(row and row[0])

    def refusals(self) -> set[str]:
        """Names of the people who opted out."""
        return {row[0] for row in self.db.execute("SELECT author FROM consent WHERE opted_in = 0")}

    def close(self) -> None:
        self.db.close()
