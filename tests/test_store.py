import sqlite3

from llm_discord.store import Message, Store
from llm_discord.transcript import windows


def test_importing_twice_adds_nothing(tmp_path):
    store = Store(tmp_path / "m.db")
    message = Message("1", "general", "7", "Ana", "hi", 1.0)
    assert store.add([message]) == 1
    assert store.add([message]) == 0
    assert store.messages() == [message]


def test_optout_covers_other_sources_under_the_same_name(tmp_path):
    store = Store(tmp_path / "m.db")
    store.add(
        [Message("1", "g", "7", "Ana", "discord", 1.0), Message("2", "g", "Ana", "Ana", "whatsapp", 2.0)]
    )
    assert store.opt_out("7", "Ana") == 1
    assert store.messages() == []


def test_database_from_before_1_0_is_migrated_in_order(tmp_path):
    path = tmp_path / "messages.db"
    old = sqlite3.connect(path)
    old.execute("CREATE TABLE messages (author text, content text)")
    old.executemany("INSERT INTO messages VALUES (?, ?)", [("ana#1", "hi"), ("leo#2", ""), ("leo#2", "yo")])
    old.commit()
    old.close()
    for _ in range(2):  # opening it again must not migrate again
        store = Store(path)
        assert [(m.author, m.content) for m in store.messages()] == [("ana#1", "hi"), ("leo#2", "yo")]
        store.close()
    assert len(windows(Store(path).messages())) == 1
