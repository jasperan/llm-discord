import sqlite3

from llm_discord.store import Message, Store
from llm_discord.transcript import identify, windows


def test_importing_twice_adds_nothing(tmp_path):
    store = Store(tmp_path / "m.db")
    message = Message("1", "c", "general", "7", "Ana", "hi", 1.0)
    assert store.add([message]) == 1
    assert store.add([message]) == 0
    assert store.messages() == [message]


def test_a_refusal_erases_the_text_from_disk_and_blocks_later_imports(tmp_path):
    store = Store(tmp_path / "m.db")
    secret = Message("1", "c", "g", "7", "Ana", "xyzzy-secret", 1.0)
    namesake = Message("2", "c", "g", "8", "Ana", "another Ana", 2.0)
    store.add([secret, namesake])
    store.opt_in("7", "500")
    assert store.refuse("7") == 1
    assert store.messages() == [namesake]
    assert not store.opted_in("7", "500")
    assert not any(b"xyzzy-secret" in file.read_bytes() for file in tmp_path.iterdir())
    assert store.add([secret]) == 0
    store.opt_in("7", "500")
    assert store.add([secret]) == 1


def test_consent_is_per_server(tmp_path):
    store = Store(tmp_path / "m.db")
    store.opt_in("7", "500")
    assert store.opted_in("7", "500")
    assert not store.opted_in("7", "501")


def test_only_the_owner_can_read_the_database(tmp_path):
    Store(tmp_path / "m.db")
    assert (tmp_path / "m.db").stat().st_mode & 0o077 == 0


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
    messages = Store(path).messages()
    assert len(windows(messages, identify(messages, {}))) == 1
    assert Store(path).refuse("123", username="ana#1") == 1
