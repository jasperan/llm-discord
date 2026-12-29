import json
from datetime import UTC, datetime

import pytest

from llm_discord import UserError, importers


def when(*parts):
    return datetime(*parts, tzinfo=UTC).timestamp()


def rows(messages):
    return [(m.author, m.content) for m in messages]


def test_discord_chat_exporter(tmp_path):
    def entry(i, content, **extra):
        return {
            "id": str(i),
            "type": "Default",
            "timestamp": "2024-05-01T10:00:00.123+02:00",
            "content": content,
            "author": {"id": "7", "name": "ana_1", "nickname": "Ana", "isBot": False},
            **extra,
        }

    file = tmp_path / "x.json"
    bot = {"id": "9", "name": "mee6", "nickname": "MEE6", "isBot": True}
    data = {
        "guild": {"id": "1", "name": "friends"},
        "channel": {"id": "2", "name": "general"},
        "messages": [
            entry(1, "hi"),
            entry(2, "level up!", author=bot),
            entry(3, ""),
            entry(4, "Pinned a message.", type="ChannelPinnedMessage"),
            entry(5, "yes", type="Reply", reference={"messageId": "1", "channelId": "2", "guildId": "1"}),
        ],
    }
    file.write_text(json.dumps(data), encoding="utf-8")
    messages = importers.read(file)
    assert rows(messages) == [("Ana", "hi"), ("Ana", "yes")]
    assert messages[0].sent_at == pytest.approx(when(2024, 5, 1, 8), abs=1)
    assert messages[1].reply_to == "1"


def test_discord_data_package(tmp_path):
    channel = tmp_path / "Messages" / "c42"
    channel.mkdir(parents=True)
    (channel / "channel.json").write_text('{"id": "42", "type": "GUILD_TEXT", "name": "general"}')
    (channel / "messages.json").write_text(
        '[{"ID": 5, "Timestamp": "2024-01-02 03:04:05", "Contents": "hi", "Attachments": ""}]'
    )
    with pytest.raises(UserError, match="--me"):
        importers.read(tmp_path)
    assert rows(importers.read(tmp_path, me="Ana")) == [("Ana", "hi")]
    (tmp_path / "Account").mkdir()
    (tmp_path / "Account" / "user.json").write_text(
        '{"id": "7", "username": "ana_1", "global_name": "Ana B"}'
    )
    [message] = importers.read(tmp_path)
    assert (message.author, message.author_id, message.channel) == ("Ana B", "7", "general")
    assert message.sent_at == when(2024, 1, 2, 3, 4, 5)


def test_telegram(tmp_path):
    file = tmp_path / "result.json"
    base = {"type": "message", "from": "Ana", "from_id": "user7", "date_unixtime": "1700000000"}
    data = {
        "name": "friends",
        "id": 1,
        "messages": [
            {"id": 1, "type": "service", "actor": "Ana", "text": ""},
            {**base, "id": 2, "text": ["see ", {"type": "bold", "text": "this"}]},
            {**base, "id": 3, "text": "ok", "reply_to_message_id": 2},
            {**base, "id": 4, "text": "BREAKING", "forwarded_from": "CNN"},
            {**base, "id": 5, "text": "🎲 6", "via_bot": "@dice"},
        ],
    }
    file.write_text(json.dumps(data))
    messages = importers.read(file)
    assert rows(messages) == [("Ana", "see this"), ("Ana", "ok")]
    assert messages[1].reply_to == messages[0].id


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        (
            "13/02/2024, 21:05 - Messages are end-to-end encrypted.\n"
            "13/02/2024, 21:05 - Ana: hi\nsecond line\n"
            "13/02/2024, 21:06 - Leo: <Media omitted>\n"
            "03/04/2024, 21:06 - Leo: note: colon",
            [("Ana", "hi\nsecond line", (2024, 2, 13, 21, 5)), ("Leo", "note: colon", (2024, 4, 3, 21, 6))],
        ),
        (
            "\u200e[2/13/24, 9:05:07\u202fPM] Ana: hi\n[2/14/24, 12:00:00\u202fAM] Leo: \u200eimage omitted\n"
            "[2/14/24, 12:01:00\u202fAM] Leo: midnight",
            [("Ana", "hi", (2024, 2, 13, 21, 5, 7)), ("Leo", "midnight", (2024, 2, 14, 0, 1))],
        ),
        ("13.02.24, 21:05 - Ana: hallo", [("Ana", "hallo", (2024, 2, 13, 21, 5))]),
    ],
)
def test_whatsapp(tmp_path, text, expected):
    file = tmp_path / "WhatsApp Chat with Friends.txt"
    file.write_text(text, encoding="utf-8")
    messages = importers.read(file)
    assert [(m.author, m.content, m.sent_at) for m in messages] == [(a, c, when(*t)) for a, c, t in expected]
    assert messages[0].channel == "Friends"


@pytest.mark.parametrize(
    "line",
    [
        "13/02/2024, 21:05 - Ana: <Medien ausgeschlossen>",
        "13/02/2024, 21:05 - Ana: <Mídia oculta>",
        "13/02/2024, 21:05 - Ana: IMG-20240213-WA0001.jpg (file attached)",
        "13/02/2024, 21:05 - Ana: Leo Work.vcf (archivo adjunto)",
        "13/02/2024, 21:05 - Ana: This message was deleted",
        "13/02/2024, 21:05 - Ana: Diese Nachricht wurde gelöscht.",
        "13/02/2024, 21:05 - Ana: Se eliminó este mensaje",
        "13/02/2024, 21:05 - Ana: Mensagem apagada",
        "13/02/2024, 21:05 - Ana: Missed voice call",
        "13/02/2024, 21:05 - Ana: POLL:\npizza?\nOPTION: yes (1 vote)",
        '13/02/2024, 21:05 - Ana changed the group name from "x" to "Trip: 2024"',
        "[13/02/2024, 21:05:01] Friends: \u200eMessages and calls are end-to-end encrypted.",
        "\u200e[13/02/2024, 21:05:01] Ana: \u200e<attached: 00000012-PHOTO.jpg>",
        "[13/02/2024, 21:05:01] Ana: \u200eContact card omitted",
    ],
)
def test_whatsapp_notices_are_not_messages(tmp_path, line):
    file = tmp_path / "chat.txt"
    file.write_text(f"{line}\n14/02/2024, 10:00 - Leo: i <3 this <b>\n", encoding="utf-8")
    assert rows(importers.read(file)) == [("Leo", "i <3 this <b>")]


def test_whatsapp_edited_mark_is_removed(tmp_path):
    file = tmp_path / "chat.txt"
    file.write_text("13/02/2024, 21:05 - Ana: see you at 9 <This message was edited>\n", encoding="utf-8")
    assert rows(importers.read(file)) == [("Ana", "see you at 9")]


def test_whatsapp_channel_names(tmp_path):
    line = "[13/02/2024, 21:05:01] Ana: hi\n"
    folder = tmp_path / "WhatsApp Chat - Friends"
    folder.mkdir()
    files = [folder / "_chat.txt", tmp_path / "WhatsApp Chat with Friends (1).txt"]
    for file in files:
        file.write_text(line, encoding="utf-8")
    [first], [second] = map(importers.read, files)
    assert (first.channel, second.channel) == ("Friends", "Friends")
    assert first.id == second.id  # so importing both adds it once
    assert importers.read(files[0], channel="gang")[0].channel == "gang"


def test_whatsapp_ids_survive_a_newer_export(tmp_path):
    file = tmp_path / "chat.txt"
    file.write_text("13/02/2024, 21:05 - Ana: ok\n13/02/2024, 21:05 - Ana: ok\n", encoding="utf-8")
    first = {m.id for m in importers.read(file)}
    with file.open("a", encoding="utf-8") as f:
        f.write("14/02/2024, 21:05 - Ana: new\n")
    assert len(first) == 2
    assert first < {m.id for m in importers.read(file)}


def test_jsonl(tmp_path):
    file = tmp_path / "irc.jsonl"
    file.write_text(
        '{"author": "Ana", "content": "a"}\n\n'
        '{"author": "Leo", "content": "b", "timestamp": "2024-01-01T00:00:00Z", "channel": "x"}\n'
    )
    messages = importers.read(file)
    assert [(m.channel, m.author) for m in messages] == [("irc", "Ana"), ("x", "Leo")]
    assert messages[1].sent_at == when(2024, 1, 1)


@pytest.mark.parametrize(
    ("name", "content", "problem"),
    [
        ("a.jsonl", '{"author": "Ana"}', "a.jsonl:1 needs"),
        ("a.jsonl", '{"author": "Ana", "content": null}', "a.jsonl:1 needs"),
        ("a.zip", "PK", "Unzip"),
        ("a.json", "{broken", "damaged"),
        ("a.json", '{"guild": {}, "messages": [{}]}', "damaged"),
        ("a.json", "[]", "not a format I know"),
        ("a.csv", "x", "not a format I know"),
        ("a.txt", "just some notes", "no WhatsApp-style lines"),
    ],
)
def test_bad_files_explain_themselves(tmp_path, name, content, problem):
    file = tmp_path / name
    file.write_text(content)
    with pytest.raises(UserError, match=problem):
        importers.read(file)
    with pytest.raises(UserError, match="does not exist"):
        importers.read(tmp_path / "nope.json")
