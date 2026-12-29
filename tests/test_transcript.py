import pytest

from llm_discord.store import Message
from llm_discord.transcript import (
    WINDOW_BYTES,
    Turn,
    clean,
    clean_name,
    parse,
    prompt,
    render,
    split,
    windows,
)


def msg(i, author, content, at=None, channel="general", **kw):
    return Message(str(i), channel, f"id-{author}", author, content, i * 60 if at is None else at, **kw)


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("look https://x.y/z?a=b", "look"),
        ("<https://example.com>", ""),
        ("nice <:pog:1234> <a:spin:99>", "nice :pog: :spin:"),
        ("<@42> and <@!7> in <#55> by <@&9>", "@Ana and @someone in by"),
        ("</ask:123456> <t:1700000000:R> ok", "ok"),
        ("!play despacito", ""),
        ("/shrug", ""),
        ("...what", "...what"),
        ("$5 is fine", "$5 is fine"),
        ("i <3 you, 1 < 2", "i <3 you, 1 < 2"),
        ("  two   spaces \n\n\n and lines ", "two spaces\nand lines"),
        ("mail me: ana.b+x@mail.example.com.", "mail me: [email]."),
        ("call +34 612 345 678 now", "call [phone] now"),
        ("(555) 123-4567", "([phone]"),
        ("card 4111 1111 1111 1111", "card [number]"),
        ("ghp_abcdefghijklmnopqrstuvwxyz0123456789", "[token]"),
        ("on 2024-01-02 at 10:30 i had 1,250,000 points", "on 2024-01-02 at 10:30 i had 1,250,000 points"),
    ],
)
def test_clean(raw, expected):
    assert clean(raw, {"42": "Ana"}) == expected


def test_names_cannot_break_the_format():
    assert clean_name("<b>\nBob ") == "b Bob"
    assert clean_name("<>") == "someone"


@pytest.mark.parametrize("text", ["hi", "a\nb", "a\n<Bob> not bob", "<3", "ends with >"])
def test_render_and_parse_round_trip(text):
    log = render("general", [Turn("Ana", text), Turn("Bob", "next")])
    assert parse(log.split("\n", 1)[1]) == Turn("Ana", text)


def test_parse_rejects_what_is_not_a_message():
    assert parse("no name here") is None
    assert parse("<Ana>   \n<Bob> hi") is None
    assert parse(" hey\n<Bob> hi", "Ana") == Turn("Ana", "hey")


def test_silence_and_channels_separate_conversations():
    hour = 3600
    found = windows(
        [
            msg(1, "Ana", "morning", at=0),
            msg(2, "Bob", "hey", at=1 * hour),
            msg(3, "Ana", "evening", at=9 * hour),
            msg(4, "Bob", "other place", at=9 * hour, channel="games"),
            msg(5, "Bob", "1", at=9 * hour, channel="counting"),
        ],
        ignore_channels=["#Counting"],
    )
    assert [(w.channel, [t.text for t in w.turns]) for w in found] == [
        ("general", ["morning", "hey"]),
        ("general", ["evening"]),
        ("games", ["other place"]),
    ]


def test_long_conversations_are_cut_and_nothing_is_lost():
    messages = [msg(i, "Ana", f"message {i} " + "x" * 90) for i in range(100)]
    found = windows(messages)
    assert sum(len(w.turns) for w in found) == 100
    assert all(len(render(*w).encode()) <= WINDOW_BYTES + 20 for w in found)


def test_newest_nickname_wins_and_names_can_be_mapped():
    messages = [msg(1, "xX_ana_Xx", "hi"), msg(2, "Ana", "me again"), msg(3, "leo#1", "yo <@id-Ana>")]
    messages[0].author_id = "id-Ana"
    turns = windows(messages, {"LEO#1": "Leo"})[0].turns
    assert [t.name for t in turns] == ["Ana", "Ana", "Leo"]


def test_a_reply_names_its_target_only_when_the_order_does_not_show_it():
    turns = windows(
        [
            msg(1, "Ana", "pizza?"),
            msg(2, "Bob", "yes", reply_to="1"),
            msg(3, "Leo", "no", reply_to="1"),
        ]
    )[0].turns
    assert [t.text for t in turns] == ["pizza?", "yes", "@Ana no"]


def test_split_keeps_held_out_conversations_out_of_training():
    found = windows([msg(i, "Ana", f"m{i}", at=i * 100_000) for i in range(25)])
    train, held_out = split(found)
    assert len(train) == 23
    assert [w.turns[0].text for w in held_out] == ["m5", "m15"]
    assert not {w.turns[0] for w in train} & {w.turns[0] for w in held_out}


def test_prompt_keeps_the_newest_messages():
    history = [Turn("Ana", f"{i} " + "x" * 100) for i in range(100)]
    text = prompt("general", history, "Bob")
    assert text.startswith("#general\n<Ana> ")
    assert "<Ana> 99 " in text and "<Ana> 0 " not in text
    assert text.endswith("\n<Bob>")
    assert len(text.encode()) <= WINDOW_BYTES + 30
