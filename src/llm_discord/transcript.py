"""The text format the model reads and writes.

A conversation is an IRC-style log, a format every base model has already seen:

    #general
    <Liza> are you coming tonight
    <Freddy> yes
     wait no
    <Liza> make up your mind

One message starts with "<name> ". Further lines of the same message are indented by
one space, so "\\n<" always means that the next person is talking. The whole group is
one transcript, and a single model learns both who speaks next and how they sound.
"""

import re
from collections.abc import Iterable, Mapping
from typing import NamedTuple

from .store import Message

SESSION_GAP = 4 * 3600  # seconds of silence that end a conversation
WINDOW_BYTES = 3000  # training example and prompt size; UTF-8 bytes / 3-4 is a safe token estimate


class Turn(NamedTuple):
    name: str
    text: str


class Window(NamedTuple):
    channel: str
    turns: list[Turn]


_URL = re.compile(r"<?https?://\S+", re.IGNORECASE)
_CUSTOM_EMOJI = re.compile(r"<a?:(\w+):\d+>")
_USER_MENTION = re.compile(r"<@!?(\d+)>")
_OTHER_MARKUP = re.compile(r"<@&\d+>|<#\d+>|<t:-?\d+(?::\w)?>|</[\w -]+:\d+>|<id:\w+>")
_BOT_COMMAND = re.compile(r"^[!/$.][a-zA-Z]+(\s|$)")
# Things a model must not learn by heart. Order matters: tokens before phone numbers.
_PRIVATE = [
    (re.compile(r"[\w.+-]+@[\w-]+\.[\w.-]*\w"), "[email]"),
    (re.compile(r"\b[MNO][\w-]{22,27}\.[\w-]{6}\.[\w-]{27,}"), "[token]"),
    (re.compile(r"\b(?:sk|pk|ghp|gho|xox[abp]|hf|AKIA)[-_]?[A-Za-z0-9_-]{16,}"), "[token]"),
    (re.compile(r"\b(?:\d[ -]?){13,19}\b"), "[number]"),
    (re.compile(r"(?<!\w)\+?\d(?:[\s().-]*\d){8,12}(?!\w)"), "[phone]"),
]


def clean_name(name: str) -> str:
    return " ".join(re.sub(r"[<>\n]", " ", name).split()) or "someone"


def clean(content: str, users: Mapping[str, str] | None = None) -> str:
    """Drop links and Discord markup, mask private data. Returns "" when nothing is left to learn."""
    if _BOT_COMMAND.match(content):
        return ""
    text = _URL.sub("", content)
    text = _CUSTOM_EMOJI.sub(r":\1:", text)
    text = _USER_MENTION.sub(lambda m: "@" + (users or {}).get(m[1], "someone"), text)
    text = _OTHER_MARKUP.sub("", text)
    for pattern, mask in _PRIVATE:
        text = pattern.sub(mask, text)
    lines = (" ".join(line.split()) for line in text.splitlines())
    return "\n".join(line for line in lines if line)


def windows(
    messages: Iterable[Message], names: Mapping[str, str] | None = None, ignore_channels: Iterable[str] = ()
) -> list[Window]:
    """Group messages (ordered by channel, then time) into conversations of at most WINDOW_BYTES.

    `names` maps what the export calls somebody (name or id) to what their friends call them.
    """
    ignored = {channel.casefold().lstrip("#") for channel in ignore_channels}
    messages = [m for m in messages if m.channel.casefold().lstrip("#") not in ignored]
    renames = {str(key).casefold(): value for key, value in (names or {}).items()}

    latest: dict[str, tuple[float, str]] = {}  # people change nicknames; use the newest everywhere
    for m in messages:
        if m.author_id not in latest or m.sent_at >= latest[m.author_id][0]:
            latest[m.author_id] = (m.sent_at, m.author)
    users = {
        author_id: clean_name(renames.get(author_id.casefold()) or renames.get(name.casefold()) or name)
        for author_id, (_, name) in latest.items()
    }
    author_of = {m.id: m.author_id for m in messages}

    result: list[Window] = []
    previous: Message | None = None
    size = 0
    for m in messages:
        text = clean(m.content, users)
        if not text:
            continue
        # Only spell out who a reply is for when it is not obvious from the order.
        target = author_of.get(m.reply_to or "")
        if target and previous and target not in (previous.author_id, m.author_id):
            text = f"@{users[target]} {text}"
        turn = Turn(users[m.author_id], text)
        length = len(render_turn(turn).encode())
        new_session = (
            previous is None or m.channel != previous.channel or m.sent_at - previous.sent_at > SESSION_GAP
        )
        if new_session or size + length > WINDOW_BYTES:
            result.append(Window(clean_name(m.channel), []))
            size = 0
        result[-1].turns.append(turn)
        size += length
        previous = m
    return result


def split(all_windows: list[Window], every: int = 10) -> tuple[list[Window], list[Window]]:
    """Hold out one window in `every`, spread over the whole history. Returns (train, held out)."""
    held_out = all_windows[every // 2 :: every]
    train = [w for i, w in enumerate(all_windows) if i % every != every // 2]
    return train, held_out


def render_turn(turn: Turn) -> str:
    return f"<{turn.name}> " + turn.text.replace("\n", "\n ") + "\n"


def render(channel: str, turns: Iterable[Turn]) -> str:
    return f"#{channel.lstrip('#')}\n" + "".join(map(render_turn, turns))


def prompt(channel: str, history: list[Turn], speaker: str | None = None) -> str:
    """The transcript so far, cut to the newest messages, ready for the next one.

    With `speaker` the model continues as that person; without it the model also picks who talks.
    """
    kept: list[Turn] = []
    size = 0
    for turn in reversed(history):
        size += len(render_turn(turn).encode())
        if kept and size > WINDOW_BYTES:
            break
        kept.append(turn)
    return render(channel, reversed(kept)) + (f"<{speaker}>" if speaker else "")


def parse(completion: str, speaker: str | None = None) -> Turn | None:
    """Read one generated message. None when the model produced something else."""
    if speaker is None:
        match = re.match(r"<([^<>\n]+)>", completion)
        if not match:
            return None
        speaker, completion = match[1], completion[match.end() :]
    text = "\n".join(line.strip() for line in completion.split("\n<")[0].split("\n")).strip()
    return Turn(speaker, text) if text else None
