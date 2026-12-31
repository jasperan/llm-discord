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
from collections.abc import Collection, Iterable, Mapping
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


_URL = re.compile(
    r"<?https?://\S+|(?<![\w.@/])(?:www\.|discord\.gg/|discord(?:app)?\.com/invite/)\S+", re.IGNORECASE
)
_URL_HINT = re.compile(r"://|www\.|discord", re.IGNORECASE)
_CUSTOM_EMOJI = re.compile(r"<a?:(\w+):\d+>")
_USER_MENTION = re.compile(r"<@!?(\d+)>")
_OTHER_MARKUP = re.compile(r"<@&\d+>|<#\d+>|<t:-?\d+(?::\w)?>|</[\w -]+:\d+>|<id:\w+>")
_BOT_COMMAND = re.compile(r"^[!/$.][a-zA-Z]+(\s|$)")


def _mask_email(match: re.Match[str]) -> str:
    return "[email]" if match[1] else match[0]


_EMAIL = re.compile(r"[\w.+-]++(@[\w-]++\.[\w.-]*\w)?")
_EMAIL_DOMAIN = re.compile(r"@[\w-]++\.[\w.-]*\w")
_TOKEN = re.compile(r"\b[MNO][\w-]{22,27}\.[\w-]{6}\.[\w-]{27,}")
_JWT = re.compile(r"\beyJ[\w-]{10,}+\.[\w-]++\.[\w-]*+")
_KEY = re.compile(r"\b(?:(?:sk|pk|ghp|gho|xox[abp]|hf)[-_]|AKIA)[A-Za-z0-9_-]{16,}")
_KEY_PREFIX = re.compile(r"sk|pk|ghp|gho|xox|hf|AKIA")
_ACCOUNT = re.compile(r"\b[A-Z]{2}\d{2}(?: ?[A-Z0-9]{4}){3,7}(?: ?[A-Z0-9]{1,3})?\b")
_NUMBER = re.compile(r"\b(?:\d[ -]?){13,19}\b")
_IP = re.compile(r"\b\d{1,3}(?:\.\d{1,3}){3}\b")
_PHONE = re.compile(r"(?<!\w)\+?\d(?:[\s().-]*\d){8,12}(?!\w)")
_DIGIT = re.compile(r"\d")
# Things a model must not learn by heart. Order matters: tokens before phone numbers.
_PRIVATE = [
    (_EMAIL, _mask_email),
    (_TOKEN, "[token]"),
    (_JWT, "[token]"),
    (_KEY, "[token]"),
    (_ACCOUNT, "[account]"),
    (_NUMBER, "[number]"),
    (_IP, "[ip]"),
    (_PHONE, "[phone]"),
]


def clean_name(name: str) -> str:
    return " ".join(re.sub(r"[<>\n]", " ", name).split()) or "someone"


_PHONE_NAME = re.compile(r"[~+\s]*\d[\d\s().-]{6,}")


def _renames(names: Mapping[str, str]) -> dict[str, str]:
    return {str(key).casefold(): value for key, value in names.items()}


def _display_name(author_id: str, author: str, renames: Mapping[str, str]) -> str:
    return clean_name(renames.get(author_id.casefold()) or renames.get(author.casefold()) or author)


def display_name(author_id: str, author: str, names: Mapping[str, str]) -> str:
    """What friends call somebody. `names` maps an id, or the name in the export, to that."""
    return _display_name(author_id, author, _renames(names))


def identify(messages: Iterable[Message], names: Mapping[str, str]) -> dict[str, str]:
    """Map every author id to one display name.

    People change nicknames, so the newest counts. Contacts that were never saved show up in exports
    as phone numbers; they become "Person 1", "Person 2" in the order they first wrote.
    """
    latest: dict[str, tuple[float, str]] = {}
    first: dict[str, float] = {}
    for m in messages:
        if m.author_id not in latest or m.sent_at >= latest[m.author_id][0]:
            latest[m.author_id] = (m.sent_at, m.author)
        first[m.author_id] = min(m.sent_at, first.get(m.author_id, m.sent_at))
    renames = _renames(names)
    result = {author_id: _display_name(author_id, name, renames) for author_id, (_, name) in latest.items()}
    unsaved = sorted((i for i, name in result.items() if _PHONE_NAME.fullmatch(name)), key=lambda i: first[i])
    return result | {author_id: f"Person {n}" for n, author_id in enumerate(unsaved, 1)}


def clean(content: str, users: Mapping[str, str] | None = None) -> str:
    """Drop links and Discord markup, mask private data. Returns "" when nothing is left to learn."""
    if _BOT_COMMAND.match(content):
        return ""
    text = content
    if _URL_HINT.search(text):
        text = _URL.sub("", text)
    if "<" in text:
        text = _CUSTOM_EMOJI.sub(r":\1:", text)
    if "<" in text:
        text = _USER_MENTION.sub(lambda m: "@" + (users or {}).get(m[1], "someone"), text)
    if "<" in text:
        text = _OTHER_MARKUP.sub("", text)
    if "@" in text and _EMAIL_DOMAIN.search(text):
        text = _EMAIL.sub(_mask_email, text)
    if "." in text:
        if "M" in text or "N" in text or "O" in text:
            text = _TOKEN.sub("[token]", text)
        if "." in text and "eyJ" in text:
            text = _JWT.sub("[token]", text)
    if _KEY_PREFIX.search(text):
        text = _KEY.sub("[token]", text)
    if _DIGIT.search(text):
        text = _ACCOUNT.sub("[account]", text)
    if _DIGIT.search(text):
        text = _NUMBER.sub("[number]", text)
    if _DIGIT.search(text):
        text = _IP.sub("[ip]", text)
    if _DIGIT.search(text):
        text = _PHONE.sub("[phone]", text)
    lines = (" ".join(line.split()) for line in text.splitlines())
    return "\n".join(line for line in lines if line)


def windows(
    messages: Iterable[Message], people: Mapping[str, str], ignore_channels: Iterable[str] = ()
) -> list[Window]:
    """Group messages (ordered by channel, then time) into conversations of at most WINDOW_BYTES.

    `people` is what `identify` returns.
    """
    ignored = {channel.casefold().lstrip("#") for channel in ignore_channels}
    messages = [m for m in messages if m.channel.casefold().lstrip("#") not in ignored]
    author_of = {m.id: m.author_id for m in messages}

    result: list[Window] = []
    previous: Message | None = None
    size = 0
    for m in messages:
        text = clean(m.content, people)
        if not text:
            continue
        # Only spell out who a reply is for when it is not obvious from the order.
        target = author_of.get(m.reply_to or "")
        if target and previous and target not in (previous.author_id, m.author_id):
            text = f"@{people[target]} {text}"
        turn = Turn(people[m.author_id], text)
        length = len(render_turn(turn).encode())
        new_session = (
            previous is None
            or m.channel_id != previous.channel_id
            or m.sent_at - previous.sent_at > SESSION_GAP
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


def spans(window: Window, names: Collection[str]) -> list[tuple[int, int]]:
    """Where these people's messages are in `render(*window)`, as character ranges.

    A range starts after "<name>" and ends after the "<" of the next message, which is what
    tells the model to stop.
    """
    result = []
    position = len(render(window.channel, []))
    for turn in window.turns:
        end = position + len(render_turn(turn))
        if turn.name in names:
            result.append((position + len(turn.name) + 2, end + 1))
        position = end
    return result


def prompt(channel: str, history: list[Turn], speaker: str | None = None) -> str:
    """The transcript so far, cut to the newest messages. With `speaker`, ready for their message."""
    kept: list[Turn] = []
    size = 0
    for turn in reversed(history):
        size += len(render_turn(turn).encode())
        if kept and size > WINDOW_BYTES:
            break
        kept.append(turn)
    return render(channel, reversed(kept)) + (f"<{speaker}>" if speaker else "")


def parse(completion: str) -> str:
    """The message in a completion of `prompt(..., speaker)`, up to where the next person starts."""
    return "\n".join(line.strip() for line in completion.split("\n<")[0].split("\n")).strip()
