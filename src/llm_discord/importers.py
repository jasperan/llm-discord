"""Read chat exports into Message objects. The format is detected from the file."""

import hashlib
import json
import re
from collections import Counter
from collections.abc import Iterator
from datetime import UTC, datetime
from pathlib import Path

from . import UserError
from .store import Message

SUPPORTED = (
    "DiscordChatExporter JSON, a Discord data package folder, Telegram Desktop JSON, "
    "WhatsApp .txt, or .jsonl with author and content"
)


def read(path: Path, me: str | None = None, channel: str | None = None) -> list[Message]:
    """Read one export. `me` names the account owner when a data package does not. `channel` names
    the chat when the file does not."""
    if not path.exists():
        raise UserError(f"{path} does not exist.")
    try:
        if path.is_dir():
            return list(_discord_package(path, me))
        if path.suffix == ".txt":
            return list(_whatsapp(path, channel))
        if path.suffix == ".jsonl":
            return list(_jsonl(path, channel))
        if path.suffix == ".json":
            data = json.loads(path.read_text(encoding="utf-8-sig"))
            if isinstance(data, dict) and "guild" in data and "messages" in data:
                return list(_chat_exporter(data))
            if isinstance(data, dict) and ("chats" in data or "messages" in data):
                return list(_telegram(data))
    except (KeyError, TypeError, ValueError) as error:
        raise UserError(f"{path} looks damaged or has an unexpected layout ({error!r}).") from error
    if path.suffix == ".zip":
        raise UserError(f"Unzip {path} first, then import what is inside.")
    raise UserError(f"{path} is not a format I know. Supported: {SUPPORTED}.")


def _timestamp(value: str | float) -> float:
    if isinstance(value, int | float):
        return float(value)
    moment = datetime.fromisoformat(value)
    return (moment if moment.tzinfo else moment.replace(tzinfo=UTC)).timestamp()


class _Ids:
    """Stable ids for exports that have none, so importing a newer export adds only what is new."""

    def __init__(self) -> None:
        self.seen: Counter[str] = Counter()

    def __call__(self, *parts: object) -> str:
        key = hashlib.sha1("\0".join(map(str, parts)).encode()).hexdigest()[:16]
        self.seen[key] += 1
        return f"{key}-{self.seen[key]}"


def _chat_exporter(data: dict) -> Iterator[Message]:
    channel = data["channel"]
    for m in data["messages"]:
        author = m["author"]
        if author.get("isBot") or m.get("type") not in ("Default", "Reply") or not m["content"]:
            continue
        yield Message(
            id=m["id"],
            channel_id=str(channel["id"]),
            channel=channel["name"],
            author_id=author["id"],
            author=author.get("nickname") or author["name"],
            content=m["content"],
            sent_at=_timestamp(m["timestamp"]),
            reply_to=(m.get("reference") or {}).get("messageId"),
            source="discord",
        )


def _discord_package(root: Path, me: str | None) -> Iterator[Message]:
    """Settings > Data & Privacy > Request Data. Holds your own messages only."""
    files = sorted(root.rglob("c*/messages.json"))
    if not files:
        raise UserError(f"No c*/messages.json under {root}. Point me at the unzipped data package.")
    account = next(root.glob("[Aa]ccount/user.json"), None)
    user = json.loads(account.read_text(encoding="utf-8")) if account else {}
    name = me or user.get("global_name") or user.get("username")
    if not name:
        raise UserError("The package has no account/user.json, so pass your name with --me NAME.")
    author_id = str(user.get("id") or name)
    for file in files:
        info_file = file.with_name("channel.json")
        info = json.loads(info_file.read_text(encoding="utf-8")) if info_file.exists() else {}
        channel = info.get("name") or file.parent.name
        for m in json.loads(file.read_text(encoding="utf-8")):
            if m["Contents"]:
                yield Message(
                    str(m["ID"]),
                    file.parent.name,
                    channel,
                    author_id,
                    name,
                    m["Contents"],
                    _timestamp(m["Timestamp"]),
                )


def _telegram(data: dict) -> Iterator[Message]:
    chats = data["chats"]["list"] if "chats" in data else [data]
    for chat in chats:
        channel = chat.get("name") or "saved-messages"
        prefix = chat.get("id", channel)
        for m in chat["messages"]:
            text = m.get("text", "")
            if isinstance(text, list):  # rich text: plain strings mixed with {"type", "text"}
                text = "".join(part if isinstance(part, str) else part["text"] for part in text)
            if m.get("type") != "message" or not text or not m.get("from"):
                continue
            if "forwarded_from" in m or "via_bot" in m:
                continue  # somebody else's words
            reply = m.get("reply_to_message_id")
            yield Message(
                id=f"tg-{prefix}-{m['id']}",
                channel_id=f"tg-{prefix}",
                channel=channel,
                author_id=str(m["from_id"]),
                author=m["from"],
                content=text,
                sent_at=float(m["date_unixtime"]),
                reply_to=f"tg-{prefix}-{reply}" if reply else None,
            )


_WHATSAPP = re.compile(
    r"^\[?(\d{1,4})[./-](\d{1,2})[./-](\d{1,4}),? "
    r"(\d{1,2})[:.](\d{2})(?:[:.](\d{2}))?(?:\s?([ap])\.?\s?m\.?)?\]?(?: -)? (.*)$",
    re.IGNORECASE,
)
# Android marks what the app wrote with <...> or with English-like phrases, in the phone's language.
_WHATSAPP_NOISE = re.compile(
    r"<[^<>]+>"  # <Media omitted>, <Medien ausgeschlossen>, <Mídia oculta>
    r"|[^\n]+\.\w{2,4} \([^()\n]+\)"  # IMG-20240213-WA0001.jpg (file attached)
    r"|(image|video|audio|sticker|gif|document|contact card) omitted|null|POLL:.*"
    r"|(missed|silenced) (voice|video|group).*call.*"
    r"|(this message was|you) deleted.*|waiting for this message.*"
    r"|(diese nachricht wurde|du hast diese nachricht) gel.scht\.?|se elimin. este mensaje\.?"
    r"|(eliminaste|has eliminado) este mensaje\.?|(essa mensagem|mensagem) (foi )?apagada\.?"
    r"|(ce message a été|vous avez) supprimé.*|questo messaggio è stato eliminato\.?",
    re.IGNORECASE | re.DOTALL,
)
_WHATSAPP_EDITED = re.compile(r"\s*<[^<>\n]*(edit|bearbeitet|modifi)[^<>\n]*>$", re.IGNORECASE)
_LRM = "\u200e"  # iOS puts this invisible mark before everything a person did not type


def _whatsapp(path: Path, channel: str | None) -> Iterator[Message]:
    """Chat > More > Export chat, without media. Times are the phone's local time."""
    text = path.read_text(encoding="utf-8-sig")
    text = re.sub("[\u200f\u202a-\u202e]", "", text).replace("\u202f", " ").replace("\u00a0", " ")
    entries: list[tuple[re.Match, list[str]]] = []
    for line in text.splitlines():
        if match := _WHATSAPP.match(line.lstrip(_LRM)):
            entries.append((match, [match[8]]))
        elif entries:
            entries[-1][1].append(line)
    if not entries:
        raise UserError(f"{path} has no WhatsApp-style lines such as '31/12/2023, 22:10 - Ana: hi'.")
    if not channel:
        # iOS calls every file _chat.txt, in a folder named after the chat.
        name = path.resolve().parent.name if path.stem == "_chat" else path.stem
        name = re.sub(r"^WhatsApp Chat (with|-) |\s*\(\d+\)$", "", name)
        channel = name.strip("_ ") or "whatsapp"
    # 03/04 is ambiguous on one line. The whole file usually has a day above 12 that settles it.
    month_first = any(int(match[2]) > 12 for match, _ in entries)
    ids = _Ids()
    for match, lines in entries:
        author, colon, first = lines[0].partition(": ")
        if not colon or first.startswith(_LRM) or re.search('["“”„«]', author):
            continue  # 'Ana joined', an iOS notice or attachment, 'Ana changed the name to "Trip: 2024"'
        content = "\n".join([first, *lines[1:]]).replace(_LRM, "").strip()
        content = _WHATSAPP_EDITED.sub("", content)
        if not content or _WHATSAPP_NOISE.fullmatch(content):
            continue
        a, b, c = int(match[1]), int(match[2]), int(match[3])
        if a > 31:
            year, month, day = a, b, c
        else:
            year, month, day = (c, a, b) if month_first else (c, b, a)
        hour = int(match[4])
        if match[7]:
            hour = hour % 12 + (12 if match[7].lower() == "p" else 0)
        year += 2000 if year < 100 else 0
        sent_at = datetime(year, month, day, hour, int(match[5]), int(match[6] or 0), tzinfo=UTC).timestamp()
        # The id leaves the channel out: the same chat may be exported again under another file name.
        yield Message(ids(sent_at, author, content), channel, channel, author, author, content, sent_at)


def _jsonl(path: Path, channel: str | None) -> Iterator[Message]:
    """{"author": ..., "content": ...} per line, with optional channel, timestamp, id and author_id."""
    ids = _Ids()
    for number, line in enumerate(path.read_text(encoding="utf-8-sig").splitlines(), 1):
        if not line.strip():
            continue
        try:
            m = json.loads(line)
            author, content = m["author"], m["content"]
            if not isinstance(author, str) or not isinstance(content, str):
                raise TypeError("author and content must be text")
            sent_at = _timestamp(m.get("timestamp", number))
        except (KeyError, TypeError, ValueError) as error:
            raise UserError(
                f'{path}:{number} needs {{"author": ..., "content": ...}} and, if present, an ISO or Unix '
                f"timestamp ({error!r})."
            ) from error
        name = str(channel or m.get("channel") or path.stem)
        message_id = m.get("id") or ids(name, sent_at, author, content)
        yield Message(str(message_id), name, name, str(m.get("author_id", author)), author, content, sent_at)
