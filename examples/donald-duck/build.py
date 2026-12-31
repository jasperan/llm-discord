"""Turn chats/*.txt into a Discord export, one JSON file per channel.

    uv run examples/donald-duck/build.py     # rewrites discord-export/

The files have the layout that DiscordChatExporter writes, so they show what an export of your own
server looks like. In chats/, a file is a channel and a blank line starts a new conversation.
"""

import json
from datetime import UTC, datetime, timedelta
from pathlib import Path

HERE = Path(__file__).parent
OUT = HERE / "discord-export"
SERVER = {"id": "000000000000000001", "name": "Duck Pond", "iconUrl": ""}
START = datetime(2026, 1, 1, 9, 0, tzinfo=UTC)
NICKNAMES = {"Donald": "Donald Duck"}  # the base model has heard of him, and of his uncle
DISCORD_EPOCH = 1420070400000  # Discord ids hold the time in milliseconds since 2015


def main() -> None:
    OUT.mkdir(exist_ok=True)
    members: dict[str, str] = {}
    total = 0
    for number, chat in enumerate(sorted((HERE / "chats").glob("*.txt"))):
        messages = []
        for day, conversation in enumerate(chat.read_text(encoding="utf-8").strip().split("\n\n")):
            # A day apart, so that the importer sees separate conversations.
            clock = START + timedelta(days=day, minutes=number)
            for line in conversation.splitlines():
                author, content = line.split(": ", 1)
                clock += timedelta(seconds=3 + len(content) // 12)
                milliseconds = int(clock.timestamp() * 1000) - DISCORD_EPOCH
                messages.append(
                    {
                        "id": str((milliseconds << 22) + number),
                        "type": "Default",
                        "timestamp": clock.isoformat(),
                        "timestampEdited": None,
                        "isPinned": False,
                        "content": content,
                        "author": {
                            "id": members.setdefault(author, f"{len(members) + 1001:018}"),
                            "name": author.lower(),
                            "nickname": NICKNAMES.get(author, author),
                            "isBot": False,
                        },
                        "attachments": [],
                        "embeds": [],
                        "reactions": [],
                        "mentions": [],
                    }
                )
        export = {
            "guild": SERVER,
            "channel": {
                "id": f"{number + 101:018}",
                "type": "GuildTextChat",
                "category": "Text Channels",
                "name": chat.stem,
                "topic": None,
            },
            "messages": messages,
            "messageCount": len(messages),
        }
        file = OUT / f"{chat.stem}.json"
        file.write_text(json.dumps(export, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        total += len(messages)
    print(f"{total} messages -> {OUT}")


if __name__ == "__main__":
    main()
