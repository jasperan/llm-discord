"""Turn Bernard Shaw's Pygmalion into a DiscordChatExporter-style JSON export.

    uv run examples/pygmalion/build.py     # rewrites pygmalion.json next to this file

The play is Project Gutenberg eBook 3825. Stage directions are dropped, characters
who are named late are given their name from the start (the Flower Girl is Liza),
and long speeches are cut at sentence ends into bursts of short messages, which is
how people type in a chat.
"""

import json
import re
import urllib.request
from datetime import UTC, datetime, timedelta
from pathlib import Path

SOURCE = "https://www.gutenberg.org/cache/epub/3825/pg3825.txt"
OUT = Path(__file__).with_name("pygmalion.json")
BURST = 160  # characters per message, roughly
PLAIN_QUOTES = str.maketrans("‘’“”", "''\"\"")

CAST = {
    "Liza": ["THE FLOWER GIRL", "LIZA"],
    "Higgins": ["THE NOTE TAKER", "HIGGINS"],
    "Pickering": ["THE GENTLEMAN", "PICKERING"],
    "Doolittle": ["DOOLITTLE"],
    "Mrs Pearce": ["MRS. PEARCE"],
    "Mrs Higgins": ["MRS. HIGGINS"],
    "Freddy": ["FREDDY"],
    "Clara": ["THE DAUGHTER", "MISS EYNSFORD HILL", "CLARA"],
    "Mrs Eynsford Hill": ["THE MOTHER", "MRS. EYNSFORD HILL"],
}
SPEAKER = {alias: name for name, aliases in CAST.items() for alias in aliases}
START = {
    "I": datetime(1912, 6, 1, 23, 15, tzinfo=UTC),
    "II": datetime(1912, 6, 2, 11, 0, tzinfo=UTC),
    "III": datetime(1912, 9, 14, 16, 30, tzinfo=UTC),
    "IV": datetime(1912, 12, 7, 0, 0, tzinfo=UTC),
    "V": datetime(1912, 12, 7, 11, 0, tzinfo=UTC),
}


def bursts(speech: str) -> list[str]:
    """Split a speech at sentence ends into chunks of about BURST characters."""
    out: list[str] = []
    for sentence in re.split(r"(?<!\bMr\.)(?<!\bMrs\.)(?<!\bSt\.)(?<=[.!?])\s+(?=[A-Z“])", speech):
        if out and len(out[-1]) + len(sentence) < BURST:
            out[-1] += " " + sentence
        else:
            out.append(sentence)
    return out


def speeches(text: str):
    """Yield (act, speaker, speech) for every line of dialogue."""
    text = text.replace("\r\n", "\n")
    play = text[text.index("\nACT I\n") : text.index("The rest of the story need not be shown")]
    line = re.compile(rf"^({'|'.join(map(re.escape, SPEAKER))})\b\.?\s*(.*)$", re.S)
    act = ""
    for paragraph in re.split(r"\n\s*\n", play):
        paragraph = paragraph.strip()
        if heading := re.fullmatch(r"ACT ([IV]+)", paragraph):
            act = heading[1]
        elif spoken := line.match(paragraph):
            speech = re.sub(r"\[[^\]]*\]", " ", spoken[2])
            speech = re.sub(r"\s+([.,!?;])", r"\1", " ".join(speech.split()))
            speech = re.sub(r"(?<!\.)([.!?—])\.(?!\.)", r"\1", speech)
            speech = speech.replace("_", "").lstrip(".,; ").translate(PLAIN_QUOTES)
            if speech:
                yield act, SPEAKER[spoken[1]], speech


def main() -> None:
    with urllib.request.urlopen(SOURCE, timeout=60) as response:
        text = response.read().decode("utf-8-sig")
    ids = {name: str(1000 + i) for i, name in enumerate(CAST)}
    messages, clock, current = [], START["I"], ""
    for act, name, speech in speeches(text):
        if act != current:
            current, clock = act, START[act]
        for burst in bursts(speech):
            clock += timedelta(seconds=3 + len(burst) // 12)
            messages.append(
                {
                    "id": str(100000 + len(messages)),
                    "type": "Default",
                    "timestamp": clock.isoformat(),
                    "content": burst,
                    "author": {
                        "id": ids[name],
                        "name": name.lower().replace(" ", "_"),
                        "nickname": name,
                        "isBot": False,
                    },
                }
            )
    export = {
        "guild": {"id": "1", "name": "Pygmalion"},
        "channel": {"id": "2", "type": "GuildTextChat", "name": "wimpole-street"},
        "messages": messages,
        "messageCount": len(messages),
    }
    OUT.write_text(json.dumps(export, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(f"{len(messages)} messages -> {OUT}")


if __name__ == "__main__":
    main()
