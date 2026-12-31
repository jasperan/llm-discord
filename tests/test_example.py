"""The Donald Duck sample: an export of a made-up Discord server."""

import importlib.util
from pathlib import Path

from llm_discord import importers
from llm_discord.transcript import identify, windows

EXAMPLE = Path(__file__).parents[1] / "examples" / "donald-duck"


def test_the_export_is_up_to_date_with_the_chats(tmp_path, monkeypatch):
    spec = importlib.util.spec_from_file_location("build", EXAMPLE / "build.py")
    build = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(build)
    monkeypatch.setattr(build, "OUT", tmp_path)
    build.main()
    built = {file.name: file.read_text(encoding="utf-8") for file in tmp_path.iterdir()}
    kept = {file.name: file.read_text(encoding="utf-8") for file in (EXAMPLE / "discord-export").iterdir()}
    assert built == kept


def test_every_message_of_the_export_is_usable():
    messages = [m for file in (EXAMPLE / "discord-export").glob("*.json") for m in importers.read(file)]
    assert len({m.id for m in messages}) == len(messages)
    messages.sort(key=lambda m: (m.channel_id, m.sent_at))
    turns = [t for w in windows(messages, identify(messages, {})) for t in w.turns]
    assert len(turns) == len(messages)
    assert sum(t.name == "Donald Duck" for t in turns) > 500
