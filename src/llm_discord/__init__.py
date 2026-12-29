"""Fine-tune a small LLM on a group chat and run it as a Discord bot."""

import json
from pathlib import Path

CONVERSATIONS = "conversations.json"  # in a run folder: the text it was trained on, and what was held out


class UserError(Exception):
    """A problem the user can fix. The CLI prints the message without a traceback."""


def load_run(run: Path) -> dict:
    """What `train` recorded about a run: base model, people, channels, losses."""
    file = run / "group.json"
    if not file.exists():
        raise UserError(f"{run} is not a training run (no group.json). Create one: llm-discord train")
    return json.loads(file.read_text(encoding="utf-8"))
