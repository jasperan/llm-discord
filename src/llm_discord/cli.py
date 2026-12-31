"""The llm-discord command."""

import argparse
import json
import os
import sys
from collections import Counter
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

import yaml
from rich.console import Console
from rich.markup import escape
from rich.table import Table

from . import UserError
from .group import MIN_MESSAGES
from .importers import SUPPORTED
from .importers import read as read_export
from .store import Message, Store
from .transcript import Turn, identify, render, split, windows

console = Console(highlight=False)
DEFAULT_CONFIG = Path("config.yaml")
PLACEHOLDER = "paste-your-discord-bot-token-here"  # as in config.example.yaml


@dataclass
class Config:
    token: str | None = None
    names: dict[str, str] = field(default_factory=dict)
    ignore_channels: list[str] = field(default_factory=list)

    @classmethod
    def load(cls, path: Path) -> "Config":
        data = {}
        if path != DEFAULT_CONFIG and not path.exists():
            raise UserError(f"{path} does not exist.")
        if path.exists():
            try:
                data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
            except yaml.YAMLError as error:
                raise UserError(f"{path} is not valid YAML: {error}") from error
            if not isinstance(data, dict):
                raise UserError(f"{path} must contain 'key: value' lines, see config.example.yaml.")
        if unknown := set(data) - {"API_TOKEN", "names", "ignore_channels"}:
            raise UserError(f"{path} has unknown settings: {', '.join(sorted(unknown))}.")
        names, ignored = data.get("names") or {}, data.get("ignore_channels") or []
        if not isinstance(names, dict) or not isinstance(ignored, list):
            raise UserError(
                f"In {path}, names must be 'old: new' lines and ignore_channels a list of '- name'."
            )
        token = data.get("API_TOKEN")
        return cls(
            token=os.environ.get("DISCORD_TOKEN") or (None if token == PLACEHOLDER else token),
            names={str(old): str(new) for old, new in names.items()},
            ignore_channels=[str(channel) for channel in ignored],
        )


class Chat:
    """What the database holds, read with the settings applied."""

    def __init__(self, args: argparse.Namespace):
        self.messages: list[Message] = Store(args.db).messages() if args.db.exists() else []
        if not self.messages:
            raise UserError(f"{args.db} has no messages yet. Start with: llm-discord import YOUR_EXPORT")
        config = Config.load(args.config)
        self.people = identify(self.messages, config.names)
        self.windows = windows(self.messages, self.people, config.ignore_channels)
        if not self.windows:
            raise UserError(f"{args.db} has no usable messages after cleaning and ignore_channels.")


def cmd_import(args: argparse.Namespace) -> None:
    for path in args.paths:
        messages = read_export(path, args.me, args.channel)
        new = Store(args.db).add(messages)
        console.print(f"{escape(str(path))}: {len(messages):,} messages, {new:,} new")


def cmd_forget(args: argparse.Namespace) -> None:
    messages: list[Message] = Store(args.db).messages() if args.db.exists() else []
    if not messages:
        raise UserError(f"{args.db} has no messages yet. Start with: llm-discord import YOUR_EXPORT")
    config = Config.load(args.config)
    people = identify(messages, config.names)
    ids = [author_id for author_id, name in people.items() if name.casefold() == args.name.casefold()]
    if not ids:
        raise UserError(f"Nobody is called {args.name}. See: llm-discord stats")
    store = Store(args.db)
    deleted = sum(store.refuse(author_id, voice=people[author_id]) for author_id in ids)
    console.print(
        f"Deleted {deleted:,} messages by {escape(args.name)}. Later imports skip them, and a running bot "
        "stops speaking as them.\nModels and run folders made before still contain them: delete those and "
        "train again."
    )


def cmd_stats(args: argparse.Namespace) -> None:
    chat = Chat(args)
    turns = [t for w in chat.windows for t in w.turns]
    counts = Counter(t.name for t in turns)
    length = Counter()
    for t in turns:
        length[t.name] += len(t.text.split())
    table = Table()
    table.add_column("person", overflow="ellipsis", no_wrap=True)
    for column in ("messages", "share", "words each"):
        table.add_column(column, justify="right", min_width=5)
    for name, count in counts.most_common(args.top):
        table.add_row(escape(name), f"{count:,}", f"{count / len(turns):.0%}", f"{length[name] / count:.0f}")
    console.print(table)
    if len(counts) > args.top:
        console.print(f"and {len(counts) - args.top} more people")
    for number, name in chat.people.items():
        if name.startswith("Person "):
            console.print(f"{name} is {escape(number)}. Give them a name in config.yaml, under names.")
    channels = Counter()
    for w in chat.windows:
        channels[w.channel] += len(w.turns)
    listed = ", ".join(f"#{escape(c)} {n:,}" for c, n in channels.most_common(8))
    console.print(f"{len(turns):,} usable messages in {len(chat.windows):,} conversations: {listed}")


def cmd_dataset(args: argparse.Namespace) -> None:
    train_windows, held_out = split(Chat(args).windows)
    args.out.mkdir(parents=True, exist_ok=True)
    for name, items in (("train", train_windows), ("heldout", held_out)):
        with open(args.out / f"{name}.jsonl", "w", encoding="utf-8") as file:
            for window in items:
                file.write(json.dumps({"text": render(*window)}, ensure_ascii=False) + "\n")
        console.print(f"{args.out / name}.jsonl: {len(items):,} conversations")


def _needs_gpu_extra(error: ImportError) -> UserError:
    return UserError(f"This command needs the gpu extra ({error.name} is missing): uv sync --extra gpu")


def cmd_train(args: argparse.Namespace) -> None:
    chat = Chat(args)
    train_windows, held_out = split(chat.windows)
    if from_api := sum(m.source == "discord" for m in chat.messages):
        console.print(
            f"[yellow]Note:[/] {from_api:,} messages came through the Discord API. Discord's Developer "
            "Policy does not allow training on them without Discord's express permission."
        )
    try:
        from .train import Settings, train
    except ImportError as error:
        raise _needs_gpu_extra(error) from error
    author_ids: dict[str, list[str]] = {}
    for author_id, name in chat.people.items():
        if not name.startswith("Person "):  # their id is a phone number
            author_ids.setdefault(name, []).append(author_id)
    voices = None
    if args.person:
        counts = Counter(t.name for w in train_windows for t in w.turns)
        known = {name.casefold(): name for name in counts}
        for name in args.person:
            if counts[known.get(name.casefold(), "")] < MIN_MESSAGES:
                raise UserError(
                    f"{name} needs at least {MIN_MESSAGES} messages to train on. See: llm-discord stats"
                )
        voices = sorted({known[name.casefold()] for name in args.person})
    settings = Settings(
        args.base, args.epochs, args.learning_rate, args.rank, args.seed, voices, args.four_bit
    )
    out = args.out or Path("runs") / datetime.now().strftime("%Y%m%d-%H%M%S")
    train(train_windows, held_out, author_ids, settings, out, console)
    console.print(f"Talk to them: [bold]llm-discord chat {escape(str(out))}[/]")


def cmd_eval(args: argparse.Namespace) -> None:
    try:
        from .evaluate import evaluate
    except ImportError as error:
        raise _needs_gpu_extra(error) from error
    evaluate(args.run, console, args.replies)


def cmd_sharpen(args: argparse.Namespace) -> None:
    try:
        from .sharpen import sharpen
    except ImportError as error:
        raise _needs_gpu_extra(error) from error
    sharpen(args.run, args.out, console, args.pairs, args.learning_rate, args.seed)
    console.print(f"Compare the two: [bold]llm-discord eval {escape(str(args.out))}[/]")


COLORS = ["cyan", "magenta", "green", "yellow", "blue", "red", "bright_cyan", "bright_magenta"]


def cmd_chat(args: argparse.Namespace) -> None:
    from .group import Group

    with console.status("Loading the model"):
        group = Group.load(args.run, args.endpoint, args.endpoint_model, args.temperature)
    colors = {name: COLORS[i % len(COLORS)] for i, name in enumerate(group.people)}
    console.print(f"[bold]#{escape(group.channel)}[/] with {escape(', '.join(group.people))}")
    console.print("[dim]Start with a name to ask one person. Enter lets them talk. Ctrl-D leaves.[/]")
    width = max(map(len, [args.name, *group.people]))
    history: list[Turn] = []
    while True:
        try:
            text = console.input(f"\n[bold]{escape(args.name):>{width}}[/]  ").strip()
        except EOFError:
            console.print()
            return
        if not sys.stdin.isatty():
            console.print(escape(text))
        if text:
            history.append(Turn(args.name, text))
        # An empty line means "go on without me", so then somebody always does.
        replies = group.reply(history) if text else group.reply(history, chime_in=1)
        while True:
            with console.status("", spinner="simpleDots"):
                turn = next(replies, None)
            if turn is None:
                break
            history.append(turn)
            line = Table.grid(padding=(0, 2))
            line.add_column(width=width, justify="right", style=f"bold {colors[turn.name]}")
            line.add_column()
            line.add_row(escape(turn.name), escape(turn.text))
            console.print(line)


def cmd_bot(args: argparse.Namespace) -> None:
    config = Config.load(args.config)
    if not config.token:
        raise UserError(f"No bot token. Put API_TOKEN in {args.config} or set DISCORD_TOKEN.")
    from .bot import run
    from .group import Group

    if not args.run and not args.log:
        raise UserError("Nothing to do. Pass a training run to talk, --log to save messages, or both.")
    group = Group.load(args.run, args.endpoint, args.endpoint_model, args.temperature) if args.run else None
    run(config.token, Store(args.db), group, config.names, args.log)


def cmd_export(args: argparse.Namespace) -> None:
    try:
        from .train import merge
    except ImportError as error:
        raise _needs_gpu_extra(error) from error
    merge(args.run, args.out)
    console.print(f"Merged model in [bold]{args.out}[/]")


def positive(value: str) -> int:
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("must be at least 1")
    return number


def temperature(value: str) -> float:
    number = float(value)
    if not 0 < number <= 2:
        raise argparse.ArgumentTypeError("must be above 0 and at most 2")
    return number


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="llm-discord", description="Fine-tune a small LLM on your group chat, then talk to it."
    )
    parser.add_argument("--db", type=Path, default=Path("messages.db"), help="message database")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG, help="settings file")
    commands = parser.add_subparsers(dest="command", required=True, metavar="COMMAND")

    p = commands.add_parser("import", help="add a chat export to the database")
    p.add_argument("paths", type=Path, nargs="+", metavar="EXPORT", help=SUPPORTED)
    p.add_argument("--me", help="your name, for a Discord data package without account data")
    p.add_argument("--channel", metavar="NAME", help="name of the chat, for WhatsApp and .jsonl files")
    p.set_defaults(run_command=cmd_import)

    p = commands.add_parser("forget", help="delete one person's messages and never use them again")
    p.add_argument("name", help="as shown by stats")
    p.set_defaults(run_command=cmd_forget)

    p = commands.add_parser("stats", help="who is in the database, and is it enough")
    p.add_argument("--top", type=positive, default=20, help="how many people to list")
    p.set_defaults(run_command=cmd_stats)

    p = commands.add_parser("dataset", help="write the training text as JSONL, to read or train elsewhere")
    p.add_argument("--out", type=Path, default=Path("dataset"))
    p.set_defaults(run_command=cmd_dataset)

    p = commands.add_parser("train", help="fine-tune a LoRA adapter")
    p.add_argument("--out", type=Path, help="where to write the run (default: runs/<time>)")
    p.add_argument("--base", default="Qwen/Qwen3-4B-Base", help="base model on Hugging Face, or a folder")
    p.add_argument(
        "--person",
        action="append",
        metavar="NAME",
        help="learn only this person or character; the others are just people they talk to (repeatable)",
    )
    p.add_argument(
        "--4bit", dest="four_bit", action="store_true", help="QLoRA: about half the memory, NVIDIA only"
    )
    p.add_argument("--epochs", type=positive, help="default: 3 to 6, more for small chats")
    p.add_argument("--learning-rate", type=float, default=2e-4)
    p.add_argument("--rank", type=positive, default=16, help="LoRA rank")
    p.add_argument("--seed", type=int, default=0)
    p.set_defaults(run_command=cmd_train)

    p = commands.add_parser("sharpen", help="preference-tune a run: real messages over its own attempts")
    p.add_argument("run", type=Path)
    p.add_argument("--out", type=Path, required=True, help="where to write the new run")
    p.add_argument("--pairs", type=positive, default=400, help="how many messages to compare")
    p.add_argument(
        "--learning-rate", type=float, default=1e-5, help="higher soon turns a voice into nonsense"
    )
    p.add_argument("--seed", type=int, default=0)
    p.set_defaults(run_command=cmd_sharpen)

    p = commands.add_parser("eval", help="compare the run with the base model on held-out messages")
    p.add_argument("run", type=Path)
    p.add_argument("--replies", type=positive, default=300, help="how many replies to generate")
    p.set_defaults(run_command=cmd_eval)

    def add_model_options(p: argparse.ArgumentParser) -> None:
        p.add_argument(
            "--endpoint", metavar="URL", help="use an OpenAI-compatible server, e.g. http://host/v1"
        )
        p.add_argument(
            "--temperature",
            type=temperature,
            help="lower makes more sense, higher surprises more (default: 0.9, or 0.7 for one person)",
        )
        p.add_argument(
            "--endpoint-model", default="default", metavar="NAME", help="model name on that server"
        )

    p = commands.add_parser("chat", help="talk to the group in the terminal")
    p.add_argument("run", type=Path)
    p.add_argument("--name", default="you", help="the name you have in the chat")
    add_model_options(p)
    p.set_defaults(run_command=cmd_chat)

    p = commands.add_parser("bot", help="run the Discord bot")
    p.add_argument("run", type=Path, nargs="?", help="training run to speak with")
    p.add_argument("--log", action="store_true", help="save the messages of people who use /optin")
    add_model_options(p)
    p.set_defaults(run_command=cmd_bot)

    p = commands.add_parser("export", help="merge the adapter into the base model, for llama.cpp or vLLM")
    p.add_argument("run", type=Path)
    p.add_argument("out", type=Path)
    p.set_defaults(run_command=cmd_export)
    return parser


def fail(message: str) -> None:
    Console(stderr=True, highlight=False).print(f"[red]error:[/] {escape(message)}", soft_wrap=True)
    sys.exit(1)


def main() -> None:
    args = build_parser().parse_args()
    try:
        args.run_command(args)
    except UserError as error:
        fail(str(error))
    except RuntimeError as error:
        if type(error).__name__ != "OutOfMemoryError":  # torch's, which may not be installed
            raise
        fail(
            "The GPU ran out of memory. Close other programs that use it (see nvidia-smi), or train a "
            "smaller model: --base Qwen/Qwen3-1.7B-Base or --base Qwen/Qwen3-0.6B-Base"
        )
    except KeyboardInterrupt:
        console.print()
        sys.exit(130)


if __name__ == "__main__":
    main()
