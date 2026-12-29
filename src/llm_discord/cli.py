"""Command line: import, stats, train, eval, chat, bot, export."""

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
from .importers import SUPPORTED
from .importers import read as read_export
from .store import Store
from .transcript import Turn, Window, render, split, windows

console = Console(highlight=False)
PLACEHOLDER = "paste-your-discord-bot-token-here"  # as in config.example.yaml


@dataclass
class Config:
    token: str | None = None
    names: dict[str, str] = field(default_factory=dict)
    ignore_channels: list[str] = field(default_factory=list)

    @classmethod
    def load(cls, path: Path) -> "Config":
        data = {}
        if path.exists():
            try:
                data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
            except yaml.YAMLError as error:
                raise UserError(f"{path} is not valid YAML: {error}") from error
            if not isinstance(data, dict):
                raise UserError(f"{path} must contain 'key: value' lines, see config.example.yaml.")
        if unknown := set(data) - {"API_TOKEN", "names", "ignore_channels"}:
            raise UserError(f"{path} has unknown settings: {', '.join(sorted(unknown))}.")
        token = data.get("API_TOKEN")
        return cls(
            token=os.environ.get("DISCORD_TOKEN") or (None if token == PLACEHOLDER else token),
            names=data.get("names") or {},
            ignore_channels=data.get("ignore_channels") or [],
        )


def load_windows(args: argparse.Namespace) -> list[Window]:
    if not args.db.exists():
        raise UserError(f"{args.db} does not exist yet. Start with: llm-discord import YOUR_EXPORT")
    config = Config.load(args.config)
    result = windows(Store(args.db).messages(), config.names, config.ignore_channels)
    if not result:
        raise UserError(f"{args.db} has no usable messages. Start with: llm-discord import YOUR_EXPORT")
    return result


def cmd_import(args: argparse.Namespace) -> None:
    for path in args.paths:
        messages = read_export(path, args.me)
        new = Store(args.db).add(messages)
        console.print(f"{escape(str(path))}: {len(messages):,} messages, {new:,} new")


def cmd_stats(args: argparse.Namespace) -> None:
    found = load_windows(args)
    turns = [t for w in found for t in w.turns]
    counts = Counter(t.name for t in turns)
    length = Counter()
    for t in turns:
        length[t.name] += len(t.text.split())
    table = Table()
    table.add_column("person", no_wrap=True)
    for column in ("messages", "share", "words each"):
        table.add_column(column, justify="right")
    for name, count in counts.most_common(args.top):
        table.add_row(escape(name), f"{count:,}", f"{count / len(turns):.0%}", f"{length[name] / count:.0f}")
    console.print(table)
    if len(counts) > args.top:
        console.print(f"and {len(counts) - args.top} more people")
    channels = Counter()
    for w in found:
        channels[w.channel] += len(w.turns)
    listed = ", ".join(f"#{escape(c)} {n:,}" for c, n in channels.most_common(8))
    console.print(f"{len(turns):,} usable messages in {len(found):,} conversations: {listed}")


def cmd_dataset(args: argparse.Namespace) -> None:
    train_windows, held_out = split(load_windows(args))
    args.out.mkdir(parents=True, exist_ok=True)
    for name, items in (("train", train_windows), ("heldout", held_out)):
        with open(args.out / f"{name}.jsonl", "w", encoding="utf-8") as file:
            for window in items:
                file.write(json.dumps({"text": render(*window)}, ensure_ascii=False) + "\n")
        console.print(f"{args.out / name}.jsonl: {len(items):,} conversations")


def _needs_gpu_extra(error: ImportError) -> UserError:
    return UserError(f"This command needs the gpu extra ({error.name} is missing): uv sync --extra gpu")


def cmd_train(args: argparse.Namespace) -> None:
    train_windows, held_out = split(load_windows(args))
    if logged := sum(m.source == "bot" for m in Store(args.db).messages()):
        console.print(
            f"[yellow]Note:[/] {logged:,} messages were logged through the Discord API. Discord's Developer "
            "Policy does not allow training on them without Discord's express permission."
        )
    try:
        from .train import Settings, train
    except ImportError as error:
        raise _needs_gpu_extra(error) from error
    settings = Settings(args.base, args.epochs, args.learning_rate, args.rank)
    out = args.out or Path("runs") / datetime.now().strftime("%Y%m%d-%H%M%S")
    train(train_windows, held_out, settings, out, console)
    console.print(f"Talk to them: [bold]llm-discord chat {out}[/]")


def cmd_eval(args: argparse.Namespace) -> None:
    train_windows, held_out = split(load_windows(args))
    try:
        from .evaluate import evaluate
    except ImportError as error:
        raise _needs_gpu_extra(error) from error
    evaluate(args.run, train_windows, held_out, console, args.replies)


COLORS = ["cyan", "magenta", "green", "yellow", "blue", "red", "bright_cyan", "bright_magenta"]


def cmd_chat(args: argparse.Namespace) -> None:
    from .group import Group

    with console.status("Loading the model"):
        group = Group.load(args.run, args.endpoint, args.endpoint_model)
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

    group = Group.load(args.run, args.endpoint, args.endpoint_model) if args.run else None
    run(config.token, Store(args.db), group, config.names)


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


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="llm-discord", description="Fine-tune a small LLM on your group chat, then talk to it."
    )
    parser.add_argument("--db", type=Path, default=Path("messages.db"), help="message database")
    parser.add_argument("--config", type=Path, default=Path("config.yaml"), help="settings file")
    commands = parser.add_subparsers(dest="command", required=True, metavar="COMMAND")

    p = commands.add_parser("import", help="add a chat export to the database")
    p.add_argument("paths", type=Path, nargs="+", metavar="EXPORT", help=SUPPORTED)
    p.add_argument("--me", help="your name, for a Discord data package without account data")
    p.set_defaults(run_command=cmd_import)

    p = commands.add_parser("stats", help="who is in the database, and is it enough")
    p.add_argument("--top", type=positive, default=20, help="how many people to list")
    p.set_defaults(run_command=cmd_stats)

    p = commands.add_parser("dataset", help="write the training text as JSONL, to read or train elsewhere")
    p.add_argument("--out", type=Path, default=Path("dataset"))
    p.set_defaults(run_command=cmd_dataset)

    p = commands.add_parser("train", help="fine-tune a LoRA adapter")
    p.add_argument("--out", type=Path, help="where to write the run (default: runs/<time>)")
    p.add_argument("--base", default="Qwen/Qwen3-4B-Base", help="base model on Hugging Face, or a folder")
    p.add_argument("--epochs", type=positive, help="default: 3 to 6, more for small chats")
    p.add_argument("--learning-rate", type=float, default=2e-4)
    p.add_argument("--rank", type=positive, default=16, help="LoRA rank")
    p.set_defaults(run_command=cmd_train)

    p = commands.add_parser("eval", help="compare the run with the base model on held-out messages")
    p.add_argument("run", type=Path)
    p.add_argument("--replies", type=positive, default=300, help="how many replies to generate")
    p.set_defaults(run_command=cmd_eval)

    def add_endpoint(p: argparse.ArgumentParser) -> None:
        p.add_argument(
            "--endpoint", metavar="URL", help="use an OpenAI-compatible server, e.g. http://host/v1"
        )
        p.add_argument(
            "--endpoint-model", default="default", metavar="NAME", help="model name on that server"
        )

    p = commands.add_parser("chat", help="talk to the group in the terminal")
    p.add_argument("run", type=Path)
    p.add_argument("--name", default="you", help="the name you have in the chat")
    add_endpoint(p)
    p.set_defaults(run_command=cmd_chat)

    p = commands.add_parser("bot", help="run the Discord bot")
    p.add_argument("run", type=Path, nargs="?", help="training run; without one the bot only logs")
    add_endpoint(p)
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
