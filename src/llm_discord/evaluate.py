"""Does the model sound like the people it was trained on? Measured on held-out conversations."""

import json
import math
import random
import re
from collections import Counter
from collections.abc import Iterable
from itertools import pairwise
from pathlib import Path
from statistics import median_low

from rich.console import Console
from rich.markup import escape
from rich.table import Table

from . import CONVERSATIONS, UserError, load_run
from .group import MIN_MESSAGES, Local, usual_temperature
from .transcript import Turn, Window, parse, prompt

CONTEXT = 3  # messages of history per reply. A new chat gives no more, and more would show the style.
POOL = 5  # one "ok" can be anybody; five messages together have a voice
DRAWS = 200  # random groups of POOL replies per person
COPY_WORDS = 6  # a reply this long that appears word for word in the training data is a copy
BATCH = 24


class StyleClassifier:
    """Naive Bayes over character n-grams: guesses who wrote a message from how it is written."""

    def __init__(self, turns: Iterable[Turn]):
        self.grams: dict[str, Counter[str]] = {}
        for turn in turns:
            self.grams.setdefault(turn.name, Counter()).update(self._ngrams(turn.text))
        self.vocabulary = len(set().union(*self.grams.values()))
        self.totals = {name: sum(grams.values()) for name, grams in self.grams.items()}
        self.names = list(self.grams)
        self._rows: dict[str, tuple[float, ...]] = {}
        self._interior: dict[str, tuple[float, ...]] = {}
        self._seams: dict[tuple[str, str], tuple[float, ...]] = {}

    @staticmethod
    def _ngrams(text: str) -> Iterable[str]:
        text = f"^{text}$"
        return (text[i : i + n] for n in (1, 2, 3, 4) for i in range(len(text) - n + 1))

    @staticmethod
    def _inside(text: str) -> Iterable[str]:
        return (text[i : i + n] for n in (1, 2, 3, 4) for i in range(len(text) - n + 1))

    def _row(self, gram: str) -> tuple[float, ...]:
        row = self._rows.get(gram)
        if row is None:
            row = self._rows[gram] = tuple(
                math.log((self.grams[name][gram] + 0.5) / (self.totals[name] + self.vocabulary / 2))
                for name in self.names
            )
        return row

    def _sum(self, grams: Iterable[str]) -> tuple[float, ...]:
        rows = [self._row(gram) for gram in grams]
        return tuple(sum(column) for column in zip(*rows, strict=True)) if rows else (0.0,) * len(self.names)

    def _part(self, text: str) -> tuple[float, ...]:
        total = self._interior.get(text)
        if total is None:
            total = self._interior[text] = self._sum(self._inside(text))
        return total

    def _seam(self, left: str, right: str) -> tuple[float, ...]:
        key = (left, right)
        total = self._seams.get(key)
        if total is None:
            joined, edge = left + right, len(left) - 1
            grams = (
                joined[i : i + n]
                for n in (1, 2, 3, 4)
                for i in range(len(joined) - n + 1)
                if i <= edge < i + n
            )
            total = self._seams[key] = self._sum(grams)
        return total

    def guess_many(self, parts: list[str]) -> str:
        """Guess the author of messages joined with newlines, summing each message once."""
        if not parts or any(len(part) < 3 for part in parts):
            return self.guess("\n".join(parts))
        sums = [0.0] * len(self.names)
        for part in parts:
            for i, value in enumerate(self._part(part)):
                sums[i] += value
        seams = (
            [("^", parts[0][:3])]
            + [(a[-3:] + "\n", b[:3]) for a, b in pairwise(parts)]
            + [(parts[-1][-3:] + "$", "")]
        )
        for left, right in seams:
            for i, value in enumerate(self._seam(left, right)):
                sums[i] += value
        return self.names[sums.index(max(sums))]

    def guess(self, text: str) -> str:
        parts = text.split("\n")
        if len(parts) > 1 and all(len(part) >= 3 for part in parts):
            return self.guess_many(parts)
        sums = [sum(column) for column in zip(*map(self._row, self._ngrams(text)), strict=True)]
        return self.names[sums.index(max(sums))]


def words(text: str) -> str:
    return " " + re.sub(r"[\W_]+", " ", text.casefold()).strip() + " "


def shouted(texts: Iterable[str]) -> float:
    """Share of the words that are in capitals. Far above the real people means an overdone character."""
    found = [word for text in texts for word in re.findall(r"[^\W\d_]{2,}", text)]
    return sum(map(str.isupper, found)) / max(1, len(found))


def load_conversations(run: Path) -> tuple[list[Window], list[Window]]:
    """The split a run was trained with: (train, held out)."""
    data = json.loads((run / CONVERSATIONS).read_text(encoding="utf-8"))
    return tuple(
        [Window(channel, [Turn(*t) for t in turns]) for channel, turns in data[part]]
        for part in ("train", "held_out")
    )


def evaluate(run: Path, console: Console, limit: int = 300) -> dict:
    info = load_run(run)
    train_windows, held_out = load_conversations(run)
    train_turns = [t for w in train_windows for t in w.turns]
    in_training = Counter(t.name for t in train_turns)
    in_held_out = Counter(t.name for w in held_out for t in w.turns[1:])
    voices = info.get("voices")
    known = {n for n, count in in_training.items() if count >= MIN_MESSAGES}
    people = {n for n in voices or known if in_held_out[n] >= POOL}
    # One person cannot be told apart from anybody. Against the people they talk to, who write less, the
    # classifier takes any longer message for theirs, whoever wrote it.
    alone = len(voices or []) == 1
    if not people or (len(people) < 2 and not alone):
        who = "a person" if alone else "two people"
        raise UserError(
            f"Evaluation needs {who} with at least {POOL} held-out messages. Import more messages."
        )
    contexts = [
        (w.channel, w.turns[max(0, i - CONTEXT) : i], turn)
        for w in held_out
        for i, turn in enumerate(w.turns)
        if i and turn.name in people
    ]
    if voices:
        # Their own earlier lines would show even the base model how they talk. A stranger who asks
        # something in Discord gives no such example, so neither does the test.
        contexts = [
            (channel, [t for t in history if t.name != turn.name], turn)
            for channel, history, turn in contexts
            if history[-1].name != turn.name
        ]
        contexts = [c for c in contexts if c[1]]
    if not alone and limit < POOL * len(people) * 2:
        raise UserError(f"--replies must be at least {POOL * len(people) * 2} for {len(people)} people.")
    rng = random.Random(0)
    rng.shuffle(contexts)
    contexts = contexts[:limit]
    moments = len(contexts)
    # A few moments are answered more than once, so that there are enough replies to count.
    contexts = (contexts * math.ceil(limit / moments))[:limit]
    prompts = [prompt(channel, history, turn.name) for channel, history, turn in contexts]
    wanted = [turn.name for _, _, turn in contexts]

    local = Local(run, info["base"], info.get("four_bit", False))
    local.temperature = usual_temperature(info)

    def generate(label: str) -> list[str]:
        local.torch.manual_seed(0)
        texts = []
        with console.status("") as status:
            for i in range(0, len(prompts), BATCH):
                status.update(f"{label}: reply {i} of {len(prompts)}")
                texts += map(parse, local.complete(prompts[i : i + BATCH]))
        return texts

    # Where the speaker changes: does the model expect the person who really spoke next?
    changes = [
        (w, i) for w in held_out for i in range(1, len(w.turns)) if w.turns[i].name != w.turns[i - 1].name
    ]
    everybody = [name for name, count in in_training.items() if count >= MIN_MESSAGES]

    def next_speaker() -> float | None:
        if voices:
            return None  # it was not trained to expect anybody else
        right = 0
        with console.status("Guessing who speaks next"):
            for w, i in changes:
                others = [n for n in everybody if n != w.turns[i - 1].name]
                history = prompt(w.channel, w.turns[max(0, i - CONTEXT) : i])
                scores = local.score(history, [f"<{n}>" for n in others])
                right += others[scores.index(max(scores))] == w.turns[i].name
        return right / len(changes)

    def back_and_forth() -> float:
        """The same guess without a model: whoever spoke last before the current speaker."""
        right = 0
        for w, i in changes:
            earlier = (t.name for t in reversed(w.turns[:i]) if t.name != w.turns[i - 1].name)
            right += next(earlier, None) == w.turns[i].name
        return right / len(changes)

    tuned, tuned_next = generate("fine-tuned"), next_speaker()
    with local.model.disable_adapter():
        base, base_next = generate("base model"), next_speaker()

    classifier = StyleClassifier(t for t in train_turns if t.name in people)
    corpus = "\n".join(words(t.text) for t in train_turns)

    def recognised(texts: list[str], names: list[str]) -> dict[str, float]:
        """Per person: how often the classifier names them as the author of POOL of their messages."""
        result = {}
        draws = random.Random(0)
        for name in sorted(people):
            own = [text for text, author in zip(texts, names, strict=True) if author == name]
            guesses = [classifier.guess_many(draws.sample(own, POOL)) for _ in range(DRAWS)]
            result[name] = guesses.count(name) / DRAWS
        return result

    def measure(texts: list[str], names: list[str]) -> dict:
        plain = [words(t) for t in texts]
        by_person = {} if alone else recognised(texts, names)
        return {
            "recognised": sum(by_person.values()) / len(by_person) if by_person else None,
            "by_person": by_person,
            "copied": sum(len(p.split()) >= COPY_WORDS and p in corpus for p in plain) / len(texts),
            "median_words": median_low(len(p.split()) for p in plain),
            "shouted": shouted(texts),
        }

    real = [turn.text for _, _, turn in contexts[:moments]]
    columns = {
        "base": measure(base, wanted),
        "tuned": measure(tuned, wanted),
        "real": measure(real, wanted[:moments]),
    }
    loss = {"base": info["held_out_loss_before"], "tuned": info["history"][-1]["held_out"]}
    speaker = {"base": base_next, "tuned": tuned_next, "back_and_forth": back_and_forth()}
    result = {
        "replies": len(contexts),
        "moments": moments,
        "loss": loss,
        "next_speaker": speaker,
        **columns,
    }
    (run / "eval.json").write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    lines = ["# Held-out moments: what they said, and what the models say\n"]
    for i, (channel, history, turn) in enumerate(contexts[: min(moments, 40)]):
        lines.append("```text\n" + prompt(channel, history).rstrip() + "\n```\n")
        lines.append(f"- **{turn.name}, really:** {turn.text}")
        lines.append(f"- **fine-tuned:** {tuned[i]}")
        lines.append(f"- **base model:** {base[i]}\n")
    (run / "samples.md").write_text("\n".join(lines), encoding="utf-8")

    table = Table()
    for heading in ("", "base model", "fine-tuned", "real people"):
        table.add_column(heading, justify="right" if table.columns else "left")

    def row(label: str, key: str, form: str, **options) -> None:
        table.add_row(label, *(form.format(column[key]) for column in columns.values()), **options)

    if not alone:
        row(f"author recognised from {POOL} messages", "recognised", "{:.0%}")
    for name in [] if alone else sorted(people, key=in_training.get, reverse=True):
        cells = (f"{column['by_person'][name]:.0%}" for column in columns.values())
        table.add_row(f"  {escape(name)}", *cells, style="dim")
    row("copied from the training data", "copied", "{:.0%}")
    row("median words per message", "median_words", "{}")
    row("words in capitals", "shouted", "{:.0%}")
    if not voices:
        table.add_row("next speaker predicted", f"{base_next:.0%}", f"{tuned_next:.0%}", "")
    table.add_row("loss per token", f"{loss['base']:.2f}", f"{loss['tuned']:.2f}", "")
    console.print(table)
    guess = "" if alone else f" Chance: {1 / len(people):.0%} for the author"
    if not voices:
        guess += f"; {speaker['back_and_forth']:.0%} for the next speaker, by always naming the previous one"
    guess += "." if guess else ""
    console.print(
        f"{len(contexts)} replies to {moments} held-out moments.{guess}\n"
        f"Read the replies side by side: [bold]{escape(str(run / 'samples.md'))}[/]"
    )
    return result
