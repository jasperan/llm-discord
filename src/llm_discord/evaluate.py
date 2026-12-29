"""Does the model sound like the people it was trained on? Measured on held-out conversations."""

import json
import math
import random
from collections import Counter
from collections.abc import Iterable
from pathlib import Path
from statistics import median_low

from rich.console import Console
from rich.markup import escape
from rich.table import Table

from . import CONVERSATIONS, UserError, load_run
from .group import MIN_MESSAGES, Local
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

    @staticmethod
    def _ngrams(text: str) -> Iterable[str]:
        text = f"^{text}$"
        return (text[i : i + n] for n in (1, 2, 3, 4) for i in range(len(text) - n + 1))

    def guess(self, text: str) -> str:
        grams = list(self._ngrams(text))

        def score(name: str) -> float:
            seen, total = self.grams[name], self.totals[name] + self.vocabulary / 2
            return sum(math.log((seen[g] + 0.5) / total) for g in grams)

        return max(self.grams, key=score)


def words(text: str) -> str:
    return " " + " ".join("".join(c if c.isalnum() else " " for c in text.casefold()).split()) + " "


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
    people = {n for n, count in in_held_out.items() if count >= POOL and in_training[n] >= MIN_MESSAGES}
    if len(people) < 2:
        raise UserError(
            f"Evaluation needs two people with at least {POOL} held-out messages each. Import more messages."
        )
    contexts = [
        (w.channel, w.turns[max(0, i - CONTEXT) : i], turn)
        for w in held_out
        for i, turn in enumerate(w.turns)
        if i and turn.name in people
    ]
    rng = random.Random(0)
    rng.shuffle(contexts)
    contexts = contexts[:limit]
    moments = len(contexts)
    # A few moments are answered more than once, so that there are enough replies to count.
    contexts = (contexts * math.ceil(limit / moments))[:limit]
    prompts = [prompt(channel, history, turn.name) for channel, history, turn in contexts]
    wanted = [turn.name for _, _, turn in contexts]

    local = Local(run, info["base"])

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

    def next_speaker() -> float:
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
            guesses = [classifier.guess("\n".join(draws.sample(own, POOL))) for _ in range(DRAWS)]
            result[name] = guesses.count(name) / DRAWS
        return result

    def measure(texts: list[str], names: list[str]) -> dict:
        plain = [words(t) for t in texts]
        by_person = recognised(texts, names)
        return {
            "recognised": sum(by_person.values()) / len(by_person),
            "by_person": by_person,
            "copied": sum(len(p.split()) >= COPY_WORDS and p in corpus for p in plain) / len(texts),
            "median_words": median_low(len(p.split()) for p in plain),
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

    row(f"author recognised from {POOL} messages", "recognised", "{:.0%}")
    for name in sorted(people, key=in_training.get, reverse=True):
        cells = (f"{column['by_person'][name]:.0%}" for column in columns.values())
        table.add_row(f"  {escape(name)}", *cells, style="dim")
    row("copied from the training data", "copied", "{:.0%}")
    row("median words per message", "median_words", "{}")
    table.add_row("next speaker predicted", f"{base_next:.0%}", f"{tuned_next:.0%}", "")
    table.add_row("loss per token", f"{loss['base']:.2f}", f"{loss['tuned']:.2f}", "")
    console.print(table)
    console.print(
        f"{len(contexts)} replies to {moments} held-out moments. Chance: {1 / len(people):.0%} for the "
        f"author; {speaker['back_and_forth']:.0%} for the next speaker, by always naming the previous one.\n"
        f"Read the replies side by side: [bold]{escape(str(run / 'samples.md'))}[/]"
    )
    return result
