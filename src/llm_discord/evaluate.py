"""Does the model sound like the people it was trained on? Measured on held-out conversations."""

import json
import math
import random
from collections import Counter
from collections.abc import Iterable
from pathlib import Path
from statistics import median_low

from rich.console import Console
from rich.table import Table

from . import UserError, load_run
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


def evaluate(
    run: Path, train_windows: list[Window], held_out: list[Window], console: Console, limit: int = 300
) -> dict:
    info = load_run(run)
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
    # A short history is answered more than once, so that there are enough replies to count.
    contexts = (contexts * math.ceil(limit / len(contexts)))[:limit]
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

    tuned, tuned_next = generate("fine-tuned"), next_speaker()
    with local.model.disable_adapter():
        base, base_next = generate("base model"), next_speaker()
    real = [turn.text for _, _, turn in contexts]

    classifier = StyleClassifier(t for t in train_turns if t.name in people)
    corpus = "\n".join(words(t.text) for t in train_turns)

    def measure(texts: list[str]) -> dict:
        by_person: dict[str, list[str]] = {name: [] for name in people}
        for name, text in zip(wanted, texts, strict=True):
            by_person[name].append(text)
        draws = random.Random(0)
        hits = [
            classifier.guess("\n".join(draws.sample(by_person[name], POOL))) == name
            for name in sorted(people)
            if len(by_person[name]) >= POOL
            for _ in range(DRAWS)
        ]
        plain = [words(t) for t in texts]
        return {
            "recognised": sum(hits) / len(hits),
            "copied": sum(len(p.split()) >= COPY_WORDS and p in corpus for p in plain) / len(texts),
            "median_words": median_low(len(p.split()) for p in plain),
        }

    columns = {"base": measure(base), "tuned": measure(tuned), "real": measure(real)}
    loss = {"base": info["held_out_loss_before"], "tuned": info["history"][-1]["held_out"]}
    speaker = {"base": base_next, "tuned": tuned_next}
    result = {
        "replies": len(contexts),
        "people": sorted(people),
        "loss": loss,
        "next_speaker": speaker,
        **columns,
    }
    (run / "eval.json").write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    lines = ["# Held-out moments: what they said, and what the models say\n"]
    unique = len({id(turn) for _, _, turn in contexts})
    for i, (channel, history, turn) in enumerate(contexts[: min(unique, 40)]):
        lines.append("```text\n" + prompt(channel, history).rstrip() + "\n```\n")
        lines.append(f"- **{turn.name}, really:** {turn.text}")
        lines.append(f"- **fine-tuned:** {tuned[i]}")
        lines.append(f"- **base model:** {base[i]}\n")
    (run / "samples.md").write_text("\n".join(lines), encoding="utf-8")

    table = Table()
    for heading in (f"{len(contexts)} held-out replies", "base model", "fine-tuned", "real people"):
        table.add_column(heading, justify="right" if table.columns else "left")
    for label, key, form in (
        (f"author recognised from {POOL} messages", "recognised", "{:.0%}"),
        ("copied from the training data", "copied", "{:.0%}"),
        ("median words per message", "median_words", "{}"),
    ):
        table.add_row(label, *(form.format(column[key]) for column in columns.values()))
    table.add_row("next speaker predicted", f"{base_next:.0%}", f"{tuned_next:.0%}", "")
    table.add_row("loss per token", f"{loss['base']:.2f}", f"{loss['tuned']:.2f}", "")
    console.print(table)
    console.print(
        f"Guessing the author at random is right {1 / len(people):.0%} of the time ({len(people)} people).\n"
        f"Read the replies side by side: [bold]{run / 'samples.md'}[/]"
    )
    return result
