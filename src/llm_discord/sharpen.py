"""Preference tuning (DPO) after `train`: prefer what people really wrote over what the model writes.

Fine-tuning shows the model good messages. This also shows it bad ones: for a real message in the
training chat, the model writes its own, and learns to move from its version towards the real one.
"""

import json
import random
import shutil
import time
from pathlib import Path

import torch
from rich.console import Console
from rich.progress import track

from . import CONVERSATIONS, UserError, load_run
from .evaluate import load_conversations
from .group import MIN_MESSAGES, Local, usual_temperature
from .train import batches, encode, mean_loss
from .transcript import parse, prompt

BETA = 0.1  # how strongly to hold on to the run it starts from; lower lets go sooner
CONTEXT = 6  # most messages of history before the message in question
STEP = 8  # pairs per optimizer step
GENERATE = 24  # replies written at once


def answer(text: str) -> str:
    """A message as it continues `prompt(..., speaker)`, up to where the next person starts."""
    return " " + text.replace("\n", "\n ") + "\n<"


def log_probability(model, tokenizer, prompts: list[str], answers: list[str]) -> torch.Tensor:
    """Of each answer as a whole, given its prompt."""
    encoded = tokenizer(
        [p + a for p, a in zip(prompts, answers, strict=True)],
        return_tensors="pt",
        padding=True,
        padding_side="right",
        return_offsets_mapping=True,
    )
    starts = torch.tensor([len(p) for p in prompts])[:, None]
    wanted = (encoded.offset_mapping[..., 1] > starts) & encoded.attention_mask.bool()
    ids = encoded.input_ids.to(model.device)
    logits = model(input_ids=ids, attention_mask=encoded.attention_mask.to(model.device)).logits
    chances = logits[:, :-1].float().log_softmax(-1).gather(-1, ids[:, 1:, None])[..., 0]
    return (chances * wanted[:, 1:].to(model.device)).sum(-1)


def sharpen(run: Path, out: Path, console: Console, limit: int, learning_rate: float, seed: int) -> None:
    info = load_run(run)
    if (out / "group.json").exists():
        raise UserError(f"{out} already holds a run. Pick another --out, or delete it first.")
    windows, held_out = load_conversations(run)
    voices = info.get("voices") or [n for n, count in info["people"].items() if count >= MIN_MESSAGES]
    moments = [(w, i) for w in windows for i in range(1, len(w.turns)) if w.turns[i].name in voices]
    if not moments:
        raise UserError(f"{run} has no replies to learn from.")
    rng = random.Random(seed)
    torch.manual_seed(seed)
    moments = rng.sample(moments, min(limit, len(moments)))
    prompts = [
        prompt(w.channel, w.turns[max(0, i - rng.randint(1, CONTEXT)) : i], w.turns[i].name)
        for w, i in moments
    ]
    started = time.monotonic()
    local = Local(run, info["base"], info.get("four_bit", False), trainable=True)
    local.temperature = usual_temperature(info)
    model, tokenizer = local.model, local.tokenizer

    own: list[str] = []
    starts = range(0, len(prompts), GENERATE)
    for i in track(starts, "  writing its own replies", console=console, transient=True):
        own += map(parse, local.complete(prompts[i : i + GENERATE]))
    pairs = [
        (text, answer(w.turns[i].text), answer(mine))
        for text, (w, i), mine in zip(prompts, moments, own, strict=True)
        if mine and mine != w.turns[i].text
    ]
    if not pairs:
        raise UserError("The model already writes every message word for word. There is nothing to sharpen.")

    def score(pair: tuple[str, str, str]) -> torch.Tensor:
        """Log-probability of the real message, and of the model's."""
        text, real, mine = pair
        return log_probability(model, tokenizer, [text, text], [real, mine])

    with torch.no_grad():
        before = [score(pair) for pair in track(pairs, "  scoring", console=console, transient=True)]

    model.train()
    model.enable_input_require_grads()
    model.activation_checkpointing_enable({"use_reentrant": False})
    weights = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(weights, lr=learning_rate, weight_decay=0.01)
    order = list(range(len(pairs)))
    rng.shuffle(order)
    steps = [order[i : i + STEP] for i in range(0, len(order), STEP)]
    losses = []
    for number, step in enumerate(track(steps, "  sharpening", console=console, transient=True)):
        for group in optimizer.param_groups:
            group["lr"] = learning_rate * min(1, (number + 1) / 5) * (1 - number / len(steps))
        for i in step:
            real, mine = score(pairs[i]) - before[i]
            loss = -torch.nn.functional.logsigmoid(BETA * (real - mine))
            (loss / len(step)).backward()
            losses.append(loss.item())
        torch.nn.utils.clip_grad_norm_(weights, 1.0)
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
    model.activation_checkpointing_disable()

    examples, learn = encode(tokenizer, held_out, info.get("voices"))
    held_out_loss = mean_loss(model, list(batches(examples, tokenizer.pad_token_id, learn)))
    out.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(out)
    shutil.copy(run / CONVERSATIONS, out / CONVERSATIONS)
    info["history"].append(
        {"epoch": "sharpen", "train": sum(losses) / len(losses), "held_out": held_out_loss}
    )
    info["sharpened"] = {
        "from": str(run),
        "pairs": len(pairs),
        "learning_rate": learning_rate,
        "seed": seed,
    }
    (out / "group.json").write_text(json.dumps(info, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    console.print(
        f"{len(pairs)} pairs in {time.monotonic() - started:.0f} s, held-out loss {held_out_loss:.3f}. "
        f"Adapter in [bold]{out}[/]"
    )
