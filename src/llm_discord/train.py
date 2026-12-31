"""LoRA fine-tuning of a base model on group chat transcripts."""

import json
import math
import random
import time
import warnings
from collections import Counter
from collections.abc import Collection, Iterable, Iterator
from dataclasses import asdict, dataclass
from pathlib import Path

import torch
from peft import LoraConfig, PeftModel, get_peft_model
from rich.console import Console
from rich.progress import BarColumn, Progress, TextColumn, TimeRemainingColumn
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from transformers.utils import logging as hf_logging

from . import CONVERSATIONS, UserError, load_run
from .transcript import Window, render, spans

warnings.filterwarnings("ignore", module="triton")  # a notice for compiler authors

MAX_TOKENS = 1024  # per forward pass
TARGET_TOKENS = 150_000  # small chats are read up to 6 times, big ones 3 times
BATCH_TOKENS = 2048  # per optimizer step
MAX_CUT = 30  # messages; most cuts are much shorter


@dataclass
class Settings:
    base: str = "Qwen/Qwen3-4B-Base"
    epochs: int | None = None  # None: enough to read TARGET_TOKENS
    learning_rate: float = 2e-4
    rank: int = 16
    seed: int = 0
    voices: list[str] | None = None  # None: learn everybody
    four_bit: bool = False


def device_and_dtype() -> tuple[str, torch.dtype]:
    if torch.cuda.is_available():
        return "cuda", torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    if torch.backends.mps.is_available():
        return "mps", torch.float16
    return "cpu", torch.float32


def load_base(name: str, four_bit: bool = False):
    hf_logging.set_verbosity_error()
    hf_logging.disable_progress_bar()
    device, dtype = device_and_dtype()
    options = {}
    if four_bit:
        if device != "cuda":
            raise UserError("4-bit models need an NVIDIA GPU.")
        options = {
            "device_map": {"": 0},
            "quantization_config": BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_use_double_quant=True,
                bnb_4bit_compute_dtype=dtype,
            ),
        }
    try:
        tokenizer = AutoTokenizer.from_pretrained(name)
        model = AutoModelForCausalLM.from_pretrained(name, dtype=dtype, **options)
        if not four_bit:
            model = model.to(device)
    except OSError as error:
        raise UserError(f"Could not load the base model {name}: {str(error).splitlines()[0]}") from error
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    return model, tokenizer


def batches(
    examples: list[torch.Tensor], pad: int, learn: list[torch.Tensor] | None = None
) -> Iterator[tuple[dict, int]]:
    """Group examples of similar length. Yields model inputs and their number of tokens to learn.

    `learn` marks those tokens in each example. Without it, that is all of them.
    """
    pad_sequence = torch.nn.utils.rnn.pad_sequence
    learn = learn or [torch.ones(len(ids), dtype=torch.bool) for ids in examples]
    group: list[tuple[torch.Tensor, torch.Tensor]] = []
    pairs = sorted(zip(examples, learn, strict=True), key=lambda pair: len(pair[0]))
    for pair in [*pairs, None]:
        if group and (pair is None or len(pair[0]) * (len(group) + 1) > MAX_TOKENS):
            padded = pad_sequence([ids for ids, _ in group], batch_first=True, padding_value=pad)
            wanted = pad_sequence([mask for _, mask in group], batch_first=True)
            sizes = torch.tensor([len(ids) for ids, _ in group])
            inputs = {
                "input_ids": padded,
                "attention_mask": (torch.arange(padded.shape[1]) < sizes[:, None]).long(),
                "labels": padded.masked_fill(~wanted, -100),
            }
            yield inputs, int(wanted[:, 1:].sum())  # nothing predicts the first token
            group = []
        if pair is not None:
            group.append(pair)


def encode(
    tokenizer, items: Iterable[Window], voices: Collection[str] | None = None
) -> tuple[list[torch.Tensor], list[torch.Tensor]]:
    """Token ids of conversations, and which of them to learn: with `voices`, what those people write."""
    items = list(items)
    examples, learn = [], []
    for start in range(0, len(items), 1000):
        part = items[start : start + 1000]
        encoded = tokenizer(
            [render(*w) for w in part],
            return_attention_mask=False,
            return_offsets_mapping=voices is not None,
            truncation=True,
            max_length=MAX_TOKENS,
        )
        for i, window in enumerate(part):
            ids = torch.tensor(encoded.input_ids[i], dtype=torch.int32)
            mask = torch.ones(len(ids), dtype=torch.bool)
            if voices is not None:
                wanted = spans(window, voices)
                offsets = encoded.offset_mapping[i]
                mask = torch.tensor([any(a < end and b > begin for begin, end in wanted) for a, b in offsets])
            if mask[1:].any():
                examples.append(ids)
                learn.append(mask)
    return examples, learn


def on_device(inputs: dict, device: torch.device | str) -> dict:
    """Move a CPU batch to the model's device, using long ids as the embeddings expect."""
    return {
        "input_ids": inputs["input_ids"].to(device=device, dtype=torch.long),
        "attention_mask": inputs["attention_mask"].to(device),
        "labels": inputs["labels"].to(device=device, dtype=torch.long),
    }


@torch.no_grad()
def mean_loss(model, held_out: list[tuple[dict, int]]) -> float:
    """Average loss per token, in nats."""
    model.eval()
    total = sum(model(**on_device(inputs, model.device)).loss.item() * size for inputs, size in held_out)
    return total / sum(size for _, size in held_out)


def cut(window: Window, rng: random.Random) -> Iterator[Window]:
    """Cut a conversation at random places, differently every time.

    In a long example the earlier messages already show how everybody writes, so the model only
    learns to imitate them. Short pieces make it learn the voice that belongs to each name. New
    cuts every epoch also mean that no text is seen twice in the same form.
    """
    start = 0
    while start < len(window.turns):
        size = round(MAX_CUT ** rng.random())
        yield Window(window.channel, window.turns[start : start + size])
        start += size


def train(
    train_windows: list[Window],
    held_out: list[Window],
    author_ids: dict[str, list[str]],
    settings: Settings,
    out: Path,
    console: Console,
) -> None:
    """`author_ids` maps names to the accounts behind them, so that /optout finds its voice."""
    if (out / "group.json").exists():
        raise UserError(f"{out} already holds a run. Pick another --out, or delete it first.")
    if not held_out:
        raise UserError("Not enough conversations to hold some out for evaluation. Import more messages.")
    torch.manual_seed(settings.seed)
    rng = random.Random(settings.seed)
    model, tokenizer = load_base(settings.base, settings.four_bit)
    device = model.device.type
    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()

    def examples_of(items: Iterable[Window]) -> list[tuple[dict, int]]:
        examples, learn = encode(tokenizer, items, settings.voices)
        return list(batches(examples, tokenizer.pad_token_id, learn))

    def epoch_examples() -> list[tuple[dict, int]]:
        return examples_of(c for w in train_windows for c in cut(w, rng))

    # Every epoch is cut up front: the learning rate schedule needs the total size.
    epochs = [epoch_examples()]
    epoch_tokens = sum(size for _, size in epochs[0])
    if settings.epochs is None:
        settings.epochs = min(6, max(3, math.ceil(TARGET_TOKENS / epoch_tokens)))
    epochs += [epoch_examples() for _ in range(settings.epochs - 1)]
    validation = examples_of(held_out)
    if not validation:
        raise UserError(
            f"{', '.join(settings.voices)} never speaks in the held-out part. Import more messages."
        )
    base_loss = mean_loss(model, validation)

    model = get_peft_model(
        model,
        LoraConfig(
            r=settings.rank,
            lora_alpha=2 * settings.rank,
            target_modules="all-linear",
            task_type="CAUSAL_LM",
        ),
    )
    if settings.four_bit:  # the adapter must not inherit half precision from the frozen weights
        for p in model.parameters():
            if p.requires_grad:
                p.data = p.data.float()
    # Recompute activations in the backward pass: a little slower, about half the memory.
    model.activation_checkpointing_enable({"use_reentrant": False})
    model.enable_input_require_grads()
    model.config.use_cache = False
    weights = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(weights, lr=settings.learning_rate, weight_decay=0.01)
    total_tokens = sum(size for epoch in epochs for _, size in epoch)

    def learning_rate(seen: int) -> float:
        """A short warm-up, then a cosine down to zero."""
        warmup, done = 0.05, seen / total_tokens
        if done < warmup:
            return settings.learning_rate * done / warmup
        return settings.learning_rate * (1 + math.cos(math.pi * (done - warmup) / (1 - warmup))) / 2

    console.print(
        f"[bold]{settings.base}[/] on {device}, {len(train_windows)} conversations "
        f"({epoch_tokens:,} tokens), {len(held_out)} held out"
    )
    if device == "cpu":
        console.print("[yellow]No GPU found.[/] This works on a CPU but takes hours, even for a small model.")
    console.print(f"  before     held-out loss {base_loss:.3f}")
    out.mkdir(mode=0o700, parents=True, exist_ok=True)  # it holds the chat
    # Evaluation must use this very split: a new one would call trained text "held out".
    (out / CONVERSATIONS).write_text(
        json.dumps({"train": train_windows, "held_out": held_out}, ensure_ascii=False), encoding="utf-8"
    )
    started = time.monotonic()
    history = []
    seen = 0
    people = Counter(t.name for w in train_windows for t in w.turns)
    channels = Counter(w.channel for w in train_windows)

    def peak_vram() -> float:
        return torch.cuda.max_memory_allocated() / 2**30

    def save_info() -> None:
        info = {
            **asdict(settings),
            "people": dict(people.most_common()),
            "author_ids": author_ids,
            "channels": dict(channels.most_common()),
            "held_out_loss_before": base_loss,
            "history": history,
            "seconds": round(time.monotonic() - started),
            "peak_vram_gb": round(peak_vram(), 1) if device == "cuda" else None,
        }
        text = json.dumps(info, ensure_ascii=False, indent=2) + "\n"
        (out / "group.json").write_text(text, encoding="utf-8")

    columns = (
        TextColumn("  epoch {task.fields[epoch]}"),
        BarColumn(),
        TextColumn("loss {task.fields[loss]:.3f}"),
        TimeRemainingColumn(),
    )
    with Progress(*columns, console=console, transient=True) as progress:
        bar = progress.add_task("", total=total_tokens, epoch=1, loss=base_loss)
        for epoch, examples in enumerate(epochs, 1):
            model.train()
            rng.shuffle(examples)
            loss_sum = tokens = pending = 0
            for i, (inputs, size) in enumerate(examples):
                loss = model(**on_device(inputs, device)).loss
                (loss * size / BATCH_TOKENS).backward()
                loss_sum, tokens = loss_sum + loss.item() * size, tokens + size
                seen, pending = seen + size, pending + size
                if pending >= BATCH_TOKENS or i == len(examples) - 1:
                    for group in optimizer.param_groups:
                        group["lr"] = learning_rate(seen)
                    torch.nn.utils.clip_grad_norm_(weights, 1.0)
                    optimizer.step()
                    optimizer.zero_grad(set_to_none=True)
                    pending = 0
                progress.update(bar, completed=seen, epoch=epoch, loss=loss_sum / tokens)
            held_out_loss = mean_loss(model, validation)
            history.append({"epoch": epoch, "train": loss_sum / tokens, "held_out": held_out_loss})
            console.print(f"  epoch {epoch:<4} held-out loss {held_out_loss:.3f}")
            # Keep the newest, not the lowest loss: voices keep getting sharper for a while after the
            # loss has bottomed out. Saving every epoch means an interrupted run is still usable.
            model.save_pretrained(out)
            save_info()

    vram = f", {peak_vram():.1f} GB peak VRAM" if device == "cuda" else ""
    console.print(f"Done in {time.monotonic() - started:.0f} s{vram}. Adapter in [bold]{out}[/]")


def merge(run: Path, out: Path) -> None:
    """Write base model + adapter as one ordinary Hugging Face model folder."""
    model, tokenizer = load_base(load_run(run)["base"])
    PeftModel.from_pretrained(model, run).merge_and_unload().save_pretrained(out)
    tokenizer.save_pretrained(out)
