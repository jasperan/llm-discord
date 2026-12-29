"""Import, train, evaluate, chat and export with a tiny random model on the CPU."""

import json
import random

import pytest

pytest.importorskip("peft", reason="needs the gpu extra")

import torch
from tokenizers import Tokenizer, decoders, models, pre_tokenizers
from transformers import AutoModelForCausalLM, PreTrainedTokenizerFast, Qwen3Config, Qwen3ForCausalLM

from llm_discord import cli


@pytest.fixture
def base(tmp_path):
    """A byte-level Qwen3 with two layers, saved like a Hugging Face model."""
    vocabulary = {c: i for i, c in enumerate(sorted(pre_tokenizers.ByteLevel.alphabet()))} | {"<|end|>": 256}
    tokenizer = Tokenizer(models.BPE(vocab=vocabulary, merges=[]))
    tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tokenizer.decoder = decoders.ByteLevel()
    folder = tmp_path / "base"
    PreTrainedTokenizerFast(tokenizer_object=tokenizer, eos_token="<|end|>").save_pretrained(folder)
    torch.manual_seed(0)
    size = {"hidden_size": 32, "intermediate_size": 64, "num_hidden_layers": 2, "head_dim": 8}
    config = Qwen3Config(vocab_size=257, num_attention_heads=4, num_key_value_heads=4, **size)
    Qwen3ForCausalLM(config).save_pretrained(folder)
    return folder


def test_from_export_to_chat(tmp_path, monkeypatch, base, capsys):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr("llm_discord.group.MAX_NEW_TOKENS", 12)
    rng = random.Random(0)
    with open("friends.jsonl", "w") as file:
        for i in range(400):
            day = i // 10
            content = " ".join(rng.choices(["pizza", "tonight", "no", "why"], k=3))
            line = {"author": "Ana" if i % 2 else "Leo", "content": content, "timestamp": day * 86400 + i}
            file.write(json.dumps(line) + "\n")

    def run(*args):
        monkeypatch.setattr("sys.argv", ["llm-discord", *map(str, args)])
        cli.main()
        return capsys.readouterr().out

    assert "400 new" in run("import", "friends.jsonl")
    run("train", "--base", base, "--epochs", 2, "--learning-rate", 0.01, "--out", "run")
    info = json.loads((tmp_path / "run" / "group.json").read_text())
    assert info["people"] == {"Leo": 180, "Ana": 180}
    assert info["history"][-1]["held_out"] < info["held_out_loss_before"]

    assert "author recognised" in run("eval", "run", "--replies", 30)
    assert "fine-tuned:" in (tmp_path / "run" / "samples.md").read_text()

    answers = iter(["ana, pizza?"])
    monkeypatch.setattr("rich.console.Console.input", lambda *_: next(answers, None) or _raise(EOFError))
    assert "Ana" in run("chat", "run")

    run("export", "run", "merged")
    merged = AutoModelForCausalLM.from_pretrained(tmp_path / "merged")
    original = AutoModelForCausalLM.from_pretrained(base)
    name = "model.layers.0.self_attn.q_proj.weight"
    assert not torch.equal(merged.state_dict()[name], original.state_dict()[name])


def _raise(error):
    raise error
