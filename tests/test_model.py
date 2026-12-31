"""Import, train, evaluate, chat and export with a tiny random model on the CPU."""

import json
import random

import pytest

pytest.importorskip("peft", reason="needs the gpu extra")

import torch
from peft import LoraConfig, get_peft_model
from safetensors.torch import load_file
from tokenizers import Tokenizer, decoders, models, pre_tokenizers
from transformers import AutoModelForCausalLM, PreTrainedTokenizerFast, Qwen3Config, Qwen3ForCausalLM

from llm_discord import cli
from llm_discord.group import Group, Local
from llm_discord.sharpen import answer, log_probability
from llm_discord.train import batches, cut, encode
from llm_discord.transcript import Turn, Window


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

    # Messages that arrive later must not change what counts as held out.
    held_out = (tmp_path / "run" / "conversations.json").read_text()
    (tmp_path / "more.jsonl").write_text('{"author": "Leo", "content": "new", "channel": "aaa"}\n' * 50)
    run("import", "more.jsonl")
    adapter_on, prompts = [], []
    complete = Local.complete

    def spy(self, batch):
        layer = self.model.base_model.model.model.layers[0].self_attn.q_proj
        adapter_on.append(not layer.disable_adapters)
        prompts.extend(batch)
        return complete(self, batch)

    monkeypatch.setattr(Local, "complete", spy)
    assert "author recognised" in run("eval", "run", "--replies", 30)
    assert adapter_on == [True, True, False, False]
    assert all(p.endswith(("<Ana>", "<Leo>")) for p in prompts)
    assert (tmp_path / "run" / "conversations.json").read_text() == held_out
    with pytest.raises(SystemExit):
        run("train", "--base", base, "--out", "run")  # would overwrite
    assert "fine-tuned:" in (tmp_path / "run" / "samples.md").read_text()

    answers = iter(["ana, pizza?"])
    monkeypatch.setattr("rich.console.Console.input", lambda *_: next(answers, None) or _raise(EOFError))
    assert "Ana" in run("chat", "run")

    run("export", "run", "merged")
    merged = AutoModelForCausalLM.from_pretrained(tmp_path / "merged")
    original = AutoModelForCausalLM.from_pretrained(base)
    name = "model.layers.0.self_attn.q_proj.weight"
    assert not torch.equal(merged.state_dict()[name], original.state_dict()[name])


def test_one_person_from_training_to_sharpening(tmp_path, monkeypatch, base, capsys):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr("llm_discord.group.MAX_NEW_TOKENS", 12)
    with open("friends.jsonl", "w") as file:
        for i in range(300):
            name, content = ("Donald Duck", "WAAAK! phooey!") if i % 2 else ("Leo", "pizza tonight?")
            line = {"author": name, "content": f"{content} {i}", "timestamp": i // 10 * 86400 + i}
            file.write(json.dumps(line) + "\n")

    def run(*args):
        monkeypatch.setattr("sys.argv", ["llm-discord", *map(str, args)])
        cli.main()
        return capsys.readouterr().out

    run("import", "friends.jsonl")
    with pytest.raises(SystemExit):
        run("train", "--base", base, "--person", "Daisy", "--out", "run")
    assert "Daisy needs at least" in capsys.readouterr().err
    run("train", "--base", base, "--epochs", 1, "--person", "donald duck", "--out", "run")
    info = json.loads((tmp_path / "run" / "group.json").read_text())
    assert info["voices"] == ["Donald Duck"]

    run("sharpen", "run", "--out", "sharp", "--pairs", 16)
    sharp = json.loads((tmp_path / "sharp" / "group.json").read_text())
    assert sharp["sharpened"]["pairs"] == 16
    before, after = (
        torch.cat([v.flatten() for v in load_file(tmp_path / r / "adapter_model.safetensors").values()])
        for r in ("run", "sharp")
    )
    assert not torch.equal(before, after)

    output = run("eval", "sharp", "--replies", 10)
    assert "Donald Duck" in output and "Leo" not in output and "next speaker" not in output
    group = Group.load(tmp_path / "sharp")
    assert list(group.people) == ["Donald Duck"]
    assert group.backend.temperature == 0.7
    assert Group.load(tmp_path / "sharp", temperature=1.2).backend.temperature == 1.2


def _raise(error):
    raise error


@pytest.fixture
def local(monkeypatch, base, tmp_path):
    """The tiny model behind the generation backend, with an adapter that changes nothing yet."""
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    model = AutoModelForCausalLM.from_pretrained(base)
    get_peft_model(model, LoraConfig(target_modules="all-linear")).save_pretrained(tmp_path / "adapter")
    return Local(tmp_path / "adapter", str(base))


def test_padding_is_not_trained_on():
    examples = [torch.tensor([5, 6, 7]), torch.tensor([8, 9, 10, 11, 12])]
    [(inputs, size)] = batches(examples, pad=0)
    assert inputs["labels"].tolist() == [[5, 6, 7, -100, -100], [8, 9, 10, 11, 12]]
    assert inputs["attention_mask"].tolist() == [[1, 1, 1, 0, 0], [1, 1, 1, 1, 1]]
    assert size == 2 + 4  # the first token of each example has nothing to predict it


def test_only_what_the_chosen_person_writes_is_learned(local):
    window = Window("g", [Turn("Ana", "hi"), Turn("Bo", "yes\nno"), Turn("Ana", "ok"), Turn("Bo", "bye")])
    [ids], [learn] = encode(local.tokenizer, [window], ["Bo"])
    learned = "".join(local.tokenizer.decode(i) if on else "|" for i, on in zip(ids, learn, strict=True))
    assert [part for part in learned.split("|") if part] == [" yes\n no\n<", " bye\n"]
    [_], [everything] = encode(local.tokenizer, [window])
    assert everything.all()


def test_log_probability_covers_the_answer_and_not_the_prompt(local):
    prompts, answers = ["#g\n<Ana> hi\n<Bo>", "#g\n<Bo>"], [answer("yes"), answer("a longer one")]
    together = log_probability(local.model, local.tokenizer, prompts, answers)
    for text, said, got in zip(prompts, answers, together, strict=True):
        assert got.item() == pytest.approx(local.score(text, [said])[0], abs=1e-3)


def test_cutting_keeps_every_message_once_and_in_order():
    window = Window("g", [Turn("Ana", str(i)) for i in range(100)])
    pieces = list(cut(window, random.Random(0)))
    assert [t for piece in pieces for t in piece.turns] == window.turns
    assert len(pieces) > 5
    assert pieces != list(cut(window, random.Random(1)))


def test_score_is_the_probability_of_the_continuation(local):
    text, options = "#g\n<Ana> hi\n", ["<Bo>", "<Leonora>"]
    for option, score in zip(options, local.score(text, options), strict=True):
        ids = local.tokenizer(text + option, return_tensors="pt").input_ids
        chances = local.model(input_ids=ids).logits[0].log_softmax(-1)
        start = len(local.tokenizer(text).input_ids)
        expected = sum(chances[i - 1, ids[0, i]].item() for i in range(start, ids.shape[1]))
        assert score == pytest.approx(expected, abs=1e-3)


def test_batching_does_not_change_the_answers(local, monkeypatch):
    monkeypatch.setattr("llm_discord.group.TOP_P", 1e-9)  # always the likeliest token
    monkeypatch.setattr("llm_discord.group.MAX_NEW_TOKENS", 8)
    prompts = ["#g\n<Ana> hi\n<Bo>", "#g\n<Ana> a much longer message than the other one\n<Bo>"]
    assert local.complete(prompts) == [local.complete([p])[0] for p in prompts]
