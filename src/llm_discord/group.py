"""The trained group: who is in it, who talks next, and what they say."""

import json
import random
import re
import urllib.error
import urllib.request
from collections.abc import Collection, Iterable, Iterator
from pathlib import Path
from typing import Protocol

from . import UserError, load_run
from .transcript import Turn, parse, prompt

STOP = "\n<"
MAX_NEW_TOKENS = 200
TEMPERATURE = 0.9
TOP_P = 0.95
MIN_MESSAGES = 20  # rarer names appear in the history but never get a voice


class Backend(Protocol):
    def complete(self, prompts: list[str]) -> list[str]: ...


class Local:
    """Base model plus adapter, in this process."""

    def __init__(self, run: Path, base: str):
        try:
            import torch
            from peft import PeftModel

            from .train import load_base
        except ImportError as error:
            raise UserError(
                "Running the model in-process needs the gpu extra: uv sync --extra gpu. "
                "Or point --endpoint at an inference server."
            ) from error
        self.torch = torch
        model, self.tokenizer = load_base(base)
        self.tokenizer.padding_side = "left"
        self.model = PeftModel.from_pretrained(model, run).eval()

    def complete(self, prompts: list[str]) -> list[str]:
        inputs = self.tokenizer(prompts, return_tensors="pt", padding=True).to(self.model.device)
        with self.torch.inference_mode():
            output = self.model.generate(
                **inputs,
                do_sample=True,
                temperature=TEMPERATURE,
                top_p=TOP_P,
                top_k=0,
                max_new_tokens=MAX_NEW_TOKENS,
                stop_strings=[STOP],
                tokenizer=self.tokenizer,
                pad_token_id=self.tokenizer.pad_token_id,
            )
        new = output[:, inputs.input_ids.shape[1] :]
        return self.tokenizer.batch_decode(new, skip_special_tokens=True)


class Endpoint:
    """An OpenAI-compatible /v1/completions server, such as llama-server, vLLM or Ollama."""

    def __init__(self, url: str, model: str = "default"):
        self.url = url.rstrip("/") + "/completions"
        self.model = model

    def complete(self, prompts: list[str]) -> list[str]:
        return [self._one(p) for p in prompts]

    def _one(self, text: str) -> str:
        body = {
            "model": self.model,
            "prompt": text,
            "max_tokens": MAX_NEW_TOKENS,
            "temperature": TEMPERATURE,
            "top_p": TOP_P,
            "stop": [STOP],
        }
        request = urllib.request.Request(
            self.url, json.dumps(body).encode(), {"Content-Type": "application/json"}
        )
        try:
            with urllib.request.urlopen(request, timeout=120) as response:
                return json.load(response)["choices"][0]["text"]
        except (urllib.error.URLError, TimeoutError) as error:
            raise UserError(f"The inference server at {self.url} failed: {error}") from error


class Group:
    def __init__(self, people: dict[str, int], channel: str, backend: Backend):
        """`people` maps names to how many messages they have in the training data."""
        self.people = {n: c for n, c in people.items() if c >= MIN_MESSAGES} or people
        self.channel = channel
        self.backend = backend

    @classmethod
    def load(cls, run: Path, endpoint: str | None = None, model: str = "default") -> "Group":
        info = load_run(run)
        backend = Endpoint(endpoint, model) if endpoint else Local(run, info["base"])
        return cls(info["people"], next(iter(info["channels"])), backend)

    def addressed(self, text: str, people: Iterable[str]) -> str | None:
        """The person a message starts with: "liza, you up?" or "@Mrs Pearce tea please"."""
        text = text.lstrip("@ ").casefold()
        for name in sorted(people, key=len, reverse=True):
            if re.match(re.escape(name.casefold()) + r"(?!\w)", text):
                return name
        return None

    def say(self, history: list[Turn], speaker: str, channel: str | None = None) -> Turn | None:
        """One message from a given person."""
        text = prompt(channel or self.channel, history, speaker)
        for _ in range(3):
            if turn := parse(self.backend.complete([text])[0], speaker):
                return turn
        return None

    def next(self, history: list[Turn], channel: str | None = None) -> Turn | None:
        """One message from whoever the model thinks talks next. None if it wrote no valid message."""
        return parse(self.backend.complete([prompt(channel or self.channel, history)])[0])

    def reply(
        self,
        history: list[Turn],
        channel: str | None = None,
        speaker: str | None = None,
        people: Collection[str] | None = None,
        limit: int = 3,
    ) -> Iterator[Turn]:
        """Yield the group's reaction to the last message: at least one message, at most `limit`.

        The first comes from `speaker`, or from the person the last message starts with. After
        that the model decides who talks, and when it is the human's turn again. `people`
        restricts who may speak. Nobody gets an answer from their own double unless they ask for it.
        """
        history = list(history)
        people = list(self.people if people is None else people)
        if speaker is None and history:
            speaker = self.addressed(history[-1].text, people)
        if history:
            people = [n for n in people if n != history[-1].name]
        turn = self.say(history, speaker, channel) if speaker else self.next(history, channel)
        if not speaker and people and (turn is None or turn.name not in people):
            speaker = random.choices(people, [self.people[n] for n in people])[0]
            turn = self.say(history, speaker, channel)
        while turn and (turn.name in people or turn.name == speaker):
            yield turn
            history.append(turn)
            limit -= 1
            turn = self.next(history, channel) if limit else None
