"""The trained group: who is in it, who talks next, and what they say."""

import http.client
import json
import math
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
ONE_PERSON_TEMPERATURE = 0.7  # a character who has to carry the whole chat should make more sense
TOP_P = 0.95
CHIME_IN = 0.35  # chance that somebody else reacts too
MIN_MESSAGES = 20  # rarer names appear in the history but never get a voice
MUSE_URL = "http://127.0.0.1:8020/v1"
MUSE_MODEL = "muse-glimmer"
MUSE_MAX_TOKENS = 4096
MUSE_TIMEOUT = 600  # seconds: a hard question took 152 s on a busy GPU
MUSE_SYSTEM = (
    "You are continuing an IRC-style group chat log. The log ends with the name of the person "
    "who speaks next, in angle brackets. Write only their next message: no name, no angle "
    "brackets and no commentary, in the style of the chat."
)


class Backend(Protocol):
    def complete(self, prompts: list[str]) -> list[str]: ...

    def score(self, text: str, continuations: list[str]) -> list[float] | None:
        """Log-probability of each continuation, or None when the backend cannot tell."""


def usual_temperature(info: dict) -> float:
    return ONE_PERSON_TEMPERATURE if len(info.get("voices") or []) == 1 else TEMPERATURE


class Local:
    """Base model plus adapter, in this process."""

    temperature = TEMPERATURE

    def __init__(self, run: Path, base: str, four_bit: bool = False):
        try:
            import torch
            from peft import PeftModel
            from transformers import StoppingCriteriaList, StopStringCriteria

            from .train import load_base
        except ImportError as error:
            raise UserError(
                "Running the model in-process needs the gpu extra: uv sync --extra gpu. "
                "Or point --endpoint at an inference server."
            ) from error
        self.torch = torch
        model, self.tokenizer = load_base(base, four_bit)
        self.tokenizer.padding_side = "left"
        self.model = PeftModel.from_pretrained(model, run).eval()
        self.stop = StopStringCriteria(self.tokenizer, [STOP])
        self.stopping_criteria = StoppingCriteriaList([self.stop])

    def complete(self, prompts: list[str]) -> list[str]:
        inputs = self.tokenizer(prompts, return_tensors="pt", padding=True).to(self.model.device)
        with self.torch.inference_mode():
            output = self.model.generate(
                **inputs,
                do_sample=True,
                temperature=self.temperature,
                top_p=TOP_P,
                top_k=0,
                max_new_tokens=MAX_NEW_TOKENS,
                stopping_criteria=self.stopping_criteria,
                pad_token_id=self.tokenizer.pad_token_id,
            )
        new = output[:, inputs.input_ids.shape[1] :]
        return self.tokenizer.batch_decode(new, skip_special_tokens=True)

    def score(self, text: str, continuations: list[str]) -> list[float]:
        prefix = self.tokenizer(text).input_ids
        start = len(prefix)
        rows = [self.tokenizer(text + c).input_ids for c in continuations]
        if not all(row[:start] == prefix for row in rows):
            return self._score_full(rows, start)
        tails = [self.torch.tensor(row[start:], device=self.model.device) for row in rows]
        padded = self.torch.nn.utils.rnn.pad_sequence(tails, batch_first=True)
        with self.torch.inference_mode():
            out = self.model(
                input_ids=self.torch.tensor([prefix], device=self.model.device),
                use_cache=True,
                logits_to_keep=1,
            )
            cache = out.past_key_values
            logits = out.logits.expand(len(continuations), -1, -1)
            cache.batch_repeat_interleave(len(continuations))
            if padded.shape[1] > 1:
                rest = self.model(input_ids=padded[:, :-1], cache=cache).logits
                logits = self.torch.cat([logits, rest], 1)
            chances = logits.float().log_softmax(-1).gather(-1, padded[..., None])[..., 0]
        return [chances[i, : len(tail)].sum().item() for i, tail in enumerate(tails)]

    def _score_full(self, rows: list[list[int]], start: int) -> list[float]:
        ids = self.torch.nn.utils.rnn.pad_sequence(
            [self.torch.tensor(row) for row in rows], batch_first=True
        ).to(self.model.device)
        with self.torch.inference_mode():
            # Padding is on the right and attention looks left, so it needs no mask.
            logits = self.model(input_ids=ids).logits[:, start - 1 : -1].float()
        chances = logits.log_softmax(-1).gather(-1, ids[:, start:, None])[..., 0]
        return [chances[i, : len(row) - start].sum().item() for i, row in enumerate(rows)]


class Endpoint:
    """An OpenAI-compatible /v1/completions server, such as llama-server, vLLM or Ollama."""

    temperature = TEMPERATURE

    def __init__(self, url: str, model: str = "default"):
        self.url = url.rstrip("/") + "/completions"
        self.model = model

    def complete(self, prompts: list[str]) -> list[str]:
        return [self._one(p) for p in prompts]

    def score(self, text: str, continuations: list[str]) -> None:
        return None  # the completions API has no portable way to ask

    def _one(self, text: str) -> str:
        body = {
            "model": self.model,
            "prompt": text,
            "max_tokens": MAX_NEW_TOKENS,
            "temperature": self.temperature,
            "top_p": TOP_P,
            "stop": [STOP],
        }
        request = urllib.request.Request(
            self.url, json.dumps(body).encode(), {"Content-Type": "application/json"}
        )

        def ask() -> str:
            with urllib.request.urlopen(request, timeout=120) as response:
                return json.load(response)["choices"][0]["text"]

        try:
            try:
                return ask()
            except (ConnectionError, http.client.IncompleteRead):
                return ask()
        except urllib.error.HTTPError as error:
            detail = error.read(300).decode(errors="replace").strip()
            raise UserError(f"{self.url} answered {error.code}: {detail or error.reason}") from error
        except (OSError, http.client.HTTPException) as error:
            raise UserError(f"{self.url} cannot be reached: {error}") from error
        except (ValueError, LookupError, TypeError) as error:
            raise UserError(f"{self.url} did not answer like a completions API.") from error


class ChatEndpoint:
    """An OpenAI-compatible /v1/chat/completions server, for Muse-Glimmer and other thinking models."""

    def __init__(self, url: str = MUSE_URL, model: str = MUSE_MODEL):
        self.url = url.rstrip("/") + "/chat/completions"
        self.model = model

    def complete(self, prompts: list[str]) -> list[str]:
        return [self._one(p) for p in prompts]

    def score(self, text: str, continuations: list[str]) -> None:
        return None  # the chat API has no portable way to ask

    def _one(self, text: str) -> str:
        speaker = re.search(r"<([^<>\n]+)>$", text)
        for max_tokens in (MUSE_MAX_TOKENS, MUSE_MAX_TOKENS * 2):
            choice = self._choice(self._ask(text, max_tokens))
            answer = ((choice.get("message") or {}).get("content") or "").strip()
            if answer:
                return self._without_name(answer, speaker[1] if speaker else None)
            if choice.get("finish_reason") != "length":
                break
        if choice.get("finish_reason") == "length":
            raise UserError(
                f"{self.url} used all {max_tokens} tokens thinking and wrote no answer. "
                "Try again, or use a shorter prompt."
            )
        raise UserError(f"{self.url} answered with no message.")

    def _ask(self, text: str, max_tokens: int) -> dict:
        body = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": MUSE_SYSTEM},
                {"role": "user", "content": text},
            ],
            "max_tokens": max_tokens,
            "reasoning_effort": "low",
        }
        request = urllib.request.Request(
            self.url, json.dumps(body).encode(), {"Content-Type": "application/json"}
        )

        def send() -> dict:
            with urllib.request.urlopen(request, timeout=MUSE_TIMEOUT) as response:
                return json.load(response)

        try:
            try:
                return send()
            except (ConnectionError, http.client.IncompleteRead):
                return send()
        except urllib.error.HTTPError as error:
            detail = error.read(300).decode(errors="replace").strip()
            raise UserError(f"{self.url} answered {error.code}: {detail or error.reason}") from error
        except (OSError, http.client.HTTPException) as error:
            raise UserError(f"{self.url} cannot be reached: {error}") from error
        except (ValueError, LookupError, TypeError) as error:
            raise UserError(f"{self.url} did not answer like a chat API.") from error

    def _choice(self, reply: dict) -> dict:
        try:
            return reply["choices"][0]
        except (LookupError, TypeError) as error:
            raise UserError(f"{self.url} did not answer like a chat API.") from error

    @staticmethod
    def _without_name(answer: str, speaker: str | None) -> str:
        if not speaker:
            return answer
        name = re.escape(speaker)
        return re.sub(rf"^(?:<{name}>|{name}\s*:)\s*", "", answer, flags=re.IGNORECASE).strip()


class Group:
    def __init__(
        self,
        people: dict[str, int],
        channel: str,
        backend: Backend,
        author_ids: dict[str, list[str]] | None = None,
        voices: Collection[str] | None = None,
    ):
        """`people` maps names to how many messages they have in the training data.

        `voices` are the ones the model was trained to speak as, when that is not everybody.
        """
        self.author_ids = author_ids or {}
        self.people = {
            n: c for n, c in people.items() if (n in voices if voices else c >= MIN_MESSAGES)
        } or people
        self.script_line = re.compile(rf"(?:^|\s)(?:{'|'.join(map(re.escape, people))}): ")
        self.channel = channel
        self.backend = backend

    @classmethod
    def load(
        cls,
        run: Path,
        endpoint: str | None = None,
        model: str = "default",
        temperature: float | None = None,
        muse_glimmer: bool = False,
    ) -> "Group":
        info = load_run(run)
        if muse_glimmer:
            backend = ChatEndpoint(endpoint or MUSE_URL, model if model != "default" else MUSE_MODEL)
        elif endpoint:
            backend = Endpoint(endpoint, model)
        else:
            backend = Local(run, info["base"], info.get("four_bit", False))
        backend.temperature = temperature or usual_temperature(info)
        channel = next(iter(info["channels"]))
        return cls(info["people"], channel, backend, info["author_ids"], info.get("voices"))

    def addressed(self, text: str, people: Iterable[str]) -> str | None:
        """The person a message starts with: "liza, you up?" or "@Mrs Pearce tea please".

        Without the comma or the @ it could be a word: "will you come?" is not for Will.
        """
        text = text.strip().casefold()
        for name in sorted(people, key=len, reverse=True):
            if re.match(
                rf"@{re.escape(name.casefold())}(?!\w)|{re.escape(name.casefold())}(\s*[,:?!]|$)", text
            ):
                return name
        return None

    def pick(self, history: list[Turn], people: list[str], channel: str | None = None) -> str:
        """Who talks next, drawn from what the model expects (or from how much everybody talks)."""
        if len(people) == 1:
            return people[0]
        scores = self.backend.score(prompt(channel or self.channel, history), [f"<{n}>" for n in people])
        if scores is None:
            weights = [self.people[n] for n in people]
        else:
            weights = [math.exp(s - max(scores)) for s in scores]
        return random.choices(people, weights)[0]

    def say(self, history: list[Turn], speaker: str, channel: str | None = None) -> Turn | None:
        """One message from a given person."""
        text = prompt(channel or self.channel, history, speaker)
        for _ in range(3):
            message = parse(self.backend.complete([text])[0])
            # Now and then the model slips into script style: "yes. Liza: no. Higgins: quiet!"
            message = self.script_line.split(message)[0].strip()
            if message:
                return Turn(speaker, message)
        return None

    def reply(
        self,
        history: list[Turn],
        channel: str | None = None,
        speaker: str | None = None,
        people: Collection[str] | None = None,
        chime_in: float = CHIME_IN,
        limit: int = 3,
    ) -> Iterator[Turn]:
        """Yield the group's reaction to the last message: at least one message, at most `limit`.

        The first comes from `speaker`, from the person the last message starts with, or from
        whoever the model picks. After each one, somebody else reacts with probability `chime_in`.
        `people` restricts who may speak. Nobody hears from their own double unless they ask for it.
        """
        history = list(history)
        people = list(self.people if people is None else people)
        if history:
            speaker = speaker or self.addressed(history[-1].text, people)
            people = [n for n in people if n != history[-1].name] if len(people) > 1 else people
        for i in range(limit):
            if i and (not people or random.random() >= chime_in):
                return
            if i or not speaker:
                if not people:
                    return
                others = [n for n in people if n != speaker] if i else people
                if not others:
                    return
                speaker = self.pick(history, others, channel)
            turn = self.say(history, speaker, channel)
            if turn is None:
                return
            yield turn
            history.append(turn)
