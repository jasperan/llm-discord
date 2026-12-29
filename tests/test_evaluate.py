import math
import random
from collections import Counter

import pytest

from llm_discord.evaluate import StyleClassifier, words
from llm_discord.transcript import Turn


def reference_guess(turns, text):
    grams = {}
    for turn in turns:
        grams.setdefault(turn.name, Counter()).update(reference_ngrams(turn.text))
    vocabulary = len(set().union(*grams.values()))
    totals = {name: sum(counts.values()) for name, counts in grams.items()}
    wanted = reference_ngrams(text)

    def score(name):
        seen, total = grams[name], totals[name] + vocabulary / 2
        return sum(math.log((seen[g] + 0.5) / total) for g in wanted)

    return max(grams, key=score)


def reference_ngrams(text):
    text = f"^{text}$"
    return [text[i : i + n] for n in (1, 2, 3, 4) for i in range(len(text) - n + 1)]


def reference_words(text):
    return " " + " ".join("".join(c if c.isalnum() else " " for c in text.casefold()).split()) + " "


@pytest.fixture
def turns():
    return [
        Turn("Alice", "hello there, how are you?"),
        Turn("Bob", "ok"),
        Turn("Alice", "hello again!"),
        Turn("Carol", "Ñandú café 👋🏽"),
        Turn("Bob", "hello world"),
        Turn("Carol", "line one\nline two"),
        Turn("Alice", "running late, sorry"),
        Turn("Bob", "see you tomorrow"),
        Turn("Carol", "  spaces   and\ttabs  "),
        Turn("Alice", "a_b-c.d"),
    ]


QUERIES = [
    "",
    "a",
    "hi",
    "hello",
    "hello there, how are you?",
    "hello again!",
    "line one\nline two",
    "line one\nx\nline two",
    "ab\ncd",
    "one\n\ntwo",
    "Ñandú café 👋🏽",
    "a_b-c.d",
    "  spaces   and\ttabs  ",
    "a much longer message with many repeated letters and words " * 3,
]


@pytest.mark.parametrize("text", QUERIES)
def test_guess_matches_reference(turns, text):
    classifier = StyleClassifier(turns)
    assert classifier.guess(text) == reference_guess(turns, text)


def test_guess_many_matches_reference(turns):
    classifier = StyleClassifier(turns)
    rng = random.Random(7)
    messages = [turn.text for turn in turns]
    for _ in range(50):
        parts = rng.choices(messages, k=rng.randint(1, 5))
        assert classifier.guess_many(parts) == reference_guess(turns, "\n".join(parts))


@pytest.mark.parametrize("text", QUERIES)
def test_words_matches_reference(text):
    assert words(text) == reference_words(text)


def test_words_unicode_matches_reference():
    rng = random.Random(0)
    special = (
        "\x00\x01\t\n 0AZ_az\xa0\u0300\u05d0\u01e9\u2028\u200b\u3000"
        "\u00b2\u00bd\u0660\u2167\U0001f600\U0001d7d9"
    )
    samples = list(special)
    samples += [chr(rng.randrange(0x110000)) for _ in range(1000)]
    for char in samples:
        if 0xD800 <= ord(char) < 0xE000:
            continue
        text = f"a{char}b{char} {char}"
        assert words(text) == reference_words(text)
