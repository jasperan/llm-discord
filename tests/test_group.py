import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest

from llm_discord import UserError
from llm_discord.evaluate import StyleClassifier
from llm_discord.group import Endpoint, Group
from llm_discord.transcript import Turn


class Script:
    def __init__(self, *completions):
        self.completions = list(completions)
        self.prompts = []

    def complete(self, prompts):
        self.prompts += prompts
        return [self.completions.pop(0) for _ in prompts]


PEOPLE = {"Mrs Higgins": 50, "Higgins": 90, "Liza": 70, "Passer-by": 2}
ME = [Turn("you", "hello")]


def test_starting_with_a_name_picks_the_speaker():
    group = Group(PEOPLE, "g", Script())
    assert group.addressed("mrs higgins, tea?", group.people) == "Mrs Higgins"
    assert group.addressed("@Liza", group.people) == "Liza"
    assert group.addressed("lizards are cool", group.people) is None
    assert group.addressed("passer-by: hi", group.people) is None  # too few messages for a voice


def test_group_talks_until_the_model_gives_the_human_a_turn():
    script = Script("<Liza> hi\n", "<Higgins> what now", "<you> nothing")
    assert list(Group(PEOPLE, "g", script).reply(ME)) == [Turn("Liza", "hi"), Turn("Higgins", "what now")]
    assert script.prompts[2] == "#g\n<you> hello\n<Liza> hi\n<Higgins> what now\n"


def test_group_never_talks_forever():
    script = Script(*["<Liza> and another thing"] * 9)
    assert len(list(Group(PEOPLE, "g", script).reply(ME, limit=3))) == 3
    assert len(script.prompts) == 3


def test_somebody_answers_even_when_the_model_picks_the_human():
    script = Script("<you> hello?", " yes yes", "")
    [turn] = Group(PEOPLE, "g", script).reply(ME, people=["Higgins"])
    assert turn == Turn("Higgins", "yes yes")


def test_a_silenced_person_never_speaks():
    script = Script("<Liza> hi", " good morning", "<Liza> hi")
    turns = list(Group(PEOPLE, "g", script).reply([Turn("you", "liza?")], people=["Higgins"]))
    assert turns == [Turn("Higgins", "good morning")]


def test_nobody_talks_to_their_own_double_unless_asked():
    me = [Turn("Liza", "hello")]
    script = Script("<Liza> hello me", " yes?", "<Liza> bye")
    assert [t.name for t in Group({"Liza": 50, "Higgins": 50}, "g", script).reply(me)] == ["Higgins"]
    script = Script(" Garn", "")
    assert [t.name for t in Group(PEOPLE, "g", script).reply([Turn("Liza", "liza?")])] == ["Liza"]


def test_endpoint_speaks_the_completions_api():
    seen = {}

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            seen.update(json.loads(self.rfile.read(int(self.headers["Content-Length"]))), path=self.path)
            self.send_response(200)
            self.end_headers()
            self.wfile.write(b'{"choices": [{"text": " hi"}]}')

        def log_message(self, *_):
            pass

    server = HTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    url = f"http://127.0.0.1:{server.server_port}/v1"
    assert Endpoint(url).complete(["#g\n<Liza>"]) == [" hi"]
    server.shutdown()
    server.server_close()
    assert (seen["path"], seen["prompt"], seen["stop"]) == ("/v1/completions", "#g\n<Liza>", ["\n<"])
    with pytest.raises(UserError, match="inference server"):
        Endpoint(url).complete(["x"])


def test_style_classifier_tells_voices_apart():
    turns = [Turn("Ana", "omg yesss pizza!!"), Turn("Ana", "omg noooo")]
    turns += [Turn("Leo", "I would prefer not to."), Turn("Leo", "That is quite enough.")]
    classifier = StyleClassifier(turns)
    assert classifier.guess("omggg yess!!") == "Ana"
    assert classifier.guess("That would not be quite right.") == "Leo"
