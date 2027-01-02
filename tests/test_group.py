import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest

from llm_discord import UserError
from llm_discord.cli import build_parser
from llm_discord.evaluate import StyleClassifier
from llm_discord.group import MUSE_MODEL, MUSE_URL, ChatEndpoint, Endpoint, Group
from llm_discord.transcript import Turn


class Script:
    """A model that writes prepared messages, and expects one person to talk next."""

    def __init__(self, *completions, next_speaker=None):
        self.completions = list(completions)
        self.next_speaker = next_speaker
        self.prompts = []

    def complete(self, prompts):
        self.prompts += prompts
        return [self.completions.pop(0) for _ in prompts]

    def score(self, text, continuations):
        if self.next_speaker:
            return [0.0 if c == f"<{self.next_speaker}>" else -1000.0 for c in continuations]


PEOPLE = {"Mrs Higgins": 50, "Higgins": 90, "Liza": 70, "Passer-by": 2}
ME = [Turn("you", "hello")]


def test_starting_with_a_name_picks_the_speaker():
    group = Group(PEOPLE, "g", Script())
    assert group.addressed("mrs higgins, tea?", group.people) == "Mrs Higgins"
    assert group.addressed("@Liza tea?", group.people) == "Liza"
    assert group.addressed("LIZA", group.people) == "Liza"
    assert group.addressed("liza is late", group.people) is None  # about her, or a name that is also a word
    assert group.addressed("lizards, wow", group.people) is None
    assert group.addressed("passer-by: hi", group.people) is None  # too few messages for a voice


def test_the_model_picks_who_answers():
    script = Script(" what now", next_speaker="Higgins")
    assert list(Group(PEOPLE, "g", script).reply(ME, chime_in=0)) == [Turn("Higgins", "what now")]
    assert script.prompts == ["#g\n<you> hello\n<Higgins>"]


def test_others_chime_in_up_to_the_limit():
    script = Script(" one", " two", " three", next_speaker="Liza")
    turns = list(Group(PEOPLE, "g", script).reply(ME, chime_in=1, limit=3))
    assert [t.text for t in turns] == ["one", "two", "three"]
    assert turns[0].name == turns[2].name == "Liza"
    assert turns[1].name != "Liza"  # somebody else, not a second message from her


def test_a_silenced_person_never_speaks():
    script = Script(" good morning", next_speaker="Liza")
    turns = list(Group(PEOPLE, "g", script).reply([Turn("you", "liza?")], people=["Higgins"], chime_in=0))
    assert turns == [Turn("Higgins", "good morning")]


def test_nobody_hears_from_their_own_double_unless_they_ask():
    group = Group({"Liza": 50, "Higgins": 50}, "g", Script(*[" hm"] * 60, next_speaker="Liza"))
    assert {t.name for _ in range(20) for t in group.reply([Turn("Liza", "hello")])} == {"Higgins"}
    [turn] = group.reply([Turn("Liza", "liza?")], chime_in=0)
    assert turn.name == "Liza"


def test_script_style_is_cut_off():
    script = Script(" You're a nuisance. Liza: Garn! Higgins: Quiet!")
    turns = list(Group(PEOPLE, "g", script).reply([Turn("you", "higgins: my accent?")], chime_in=0))
    assert turns == [Turn("Higgins", "You're a nuisance.")]


def test_without_scores_talkative_people_answer_more():
    group = Group({"Liza": 900, "Higgins": 100}, "g", Script())
    picks = [group.pick(ME, ["Liza", "Higgins"]) for _ in range(300)]
    assert 200 < picks.count("Liza") < 300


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
    with pytest.raises(UserError, match="cannot be reached"):
        Endpoint(url).complete(["x"])


@pytest.mark.parametrize(
    ("status", "body", "problem"),
    [
        (404, b"model 'x' not found", "answered 404: model 'x' not found"),
        (200, b'{"error": "loading"}', "did not answer like a completions API"),
        (200, b"<html>", "did not answer like a completions API"),
    ],
)
def test_endpoint_problems_are_explained(status, body, problem):
    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            self.rfile.read(int(self.headers["Content-Length"]))
            self.send_response(status)
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *_):
            pass

    server = HTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    with pytest.raises(UserError, match=problem):
        Endpoint(f"http://127.0.0.1:{server.server_port}/v1").complete(["x"])
    server.shutdown()
    server.server_close()


def chat_server(*replies):
    """Answers each request with the next reply (repeating the last), and records the bodies."""
    seen = []

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            seen.append(json.loads(self.rfile.read(int(self.headers["Content-Length"]))))
            self.send_response(200)
            self.end_headers()
            self.wfile.write(json.dumps(replies[min(len(seen), len(replies)) - 1]).encode())

        def log_message(self, *_):
            pass

    server = HTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server, seen


def chat_answer(content, finish="stop"):
    return {
        "choices": [
            {"message": {"content": content, "reasoning_content": "thinking"}, "finish_reason": finish}
        ]
    }


def test_chat_endpoint_speaks_the_chat_api():
    server, seen = chat_server(chat_answer("<Liza> hi"))
    url = f"http://127.0.0.1:{server.server_port}/v1"
    assert ChatEndpoint(url).complete(["#g\n<Liza>"]) == ["hi"]
    server.shutdown()
    server.server_close()
    [body] = seen
    assert body["model"] == MUSE_MODEL
    assert body["max_tokens"] == 4096
    assert body["reasoning_effort"] == "low"
    assert "temperature" not in body and "top_p" not in body
    assert body["messages"][0]["role"] == "system"
    assert body["messages"][1] == {"role": "user", "content": "#g\n<Liza>"}
    with pytest.raises(UserError, match="cannot be reached"):
        ChatEndpoint(url).complete(["x"])


def test_group_replies_through_chat_endpoint():
    server, _ = chat_server(chat_answer("<Liza> hi there"))
    url = f"http://127.0.0.1:{server.server_port}/v1"
    group = Group({"Liza": 50}, "g", ChatEndpoint(url))
    assert list(group.reply([Turn("you", "liza?")], chime_in=0)) == [Turn("Liza", "hi there")]
    server.shutdown()
    server.server_close()


def test_chat_endpoint_retries_when_thinking_uses_all_tokens():
    server, seen = chat_server(chat_answer(None, "length"), chat_answer("hi"))
    url = f"http://127.0.0.1:{server.server_port}/v1"
    assert ChatEndpoint(url).complete(["#g\n<Liza>"]) == ["hi"]
    server.shutdown()
    server.server_close()
    assert [body["max_tokens"] for body in seen] == [4096, 8192]


def test_chat_endpoint_explains_when_no_answer_arrives():
    server, seen = chat_server(chat_answer(None, "length"))
    url = f"http://127.0.0.1:{server.server_port}/v1"
    with pytest.raises(UserError, match="used all 8192 tokens thinking"):
        ChatEndpoint(url).complete(["#g\n<Liza>"])
    server.shutdown()
    server.server_close()
    assert len(seen) == 2

    server, _ = chat_server(chat_answer(None))
    url = f"http://127.0.0.1:{server.server_port}/v1"
    with pytest.raises(UserError, match="answered with no message"):
        ChatEndpoint(url).complete(["#g\n<Liza>"])
    server.shutdown()
    server.server_close()


def test_group_load_picks_the_muse_glimmer_chat_route(tmp_path):
    run = tmp_path / "run"
    run.mkdir()
    info = {"base": "unused", "people": {"Liza": 50, "Higgins": 60}, "channels": ["g"], "author_ids": {}}
    (run / "group.json").write_text(json.dumps(info), encoding="utf-8")
    group = Group.load(run, muse_glimmer=True)
    assert isinstance(group.backend, ChatEndpoint)
    assert group.backend.url == f"{MUSE_URL}/chat/completions"
    assert group.backend.model == MUSE_MODEL
    custom = Group.load(run, endpoint="http://host:9000/v1", model="other", muse_glimmer=True)
    assert custom.backend.url == "http://host:9000/v1/chat/completions"
    assert custom.backend.model == "other"
    assert isinstance(Group.load(run, endpoint="http://host:9000/v1").backend, Endpoint)


def test_cli_offers_muse_glimmer_for_chat_and_bot():
    for command in ("chat", "bot"):
        args = build_parser().parse_args([command, "run", "--muse-glimmer"])
        assert args.muse_glimmer and args.endpoint is None
        assert not build_parser().parse_args([command, "run"]).muse_glimmer


def test_style_classifier_tells_voices_apart():
    turns = [Turn("Ana", "omg yesss pizza!!"), Turn("Ana", "omg noooo")]
    turns += [Turn("Leo", "I would prefer not to."), Turn("Leo", "That is quite enough.")]
    classifier = StyleClassifier(turns)
    assert classifier.guess("omggg yess!!") == "Ana"
    assert classifier.guess("That would not be quite right.") == "Leo"


def test_a_lone_person_does_not_answer_themselves():
    script = Script(" hiya", " me again")
    turns = list(
        Group({"Donald Duck": 50, "sam": 40}, "g", script, voices=["Donald Duck"]).reply(ME, chime_in=1)
    )
    assert turns == [Turn("Donald Duck", "hiya")]
