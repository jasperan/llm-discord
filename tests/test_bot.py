import asyncio
import threading
from contextlib import asynccontextmanager

import discord
import pytest
import yarl
from fake_discord import FakeDiscord

from llm_discord import UserError
from llm_discord.bot import Bot
from llm_discord.group import Group
from llm_discord.store import Store

ANA = {"id": "2", "username": "ana", "global_name": "Ana", "discriminator": "0", "avatar": None}
LEO = {"id": "3", "username": "leo", "global_name": "Leo", "discriminator": "0", "avatar": None}
MENTION = {
    "mentions": [{"id": "1", "username": "groupbot", "discriminator": "0", "avatar": None, "bot": True}]
}


class Script:
    """A model that returns prepared completions and remembers its prompts."""

    def __init__(self, *completions: str):
        self.completions = list(completions)
        self.prompts: list[str] = []

    def complete(self, prompts: list[str]) -> list[str]:
        self.prompts += prompts
        return [self.completions.pop(0) if self.completions else "" for _ in prompts]

    def score(self, text: str, continuations: list[str]) -> list[float]:
        return [0.0, *[-1000.0] * (len(continuations) - 1)]  # always the first person


@asynccontextmanager
async def running(server: FakeDiscord, monkeypatch, store: Store, script, names=None, log=True):
    """The real client, connected to the fake server."""
    monkeypatch.setattr("random.random", lambda: 0.0)  # somebody always chimes in
    monkeypatch.setattr(discord.http.Route, "BASE", f"http://127.0.0.1:{server.port}/api")
    gateway = yarl.URL(f"ws://127.0.0.1:{server.port}/gw")
    monkeypatch.setattr(discord.gateway.DiscordWebSocket, "DEFAULT_GATEWAY", gateway)
    ids = {"Liza": ["77"], "Mrs Pearce": ["Mrs Pearce"]}
    group = Group({"Liza": 90, "Mrs Pearce": 40}, "general", script, ids) if script else None
    bot = Bot(store, group, names or {}, log)
    task = asyncio.create_task(bot.start("token"))
    try:
        ready = asyncio.create_task(server.ready.wait())
        await asyncio.wait({task, ready}, timeout=5, return_when=asyncio.FIRST_COMPLETED)
        if task.done():
            task.result()  # raises whatever stopped the client
        await asyncio.wait_for(bot.wait_until_ready(), 5)
        yield bot
    finally:
        await bot.close()
        await asyncio.gather(task, return_exceptions=True)


@pytest.fixture
def store(tmp_path):
    return Store(tmp_path / "messages.db")


def scenario(coroutine):
    return asyncio.run(asyncio.wait_for(coroutine, 20))


def said(server: FakeDiscord) -> list[tuple[str, str]]:
    posts = (m for m in server.messages if m["author"].get("bot") and "interaction_metadata" not in m)
    return [(m["author"]["username"], m["content"]) for m in posts]


def test_logs_only_people_who_opted_in(store, monkeypatch):
    async def go():
        async with FakeDiscord() as server, running(server, monkeypatch, store, None):
            await server.user_says(ANA, "before opting in")
            await server.slash(ANA, "optin")
            await server.wait_for(lambda: server.interaction_replies)
            kept = await server.user_says(ANA, "typo")
            gone = await server.user_says(ANA, "regret")
            await server.user_says(LEO, "nobody asked me")
            await server.dispatch("MESSAGE_UPDATE", {**kept, "content": "fixed"})
            await server.dispatch(
                "MESSAGE_DELETE", {"id": gone["id"], "channel_id": "600", "guild_id": "500"}
            )
            await server.slash(LEO, "optin")
            await server.wait_for(lambda: len(server.interaction_replies) == 2)
            return [m.content for m in store.messages()]

    assert scenario(go()) == ["fixed"]


def test_nothing_is_logged_without_the_log_flag(store, monkeypatch):
    store.opt_in("2", "500")

    async def go():
        async with (
            FakeDiscord() as server,
            running(server, monkeypatch, store, Script(" hm"), log=False),
        ):
            await server.user_says(ANA, "<@1> hello", **MENTION)
            await server.wait_for(lambda: said(server))
            return [c["name"] for c in server.commands]

    assert scenario(go()) == ["optout", "ask"]
    assert store.messages() == []


LIZA = {**ANA, "id": "77", "username": "liza77", "global_name": "whatever"}


@pytest.mark.parametrize(
    ("user", "names"),
    [(LIZA, {}), (ANA, {"2": "Liza"})],
    ids=["id in the training data", "id in config.yaml"],
)
def test_optout_erases_and_silences(store, monkeypatch, user, names):
    async def go():
        script = Script(" tea is ready")
        async with FakeDiscord() as server, running(server, monkeypatch, store, script, names) as bot:
            await server.slash(user, "optin")
            await server.wait_for(lambda: server.interaction_replies)
            await server.user_says(user, "hello")
            await server.slash(user, "optout")
            await server.wait_for(lambda: len(server.interaction_replies) == 2)
            await server.user_says(user, "still here")
            answer = server.interaction_replies[1]["data"]["content"]
            assert answer.startswith("Deleted 1 of your saved messages. I will not log you")
            assert "keeps what it learned until it is retrained" in answer
            assert answer.endswith("I no longer speak as Liza.")
            assert bot.people() == ["Mrs Pearce"]
            await server.user_says(LEO, "<@1> liza, anyone home?", **MENTION)
            await server.wait_for(lambda: said(server))
            assert "still here" not in script.prompts[0]  # nor is what they write now read as context
            return said(server)

    assert scenario(go()) == [("Mrs Pearce (bot)", "tea is ready")]
    assert store.messages() == []


def test_taking_somebodys_nickname_does_not_silence_them(store, monkeypatch):
    async def go():
        async with FakeDiscord() as server, running(server, monkeypatch, store, Script()) as bot:
            await server.slash({**LEO, "global_name": "Liza"}, "optout")
            await server.wait_for(lambda: server.interaction_replies)
            return server.interaction_replies[0]["data"]["content"], bot.people()

    answer, people = scenario(go())
    assert "None of my voices (Liza, Mrs Pearce) is linked to your account" in answer
    assert people == ["Liza", "Mrs Pearce"]


def test_owner_can_silence_a_voice_while_the_bot_runs(store, monkeypatch):
    async def go():
        script = Script(" quiet")
        async with FakeDiscord() as server, running(server, monkeypatch, store, script) as bot:
            store.refuse("+34 600 000 000", voice="Liza")
            assert bot.people() == ["Mrs Pearce"]
            store.refuse("x", voice="Mrs Pearce")
            await server.user_says(LEO, "<@1> hi", **MENTION)
            await server.wait_for(lambda: server.messages[-1]["author"].get("bot"))
            return server.messages[-1]["content"]

    assert scenario(go()) == "Everybody I could speak as has opted out."


def test_mention_gets_an_answer_under_the_friends_name(store, monkeypatch):
    async def go():
        script = Script(" I'm a good girl, I am\n", " @everyone sit down")
        async with FakeDiscord() as server, running(server, monkeypatch, store, script):
            server.messages.append(server.message(ANA, "yesterday's topic"))
            server.next_id(seconds=5 * 3600)
            await server.user_says(ANA, "is https://example.com down")
            await server.user_says(LEO, "<@1> how are you all", **MENTION)
            await server.wait_for(lambda: len(said(server)) == 2)
            return script.prompts[0], said(server), server.messages[-1]["_allowed_mentions"]

    first_prompt, replies, allowed = scenario(go())
    assert first_prompt == "#general\n<Ana> is down\n<Leo> how are you all\n<Liza>"
    assert replies == [("Liza (bot)", "I'm a good girl, I am"), ("Mrs Pearce (bot)", "@everyone sit down")]
    assert allowed == {"parse": []}


def test_reply_to_a_voice_continues_with_that_voice(store, monkeypatch):
    async def go():
        script = Script(" what do you want", "", "", "", " Garn!")
        async with FakeDiscord() as server, running(server, monkeypatch, store, script) as bot:
            await server.user_says(LEO, "<@1> liza, hello", **MENTION)
            await server.wait_for(lambda: said(server) and len(script.prompts) >= 4 and not bot.waiting)
            voice = server.messages[-1]
            await server.user_says(
                LEO,
                "nothing",
                type=19,
                message_reference={"message_id": voice["id"], "channel_id": "600"},
                referenced_message=voice,
            )
            await server.wait_for(lambda: len(said(server)) == 2)
            return script.prompts[4], said(server)

    prompt, replies = scenario(go())
    assert prompt == "#general\n<Leo> liza, hello\n<Liza> what do you want\n<Leo> nothing\n<Liza>"
    assert replies[1] == ("Liza (bot)", "Garn!")


@pytest.mark.parametrize("error", [(403, 50013), (400, 30007)], ids=["no permission", "too many webhooks"])
def test_without_a_webhook_the_name_goes_in_the_text(store, monkeypatch, error):
    async def go():
        script = Script(" yes", "", "", "", " still here")
        async with (
            FakeDiscord(webhook_error=error) as server,
            running(server, monkeypatch, store, script) as bot,
        ):
            await server.user_says(LEO, "<@1> liza?", **MENTION)
            await server.wait_for(lambda: said(server) and len(script.prompts) >= 4 and not bot.waiting)
            await server.user_says(LEO, "<@1> and now", **MENTION)
            await server.wait_for(lambda: len(said(server)) == 2)
            return script.prompts[4], said(server)

    prompt, replies = scenario(go())
    assert replies[0] == ("groupbot", "**Liza (bot):** yes")
    assert prompt.endswith("<Leo> liza?\n<Liza> yes\n<Leo> and now\n<Liza>")


def test_a_deleted_webhook_is_replaced(store, monkeypatch):
    async def go():
        script = Script(" one", "", "", "", " two")
        async with FakeDiscord() as server, running(server, monkeypatch, store, script) as bot:
            await server.user_says(LEO, "<@1> liza?", **MENTION)
            await server.wait_for(lambda: said(server) and len(script.prompts) >= 4 and not bot.waiting)
            server.webhook = None
            await server.user_says(LEO, "<@1> liza?", **MENTION)
            await server.wait_for(lambda: len(said(server)) == 2)
            return said(server)

    assert scenario(go()) == [("Liza (bot)", "one"), ("Liza (bot)", "two")]


def test_answers_in_a_thread_stay_in_the_thread_and_fit_in_a_message(store, monkeypatch):
    async def go():
        async with FakeDiscord() as server, running(server, monkeypatch, store, Script(" a" * 3000)):
            await server.user_says(LEO, "<@1> liza?", channel_id="650", **MENTION)
            await server.wait_for(lambda: said(server))
            return server.thread_ids, len(said(server)[0][1])

    assert scenario(go()) == (["650"], 1900)


def test_ask_shows_the_question_and_later_answers_know_it(store, monkeypatch):
    async def go():
        script = Script(" Garn!", "", "", "", " more")
        async with FakeDiscord() as server, running(server, monkeypatch, store, script) as bot:
            await server.slash(LEO, "ask", message="tea?", friend="Nobody")
            await server.wait_for(lambda: server.interaction_replies)
            await server.slash(LEO, "ask", message="tea?\nor coffee?", friend="Liza")
            await server.wait_for(lambda: len(script.prompts) >= 4 and not bot.waiting)
            await server.slash(LEO, "ask", message="well?", friend="Liza")
            await server.wait_for(lambda: len(script.prompts) >= 5)
            return [r["data"]["content"] for r in server.interaction_replies], script.prompts

    shown, prompts = scenario(go())
    assert shown == ["I can speak as Liza, Mrs Pearce.", "> tea?\n> or coffee?", "> well?"]
    assert prompts[0] == "#general\n<Leo> tea?\n or coffee?\n<Liza>"
    assert prompts[4] == "#general\n<Leo> tea?\n or coffee?\n<Liza> Garn!\n<Leo> well?\n<Liza>"


def test_one_request_at_a_time_per_person(store, monkeypatch):
    async def go():
        gate = threading.Event()

        class Slow(Script):
            def complete(self, prompts):
                gate.wait(5)
                return super().complete(prompts)

        script = Slow(" first", "", "", "", " second")
        async with FakeDiscord() as server, running(server, monkeypatch, store, script):
            await server.user_says(LEO, "<@1> liza?", **MENTION)
            await server.user_says(LEO, "<@1> liza??", **MENTION)
            await server.user_says(ANA, "<@1> liza!", **MENTION)
            await server.wait_for(lambda: server.reactions)
            gate.set()
            await server.wait_for(lambda: len(said(server)) == 2)
            return script.prompts

    assert [p for p in scenario(go()) if p.endswith("<Ana> liza!\n<Liza>")] == [
        "#general\n<Leo> liza?\n<Leo> liza??\n<Liza> first\n<Ana> liza!\n<Liza>"
    ]


def test_failures_are_told_to_the_channel_once(store, monkeypatch):
    class Broken(Script):
        def complete(self, prompts):
            raise UserError("connection refused")

    async def go():
        async with FakeDiscord() as server, running(server, monkeypatch, store, Broken()):
            await server.user_says(LEO, "<@1> liza?", **MENTION)
            await server.wait_for(lambda: said(server))
            return said(server)

    [(name, text)] = scenario(go())
    assert name == "groupbot" and "can't answer right now" in text


def test_asks_for_no_more_than_the_message_intent(store, monkeypatch):
    async def go():
        async with FakeDiscord() as server, running(server, monkeypatch, store, None):
            return server.identify["intents"], [c["name"] for c in server.commands]

    intents, commands = scenario(go())
    assert intents == (1 << 0) | (1 << 9) | (1 << 15)  # guilds, guild messages, message content
    assert commands == ["optout", "optin"]  # /ask needs a model


def test_a_hung_history_does_not_stall_the_answer(store, monkeypatch):
    monkeypatch.setattr("llm_discord.bot.NETWORK_TIMEOUT", 0.1)

    async def go():
        async with FakeDiscord() as server, running(server, monkeypatch, store, Script(" hi")) as bot:

            async def hung(*_):
                await asyncio.Event().wait()

            monkeypatch.setattr(bot, "_history", hung)
            started = asyncio.get_running_loop().time()
            await server.user_says(LEO, "<@1> liza?", **MENTION)
            await server.wait_for(lambda: said(server), timeout=3)
            return asyncio.get_running_loop().time() - started, said(server)

    elapsed, posts = scenario(go())
    assert elapsed < 2
    [(name, text)] = posts
    assert name == "groupbot" and "can't answer right now" in text


def test_two_asks_from_one_person_at_once_are_rejected(store, monkeypatch):
    class Slow(FakeDiscord):
        async def _rest(self, request):
            if request.method == "POST" and request.match_info["path"].startswith("interactions/"):
                await asyncio.sleep(0.1)
            return await super()._rest(request)

    async def go():
        async with Slow() as server, running(server, monkeypatch, store, Script(" yes", "", "", "")) as bot:
            await server.slash(LEO, "ask", message="first", friend="Liza")
            await server.slash(LEO, "ask", message="second", friend="Liza")
            await server.wait_for(lambda: len(server.interaction_replies) == 2)
            await server.wait_for(lambda: not bot.waiting)
            return [r["data"]["content"] for r in server.interaction_replies], said(server)

    replies, answers = scenario(go())
    assert set(replies) == {"> first", "One at a time, please. I am still answering."}
    assert answers == [("Liza (bot)", "yes")]
