import asyncio
from contextlib import asynccontextmanager

import discord
import pytest
import yarl
from fake_discord import FakeDiscord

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
async def running(server: FakeDiscord, monkeypatch, store: Store, script: Script | None):
    """The real client, connected to the fake server."""
    monkeypatch.setattr("random.random", lambda: 0.0)  # somebody always chimes in
    monkeypatch.setattr(discord.http.Route, "BASE", f"http://127.0.0.1:{server.port}/api")
    gateway = yarl.URL(f"ws://127.0.0.1:{server.port}/gw")
    monkeypatch.setattr(discord.gateway.DiscordWebSocket, "DEFAULT_GATEWAY", gateway)
    group = Group({"Liza": 90, "Mrs Pearce": 40}, "general", script) if script else None
    bot = Bot(store, group, {})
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
    return [(m["author"]["username"], m["content"]) for m in server.messages if m["author"].get("bot")]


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


def test_optout_deletes_messages_and_silences_the_voice(store, monkeypatch):
    liza = {**ANA, "global_name": "Liza"}

    async def go():
        script = Script(" tea is ready")
        async with FakeDiscord() as server, running(server, monkeypatch, store, script) as bot:
            await server.slash(liza, "optin")
            await server.wait_for(lambda: server.interaction_replies)
            await server.user_says(liza, "hello")
            await server.slash(liza, "optout")
            await server.wait_for(lambda: len(server.interaction_replies) == 2)
            assert store.messages() == []
            assert "Deleted 1" in server.interaction_replies[1]["data"]["content"]
            assert bot.people() == ["Mrs Pearce"]
            await server.user_says(LEO, "<@1> anyone home?", **MENTION)
            await server.wait_for(lambda: said(server))
            return said(server)

    assert scenario(go()) == [("Mrs Pearce (bot)", "tea is ready")]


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
    assert replies == [("Liza (bot)", "I'm a good girl, I am"), ("Liza (bot)", "@everyone sit down")]
    assert allowed == {"parse": []}


def test_reply_to_a_voice_continues_with_that_voice(store, monkeypatch):
    async def go():
        script = Script(" what do you want", "", "", "", " Garn!")
        async with FakeDiscord() as server, running(server, monkeypatch, store, script):
            await server.user_says(LEO, "<@1> liza, hello", **MENTION)
            await server.wait_for(lambda: said(server) and len(script.prompts) == 4)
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


def test_without_webhook_permission_the_name_goes_in_the_text(store, monkeypatch):
    async def go():
        script = Script(" yes", "", "", "", " still here")
        async with FakeDiscord(webhooks_allowed=False) as server, running(server, monkeypatch, store, script):
            await server.user_says(LEO, "<@1> liza?", **MENTION)
            await server.wait_for(lambda: said(server) and len(script.prompts) == 4)
            await server.user_says(LEO, "<@1> and now", **MENTION)
            await server.wait_for(lambda: len(said(server)) == 2)
            return script.prompts[4], said(server)

    prompt, replies = scenario(go())
    assert replies[0] == ("groupbot", "**Liza (bot):** yes")
    assert prompt.endswith("<Leo> liza?\n<Liza> yes\n<Leo> and now\n<Liza>")


def test_ask_command(store, monkeypatch):
    async def go():
        script = Script(" Garn!")
        async with FakeDiscord() as server, running(server, monkeypatch, store, script):
            await server.slash(LEO, "ask", message="tea?", friend="Nobody")
            await server.wait_for(lambda: server.interaction_replies)
            await server.slash(LEO, "ask", message="tea?", friend="Liza")
            await server.wait_for(lambda: said(server))
            return [r["data"]["content"] for r in server.interaction_replies], script.prompts[0], said(server)

    shown, prompt, replies = scenario(go())
    assert shown == ["I can speak as Liza, Mrs Pearce.", "> tea?"]
    assert prompt == "#general\n<Leo> tea?\n<Liza>"
    assert replies == [("Liza (bot)", "Garn!")]


def test_asks_for_no_more_than_the_message_intent(store, monkeypatch):
    async def go():
        async with FakeDiscord() as server, running(server, monkeypatch, store, None):
            return server.identify["intents"], [c["name"] for c in server.commands]

    intents, commands = scenario(go())
    assert intents == (1 << 0) | (1 << 9) | (1 << 15)  # guilds, guild messages, message content
    assert commands == ["optin", "optout"]  # /ask needs a model
