"""The Discord side: log the people who agreed, and answer in the voice of the group."""

import asyncio
import logging

import discord
from discord import app_commands

from . import UserError
from .group import Group
from .store import Message, Store
from .transcript import SESSION_GAP, Turn, clean, clean_name

log = logging.getLogger("llm_discord")

HISTORY = 30  # messages of context read from the channel for each reply
SUFFIX = " (bot)"  # after a friend's name, so nobody mistakes the bot for the friend
WEBHOOK = "llm group chat"


class Bot(discord.Client):
    def __init__(self, store: Store, group: Group | None, names: dict[str, str]):
        intents = discord.Intents(guilds=True, guild_messages=True, message_content=True)
        # A model can write "@everyone". It must never ping anybody.
        super().__init__(intents=intents, allowed_mentions=discord.AllowedMentions.none())
        self.store = store
        self.group = group
        self.names = {str(key).casefold(): value for key, value in names.items()}
        self.webhooks: dict[int, discord.Webhook | None] = {}
        self.writing = asyncio.Lock()  # one GPU, one reply at a time
        self.tree = app_commands.CommandTree(self)
        self._add_commands()

    async def setup_hook(self) -> None:
        await self.tree.sync()

    async def on_ready(self) -> None:
        people = f", speaking as {', '.join(self.people())}" if self.group else ", logging only"
        log.info("Connected as %s in %d servers%s", self.user, len(self.guilds), people)

    def people(self) -> list[str]:
        """Who the bot may speak as: everybody in the model except those who opted out."""
        refused = {self.friendly_name("", name).casefold() for name in self.store.refusals()}
        return [n for n in self.group.people if n.casefold() not in refused] if self.group else []

    def friendly_name(self, user_id: str, name: str) -> str:
        return clean_name(self.names.get(user_id) or self.names.get(name.casefold()) or name)

    # Logging

    async def on_message(self, message: discord.Message) -> None:
        if message.author.bot or message.webhook_id or not message.guild:
            return
        if message.content and self.store.opted_in(str(message.author.id)):
            reference = message.reference
            self.store.add(
                [
                    Message(
                        id=str(message.id),
                        channel=message.channel.name,
                        author_id=str(message.author.id),
                        author=message.author.display_name,
                        content=message.content,
                        sent_at=message.created_at.timestamp(),
                        reply_to=str(reference.message_id) if reference and reference.message_id else None,
                        source="bot",
                    )
                ]
            )
        if self.group:
            await self._maybe_reply(message)

    async def on_raw_message_edit(self, event: discord.RawMessageUpdateEvent) -> None:
        if content := event.data.get("content"):
            self.store.edit(str(event.message_id), content)

    async def on_raw_message_delete(self, event: discord.RawMessageDeleteEvent) -> None:
        self.store.delete([str(event.message_id)])

    async def on_raw_bulk_message_delete(self, event: discord.RawBulkMessageDeleteEvent) -> None:
        self.store.delete(map(str, event.message_ids))

    # Replying

    async def _maybe_reply(self, message: discord.Message) -> None:
        """Answer when mentioned, or when somebody replies to one of the voices."""
        replied = message.reference.resolved if message.reference else None
        speaker = self.voice_of(replied) if isinstance(replied, discord.Message) else None
        if speaker is None and self.user not in message.mentions:
            return
        async with message.channel.typing():
            history = await self._history(message.channel, before=message)
            if turn := self._turn(message):
                history.append(turn)
            await self._speak(message.channel, history, speaker)

    def voice_of(self, message: discord.Message) -> str | None:
        """The friend a message of ours was written as."""
        name = None
        if message.webhook_id and message.author.name.endswith(SUFFIX):
            name = message.author.name.removesuffix(SUFFIX)
        elif message.author == self.user and message.content.startswith("**"):
            name = message.content[2:].partition(f"{SUFFIX}:** ")[0]
        return name if self.group and name in self.group.people else None

    def _turn(self, message: discord.Message) -> Turn | None:
        text, voice = message.content, self.voice_of(message)
        if voice and not message.webhook_id:
            text = text.partition(":** ")[2]
        elif not voice and message.author.bot:
            return None
        text = clean(
            text.replace(self.user.mention, ""), {str(u.id): u.display_name for u in message.mentions}
        )
        name = voice or self.friendly_name(str(message.author.id), message.author.display_name)
        return Turn(name, text) if text else None

    async def _history(self, channel: discord.abc.Messageable, before: discord.abc.Snowflake) -> list[Turn]:
        """The current conversation, read from Discord and not stored."""
        turns: list[Turn] = []
        newer = discord.utils.snowflake_time(before.id)
        async for m in channel.history(limit=HISTORY, before=before):
            if (newer - m.created_at).total_seconds() > SESSION_GAP:
                break
            if turn := self._turn(m):
                turns.append(turn)
            newer = m.created_at
        return turns[::-1]

    async def _speak(
        self, channel: discord.abc.Messageable, history: list[Turn], speaker: str | None = None
    ) -> None:
        async with self.writing:
            replies = self.group.reply(history, channel.name, speaker=speaker, people=self.people())
            try:
                while turn := await asyncio.to_thread(next, replies, None):
                    await self._send_as(channel, turn)
            except UserError as error:  # the inference server is down
                log.error("%s", error)

    async def _send_as(self, channel: discord.abc.Messageable, turn: Turn) -> None:
        text = turn.text[:1900]
        webhook = await self._webhook(channel)
        if webhook is None:
            await channel.send(f"**{turn.name}{SUFFIX}:** {text}")
            return
        thread = channel if isinstance(channel, discord.Thread) else discord.utils.MISSING
        await webhook.send(text, username=turn.name + SUFFIX, thread=thread, wait=True)

    async def _webhook(self, channel: discord.abc.Messageable) -> discord.Webhook | None:
        """Webhooks can post under a friend's name. Without the permission, None."""
        parent = channel.parent if isinstance(channel, discord.Thread) else channel
        if parent.id not in self.webhooks:
            try:
                ours = [w for w in await parent.webhooks() if w.user == self.user and w.token]
                self.webhooks[parent.id] = ours[0] if ours else await parent.create_webhook(name=WEBHOOK)
            except discord.Forbidden:
                log.warning("No Manage Webhooks permission in #%s, posting under my own name", parent.name)
                self.webhooks[parent.id] = None
        return self.webhooks[parent.id]

    # Slash commands

    def _add_commands(self) -> None:
        @self.tree.command(description="Let this bot save the messages you write from now on")
        @app_commands.guild_only()
        async def optin(interaction: discord.Interaction) -> None:
            self.store.opt_in(str(interaction.user.id), interaction.user.display_name)
            await interaction.response.send_message(
                "Saved. I now log what you write here, to train a model that talks like this group. "
                "`/optout` stops that and deletes everything.",
                ephemeral=True,
            )

        @self.tree.command(description="Delete your saved messages and never speak as you")
        @app_commands.guild_only()
        async def optout(interaction: discord.Interaction) -> None:
            deleted = self.store.opt_out(str(interaction.user.id), interaction.user.display_name)
            await interaction.response.send_message(
                f"Deleted {deleted:,} of your messages. I no longer log you or speak as you.", ephemeral=True
            )

        if not self.group:
            return

        @self.tree.command(description="Ask one friend, or leave the name out and see who answers")
        @app_commands.guild_only()
        @app_commands.describe(message="What you want to say", friend="Who should answer")
        async def ask(interaction: discord.Interaction, message: str, friend: str | None = None) -> None:
            if friend and friend not in self.people():
                await interaction.response.send_message(
                    f"I can speak as {', '.join(self.people())}.", ephemeral=True
                )
                return
            name = self.friendly_name(str(interaction.user.id), interaction.user.display_name)
            await interaction.response.send_message(f"> {message}")
            history = await self._history(interaction.channel, before=interaction)
            await self._speak(interaction.channel, [*history, Turn(name, clean(message))], friend)

        @ask.autocomplete("friend")
        async def friends(_: discord.Interaction, typed: str) -> list[app_commands.Choice[str]]:
            matching = [n for n in self.people() if typed.casefold() in n.casefold()]
            return [app_commands.Choice(name=n, value=n) for n in matching[:25]]


def run(token: str, store: Store, group: Group | None, names: dict[str, str]) -> None:
    try:
        Bot(store, group, names).run(token, root_logger=True)
    except discord.LoginFailure as error:
        raise UserError("Discord rejected the bot token.") from error
    except discord.PrivilegedIntentsRequired as error:
        raise UserError(
            "Turn on the Message Content intent under Bot at https://discord.com/developers/applications"
        ) from error
