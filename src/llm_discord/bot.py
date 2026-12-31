"""The Discord side: answer in the voice of the group, and log the people who agreed to it."""

import asyncio
import contextlib
import logging

import aiohttp
import discord
from discord import app_commands

from . import UserError
from .group import Group
from .store import Message, Store
from .transcript import SESSION_GAP, Turn, clean, display_name

log = logging.getLogger("llm_discord")

HISTORY = 30  # messages of context read from the channel for each reply
QUEUE = 5  # requests that may wait for the model at once, one per person
MAX_LENGTH = 1900  # Discord allows 2000, and a reply may carry a name
SUFFIX = " (bot)"  # after a friend's name, so nobody mistakes the bot for the friend
WEBHOOK = "llm group chat"
NETWORK_TIMEOUT = 10  # seconds a Discord request may take before we give up on it


class Bot(discord.Client):
    def __init__(self, store: Store, group: Group | None, names: dict[str, str], logging_enabled: bool):
        intents = discord.Intents(guilds=True, guild_messages=True, message_content=True)
        # A model can write "@everyone". It must never ping anybody.
        super().__init__(intents=intents, allowed_mentions=discord.AllowedMentions.none())
        self.store = store
        self.group = group
        self.names = names
        self.logging_enabled = logging_enabled
        self.webhooks: dict[int, discord.Webhook] = {}
        self.waiting: set[int] = set()  # users whose request is queued or being answered
        self.model = asyncio.Lock()  # one GPU, one conversation at a time
        self.tree = app_commands.CommandTree(self)
        self.tree.error(self._command_failed)
        self._add_commands()

    async def setup_hook(self) -> None:
        await self.tree.sync()

    async def on_ready(self) -> None:
        jobs = [f"speaking as {', '.join(self.people())}"] if self.group else []
        jobs += ["logging people who opt in"] if self.logging_enabled else []
        log.info("Connected as %s in %d servers, %s", self.user, len(self.guilds), " and ".join(jobs))

    # Who the bot may speak as

    def voices_of(self, user_id: str) -> set[str]:
        """The voices that belong to an account: by the ids in the training data, or by `names`."""
        if not self.group:
            return set()
        found = {name for name, ids in self.group.author_ids.items() if user_id in ids}
        return (found | {self.names.get(user_id)}) & set(self.group.people)

    def people(self) -> list[str]:
        """Everybody in the model except those who refused."""
        silenced: set[str | None] = set()
        for author_id, voice in self.store.refusals().items():
            silenced |= {voice} | self.voices_of(author_id)
        return [name for name in self.group.people if name not in silenced]

    def name_of(self, user: discord.abc.User) -> str:
        return display_name(str(user.id), user.display_name, self.names)

    # Logging

    async def on_message(self, message: discord.Message) -> None:
        if message.author.bot or message.webhook_id or not message.guild:
            return
        author_id = str(message.author.id)
        if self.logging_enabled and message.content and self.store.opted_in(author_id, str(message.guild.id)):
            reference = message.reference
            self.store.add(
                [
                    Message(
                        id=str(message.id),
                        channel_id=str(message.channel.id),
                        channel=message.channel.name,
                        author_id=author_id,
                        author=message.author.display_name,
                        content=message.content,
                        sent_at=message.created_at.timestamp(),
                        reply_to=str(reference.message_id) if reference and reference.message_id else None,
                        source="discord",
                    )
                ]
            )
        if self.group:
            await self._maybe_answer(message)

    async def on_raw_message_edit(self, event: discord.RawMessageUpdateEvent) -> None:
        content = event.data.get("content")
        if content:
            self.store.edit(str(event.message_id), content)
        elif content == "":
            self.store.delete([str(event.message_id)])

    async def on_raw_message_delete(self, event: discord.RawMessageDeleteEvent) -> None:
        self.store.delete([str(event.message_id)])

    async def on_raw_bulk_message_delete(self, event: discord.RawBulkMessageDeleteEvent) -> None:
        self.store.delete(map(str, event.message_ids))

    # Answering

    async def _maybe_answer(self, message: discord.Message) -> None:
        """Answer when mentioned, or when somebody replies to one of the voices."""
        replied = message.reference.resolved if message.reference else None
        speaker = self.voice_of(replied) if isinstance(replied, discord.Message) else None
        if speaker is None and self.user not in message.mentions:
            return
        if self._busy(message.author):
            with contextlib.suppress(discord.HTTPException, aiohttp.ClientError, TimeoutError, OSError):
                await message.add_reaction("⏳")
            return
        await self._answer(message.channel, message.author, message.id, self._turn(message), speaker)

    def _busy(self, user: discord.abc.User) -> bool:
        return user.id in self.waiting or len(self.waiting) >= QUEUE

    async def _answer(
        self,
        channel: discord.abc.Messageable,
        user: discord.abc.User,
        question_id: int,
        question: Turn | None,
        speaker: str | None,
    ) -> None:
        self.waiting.add(user.id)
        try:
            async with self.model:
                people = self.people()
                if speaker not in people:
                    speaker = None
                if not people:
                    await channel.send("Everybody I could speak as has opted out.")
                    return
                async with channel.typing():
                    async with asyncio.timeout(NETWORK_TIMEOUT):
                        history = await self._history(channel, question_id)
                    history += [question] if question else []
                    replies = self.group.reply(history, channel.name, speaker=speaker, people=people)
                    while turn := await asyncio.to_thread(next, replies, None):
                        async with asyncio.timeout(NETWORK_TIMEOUT):
                            await self._send_as(channel, turn)
        except (UserError, discord.HTTPException, aiohttp.ClientError, TimeoutError, OSError) as error:
            log.error("Could not answer in #%s: %s", channel.name, error)
            with contextlib.suppress(discord.HTTPException, aiohttp.ClientError, TimeoutError, OSError):
                await channel.send(
                    "I can't answer right now. Whoever runs me will find the reason in my log."
                )
        finally:
            self.waiting.discard(user.id)

    def voice_of(self, message: discord.Message) -> str | None:
        """The friend a message of ours was written as."""
        name = None
        if message.webhook_id and message.author.name.endswith(SUFFIX):
            name = message.author.name.removesuffix(SUFFIX)
        elif message.author == self.user and message.content.startswith("**"):
            name = message.content[2:].partition(f"{SUFFIX}:** ")[0]
        return name if self.group and name in self.group.people else None

    def _turn(self, message: discord.Message) -> Turn | None:
        """A Discord message as a line of the transcript. None for other bots and empty messages."""
        text = message.content
        if voice := self.voice_of(message):
            name = voice
            if not message.webhook_id:
                text = text.partition(":** ")[2]
        elif message.author == self.user and message.interaction_metadata:  # the question of an /ask
            name = self.name_of(message.interaction_metadata.user)
            text = "\n".join(line.removeprefix("> ") for line in text.splitlines())
        elif message.author.bot:
            return None
        else:
            name = self.name_of(message.author)
        mentioned = {str(u.id): self.name_of(u) for u in message.mentions}
        text = clean(text.replace(self.user.mention, ""), mentioned)
        return Turn(name, text) if text else None

    async def _history(self, channel: discord.abc.Messageable, question_id: int) -> list[Turn]:
        """The current conversation without the question itself, read from Discord and not stored.

        It is read when the model is free, so it includes answers given while this question waited.
        """
        turns: list[Turn] = []
        refused = self.store.refusals()
        newer = discord.utils.snowflake_time(question_id)
        async for m in channel.history(limit=HISTORY):
            if (newer - m.created_at).total_seconds() > SESSION_GAP:
                break
            asked_with = m.interaction_metadata.id if m.interaction_metadata else None
            if str(m.author.id) in refused:
                newer = m.created_at
                continue
            if question_id not in (m.id, asked_with) and (turn := self._turn(m)):
                turns.append(turn)
            newer = m.created_at
        return turns[::-1]

    async def _send_as(self, channel: discord.abc.Messageable, turn: Turn) -> None:
        """Post under the friend's name through a webhook, or under our own when that is impossible."""
        text = turn.text[:MAX_LENGTH]
        parent = channel.parent if isinstance(channel, discord.Thread) else channel
        thread = channel if isinstance(channel, discord.Thread) else discord.utils.MISSING
        try:
            for fresh in (False, True):
                webhook = await self._webhook(parent, fresh)
                try:
                    await webhook.send(text, username=turn.name + SUFFIX, thread=thread, wait=True)
                    return
                except discord.NotFound:  # somebody deleted it: make another
                    continue
        except (discord.HTTPException, aiohttp.ClientError) as error:
            # No Manage Webhooks permission, 15 webhooks already, or a name Discord does not allow.
            log.warning("No webhook post in #%s, using my own name: %s", channel.name, error)
        await channel.send(f"**{turn.name}{SUFFIX}:** {text}")

    async def _webhook(self, channel: discord.TextChannel, fresh: bool) -> discord.Webhook:
        if fresh or channel.id not in self.webhooks:
            ours = [w for w in await channel.webhooks() if w.user == self.user and w.token]
            self.webhooks[channel.id] = ours[0] if ours else await channel.create_webhook(name=WEBHOOK)
        return self.webhooks[channel.id]

    # Slash commands

    async def _command_failed(
        self, interaction: discord.Interaction, error: app_commands.AppCommandError
    ) -> None:
        log.error("A command failed", exc_info=error)
        if not interaction.response.is_done():
            await interaction.response.send_message("That did not work, sorry.", ephemeral=True)

    def _add_commands(self) -> None:
        @self.tree.command(description="Delete your saved messages, and never speak as you")
        @app_commands.guild_only()
        async def optout(interaction: discord.Interaction) -> None:
            user = interaction.user
            deleted = self.store.refuse(str(user.id), username=user.name)
            text = (
                f"Deleted {deleted:,} of your saved messages. I will not log you, or read you as context. "
                "A model that was already trained on them keeps what it learned until it is retrained."
            )
            if voices := self.voices_of(str(user.id)):
                text += f" I no longer speak as {' or '.join(sorted(voices))}."
            elif self.group:
                # Never guess from a nickname: anybody could take one and silence somebody else.
                text += (
                    f" None of my voices ({', '.join(self.people())}) is linked to your account. If "
                    "one of them is you, ask whoever runs me to run `llm-discord forget NAME`."
                )
            await interaction.response.send_message(text[:MAX_LENGTH], ephemeral=True)

        if self.logging_enabled:

            @self.tree.command(
                description="Let this bot save the messages you write on this server from now on"
            )
            @app_commands.guild_only()
            async def optin(interaction: discord.Interaction) -> None:
                self.store.opt_in(str(interaction.user.id), str(interaction.guild_id))
                await interaction.response.send_message(
                    "I now save what you write on this server, in the channels I can see, so that a language "
                    "model can learn how this group talks. `/optout` stops that and deletes what I saved. "
                    "A model trained in the meantime keeps what it learned.",
                    ephemeral=True,
                )

        if not self.group:
            return

        @self.tree.command(description="Ask one friend, or leave the name out and see who answers")
        @app_commands.guild_only()
        @app_commands.describe(message="What you want to say", friend="Who should answer")
        async def ask(
            interaction: discord.Interaction,
            message: app_commands.Range[str, 1, 1500],
            friend: str | None = None,
        ) -> None:
            people = self.people()
            problem = None
            if friend and friend not in people:
                problem = f"I can speak as {', '.join(people)}."
            elif self._busy(interaction.user):
                problem = "One at a time, please. I am still answering."
            if problem:
                await interaction.response.send_message(problem[:MAX_LENGTH], ephemeral=True)
                return
            # Hold the slot before the first await, so a second /ask cannot pass the check too.
            self.waiting.add(interaction.user.id)
            quoted = "\n".join(f"> {line}" for line in message.splitlines())
            try:
                await interaction.response.send_message(quoted[:MAX_LENGTH])
            except BaseException:
                self.waiting.discard(interaction.user.id)
                raise
            question = Turn(self.name_of(interaction.user), clean(message) or message)
            await self._answer(interaction.channel, interaction.user, interaction.id, question, friend)

        @ask.autocomplete("friend")
        async def friends(_: discord.Interaction, typed: str) -> list[app_commands.Choice[str]]:
            matching = [n for n in self.people() if typed.casefold() in n.casefold()]
            return [app_commands.Choice(name=n[:100], value=n) for n in matching[:25] if len(n) <= 100]


def run(token: str, store: Store, group: Group | None, names: dict[str, str], logging_enabled: bool) -> None:
    try:
        Bot(store, group, names, logging_enabled).run(token, root_logger=True)
    except discord.LoginFailure as error:
        raise UserError("Discord rejected the bot token.") from error
    except discord.PrivilegedIntentsRequired as error:
        raise UserError(
            "Turn on the Message Content intent under Bot at https://discord.com/developers/applications"
        ) from error
