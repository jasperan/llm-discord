"""A small stand-in for Discord: the gateway websocket and the REST routes the bot uses.

The real discord.py client connects to it, so tests cover intents, webhooks, slash
commands and history without an account or a network.
"""

import asyncio
import json
import time
from datetime import UTC, datetime

from aiohttp import WSMsgType, web

BOT = {"id": "1", "username": "groupbot", "discriminator": "0", "avatar": None, "bot": True}
APP = "900"
GUILD, CHANNEL, THREAD = "500", "600", "650"
EPOCH_MS = 1420070400000


def reply(data: object, status: int = 200) -> web.Response:
    # discord.py only parses the body when the type is exactly this, without a charset.
    return web.Response(
        body=json.dumps(data).encode(), status=status, headers={"Content-Type": "application/json"}
    )


class FakeDiscord:
    def __init__(self, webhook_error: tuple[int, int] | None = None):
        self.webhook_error = webhook_error  # (HTTP status, Discord code) for every webhook route
        self.reactions: list[str] = []
        self.thread_ids: list[str | None] = []  # of webhook posts
        self.messages: list[dict] = []  # everything in the channel, oldest first
        self.interaction_replies: list[dict] = []
        self.commands: list[dict] = []
        self.identify: dict = {}
        self.webhook: dict | None = None
        self.webhooks_made = 0
        self.clock_ms = int(time.time() * 1000) - 20 * 3600 * 1000  # room to move forward
        self.sequence = 0
        self.socket: web.WebSocketResponse | None = None
        self.ready = asyncio.Event()

    # Lifecycle

    async def __aenter__(self) -> "FakeDiscord":
        app = web.Application()
        app.router.add_get("/gw", self._gateway)
        app.router.add_route("*", "/api/{path:.*}", self._rest)
        self.runner = web.AppRunner(app)
        await self.runner.setup()
        site = web.TCPSite(self.runner, "127.0.0.1", 0)
        await site.start()
        self.port = site._server.sockets[0].getsockname()[1]
        return self

    async def __aexit__(self, *_) -> None:
        await self.runner.cleanup()

    # What a test does

    def next_id(self, seconds: float = 1) -> str:
        self.clock_ms += int(seconds * 1000)
        return str((self.clock_ms - EPOCH_MS) << 22)

    def message(self, author: dict, content: str, seconds: float = 1, **extra) -> dict:
        message_id = self.next_id(seconds)
        return {
            "id": message_id,
            "channel_id": CHANNEL,
            "guild_id": GUILD,
            "author": author,
            "content": content,
            "timestamp": datetime.fromtimestamp(self.clock_ms / 1000, UTC).isoformat(),
            "edited_timestamp": None,
            "tts": False,
            "mention_everyone": False,
            "mentions": [],
            "mention_roles": [],
            "attachments": [],
            "embeds": [],
            "pinned": False,
            "type": 0,
            **extra,
        }

    async def user_says(self, author: dict, content: str, **extra) -> dict:
        message = self.message(author, content, **extra)
        self.messages.append(message)
        await self.dispatch("MESSAGE_CREATE", message)
        return message

    async def slash(self, user: dict, name: str, **options) -> None:
        command = next(c for c in self.commands if c["name"] == name)
        self.interaction_user, self.interaction_id = user, self.next_id()
        await self.dispatch(
            "INTERACTION_CREATE",
            {
                "id": self.interaction_id,
                "application_id": APP,
                "type": 2,
                "token": "interaction-token",
                "version": 1,
                "guild_id": GUILD,
                "channel": self._channel(),
                "channel_id": CHANNEL,
                "member": {
                    "user": user,
                    "roles": [],
                    "joined_at": "2020-01-01T00:00:00+00:00",
                    "permissions": "0",
                    "deaf": False,
                    "mute": False,
                    "flags": 0,
                },
                "locale": "en-US",
                "entitlements": [],
                "authorizing_integration_owners": {},
                "attachment_size_limit": 1,
                "data": {
                    "id": command["id"],
                    "name": name,
                    "type": 1,
                    "options": [{"name": k, "type": 3, "value": v} for k, v in options.items()],
                },
            },
        )

    async def wait_for(self, condition, timeout: float = 5) -> None:
        async with asyncio.timeout(timeout):
            while not condition():
                await asyncio.sleep(0.005)

    async def dispatch(self, event: str, data: dict) -> None:
        self.sequence += 1
        await self.socket.send_json({"op": 0, "t": event, "s": self.sequence, "d": data})

    # Discord's side

    async def _gateway(self, request: web.Request) -> web.WebSocketResponse:
        self.socket = socket = web.WebSocketResponse()
        await socket.prepare(request)
        await socket.send_json({"op": 10, "d": {"heartbeat_interval": 40000}})
        async for frame in socket:
            if frame.type is not WSMsgType.TEXT:
                continue
            payload = json.loads(frame.data)
            if payload["op"] == 1:
                await socket.send_json({"op": 11})
            elif payload["op"] == 2:
                self.identify = payload["d"]
                await self.dispatch(
                    "READY",
                    {
                        "v": 10,
                        "user": BOT,
                        "guilds": [{"id": GUILD, "unavailable": True}],
                        "session_id": "s",
                        "resume_gateway_url": f"ws://127.0.0.1:{self.port}/gw",
                        "application": {"id": APP, "flags": 0},
                    },
                )
                await self.dispatch(
                    "GUILD_CREATE",
                    {
                        "id": GUILD,
                        "name": "friends",
                        "owner_id": "2",
                        "roles": [
                            {
                                "id": GUILD,
                                "name": "@everyone",
                                "permissions": "0",
                                "position": 0,
                                "color": 0,
                                "hoist": False,
                                "managed": False,
                                "mentionable": False,
                            }
                        ],
                        "emojis": [],
                        "features": [],
                        "channels": [self._channel()],
                        "members": [],
                        "threads": [self._thread()],
                        "voice_states": [],
                        "presences": [],
                        "member_count": 2,
                        "large": False,
                        "stickers": [],
                        "verification_level": 0,
                        "default_message_notifications": 0,
                        "explicit_content_filter": 0,
                        "mfa_level": 0,
                        "premium_tier": 0,
                        "nsfw_level": 0,
                        "system_channel_flags": 0,
                        "preferred_locale": "en-US",
                        "afk_timeout": 0,
                        "joined_at": "2020-01-01T00:00:00+00:00",
                    },
                )
                self.ready.set()
        return socket

    @staticmethod
    def _channel() -> dict:
        return {
            "id": CHANNEL,
            "type": 0,
            "name": "general",
            "position": 0,
            "guild_id": GUILD,
            "permission_overwrites": [],
            "nsfw": False,
            "parent_id": None,
            "topic": None,
        }

    @staticmethod
    def _thread() -> dict:
        return {
            "id": THREAD,
            "type": 11,
            "name": "side-talk",
            "guild_id": GUILD,
            "parent_id": CHANNEL,
            "owner_id": "2",
            "message_count": 0,
            "member_count": 1,
            "rate_limit_per_user": 0,
            "thread_metadata": {
                "archived": False,
                "auto_archive_duration": 60,
                "archive_timestamp": "2026-01-01T00:00:00+00:00",
                "locked": False,
            },
        }

    async def _rest(self, request: web.Request) -> web.Response:
        path = request.match_info["path"]
        body = await request.json() if request.can_read_body else {}
        match request.method, path.split("/"):
            case "GET", ["users", "@me"]:
                return reply(BOT)
            case "GET", ["oauth2", "applications", "@me"]:
                return reply(
                    {
                        "id": APP,
                        "name": "groupbot",
                        "description": "",
                        "icon": None,
                        "bot_public": True,
                        "bot_require_code_grant": False,
                        "verify_key": "",
                        "flags": 0,
                        "owner": BOT,
                        "team": None,
                    }
                )
            case "PUT", ["applications", _, "commands"]:
                self.commands = [
                    {
                        **c,
                        "id": str(700 + i),
                        "application_id": APP,
                        "version": "1",
                        "default_member_permissions": None,
                    }
                    for i, c in enumerate(body)
                ]
                return reply(self.commands)
            case "POST", ["channels", _, "typing"]:
                return web.Response(status=204)
            case "GET", ["channels", _, "messages"]:
                before = int(request.query.get("before", 1 << 63))
                older = [m for m in reversed(self.messages) if int(m["id"]) < before]
                return reply(older[: int(request.query.get("limit", 50))])
            case "POST", ["channels", _, "messages"]:
                return await self._post(BOT, body)
            case _, ["channels", _, "webhooks"] if self.webhook_error:
                status, code = self.webhook_error
                return reply({"code": code, "message": "No"}, status=status)
            case "GET", ["channels", _, "webhooks"]:
                return reply([self.webhook] if self.webhook else [])
            case "POST", ["channels", _, "webhooks"]:
                self.webhooks_made += 1
                self.webhook = {
                    "id": self.next_id(),
                    "type": 1,
                    "token": "hook-token",
                    "name": body["name"],
                    "user": BOT,
                    "channel_id": CHANNEL,
                    "guild_id": GUILD,
                    "avatar": None,
                    "application_id": APP,
                }
                return reply(self.webhook)
            case "PUT", ["channels", _, "messages", _, "reactions", emoji, "@me"]:
                self.reactions.append(emoji)
                return web.Response(status=204)
            case "POST", ["webhooks", hook, _] if not self.webhook or hook != self.webhook["id"]:
                return reply({"code": 10015, "message": "Unknown Webhook"}, status=404)
            case "POST", ["webhooks", _, _]:
                self.thread_ids.append(request.query.get("thread_id"))
                author = {
                    "id": str(800 + self.webhooks_made),
                    "username": body["username"],
                    "discriminator": "0000",
                    "avatar": None,
                    "bot": True,
                }
                return await self._post(author, body, webhook_id=self.webhook["id"])
            case "POST", ["interactions", *_]:
                self.interaction_replies.append(body)
                if not body["data"].get("flags"):  # not ephemeral: everybody sees it in the channel
                    metadata = {"id": self.interaction_id, "type": 2, "user": self.interaction_user}
                    metadata["authorizing_integration_owners"] = {}
                    content = body["data"]["content"]
                    self.messages.append(self.message(BOT, content, interaction_metadata=metadata))
                return reply({"interaction": {"id": "1", "type": 2}, "resource": {"type": 4}})
        return reply({"message": f"no fake route for {request.method} {path}"}, status=404)

    async def _post(self, author: dict, body: dict, **extra) -> web.Response:
        message = self.message(author, body["content"], **extra)
        self.messages.append(message | {"_allowed_mentions": body.get("allowed_mentions")})
        await self.dispatch("MESSAGE_CREATE", message)
        return reply(message)
