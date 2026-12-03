"""Opt-in Discord client for the local daemon; discord.py is loaded only at startup."""

from __future__ import annotations

import asyncio
import contextlib
import logging
import os
import re
import shutil
import stat
import sys
import time
import tomllib
from dataclasses import dataclass, field
from difflib import SequenceMatcher
from pathlib import Path
from typing import Protocol

from . import config
from .protocol import Client

log = logging.getLogger(__name__)
MAX_ATTACHMENT = 25 * 1024 * 1024
HELP = (
    "/pic [0-3] description · /regen · /roleplay start name · /roleplay end · "
    "/dnd minutes|off · /mood · /help"
)


@dataclass(frozen=True)
class DiscordConfig:
    token: str = field(repr=False)
    user_id: int
    guild_id: int | None = None
    channel_id: int | None = None
    private_photos_in_channel: bool = False


def load_config(path: Path | None = None) -> DiscordConfig:
    path = path if path is not None else config.CONFIG_DIR / "discord.toml"
    try:
        with path.open("rb") as stream:
            if stat.S_IMODE(os.fstat(stream.fileno()).st_mode) & 0o077:
                raise ValueError("discord.toml must be private: chmod 600 " + str(path))
            data = tomllib.load(stream)
    except FileNotFoundError:
        raise ValueError(f"Missing Discord config: {path}; see docs/discord-setup.md") from None
    except tomllib.TOMLDecodeError:
        # TOML errors can contain the line holding the secret.
        raise ValueError("Invalid discord.toml syntax") from None
    token = os.environ.get("SHIORI_DISCORD_TOKEN", data.get("token", ""))
    if not isinstance(token, str) or not token.strip():
        raise ValueError("Discord token missing: set token in discord.toml or SHIORI_DISCORD_TOKEN")
    for key in ("user_id", "guild_id", "channel_id"):
        value = data.get(key)
        if (key == "user_id" or value is not None) and (type(value) is not int or value <= 0):
            raise ValueError(f"discord.toml requires a positive integer {key}")
    private = data.get("private_photos_in_channel", False)
    if type(private) is not bool:
        raise ValueError("private_photos_in_channel must be true or false")
    return DiscordConfig(
        token.strip(), data["user_id"], data.get("guild_id"), data.get("channel_id"), private
    )


@dataclass(frozen=True)
class Incoming:
    id: int
    author_id: int
    channel_id: int
    guild_id: int | None
    is_dm: bool
    content: str
    attachments: tuple = ()  # objects with size, filename, async save(path)


@dataclass(frozen=True)
class Upload:
    path: Path
    filename: str


class DiscordIO(Protocol):
    # None always means the configured user's DM, never an arbitrary user.
    async def send(self, target: int | None, text: str, files: list[Upload]) -> None: ...
    async def typing(self, target: int | None, on: bool) -> None: ...
    async def is_nsfw(self, target: int) -> bool: ...


def split_message(text: str, limit: int = 2000) -> list[str]:
    """Preserve all text, preferring paragraphs, then sentences, then whitespace."""
    chunks = []
    while len(text) > limit:
        end = text.rfind("\n\n", 0, limit + 1)
        if end > 0:
            end += 2 if end + 2 <= limit else 0
        else:
            boundaries = list(re.finditer(r"[.!?]\s+|\s+", text[:limit]))
            sentences = [m.end() for m in boundaries if m[0][0] in ".!?"]
            end = sentences[-1] if sentences else boundaries[-1].end() if boundaries else limit
        chunks.append(text[:end])
        text = text[end:]
    if text:
        chunks.append(text)
    return chunks


def clean_cache(root: Path) -> None:
    root.mkdir(mode=0o700, parents=True, exist_ok=True)
    root.chmod(0o700)
    cutoff = time.time() - 7 * 86400
    for child in root.iterdir():
        if child.is_dir() and not child.is_symlink():
            if child.lstat().st_mtime < cutoff:
                shutil.rmtree(child)
                continue
            for cached in child.iterdir():
                if not cached.is_dir() and cached.lstat().st_mtime < cutoff:
                    cached.unlink()
        elif child.lstat().st_mtime < cutoff:
            child.unlink()


class Bridge:
    def __init__(
        self,
        cfg: DiscordConfig,
        discord: DiscordIO,
        daemon,
        *,
        cache: Path | None = None,
        clock=time.monotonic,
    ):
        self.cfg, self.discord, self.daemon = cfg, discord, daemon
        self.cache = cache if cache is not None else Path.home() / ".cache/shiori/discord"
        self.clock = clock
        self.last_target: int | None = None
        self.last_written: float | None = None
        self.identity: dict = {}
        self.state: dict = {}
        self._typing: asyncio.Task | None = None
        self._incoming_lock = asyncio.Lock()

    def target(self, proactive=False) -> int | None:
        if proactive or self.last_written is None or self.clock() - self.last_written >= 1800:
            return None
        return self.last_target

    async def say(self, target, text, files=None):
        chunks = split_message(text)
        if not chunks and files:
            chunks = [""]
        for index, chunk in enumerate(chunks):
            await self.discord.send(target, chunk, files if index == 0 and files else [])

    async def incoming(self, msg: Incoming):
        if msg.author_id != self.cfg.user_id:
            return
        if not msg.is_dm and not (
            self.cfg.guild_id is not None
            and self.cfg.channel_id is not None
            and msg.guild_id == self.cfg.guild_id
            and msg.channel_id == self.cfg.channel_id
        ):
            return
        async with self._incoming_lock:
            self.last_target = None if msg.is_dm else msg.channel_id
            self.last_written = self.clock()
            try:
                if msg.content.startswith("/"):
                    await self.command(msg.content)
                    return
                if len(msg.attachments) > 20 or any(a.size > MAX_ATTACHMENT for a in msg.attachments):
                    await self.say(self.last_target, "Please send at most 20 files, each at most 25 MB.")
                    return
                attachments = []
                if msg.attachments:
                    clean_cache(self.cache)
                    directory = self.cache / str(int(msg.id))
                    directory.mkdir(mode=0o700, exist_ok=True)
                    directory.chmod(0o700)
                    attachments_done = False
                    for i, attachment in enumerate(msg.attachments):
                        # Never trust a remote filename as a path; retain only its extension.
                        suffix = Path(attachment.filename).suffix
                        suffix = suffix if re.fullmatch(r"\.[a-zA-Z0-9]{1,12}", suffix) else ".bin"
                        path = directory / f"{i}{suffix}"
                        try:
                            await attachment.save(path)
                            path.chmod(0o600)
                            if path.stat().st_size > MAX_ATTACHMENT:
                                raise ValueError("oversized attachment")
                        except Exception:
                            path.unlink(missing_ok=True)
                            raise
                        attachments.append({"path": str(path), "source": "paste"})
                    attachments_done = True
                if msg.content or attachments:
                    await self.daemon.send(
                        "send", text=msg.content, **({"attachments": attachments} if attachments else {})
                    )
            except Exception:
                if msg.attachments and not locals().get("attachments_done"):
                    shutil.rmtree(self.cache / str(int(msg.id)), ignore_errors=True)
                log.warning("Discord input could not be delivered")
                await self.say(self.last_target, "Could not deliver that to Shiori. Please try again.")

    async def request(self, op, **fields):
        reply = await self.daemon.request(op, **fields)
        if reply.get("ev") == "error":
            # Daemon errors may contain local paths. Keep the Discord response generic.
            await self.say(self.last_target, "Shiori could not complete that command.")
        return reply

    async def command(self, text):
        command, _, args = text[1:].partition(" ")
        args = args.strip()
        if command == "pic":
            first, _, rest = args.partition(" ")
            numbered = first in {"0", "1", "2", "3"}
            if not (rest if numbered else args).strip():
                await self.say(self.last_target, "Usage: /pic [0-3] description")
                return
            await self.daemon.send(
                "pic", spice=int(first) if numbered else 0, description=rest if numbered else args
            )
        elif command == "regen" and not args:
            await self.daemon.send("regen")
        elif command == "dnd":
            try:
                minutes = 0 if args == "off" else int(args)
                if minutes < 0:
                    raise ValueError
            except ValueError:
                await self.say(self.last_target, "Usage: /dnd minutes|off")
                return
            await self.daemon.send("dnd", minutes=minutes)
        elif command == "mood" and not args:
            reply = await self.request("state")
            await self.say(self.last_target, str(reply.get("mood", {}).get("label", "Waiting for her mood…")))
        elif command == "roleplay":
            action, _, name = args.partition(" ")
            if action == "end" and not name:
                await self.request("rp_end")
            elif action == "start" and name.strip():
                reply = await self.request("rp_list")
                query = name.strip().casefold()

                def score(row):
                    values = [str(row.get(k, "")).casefold() for k in ("title", "character", "slug")]
                    return max(
                        1 if query == v else 0.9 if query in v else SequenceMatcher(None, query, v).ratio()
                        for v in values
                    )

                rows = sorted(reply.get("roleplays", []), key=score, reverse=True)
                if not rows or score(rows[0]) < 0.45:
                    await self.say(
                        self.last_target, "No matching persona. Use its title, character name, or slug."
                    )
                elif len(rows) > 1 and score(rows[0]) == score(rows[1]):
                    await self.say(
                        self.last_target, "More than one persona matches. Use its full title or slug."
                    )
                else:
                    await self.request("rp_start", id=rows[0]["id"])
            else:
                await self.say(self.last_target, "Usage: /roleplay start name | /roleplay end")
        else:
            await self.say(self.last_target, HELP if command == "help" else "Unknown command. " + HELP)

    async def stop_typing(self):
        if self._typing:
            self._typing.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await self._typing
            self._typing = None

    async def typing_loop(self):
        target = self.target()
        try:
            while True:
                await self.discord.typing(target, True)
                await asyncio.sleep(8)
        except Exception:
            log.warning("Discord typing indicator unavailable")
        finally:
            with contextlib.suppress(Exception):
                await self.discord.typing(target, False)

    async def event(self, event):
        kind = event.get("ev")
        if kind in {"welcome", "state"}:
            self.state = event.get("state", event)
            self.identity = event.get("identity") or self.state.get("identity") or self.identity
            if kind == "welcome":
                await self.stop_typing()
            return  # Never replay welcome history to Discord on reconnect.
        if kind == "typing":
            if event.get("on"):
                if self._typing is None or self._typing.done():
                    self._typing = asyncio.create_task(self.typing_loop())
            else:
                await self.stop_typing()
            return
        if kind == "chat_wiped":
            await self.say(self.target(), "Chat wiped.")
            return
        if kind == "error":
            # Errors from the TUI's own actions are not his Discord business.
            if self.last_written is not None and self.clock() - self.last_written < 60:
                await self.say(self.target(), "Shiori could not complete that request.")
            return
        if kind != "message":
            return
        msg = event.get("msg", {})
        target = self.target(msg.get("kind") == "auto")
        if msg.get("kind") in {"rp_start", "rp_end"}:
            meta = msg.get("meta") or {}
            starting = msg["kind"] == "rp_start"
            self.identity = (
                {"mode": "roleplay", "name": meta.get("character", ""), "title": meta.get("title", "")}
                if starting
                else {"mode": "shiori"}
            )
            title = meta.get("title", "Role-play")
            detail = meta.get("user_pov" if starting else "summary", "")

            def plain(value):
                return " ".join(str(value).replace("*", "").split())

            await self.say(
                target, f"*{plain(title)}*\n*{plain(detail)}*" if plain(detail) else f"*{plain(title)}*"
            )
            return
        if msg.get("role") != "her":
            return
        text = msg.get("text", "")
        if self.identity.get("mode") == "roleplay":
            text = f"**{self.identity.get('name') or 'Character'}:** " + text
        image = msg.get("image")
        if image:
            spice = image.get("spice", 0)
            if (
                target is not None
                and spice >= 1
                and not (self.cfg.private_photos_in_channel and await self.discord.is_nsfw(target))
            ):
                await self.say(target, "sent you a photo in DMs")
                target = None
            path = Path(image["path"])
            # Generic upload names never reveal daemon filesystem paths or private basenames.
            suffix = path.suffix if re.fullmatch(r"\.[a-zA-Z0-9]{1,12}", path.suffix) else ".png"
            filename = ("SPOILER_" if spice >= 2 else "") + "photo" + suffix
            await self.say(target, text, [Upload(path, filename)])
        else:
            await self.say(target, text)

    async def run(self):
        clean_cache(self.cache)
        delay = 0.25
        try:
            while True:
                try:
                    await self.daemon.connect()
                    await self.daemon.send("hello", client="discord")
                    break
                except (OSError, ConnectionError):
                    log.warning("Waiting for local Shiori daemon")
                    await asyncio.sleep(delay)
                    delay = min(delay * 2, 10)
            async for event in self.daemon.events():
                try:
                    await self.event(event)
                except Exception:
                    # Neither Discord nor daemon exception strings belong in logs (secrets/paths).
                    log.warning("Discord event delivery failed; continuing")
        finally:
            await self.stop_typing()
            await self.daemon.close()


def make_discord_client(cfg: DiscordConfig):
    try:
        import discord
    except ImportError:
        raise RuntimeError("Discord support is missing: pip install 'shiori[discord]'") from None

    class Adapter:
        def __init__(self, client):
            self.client = client

        async def channel(self, target):
            if target is None:
                user = self.client.get_user(cfg.user_id) or await self.client.fetch_user(cfg.user_id)
                return user.dm_channel or await user.create_dm()
            if cfg.channel_id is None or cfg.guild_id is None or target != cfg.channel_id:
                raise ValueError("Channel is not allowed")
            channel = self.client.get_channel(target) or await self.client.fetch_channel(target)
            if getattr(getattr(channel, "guild", None), "id", None) != cfg.guild_id:
                raise ValueError("Guild is not allowed")
            return channel

        async def send(self, target, text, files):
            channel = await self.channel(target)
            uploads = []
            try:
                uploads.extend(discord.File(upload.path, filename=upload.filename) for upload in files)
                await channel.send(
                    content=text or None, files=uploads, allowed_mentions=discord.AllowedMentions.none()
                )
            finally:
                for upload in uploads:
                    upload.close()

        async def typing(self, target, on):
            if on:
                await (await self.channel(target)).typing()

        async def is_nsfw(self, target):
            channel = await self.channel(target)
            return bool(getattr(channel, "is_nsfw", lambda: False)())

    intents = discord.Intents.none()
    intents.guilds = intents.guild_messages = intents.dm_messages = intents.message_content = True

    class DiscordClient(discord.Client):
        async def setup_hook(self):
            self.bridge = Bridge(cfg, Adapter(self), Client())
            self.bridge_task = asyncio.create_task(self.run_bridge())

        async def run_bridge(self):
            await self.wait_until_ready()
            await self.bridge.run()

        async def on_message(self, message):
            await self.bridge.incoming(
                Incoming(
                    message.id,
                    message.author.id,
                    message.channel.id,
                    message.guild.id if message.guild else None,
                    isinstance(message.channel, discord.DMChannel),
                    message.content,
                    tuple(message.attachments),
                )
            )

        async def on_error(self, event_method, *args, **kwargs):
            log.warning("Discord callback failed")

        async def close(self):
            task = getattr(self, "bridge_task", None)
            if task:
                task.cancel()
                with contextlib.suppress(asyncio.CancelledError):
                    await task
            await super().close()

    return DiscordClient(intents=intents)


def main():
    try:
        cfg = load_config()
        client = make_discord_client(cfg)
    except (ValueError, OSError, RuntimeError) as exc:
        print(f"shiori-discord: {exc}", file=sys.stderr)
        raise SystemExit(2) from None
    try:
        # Disable library logging setup; never print exception strings containing credentials.
        client.run(cfg.token, log_handler=None)
    except KeyboardInterrupt:
        pass
    except Exception:
        print(
            "shiori-discord: Discord connection failed; check token, intents, and network.", file=sys.stderr
        )
        raise SystemExit(2) from None


if __name__ == "__main__":
    main()
