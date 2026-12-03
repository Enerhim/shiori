"""Discord bridge contract tests: no discord.py or live network required."""

import asyncio
import builtins
import logging
import os
import sys
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest

from shiori import cli
from shiori.discord_bridge import (
    Bridge,
    DiscordConfig,
    Incoming,
    clean_cache,
    load_config,
    main,
    make_discord_client,
    split_message,
)


class FakeDiscord:
    def __init__(self):
        self.sent = []
        self.indicators = []
        self.nsfw = False
        self.fail_next = False

    async def send(self, target, text, files):
        if self.fail_next:
            self.fail_next = False
            raise RuntimeError("SECRET_TOKEN /private/file")
        self.sent.append((target, text, files))

    async def typing(self, target, on):
        self.indicators.append((target, on))

    async def is_nsfw(self, target):
        return self.nsfw


class FakeDaemon:
    def __init__(self):
        self.ops = []
        self.closed = False

    async def send(self, op, **kw):
        self.ops.append({"op": op, **kw})

    async def request(self, op, **kw):
        await self.send(op, **kw)
        if op == "rp_list":
            return {
                "ev": "rp_list",
                "roleplays": [{"id": 7, "title": "Rain", "character": "Reina", "slug": "rain"}],
            }
        if op == "state":
            return {"ev": "state", "mood": {"label": "happy"}}
        return {"ev": "ok"}

    async def close(self):
        self.closed = True


@pytest.fixture
def setup(tmp_path):
    now = [100.0]
    io, daemon = FakeDiscord(), FakeDaemon()
    bridge = Bridge(
        DiscordConfig("SECRET_TOKEN", 1, 2, 3), io, daemon, cache=tmp_path / "cache", clock=lambda: now[0]
    )
    return bridge, io, daemon, now


def incoming(**kw):
    return replace(Incoming(1000, 1, 3, 2, False, "hello"), **kw)


def message(**kw):
    return {"ev": "message", "msg": {"role": "her", "text": "hi", **kw}}


@pytest.mark.parametrize(
    "fields,accepted",
    [
        ({"author_id": 9}, False),
        ({"channel_id": 4}, False),
        ({"guild_id": 8}, False),
        ({"is_dm": True, "guild_id": None, "channel_id": 99}, True),
        ({}, True),
        ({"author_id": 9, "is_dm": True}, False),
    ],
)
async def test_allowlist(setup, fields, accepted):
    bridge, io, daemon, _ = setup
    await bridge.incoming(incoming(**fields))
    assert bool(daemon.ops) == accepted
    assert not io.sent
    if accepted:
        assert daemon.ops == [{"op": "send", "text": "hello"}]
    else:
        assert bridge.last_written is None


async def test_dm_only(setup):
    bridge, _, daemon, _ = setup
    bridge.cfg = replace(bridge.cfg, guild_id=None, channel_id=None)
    await bridge.incoming(incoming())
    assert not daemon.ops
    await bridge.incoming(incoming(is_dm=True, guild_id=None))
    assert daemon.ops


@pytest.mark.parametrize(
    "text,op",
    [
        ("/pic 2 x", {"op": "pic", "description": "x", "spice": 2}),
        ("/pic a selfie", {"op": "pic", "description": "a selfie", "spice": 0}),
        ("/regen", {"op": "regen"}),
        ("/roleplay start Reina", {"op": "rp_start", "id": 7}),
        ("/roleplay end", {"op": "rp_end"}),
        ("/dnd 10", {"op": "dnd", "minutes": 10}),
        ("/dnd off", {"op": "dnd", "minutes": 0}),
        ("/mood", {"op": "state"}),
    ],
)
async def test_commands(setup, text, op):
    bridge, _, daemon, _ = setup
    await bridge.incoming(incoming(content=text))
    assert daemon.ops[-1] == op


async def test_help_invalid_and_mood(setup):
    bridge, io, daemon, _ = setup
    for text in ("/help", "/unknown", "/dnd -1", "/roleplay start nobodyxyz"):
        await bridge.incoming(incoming(content=text))
        assert io.sent[-1][1]
    assert not any(op["op"] == "send" for op in daemon.ops)
    await bridge.incoming(incoming(content="/mood"))
    assert io.sent[-1][1] == "happy"


async def test_reply_and_proactive_routing(setup):
    bridge, io, _, now = setup
    await bridge.event(message())
    assert io.sent[-1][0] is None
    await bridge.incoming(incoming())
    await bridge.event(message())
    assert io.sent[-1][0] == 3
    await bridge.event(message(kind="auto"))
    assert io.sent[-1][0] is None
    now[0] += 1800
    await bridge.event(message())
    assert io.sent[-1][0] is None
    await bridge.incoming(incoming(is_dm=True, guild_id=None, channel_id=99))
    await bridge.event(message())
    assert io.sent[-1][0] is None


@pytest.mark.parametrize(
    "spice,flag,nsfw,target,note,spoiler",
    [
        (0, False, False, 3, False, False),
        (2, False, True, None, True, True),
        (1, True, False, None, True, False),
        (2, True, True, 3, False, True),
        (1, True, True, 3, False, False),
        (3, False, False, None, True, True),
    ],
)
async def test_photo_routing(setup, tmp_path, spice, flag, nsfw, target, note, spoiler):
    bridge, io, _, _ = setup
    bridge.cfg = replace(bridge.cfg, private_photos_in_channel=flag)
    io.nsfw = nsfw
    await bridge.incoming(incoming())
    path = tmp_path / "private-name.png"
    path.write_bytes(b"image")
    await bridge.event(message(image={"path": str(path), "spice": spice}))
    assert io.sent[-1][0] == target
    upload = io.sent[-1][2][0]
    assert upload.path == path
    assert upload.filename == ("SPOILER_" if spoiler else "") + "photo.png"
    assert (len(io.sent) == 2) == note
    if note:
        assert io.sent[0][:2] == (3, "sent you a photo in DMs")
    assert "private-name" not in repr([(t, s, [f.filename for f in files]) for t, s, files in io.sent])


async def test_identity_and_transitions(setup):
    bridge, io, _, _ = setup
    await bridge.event(
        {
            "ev": "welcome",
            "identity": {"mode": "roleplay", "name": "Reina"},
            "history": [{"role": "her", "text": "old"}],
        }
    )
    assert not io.sent
    await bridge.event(message())
    assert io.sent[-1][1] == "**Reina:** hi"
    await bridge.event(
        message(role="system", kind="rp_end", meta={"title": "Rain", "summary": "A good evening."})
    )
    assert io.sent[-1][1] == "*Rain*\n*A good evening.*"
    await bridge.event(message())
    assert io.sent[-1][1] == "hi"
    await bridge.event(
        message(
            role="system",
            kind="rp_start",
            meta={"title": "Rain", "character": "Reina", "user_pov": "You are visiting."},
        )
    )
    assert io.sent[-1][1] == "*Rain*\n*You are visiting.*"
    await bridge.event(message())  # opening precedes the daemon's next state event
    assert io.sent[-1][1].startswith("**Reina:**")
    await bridge.event({"ev": "state", "identity": {"mode": "shiori", "name": "Shiori"}})
    await bridge.event(message(role="user"))
    assert io.sent[-1][1].startswith("**Reina:**")  # user's message ignored


@pytest.mark.parametrize("text", ["a" * 7000, ("Hello world. " * 500), ("Paragraph\n\n" * 400), "🙂" * 4001])
def test_splitting(text):
    chunks = split_message(text)
    assert "".join(chunks) == text
    assert all(0 < len(c) <= 2000 for c in chunks)


def test_split_boundaries():
    assert split_message("a" * 1500 + "\n\n" + "b" * 1000)[0].endswith("\n\n")
    assert split_message("a" * 1500 + ". " + "b" * 1000)[0].endswith(". ")


async def test_long_delivery_and_typing(setup):
    bridge, io, _, _ = setup
    await bridge.incoming(incoming())
    await bridge.event(message(text="a" * 4001))
    assert [len(row[1]) for row in io.sent] == [2000, 2000, 1]
    await bridge.event({"ev": "typing", "on": True})
    await asyncio.sleep(0)
    await bridge.event({"ev": "typing", "on": True})
    await bridge.event({"ev": "typing", "on": False})
    assert io.indicators == [(3, True), (3, False)]
    assert bridge._typing is None


class Attachment:
    size = 4
    filename = "../../escape.png"

    async def save(self, path):
        path.write_bytes(b"file")


async def test_attachments_private_and_ignored(setup):
    bridge, io, daemon, _ = setup

    class Untouched(Attachment):
        async def save(self, path):
            pytest.fail("ignored attachment downloaded")

    await bridge.incoming(incoming(author_id=9, attachments=(Untouched(),)))
    await bridge.incoming(incoming(content="", attachments=(Attachment(), Attachment())))
    op = daemon.ops[-1]
    assert op["text"] == ""
    assert len(op["attachments"]) == 2
    for attachment in op["attachments"]:
        assert attachment["source"] == "paste"
        path = Path(attachment["path"])
        assert path.parent == bridge.cache / "1000"
        assert path.read_bytes() == b"file"
        assert path.stat().st_mode & 0o777 == 0o600
        assert path.parent.stat().st_mode & 0o777 == 0o700
    assert bridge.cache.stat().st_mode & 0o777 == 0o700
    assert not io.sent


async def test_attachment_limits(setup):
    bridge, io, daemon, _ = setup
    await bridge.incoming(incoming(attachments=(Attachment(),) * 21))
    huge = Attachment()
    huge.size = 25 * 1024 * 1024 + 1
    await bridge.incoming(incoming(attachments=(huge,)))
    assert not daemon.ops
    assert len(io.sent) == 2
    assert not bridge.cache.exists()


def test_cache_cleanup(tmp_path):
    root = tmp_path / "cache"
    clean_cache(root)
    old = root / "old"
    old.mkdir()
    (old / "upload").write_text("old")
    os.utime(old, (1, 1))
    recent = root / "recent"
    recent.mkdir()
    clean_cache(root)
    assert not old.exists() and recent.exists()


@pytest.mark.parametrize(
    "content,error",
    [
        ("user_id = 1", "token missing"),
        ('token = "secret"', "user_id"),
        ('token = "secret"\nuser_id = true', "user_id"),
        ('token = "secret"\nuser_id = 1\nchannel_id = "secret"', "channel_id"),
        ('token = "SECRET_TOKEN" invalid', "syntax"),
    ],
)
def test_config_refusal(tmp_path, monkeypatch, content, error):
    monkeypatch.delenv("SHIORI_DISCORD_TOKEN", raising=False)
    path = tmp_path / "discord.toml"
    path.write_text(content)
    path.chmod(0o600)
    with pytest.raises(ValueError, match=error) as exc:
        load_config(path)
    assert "SECRET_TOKEN" not in str(exc.value)


@pytest.mark.parametrize("mode", [0o644, 0o640, 0o604])
def test_config_permissions(tmp_path, mode):
    path = tmp_path / "discord.toml"
    path.write_text('token = "SECRET_TOKEN"\nuser_id = 1')
    path.chmod(mode)
    with pytest.raises(ValueError, match="chmod 600"):
        load_config(path)


def test_config_private_env_and_missing(tmp_path, monkeypatch):
    path = tmp_path / "discord.toml"
    with pytest.raises(ValueError, match="Missing Discord config"):
        load_config(path)
    path.write_text('user_id = 1\ntoken = "file-token"')
    path.chmod(0o400)
    monkeypatch.setenv("SHIORI_DISCORD_TOKEN", "SECRET_TOKEN")
    cfg = load_config(path)
    assert cfg.token == "SECRET_TOKEN"
    assert "SECRET_TOKEN" not in repr(cfg)


def test_missing_config_exit(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr("shiori.discord_bridge.config.CONFIG_DIR", tmp_path)
    with pytest.raises(SystemExit) as exc:
        main()
    assert exc.value.code == 2
    assert "Missing Discord config" in capsys.readouterr().err


def test_optional_dependency(monkeypatch):
    original = builtins.__import__

    def no_discord(name, *args, **kwargs):
        if name == "discord":
            raise ImportError("not installed")
        return original(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", no_discord)
    with pytest.raises(RuntimeError, match=r"pip install 'shiori\[discord\]'"):
        make_discord_client(DiscordConfig("SECRET_TOKEN", 1))


async def test_event_failure_survives_and_token_not_logged(setup, caplog):
    bridge, io, daemon, _ = setup
    tries = []

    async def connect():
        tries.append(1)
        if len(tries) == 1:
            raise OSError("SECRET_TOKEN")

    async def events():
        yield message(text="first")
        yield {"ev": "welcome", "history": [{"text": "do not replay"}]}
        yield message(text="second")

    daemon.connect, daemon.events = connect, events
    io.fail_next = True
    with caplog.at_level(logging.WARNING):
        await bridge.run()
    assert io.sent == [(None, "second", [])]
    assert daemon.closed
    assert daemon.ops[0] == {"op": "hello", "client": "discord"}
    assert "SECRET_TOKEN" not in caplog.text and "/private/file" not in caplog.text
    assert "continuing" in caplog.text


async def test_error_event_hides_paths(setup):
    bridge, io, _, _ = setup
    await bridge.event({"ev": "error", "message": "from a TUI action"})
    assert not io.sent  # he has not written from Discord recently
    bridge.last_written = bridge.clock()
    await bridge.event({"ev": "error", "message": "SECRET_TOKEN /home/private"})
    assert "SECRET_TOKEN" not in io.sent[-1][1]
    await bridge.event({"ev": "chat_wiped"})
    assert io.sent[-1][1] == "Chat wiped."


def test_installer(tmp_path, monkeypatch):
    calls = []
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    monkeypatch.setattr(cli.sys, "executable", "/tmp/a venv%/bin/python")
    monkeypatch.setattr(cli.subprocess, "run", lambda cmd, **kw: calls.append((cmd, kw)))
    monkeypatch.setitem(sys.modules, "discord", SimpleNamespace())
    import shiori.discord_bridge as bridge_module

    monkeypatch.setattr(
        bridge_module, "load_config", lambda: (_ for _ in ()).throw(ValueError("Missing Discord config"))
    )
    with pytest.raises(SystemExit, match="Missing Discord config"):
        cli.discord_install()  # never enable a unit that would only crash-loop
    assert not calls
    monkeypatch.setattr(bridge_module, "load_config", lambda: None)
    cli.discord_install()
    unit = (tmp_path / ".config/systemd/user/shiori-discord.service").read_text()
    assert "After=shiori.service\nWants=shiori.service" in unit
    assert 'ExecStart="/tmp/a venv%%/bin/python" -m shiori.discord_bridge' in unit
    assert "Restart=on-failure" in unit
    assert calls == [
        (["systemctl", "--user", "daemon-reload"], {"check": True}),
        (["systemctl", "--user", "enable", "--now", "shiori-discord"], {"check": True}),
    ]


async def test_pic_without_description_gets_usage(setup):
    bridge, io, _daemon, _ = setup
    await bridge.command("/pic 2")
    assert io.sent[-1][1] == "Usage: /pic [0-3] description"


async def test_discord_adapter_contract(monkeypatch, tmp_path):
    class Channel:
        id = 3
        guild = SimpleNamespace(id=2)

        def __init__(self):
            self.sent = []

        async def send(self, **kwargs):
            self.sent.append(kwargs)

        def is_nsfw(self):
            return True

    channel, dm = Channel(), Channel()

    class BaseClient:
        def __init__(self, **kwargs):
            self.intents = kwargs["intents"]

        async def wait_until_ready(self):
            await asyncio.Event().wait()

        def get_channel(self, target):
            return channel

        def get_user(self, target):
            assert target == 1
            return SimpleNamespace(dm_channel=dm)

        async def close(self):
            pass

    class File:
        def __init__(self, path, filename):
            self.path, self.filename, self.closed = path, filename, False

        def close(self):
            self.closed = True

    fake = SimpleNamespace(
        Client=BaseClient,
        Intents=SimpleNamespace(none=SimpleNamespace),
        File=File,
        AllowedMentions=SimpleNamespace(none=lambda: "none"),
        DMChannel=type("DMChannel", (), {}),
    )
    monkeypatch.setitem(sys.modules, "discord", fake)
    client = make_discord_client(DiscordConfig("SECRET_TOKEN", 1, 2, 3))
    assert vars(client.intents) == {
        "guilds": True,
        "guild_messages": True,
        "dm_messages": True,
        "message_content": True,
    }
    await client.setup_hook()
    adapter = client.bridge.discord
    from shiori.discord_bridge import Upload

    upload = Upload(tmp_path / "private.png", "SPOILER_photo.png")
    await adapter.send(3, "hello", [upload])
    assert channel.sent[-1]["allowed_mentions"] == "none"
    assert channel.sent[-1]["files"][0].filename == "SPOILER_photo.png"
    assert channel.sent[-1]["files"][0].closed
    await adapter.send(None, "dm", [])
    assert dm.sent[-1]["content"] == "dm"
    assert await adapter.is_nsfw(3)
    with pytest.raises(ValueError, match="not allowed"):
        await adapter.send(99, "never send", [])
    channel.guild.id = 99
    with pytest.raises(ValueError, match="not allowed"):
        await adapter.send(3, "never send", [])
    await client.close()


def test_startup_failure_does_not_leak_token(tmp_path, monkeypatch, capsys):
    import shiori.discord_bridge as module

    monkeypatch.setattr(module, "load_config", lambda: DiscordConfig("SECRET_TOKEN", 1))

    class FailedClient:
        def run(self, token, **kwargs):
            raise RuntimeError(token)

    monkeypatch.setattr(module, "make_discord_client", lambda cfg: FailedClient())
    with pytest.raises(SystemExit) as exc:
        module.main()
    assert exc.value.code == 2
    captured = capsys.readouterr()
    assert "SECRET_TOKEN" not in captured.out + captured.err
    assert "Discord connection failed" in captured.err
