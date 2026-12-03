"""Desktop notifications: subprocess creation is replaced with fakes, so nothing is spawned."""

from __future__ import annotations

import asyncio
import copy
import logging
import sys
from pathlib import Path

import pytest

from shiori import notify
from shiori.config import DEFAULTS, Config


class FakeProcess:
    def __init__(self, stdout=b"", *, returncode=0, communicate_error=None):
        self.stdout = stdout
        self.final_returncode = returncode
        self.returncode = None
        self.communicate_error = communicate_error
        self.killed = False
        self.waited = False

    async def communicate(self):
        if self.communicate_error is not None:
            raise self.communicate_error
        self.returncode = self.final_returncode
        return self.stdout, b""

    async def wait(self):
        self.waited = True
        self.returncode = self.final_returncode if self.returncode is None else self.returncode
        return self.returncode

    def kill(self):
        self.killed = True
        self.returncode = -9


class Spawner:
    """Stands in for asyncio.create_subprocess_exec: hands out queued fakes and records each call."""

    def __init__(self):
        self.items = []
        self.calls = []

    def queue(self, *items):
        self.items.extend(items)

    async def __call__(self, *args, **kwargs):
        self.calls.append((args, kwargs))
        item = self.items.pop(0)
        if isinstance(item, BaseException):
            raise item
        return item


@pytest.fixture
def spawn(monkeypatch):
    spawner = Spawner()
    monkeypatch.setattr(notify.asyncio, "create_subprocess_exec", spawner)
    return spawner


def make_cfg():
    return Config(copy.deepcopy(DEFAULTS))


async def test_command_puts_title_and_body_after_separator(spawn):
    spawn.queue(FakeProcess(b""))
    await notify.notify(make_cfg(), "-rf /", "body text", None)
    args, kwargs = spawn.calls[0]
    assert args == (
        "notify-send",
        "-a",
        "Shiori",
        "--action=open=Open",
        "--wait",
        "-t",
        "15000",
        "--",
        "-rf /",
        "body text",
    )
    assert kwargs["stdout"] == asyncio.subprocess.PIPE
    assert kwargs["stderr"] == asyncio.subprocess.DEVNULL
    assert len(spawn.calls) == 1  # no action chosen, so nothing else opens


async def test_icon_and_image_hint_are_added_before_separator(spawn):
    spawn.queue(FakeProcess(b""))
    await notify.notify(make_cfg(), "title", "body", Path("/icons/shiori.png"), Path("/shots/a.png"))
    args, _ = spawn.calls[0]
    assert args == (
        "notify-send",
        "-a",
        "Shiori",
        "--action=open=Open",
        "--wait",
        "-t",
        "15000",
        "-i",
        "/icons/shiori.png",
        "-h",
        "string:image-path:/shots/a.png",
        "--",
        "title",
        "body",
    )


async def test_app_name_comes_from_companion_config(spawn):
    spawn.queue(FakeProcess(b""))
    cfg = make_cfg()
    cfg.data["companion"]["name"] = "Hana"
    await notify.notify(cfg, "t", "b", None)
    assert spawn.calls[0][0][1:3] == ("-a", "Hana")


async def test_open_action_launches_conversation_in_kitty(spawn):
    shown = FakeProcess(b"open\n", returncode=0)
    terminal = FakeProcess(b"")
    spawn.queue(shown, terminal)
    await notify.notify(make_cfg(), "t", "b", None)
    assert len(spawn.calls) == 2
    args, kwargs = spawn.calls[1]
    assert args == ("kitty", "--class", "shiori", "-e", sys.executable, "-m", "shiori.cli")
    assert kwargs["start_new_session"] is True
    assert kwargs["stdout"] == asyncio.subprocess.DEVNULL
    assert kwargs["stderr"] == asyncio.subprocess.DEVNULL
    assert terminal.waited  # the launcher waits for the terminal to exit
    assert not shown.killed  # notify-send already finished


@pytest.mark.parametrize("output", [b"", b"closed", b"dismissed\n"])
async def test_other_actions_or_no_action_do_not_open_a_terminal(spawn, output):
    spawn.queue(FakeProcess(output))
    await notify.notify(make_cfg(), "t", "b", None)
    assert len(spawn.calls) == 1


async def test_missing_notify_send_is_logged_and_ignored(spawn, caplog):
    spawn.queue(FileNotFoundError("notify-send"))
    with caplog.at_level(logging.WARNING, logger="shiori.notify"):
        await notify.notify(make_cfg(), "t", "b", None)
    assert "unavailable" in caplog.text
    assert len(spawn.calls) == 1


async def test_missing_kitty_is_logged_and_ignored(spawn, caplog):
    spawn.queue(FakeProcess(b"open"), FileNotFoundError("kitty"))
    with caplog.at_level(logging.WARNING, logger="shiori.notify"):
        await notify.notify(make_cfg(), "t", "b", None)
    assert "unavailable" in caplog.text
    assert len(spawn.calls) == 2


async def test_unexpected_error_is_logged_and_notify_send_is_cleaned_up(spawn, caplog):
    proc = FakeProcess(communicate_error=RuntimeError("pipe broke"))
    spawn.queue(proc)
    with caplog.at_level(logging.ERROR, logger="shiori.notify"):
        await notify.notify(make_cfg(), "t", "b", None)
    assert "desktop notification failed" in caplog.text
    assert proc.killed and proc.waited


async def test_unexpected_error_launching_kitty_is_logged(spawn, caplog):
    spawn.queue(FakeProcess(b"open"), RuntimeError("fork failed"))
    with caplog.at_level(logging.ERROR, logger="shiori.notify"):
        await notify.notify(make_cfg(), "t", "b", None)
    assert "desktop notification failed" in caplog.text


async def test_cancellation_propagates_and_kills_notify_send(spawn):
    proc = FakeProcess(communicate_error=asyncio.CancelledError())
    spawn.queue(proc)
    with pytest.raises(asyncio.CancelledError):
        await notify.notify(make_cfg(), "t", "b", None)
    assert proc.killed and proc.waited
    assert len(spawn.calls) == 1  # cancellation never opens the terminal


async def test_timeout_after_120_seconds_kills_notify_send(spawn, monkeypatch, caplog):
    seen_timeouts = []

    async def fake_wait_for(awaitable, timeout):
        seen_timeouts.append(timeout)
        awaitable.close()  # the dialog never answers; drop the pending communicate()
        raise TimeoutError()

    monkeypatch.setattr(notify.asyncio, "wait_for", fake_wait_for)
    proc = FakeProcess(b"open")
    spawn.queue(proc)
    with caplog.at_level(logging.ERROR, logger="shiori.notify"):
        await notify.notify(make_cfg(), "t", "b", None)
    assert seen_timeouts == [120]
    assert proc.killed and proc.waited
    assert "desktop notification failed" in caplog.text
    assert len(spawn.calls) == 1  # a timed-out dialog does not open the terminal
