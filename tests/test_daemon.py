import asyncio
import copy
import json
import logging
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import numpy as np
import pytest
import pytest_asyncio

from shiori import config, daemon
from shiori.config import DEFAULTS, Config
from shiori.daemon import Connection, Daemon
from shiori.db import DB
from shiori.protocol import Client


class Writer:
    def __init__(self):
        self.data = []
        self.closed = False

    def write(self, data):
        self.data.append(json.loads(data))

    async def drain(self):
        pass

    def close(self):
        self.closed = True

    async def wait_closed(self):
        pass


@pytest_asyncio.fixture
async def service(tmp_path, monkeypatch):
    cfg = Config(copy.deepcopy(DEFAULTS))
    cfg.data["companion"]["home_dir"] = str(tmp_path / "home")
    cfg.set = Mock(side_effect=lambda section, key, value: cfg.data[section].update({key: value}))
    db = DB(tmp_path / "db")
    llm = SimpleNamespace(
        embed=AsyncMock(return_value=np.array([[1, 0, 0]], dtype=np.float32)),
        gpu_lock=asyncio.Lock(),
        warm=AsyncMock(),
        reload_if_split=AsyncMock(return_value=False),
        close=AsyncMock(),
    )
    sensors = SimpleNamespace(to_wire=lambda snap: {"cpu": 10}, idle=SimpleNamespace(run=AsyncMock()))
    activity = SimpleNamespace(current=lambda: {"summary": "coding"})
    mood = SimpleNamespace(to_wire=lambda: {"label": "happy"}, save=Mock(), reset=Mock())
    world = SimpleNamespace(
        current=lambda: {"activity": "reading"},
        status=lambda: "online",
        room_text=lambda: "a room",
        log=lambda now: [],
    )
    autonomy = SimpleNamespace(on_user_message=Mock())
    images = SimpleNamespace(
        shutdown=AsyncMock(),
        ensure_avatar=AsyncMock(),
        ensure_mood_portraits=AsyncMock(return_value=0),
        clear_outputs=Mock(),
        _job_lock=(_lock := asyncio.Lock()),
        _job=lambda: _lock,
    )

    async def reset(action):
        await action()

    chat = SimpleNamespace(
        on_user_message=AsyncMock(),
        on_typing=AsyncMock(),
        request_photo=AsyncMock(),
        regen=AsyncMock(),
        close=AsyncMock(),
        typing=False,
        reset=AsyncMock(side_effect=reset),
    )
    instance = Daemon(cfg, db, llm, sensors, activity, mood, world, autonomy, images, object(), chat)
    monkeypatch.setattr(daemon.notify, "notify", AsyncMock())
    yield instance
    tasks = list(instance.tasks | instance._client_tasks)
    for task in tasks:
        task.cancel()
    await asyncio.gather(*tasks, return_exceptions=True)
    db.close()


async def operation(service, op, **kw):
    client = Connection(Writer())
    service.clients.add(client)
    await service.handle_op(client, {"op": op, "rid": "test-id", **kw})
    return next(e for e in client.writer.data if e.get("rid") == "test-id")


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "op,event",
    [
        ("hello", "welcome"),
        ("state", "state"),
        ("history", "history"),
        ("gallery", "gallery"),
        ("memories", "memories"),
        ("world", "world"),
    ],
)
async def test_read_ops_echo_rid(service, op, event):
    result = await operation(service, op)
    assert result["ev"] == event
    if op == "hello":
        assert result["name"] == "Shiori" and result["history"] == []
    if op == "state":
        assert result["status"] == "online" and result["system"] == {} and result["dnd_until"] is None


@pytest.mark.asyncio
async def test_chat_ops_and_typing_focus(service):
    assert (await operation(service, "send", text="hello"))["ev"] == "ok"
    service.chat.on_user_message.assert_awaited_once_with("hello", [])
    shared = [{"path": "~/Pictures/cat.png", "source": "path"}]
    assert (await operation(service, "send", text="", attachments=shared))["ev"] == "ok"
    service.chat.on_user_message.assert_awaited_with("", shared)
    assert (await operation(service, "send", text="x", attachments="nope"))["ev"] == "error"
    assert (await operation(service, "send", text=""))["ev"] == "error"
    await operation(service, "pic", description="adult portrait", spice=3)
    service.chat.request_photo.assert_awaited_once_with("adult portrait", 3)
    client = Connection(Writer())
    service.clients.add(client)
    await service.handle_op(client, {"op": "typing", "on": True})
    service.chat.on_typing.assert_awaited_with(True)
    row = service.db.add_message("her", "hi")
    await service.handle_op(client, {"op": "focus", "focused": True})
    assert service.db.get_message(row["id"])["seen"] == 1
    assert client.focused
    await operation(service, "regen")
    await asyncio.gather(*list(service.tasks))
    service.chat.regen.assert_awaited_once()


@pytest.mark.asyncio
async def test_memories_edit_reembeds_and_flags(service):
    ident = service.db.add_memory("work", "old", 2, np.array([0, 1, 0]))
    reply = await operation(
        service, "memory_edit", id=ident, text="new", importance=5, pinned=True, active=False
    )
    assert reply["ev"] == "ok"
    service.llm.embed.assert_awaited_once_with(["search_document: new"])
    row = service.db.list_memories(active_only=False)[0]
    assert (row["text"], row["importance"], row["pinned"], row["active"]) == ("new", 5, 1, 0)


@pytest.mark.asyncio
async def test_memory_delete_removes_it_and_list_shows_only_active(service):
    keep = service.db.add_memory("work", "keep", 2, np.array([0, 1, 0]))
    gone = service.db.add_memory("work", "gone", 2, np.array([1, 0, 0]))
    hidden = service.db.add_memory("work", "hidden", 2, np.array([1, 0, 0]))
    service.db.update_memory(hidden, active=False)
    assert (await operation(service, "memory_delete", id=gone))["ev"] == "ok"
    listed = (await operation(service, "memories"))["memories"]
    assert [m["id"] for m in listed] == [keep]
    assert len(service.db.list_memories(active_only=False)) == 2


@pytest.mark.asyncio
async def test_image_favorite_and_delete_moves_only_gallery_files(service, tmp_path):
    path = service.cfg.home_dir / "gallery/photo.png"
    path.parent.mkdir(parents=True)
    path.write_bytes(b"png")
    ident = service.db.add_image(str(path), "", "", 0, {}, 1)
    await operation(service, "image_fav", id=ident, favorite=True)
    assert service.db.get_image(ident)["favorite"] == 1
    assert (await operation(service, "gallery", favorites=True))["images"][0]["id"] == ident
    assert (await operation(service, "image_delete", id=ident))["ev"] == "ok"
    assert not path.exists() and list((path.parent / ".trash").iterdir())
    assert service.db.get_image(ident) is None
    outside = tmp_path / "user-file"
    outside.write_text("keep")
    ident = service.db.add_image(str(outside), "", "", 0, {}, 1)
    assert (await operation(service, "image_delete", id=ident))["ev"] == "error"
    assert outside.read_text() == "keep"


@pytest.mark.asyncio
async def test_settings_dnd_and_bad_ops(service):
    assert (await operation(service, "set", section="chat", key="debounce_seconds", value=1.0))["ev"] == "ok"
    assert service.cfg["chat"]["debounce_seconds"] == 1
    assert (await operation(service, "set", section="models", key="ollama_url", value="http://example.com"))[
        "ev"
    ] == "error"
    assert (await operation(service, "set", section="autonomy", key="diary_hour", value=24))["ev"] == "error"
    await operation(service, "dnd", minutes=30)
    assert service.state()["dnd_until"] is not None
    await operation(service, "dnd", minutes=0)
    assert service.state()["dnd_until"] is None
    for op, fields in [
        ("nope", {}),
        ("send", {"text": " "}),
        ("history", {"limit": "bad"}),
        ("typing", {"on": "false"}),
        ("gallery", {"favorites": "yes"}),
    ]:
        assert (await operation(service, op, **fields))["ev"] == "error"


@pytest.mark.asyncio
async def test_broadcast_focus_notification_preview_and_dead_clients(service):
    writer = Writer()
    client = Connection(writer, focused=True)
    service.clients.add(client)
    row = service.db.add_message("her", "hi")
    await service.broadcast(
        {"ev": "message", "msg": {"id": row["id"], "role": "her", "text": "hi", "image": None}}
    )
    assert service.db.get_message(row["id"])["seen"]
    daemon.notify.notify.assert_not_awaited()
    client.focused = False
    service.cfg["image"]["notify_preview_max_spice"] = 3
    await service.broadcast(
        {
            "ev": "message",
            "msg": {
                "id": row["id"],
                "role": "her",
                "text": "caption",
                "image": {"id": 8, "path": "/private/spicy.png", "spice": 3},
            },
        }
    )
    await asyncio.gather(*list(service.tasks))
    call = daemon.notify.notify.await_args.args
    assert call[2] == "caption" and call[4] == Path("/private/spicy.png")
    service.cfg["image"]["notify_preview_max_spice"] = 0
    await service._notify_message({"text": "caption", "image": {"path": "/private/spicy.png", "spice": 1}})
    assert daemon.notify.notify.await_args.args[2] == "sent you a photo"
    assert daemon.notify.notify.await_args.args[4] is None
    await service._notify_message({"text": "caption", "image": {"path": "/safe.png", "spice": 0}})
    assert daemon.notify.notify.await_args.args[4] == Path("/safe.png")

    async def fail():
        raise BrokenPipeError()

    writer.drain = fail
    await service.broadcast({"ev": "state"})
    async with asyncio.timeout(1):
        while client in service.clients:
            await asyncio.sleep(0)
    assert writer.closed


@pytest.mark.asyncio
async def test_sensor_loop_recovers_after_error_and_records_world_events(service):
    snapshot = object()
    service.cfg["sensors"]["poll_seconds"] = 0.1
    service.sensors.snapshot = AsyncMock(side_effect=[RuntimeError("sensor offline"), snapshot])
    service.sensors.detect_events = Mock(return_value=[("cpu_hot", {"temp": 95})])
    service.activity.record = Mock()
    service.activity.user_present = Mock(return_value=True)
    service.world.tick = Mock(return_value=[("world_change", {"activity": "reading"})])
    service.mood.apply_event = Mock()
    service.mood.tick = Mock()
    task = asyncio.create_task(service.sensor_loop())
    try:
        async with asyncio.timeout(1):
            while service.snapshot is None:
                await asyncio.sleep(0.01)
        assert len(service.pending_events) == 2
        assert len(service.db.events_since(0)) == 2
        service.mood.tick.assert_called_once()
    finally:
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)


def test_cli_install_writes_service_and_links_without_running_systemd(service, tmp_path, monkeypatch):
    from shiori import cli

    home = tmp_path / "user"
    source = tmp_path / "project/comfy_node/shiori_detailer"
    source.mkdir(parents=True)
    executable = tmp_path / "venv/bin/python"
    executable.parent.mkdir(parents=True)
    executable.with_name("shiori").write_text("entrypoint")
    monkeypatch.setattr(Path, "home", lambda: home)
    monkeypatch.setattr(cli.sys, "executable", str(executable))
    monkeypatch.setattr(config, "PROJECT_DIR", source.parents[1])
    monkeypatch.setattr(config, "load_config", lambda: service.cfg)
    service.cfg["image"]["comfy_dir"] = str(tmp_path / "comfy")
    (tmp_path / "comfy/custom_nodes").mkdir(parents=True)
    run = Mock()
    monkeypatch.setattr(cli.subprocess, "run", run)
    cli.install()
    unit = (home / ".config/systemd/user/shiori.service").read_text()
    assert f'ExecStart="{executable}" -m shiori.cli daemon' in unit
    assert "Restart=on-failure" in unit and "After=ollama.service" in unit
    assert (home / ".local/bin/shiori").resolve() == executable.with_name("shiori")
    assert (tmp_path / "comfy/custom_nodes/shiori_detailer").resolve() == source
    assert run.call_count == 2


@pytest.mark.asyncio
async def test_notify_open_action_uses_argument_list(service, monkeypatch):
    # Test the function itself; the service fixture replaces it for broadcast tests.
    import importlib

    module = importlib.reload(daemon.notify)
    process = SimpleNamespace(communicate=AsyncMock(return_value=(b"open\n", b"")), returncode=0)
    terminal = SimpleNamespace(wait=AsyncMock(return_value=0))
    spawn = AsyncMock(side_effect=[process, terminal])
    monkeypatch.setattr(module.asyncio, "create_subprocess_exec", spawn)
    await module.notify(service.cfg, "hello", "a; $(shell)", Path("/icon.png"), Path("/safe.png"))
    assert "string:image-path:/safe.png" in spawn.call_args_list[0].args
    assert spawn.call_args_list[0].args[-1] == "a; $(shell)"
    assert spawn.call_args_list[1].args[:4] == ("kitty", "--class", "shiori", "-e")


def patch_daemon_main(service, tmp_path, monkeypatch, path):
    """Wire daemon.main() to the test service's parts instead of real ones."""
    import sys

    import shiori.db
    import shiori.llm

    monkeypatch.setattr(config, "SOCKET_PATH", path)
    monkeypatch.setattr(config, "DATA_DIR", tmp_path)
    monkeypatch.setattr(config, "DB_FILE", tmp_path / "db")
    monkeypatch.setattr(config, "LOG_FILE", tmp_path / "daemon.log")
    monkeypatch.setattr(config, "PROJECT_DIR", tmp_path)
    monkeypatch.setattr(config, "load_config", lambda: service.cfg)
    monkeypatch.setattr(shiori.db, "DB", lambda path: service.db)
    monkeypatch.setattr(shiori.llm, "LLM", lambda cfg: service.llm)
    monkeypatch.setattr(daemon, "ChatEngine", lambda *args: service.chat)
    service.sensors.snapshot = AsyncMock(return_value=object())
    service.sensors.detect_events = Mock(return_value=[])
    service.activity.record = Mock()
    service.activity.user_present = Mock(return_value=False)
    service.world.tick = Mock(return_value=[])
    service.mood.tick = Mock()
    service.autonomy.decide = Mock(return_value=None)
    for module, class_name, instance in [
        ("activity", "ActivityTracker", service.activity),
        ("autonomy", "Autonomy", service.autonomy),
        ("sensors", "Sensors", service.sensors),
        ("mood", "MoodEngine", service.mood),
        ("world", "World", service.world),
        ("imagegen", "ImageService", service.images),
    ]:
        monkeypatch.setitem(
            sys.modules, "shiori." + module, SimpleNamespace(**{class_name: lambda *args, obj=instance: obj})
        )
    from shiori.memory import Memory

    monkeypatch.setattr(Memory, "import_seed_facts", Mock(side_effect=RuntimeError("seed unavailable")))


@pytest.mark.asyncio
@pytest.mark.parametrize("probe_error", [None, TimeoutError, PermissionError])
async def test_main_stale_socket_permissions_and_signal_shutdown(service, tmp_path, monkeypatch, probe_error):
    import signal
    import socket
    import sys

    import shiori.db
    import shiori.llm

    path = tmp_path / "shiori.sock"
    stale = socket.socket(socket.AF_UNIX)
    stale.bind(str(path))
    stale.close()
    patch_daemon_main(service, tmp_path, monkeypatch, path)
    from shiori.memory import Memory

    if probe_error:
        original_connect = asyncio.open_unix_connection
        first_probe = True

        async def connect(*args, **kwargs):
            nonlocal first_probe
            if first_probe:
                first_probe = False
                raise probe_error("probe failed")
            return await original_connect(*args, **kwargs)

        monkeypatch.setattr(asyncio, "open_unix_connection", connect)
    loop = asyncio.get_running_loop()
    handlers = {}
    monkeypatch.setattr(loop, "add_signal_handler", lambda sig, handler: handlers.update({sig: handler}))
    monkeypatch.setattr(loop, "remove_signal_handler", lambda sig: handlers.pop(sig, None))
    task = asyncio.create_task(daemon.main())
    client = Client(path)
    try:
        async with asyncio.timeout(3):
            while signal.SIGTERM not in handlers:
                if task.done():
                    await task
                await asyncio.sleep(0.01)
        await client.connect()
        reply = await client.request("hello", client="test")
        assert reply["ev"] == "welcome" and reply["state"]["status"] == "online"
        assert path.stat().st_mode & 0o777 == 0o600
        await asyncio.sleep(0)
        service.llm.warm.assert_awaited_once()
        service.images.ensure_avatar.assert_awaited_once()
        service.images.ensure_mood_portraits.assert_awaited_once()
        handlers[signal.SIGTERM]()
        await asyncio.wait_for(task, 3)
        assert not path.exists()
        service.images.shutdown.assert_awaited_once()
        service.llm.close.assert_awaited_once()
        service.mood.save.assert_called_once()
        Memory.import_seed_facts.assert_not_called()  # profile lives in the prompt, not in memory
    finally:
        await client.close()
        if not task.done():
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)


@pytest.mark.asyncio
@pytest.mark.parametrize("value", [float("nan"), float("inf"), -float("inf")])
async def test_set_rejects_nonfinite(service, value):
    assert (await operation(service, "set", section="models", key="temperature", value=value))[
        "ev"
    ] == "error"
    service.cfg.set.assert_not_called()


@pytest.mark.asyncio
async def test_set_coerces_float_and_rejects_empty_names_and_photo(service):
    assert (await operation(service, "set", section="models", key="temperature", value=1))["ev"] == "ok"
    assert type(service.cfg["models"]["temperature"]) is float
    for section, keys in [("models", ("chat", "helper", "embed")), ("image", ("checkpoint", "controlnet"))]:
        for key in keys:
            assert (await operation(service, "set", section=section, key=key, value="  "))["ev"] == "error"
    assert (await operation(service, "pic", description="  "))["ev"] == "error"
    service.chat.request_photo.assert_not_awaited()


@pytest.mark.asyncio
async def test_startup_models_logs_each_failure_and_continues(service, caplog):
    service.llm.warm.side_effect = RuntimeError("warm unavailable")
    service.images.ensure_avatar.side_effect = RuntimeError("avatar unavailable")
    await service.startup_models()
    service.images.ensure_avatar.assert_awaited_once()
    assert "startup model warm failed" in caplog.text
    assert "startup avatar failed" in caplog.text
    service.images.ensure_mood_portraits.assert_not_awaited()  # no avatar to start from
    assert not service.llm.gpu_lock.locked()


async def test_crisis_setting_and_clear_action(service):
    from shiori import safety

    safety.set_crisis(service.db)
    assert (await operation(service, "set", section="safety", key="crisis_detection", value=False))[
        "ev"
    ] == "ok"
    service.cfg.set.assert_called_with("safety", "crisis_detection", False)
    assert not safety.crisis_active(service.db) and not service.state()["crisis"]
    assert service.db.kv_get(safety.CRISIS_KEY) == 0
    await operation(service, "set", section="safety", key="crisis_detection", value=True)
    safety.set_crisis(service.db)
    assert service.state()["crisis"]
    assert (await operation(service, "clear_crisis"))["ev"] == "ok"
    assert not service.state()["crisis"]
    assert (await operation(service, "set", section="models", key="chat_think", value=False))["ev"] == "ok"
    service.cfg.set.assert_called_with("models", "chat_think", False)


@pytest.mark.parametrize("extras", [False, True])
async def test_wipe_chat_preserves_seeds_and_optional_artifacts(service, extras):
    from shiori import safety

    home = service.cfg.home_dir
    photo, diary = home / "gallery/2026-11/photo.png", home / "diary/2026-11-10.md"
    photo.parent.mkdir(parents=True)
    diary.parent.mkdir(parents=True)
    photo.write_bytes(b"photo")
    diary.write_text("diary")
    service.db.execute(
        "INSERT INTO diary(date,text,mood,created) VALUES(?,?,?,?)", ("2026-11-10", "legacy entry", "{}", 1)
    )
    shared = home / "shared/2026-11/his.jpg"
    shared.parent.mkdir(parents=True)
    shared.write_bytes(b"his picture")
    seed = service.db.add_memory("life", "seed fact", 4, None, source="seed_facts_imported:starter")
    service.db.add_memory("work", "learned", 4, None, pinned=True)
    image = service.db.add_image(str(photo), "", "", 3, {}, 1)
    service.db.add_message("her", "reply", image_id=image)
    service.db.add_message("user", "message")
    service.db.add_summary(2, "summary")
    service.db.add_promise("her", "promise", None)
    safety.set_crisis(service.db)
    service.broadcast = AsyncMock()
    reply = await operation(service, "wipe_chat", also_delete_photos=extras)
    assert reply["ev"] == "ok"
    service.chat.reset.assert_awaited_once()
    assert service.db.recent_messages() == [] and service.db.latest_summary() is None
    assert service.db.open_promises() == [] and not safety.crisis_active(service.db)
    assert [m["id"] for m in service.db.list_memories()] == [seed]
    assert photo.exists() is (not extras) and diary.exists()
    assert service.db.one("SELECT text FROM diary")["text"] == "legacy entry"
    assert not shared.exists()  # pictures he shared belong to the wiped chat
    service.mood.reset.assert_called_once()  # no leftover feelings or reasons from the old chat
    assert bool(service.db.list_images()) is (not extras)
    service.broadcast.assert_any_await({"ev": "chat_wiped", "also_delete_photos": extras})
    assert (await operation(service, "hello"))["history"] == []


async def test_wipe_validates_boolean_and_refuses_linked_directories(service, tmp_path):
    assert (await operation(service, "wipe_chat", also_delete_photos="yes"))["ev"] == "error"
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "keep").write_text("keep")
    service.cfg.home_dir.mkdir(parents=True)
    (service.cfg.home_dir / "gallery").symlink_to(outside)
    service.db.add_message("user", "keep until reset succeeds")
    assert (await operation(service, "wipe_chat", also_delete_photos=True))["ev"] == "error"
    assert (outside / "keep").read_text() == "keep"
    assert service.db.last_message("user") is not None


@pytest.mark.parametrize(
    "answer,extras,called", [("", False, False), ("n", False, False), ("y", False, True), ("yes", True, True)]
)
def test_cli_wipe_requires_confirmation(monkeypatch, answer, extras, called):
    from shiori import cli

    command = AsyncMock()
    monkeypatch.setattr(cli, "_socket_command", command)
    monkeypatch.setattr("builtins.input", lambda prompt: answer)
    monkeypatch.setattr(cli.sys, "argv", ["shiori", "wipe"] + (["--also-delete-photos"] if extras else []))
    cli.main()
    assert bool(command.await_count) is called
    if called:
        assert command.await_args.args[0].also_delete_photos is extras


async def test_cli_wipe_uses_protocol_request(monkeypatch):
    import argparse

    from shiori import cli

    client = SimpleNamespace(request=AsyncMock(return_value={"ev": "ok"}), close=AsyncMock())
    monkeypatch.setattr(cli, "ensure_daemon", AsyncMock())
    monkeypatch.setattr(cli, "Client", lambda: SimpleNamespace(connect=AsyncMock(return_value=client)))
    await cli._socket_command(argparse.Namespace(command="wipe", also_delete_photos=True))
    client.request.assert_awaited_once_with("wipe_chat", also_delete_photos=True)
    client.close.assert_awaited_once()


async def test_wipe_over_socket_broadcasts_to_all_clients(service, tmp_path):
    from shiori.chat import ChatEngine

    service.chat = ChatEngine(
        service.cfg,
        service.db,
        service.llm,
        service.memory,
        service.mood,
        service.world,
        service.activity,
        service.sensors,
        service.images,
        service.broadcast,
        lambda: None,
    )
    path = tmp_path / "wipe.sock"
    server = await asyncio.start_unix_server(service.accept, str(path))
    clients = [Client(path), Client(path)]
    service.db.add_message("user", "old conversation")
    streams = []
    try:
        for client in clients:
            await client.connect()
            assert (await client.request("hello"))["history"]
            streams.append(client.events())
        assert (await clients[0].request("wipe_chat"))["ev"] == "ok"
        for stream in streams:
            async with asyncio.timeout(1):
                event = await anext(stream)
                while event.get("ev") != "chat_wiped":
                    event = await anext(stream)
                assert event["also_delete_photos"] is False
        assert (await clients[1].request("hello"))["history"] == []
    finally:
        for stream in streams:
            await stream.aclose()
        for client in clients:
            await client.close()
        server.close()
        await server.wait_closed()
        await service.chat.close()


@pytest.mark.asyncio
async def test_broadcast_stalled_client_does_not_delay_healthy_client(service):
    stalled = Connection(Writer())
    healthy = Connection(Writer())
    blocked = asyncio.Event()
    stalled.writer.drain = blocked.wait
    service.clients.update((stalled, healthy))
    async with asyncio.timeout(0.5):
        await service.broadcast({"ev": "state", "number": 0})
        await healthy.queue.join()
    assert healthy.writer.data == [{"ev": "state", "number": 0}]
    # Allow the blocked writer to take its first event before filling its queue.
    await asyncio.sleep(0)
    for number in range(1, 502):
        await service.broadcast({"ev": "state", "number": number})
        await healthy.queue.join()
    assert stalled not in service.clients and stalled.writer.closed
    assert healthy in service.clients
    assert len(healthy.writer.data) == 502


@pytest.mark.asyncio
async def test_writer_timeout_drops_client(service, monkeypatch, caplog):
    client = Connection(Writer())
    client.writer.drain = asyncio.Event().wait
    service.clients.add(client)
    original_wait = asyncio.wait_for

    async def short_timeout(awaitable, timeout):
        assert timeout == 5
        return await original_wait(awaitable, 0.01)

    monkeypatch.setattr(daemon.asyncio, "wait_for", short_timeout)
    await service.broadcast({"ev": "state"})
    async with asyncio.timeout(1):
        while client in service.clients:
            await asyncio.sleep(0)
    assert client.writer.closed and "client send timed out" in caplog.text


@pytest.mark.asyncio
@pytest.mark.parametrize("failure", [ValueError("encode failed"), RuntimeError("write failed")])
async def test_send_exceptions_are_logged_and_do_not_escape_broadcast(service, monkeypatch, caplog, failure):
    client = Connection(Writer())
    service.clients.add(client)
    if isinstance(failure, ValueError):
        monkeypatch.setattr(daemon, "encode", Mock(side_effect=failure))
    else:
        client.writer.write = Mock(side_effect=failure)
    await service.broadcast({"ev": "state"})
    await client.queue.join()
    assert client not in service.clients and client.writer.closed
    assert "client send failed" in caplog.text


@pytest.mark.asyncio
@pytest.mark.parametrize("systemctl", ["missing", "nonzero", "raises", "lookup_raises"])
async def test_cli_falls_back_and_reaps_without_duplicate_logging(service, tmp_path, monkeypatch, systemctl):
    import threading

    from shiori import cli

    home = tmp_path / "user"
    monkeypatch.setattr(Path, "home", lambda: home)
    monkeypatch.setattr(config, "LOG_FILE", tmp_path / "daemon.log")
    if systemctl != "lookup_raises":
        unit = home / ".config/systemd/user/shiori.service"
        unit.parent.mkdir(parents=True)
        unit.touch()
    monkeypatch.setattr(
        cli.shutil, "which", lambda name: None if systemctl == "missing" else "/usr/bin/systemctl"
    )
    monkeypatch.setattr(cli, "_connectable", AsyncMock(side_effect=[False, True]))
    run = AsyncMock(return_value=1)
    if systemctl == "raises":
        run.side_effect = FileNotFoundError("systemctl")
    monkeypatch.setattr(cli, "_run_command", run)
    if systemctl == "lookup_raises":
        monkeypatch.setattr(
            cli.asyncio, "create_subprocess_exec", AsyncMock(side_effect=OSError("no systemd"))
        )
    reaped = threading.Event()
    process = SimpleNamespace(wait=Mock(side_effect=reaped.set))
    spawn = Mock(return_value=process)
    monkeypatch.setattr(cli.subprocess, "Popen", spawn)
    await cli.ensure_daemon()
    assert await asyncio.to_thread(reaped.wait, 1)
    assert spawn.call_args.kwargs["start_new_session"] is True
    assert spawn.call_args.kwargs["stderr"] == cli.subprocess.DEVNULL
    assert spawn.call_args.kwargs["stdout"] == cli.subprocess.DEVNULL
    assert not config.LOG_FILE.exists()
    process.wait.assert_called_once()


def test_cli_install_skips_absent_custom_nodes(service, tmp_path, monkeypatch, capsys):
    from shiori import cli

    source = tmp_path / "project/comfy_node/shiori_detailer"
    source.mkdir(parents=True)
    monkeypatch.setattr(Path, "home", lambda: tmp_path / "user")
    monkeypatch.setattr(config, "PROJECT_DIR", source.parents[1])
    monkeypatch.setattr(config, "load_config", lambda: service.cfg)
    monkeypatch.setattr(cli.subprocess, "run", Mock())
    comfy = tmp_path / "missing-comfy"
    service.cfg["image"]["comfy_dir"] = str(comfy)
    cli.install()
    assert not comfy.exists()
    assert "Warning:" in capsys.readouterr().out


async def test_preferences_protocol(service, tmp_path, monkeypatch):
    from shiori import preferences

    monkeypatch.setattr(config, "CONFIG_DIR", tmp_path / "preferences-config")
    original = {
        k: v for k, v in (await operation(service, "get_preferences")).items() if k not in ("ev", "rid")
    }
    updated = copy.deepcopy(original)
    updated["likes"] = ["late nights"]
    result = await operation(service, "set_preferences", preferences=updated)
    assert result == {"ev": "preferences", **updated, "rid": "test-id"}
    assert preferences.load() == updated
    invalid = copy.deepcopy(updated)
    invalid["image"]["extra_tags"] = [""]
    assert (await operation(service, "set_preferences", preferences=invalid))["ev"] == "error"
    assert preferences.load() == updated
    assert (await operation(service, "set_preferences", **updated)) == {
        "ev": "preferences",
        **updated,
        "rid": "test-id",
    }
    assert (await operation(service, "reset_preferences")) == {
        "ev": "preferences",
        **original,
        "rid": "test-id",
    }


async def test_preferences_through_real_protocol_client(service, tmp_path, monkeypatch):
    monkeypatch.setattr(config, "CONFIG_DIR", tmp_path / "preferences-config")
    path = tmp_path / "prefs.sock"
    server = await asyncio.start_unix_server(service.accept, path)
    client = await Client(path).connect()
    try:
        result = await client.request("get_preferences")
        assert result["ev"] == "preferences"
        data = {k: result[k] for k in ("likes", "dislikes", "romance", "limits", "image")}
        data["likes"] = ["music"]
        assert (await client.request("set_preferences", **data))["likes"] == ["music"]
        assert (await client.request("reset_preferences"))["likes"] != ["music"]
    finally:
        await client.close()
        server.close()
        await server.wait_closed()


async def test_main_logs_why_it_cannot_listen(service, tmp_path, monkeypatch, caplog):
    # `shiori` says "daemon did not start; check daemon.log", so the reason must be logged.
    path = tmp_path / "shiori.sock"
    patch_daemon_main(service, tmp_path, monkeypatch, path)
    monkeypatch.setattr(asyncio, "start_unix_server", AsyncMock(side_effect=OSError("AF_UNIX path too long")))
    with caplog.at_level(logging.ERROR, logger="shiori.daemon"), pytest.raises(OSError, match="too long"):
        await daemon.main()
    assert any(
        "cannot listen on" in r.getMessage() and "AF_UNIX path too long" in r.getMessage()
        for r in caplog.records
    )


async def test_autonomy_tick_with_a_missing_model_logs_one_line(service, monkeypatch, caplog):
    error = LLMErrorForTest('ollama /api/chat 404: {"error":"model \'tiny:1b\' not found"}')
    service.autonomy.decide = Mock(side_effect=error)
    sleeps = 0

    async def pause(seconds):
        nonlocal sleeps
        sleeps += 1
        raise asyncio.CancelledError

    monkeypatch.setattr(daemon.asyncio, "sleep", pause)
    with caplog.at_level(logging.ERROR, logger="shiori.daemon"), pytest.raises(asyncio.CancelledError):
        await service.autonomy_loop()
    record = next(r for r in caplog.records if "autonomy tick failed" in r.getMessage())
    assert "tiny:1b" in record.getMessage() and record.exc_info is None


class LLMErrorForTest(RuntimeError):
    pass
