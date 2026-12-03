"""Headless messenger integration tests using a real temporary Unix socket."""

import asyncio
import copy
import json
import time
from contextlib import asynccontextmanager
from datetime import datetime
from pathlib import Path
from threading import Event

import pytest
from PIL import Image

from shiori import config
from shiori.tui import app as tui_app
from shiori.tui import widgets as tui_widgets
from shiori.tui.app import ShioriApp
from shiori.tui.client import Client
from shiori.tui.screens import (
    GalleryScreen,
    HelpScreen,
    ImageViewer,
    MemoriesScreen,
    SettingsScreen,
    WorldScreen,
)
from shiori.tui.widgets import Bubble, Composer, Photo, thumbnail


@asynccontextmanager
async def messenger(
    tmp_path, monkeypatch, *, initial=None, photo=None, welcome=None, size=(130, 40), persisted_cfg=None
):
    socket = tmp_path / "shiori.sock"
    monkeypatch.setattr(config, "SOCKET_PATH", socket)
    operations = []
    writers = []
    history = initial or [
        {"id": 1, "ts": time.time(), "role": "her", "text": "hello Anon", "seen": False, "image": None}
    ]
    state = {
        "status": "busy",
        "mood": {"label": "warm", "emotions": {"joy": 0.6}, "needs": {"energy": 0.7}},
        "world": {"activity": "reading", "detail": "reading in her room", "since": time.time()},
        "system": {"cpu": 12, "ram": 40},
        "user_activity": {"summary": "coding"},
    }
    default_preferences = {
        "likes": ["rain", "quiet evenings"],
        "dislikes": ["being rushed"],
        "romance": ["teasing"],
        "limits": ["respect boundaries"],
        "image": {"extra_tags": ["soft light"], "blocked_tags": ["watermark"]},
    }
    preferences = copy.deepcopy(default_preferences)

    async def emit(writer, obj):
        writer.write((json.dumps(obj) + "\n").encode())
        await writer.drain()

    async def serve(reader, writer):
        nonlocal preferences
        writers.append(writer)
        try:
            while line := await reader.readline():
                obj = json.loads(line)
                operations.append(obj)
                op = obj["op"]
                rid = obj.get("rid")
                if op == "hello":
                    await emit(
                        writer,
                        welcome or {"ev": "welcome", "name": "Shiori", "state": state, "history": history},
                    )
                    await emit(writer, {"ev": "typing", "on": True, "what": "typing"})
                elif op == "send":
                    msg = {
                        "id": 1000 + len(operations),
                        "ts": time.time(),
                        "role": "user",
                        "text": obj["text"],
                        "image": None,
                    }
                    await emit(writer, {"ev": "message", "msg": msg})
                    await emit(writer, {"ev": "seen", "role": "user", "upto": msg["id"]})
                elif op == "set" and persisted_cfg is not None:
                    persisted_cfg.set(obj["section"], obj["key"], obj["value"])
                    await emit(writer, {"ev": "ok", "rid": rid})
                elif op in {"get_preferences", "set_preferences", "reset_preferences"}:
                    if op == "set_preferences":
                        preferences = {key: obj[key] for key in default_preferences}
                    elif op == "reset_preferences":
                        preferences = copy.deepcopy(default_preferences)
                    await emit(writer, {"ev": "preferences", "rid": rid, **preferences})
                elif op not in {"typing", "focus", "pic", "dnd", "regen", "edit_last"}:
                    payload = {
                        "gallery": {"images": [photo] if photo else []},
                        "memories": {
                            "memories": [
                                {"id": 1, "category": "life", "text": "tea", "importance": 3, "pinned": False}
                            ]
                        },
                        "world": {"room": "# Her room", "log": [], "current": {"activity": "reading"}},
                        "history": {"messages": []},
                        "state": state,
                    }
                    await emit(
                        writer, {"ev": op if op in payload else "ok", "rid": rid, **payload.get(op, {})}
                    )
        except (ConnectionError, asyncio.CancelledError):
            pass
        finally:
            writer.close()

    server = await asyncio.start_unix_server(serve, path=socket)
    cfg = config.Config(copy.deepcopy(config.DEFAULTS))
    cfg.data["companion"]["home_dir"] = str(tmp_path / "home")
    app = ShioriApp(cfg=cfg, preferences_path=tmp_path / "tui.json", thumb_dir=tmp_path / "thumbs")
    try:
        async with app.run_test(size=size) as pilot:
            await pilot.pause(0.15)
            yield app, pilot, operations, writers, emit
    finally:
        server.close()
        await server.wait_closed()
        for writer in writers:
            writer.close()
            await writer.wait_closed()


async def wait_until(pilot, condition, *, timeout=10):
    """Wait for a UI condition while allowing Textual to process its queue."""
    deadline = time.monotonic() + timeout
    while not condition():
        if time.monotonic() >= deadline:
            pytest.fail("timed out waiting for TUI condition")
        await pilot.pause(0.01)


async def test_chat_send_state_and_commands(tmp_path, monkeypatch):
    async with messenger(tmp_path, monkeypatch) as (app, pilot, ops, writers, emit):
        assert len(app.query(Bubble)) == 1
        assert app.messages[0]["text"] == "hello Anon"
        assert app.state["mood"]["label"] == "warm"
        assert not app.sidebar.display
        app.composer.insert("hey")
        await pilot.press("enter")
        await pilot.pause(0.1)
        assert any(op["op"] == "send" and op["text"] == "hey" for op in ops)
        assert any(bubble.msg["text"] == "hey" for bubble in app.query(Bubble))
        assert not app.chat.query(".receipt")
        assert any(op["op"] == "typing" and op["on"] for op in ops)
        await app.submit_text("/pic 2 rainy window")
        await app.submit_text("/dnd 15")
        await app.submit_text("/dnd off")
        await app.submit_text("/regen")
        await app.submit_text("/mood")
        await pilot.pause(0.05)
        assert any(
            op["op"] == "pic" and op["spice"] == 2 and op["description"] == "rainy window" for op in ops
        )
        assert any(op["op"] == "dnd" and op["minutes"] == 0 for op in ops)
        assert all(type(op["minutes"]) is int for op in ops if op["op"] == "dnd")
        before = len([op for op in ops if op["op"] == "dnd"])
        assert not await app.submit_text("/dnd -2")
        assert not await app.submit_text("/dnd nope")
        assert len([op for op in ops if op["op"] == "dnd"]) == before
        assert any(op["op"] == "regen" for op in ops)
        await emit(writers[0], {"ev": "image_progress", "pct": 45, "stage": "sampling"})
        await pilot.pause(0.45)
        assert app.photo_pct == 45
        assert str(app.typing_row.render()) == "[taking a pic]"
        await pilot.press("ctrl+b")
        assert app.sidebar.display
        app.composer.insert("one")
        await pilot.press("ctrl+j")
        assert "\n" in app.composer.text


@pytest.mark.parametrize("missing_photo", [False, True])
async def test_synthetic_welcome_layout(tmp_path, monkeypatch, missing_photo):
    welcome = json.loads(Path(__file__).with_name("fixtures_welcome.json").read_text())

    class FixtureDatetime(datetime):
        @classmethod
        def now(cls, tz=None):
            return cls.fromtimestamp(welcome["history"][0]["ts"], tz)

    monkeypatch.setattr(tui_app, "datetime", FixtureDatetime)
    if missing_photo:

        def missing_thumbnail(*args, **kwargs):
            raise FileNotFoundError("fixture photo is missing")

        monkeypatch.setattr(tui_widgets, "thumbnail", missing_thumbnail)
    async with messenger(tmp_path, monkeypatch, welcome=welcome, size=(150, 46)) as (app, pilot, *_):
        await wait_until(pilot, lambda: len(app.query(Bubble)) == 16 and not app._render_lock.locked())
        await wait_until(pilot, lambda: all(photo.loaded for photo in app.query(Photo)))
        await pilot.pause()
        assert app.messages == welcome["history"]
        app.chat.anchor(False)
        for bubble in app.query(Bubble):
            for part in bubble.children:
                if part.has_class("day"):
                    continue
                if bubble.msg["role"] == "user":
                    assert part.region.right == bubble.region.right
                else:
                    assert part.region.x == bubble.region.x
        for text in ("The rain sounds nice.", "A story about a lighthouse.", "Let us take the scenic route."):
            widget = next(widget for widget in app.query(".message-text") if str(widget.render()) == text)
            app.chat.scroll_to_widget(widget, animate=False, immediate=True)
            await pilot.pause()
            assert widget.region.width > 0 and widget.region.height > 0, (text, widget.region)
            assert widget.region.overlaps(app.chat.content_region)
        day = app.query_one(".day")
        app.chat.scroll_to_widget(day, animate=False)
        await pilot.pause()
        assert str(day.render()).startswith("Today, ")
        assert day.region.height == 1 and day.region.width > 0
        chat = app.chat.region
        assert abs((day.region.x + day.region.width / 2) - (chat.x + chat.width / 2)) <= 3
        assert not app.sidebar.display
        photo = app.query_one(Photo)
        app.chat.scroll_to_widget(photo, animate=False)
        await wait_until(pilot, lambda: photo.loaded)
        if missing_photo:
            label = photo.query_one(".photo-label")
            assert "photo deleted" in str(label.render())
            assert label.region.width > 0 and label.region.height > 0
            app.chat.scroll_home(animate=False)
            await pilot.pause()
            target = tmp_path / "tui_fixed.svg"
            target.parent.mkdir(parents=True, exist_ok=True)
            app.save_screenshot(str(target))


async def test_photo_removed_during_decode(tmp_path, monkeypatch):
    started, release = Event(), Event()

    def delayed_thumbnail(*args, **kwargs):
        started.set()
        assert release.wait(3)
        return Image.new("RGB", (80, 80), "black")

    monkeypatch.setattr(tui_widgets, "thumbnail", delayed_thumbnail)
    initial = [
        {
            "id": 1,
            "ts": time.time(),
            "role": "her",
            "text": "photo",
            "image": {"path": "delayed.png", "spice": 0},
        }
    ]
    try:
        async with messenger(tmp_path, monkeypatch, initial=initial) as (app, pilot, *_):
            photo = app.query_one(Photo)
            await wait_until(pilot, started.is_set)
            # Image decoding must not enable Textual's loading cover.
            assert photo._image_loading and not photo.loading
            await photo.remove()
            release.set()
            await pilot.pause()
            assert app.is_running
    finally:
        release.set()


async def test_messenger_layout_screenshot(tmp_path, monkeypatch):
    now = time.time()
    photo_path = tmp_path / "layout.png"
    Image.new("RGB", (320, 220), "#503047").save(photo_path)
    photo = {"id": 3, "path": str(photo_path), "spice": 2}
    initial = [
        {"id": 1, "ts": now - 10, "role": "her", "text": "you know that right?", "image": None},
        {
            "id": 2,
            "ts": now - 9,
            "role": "her",
            "text": "A longer thought that should wrap naturally inside the bubble width instead of stretching across the whole chat column.",
            "image": photo,
        },
        {"id": 3, "ts": now - 8, "role": "user", "text": "Yes, I know.", "image": None},
        {
            "id": 4,
            "ts": now - 7,
            "role": "user",
            "text": "And here's another message from me.",
            "image": None,
        },
        {"id": 5, "ts": now - 6, "role": "her", "text": "Good.", "image": None},
    ]
    async with messenger(tmp_path, monkeypatch, initial=initial, photo=photo, size=(150, 46)) as (
        app,
        pilot,
        *_,
    ):
        await pilot.pause(0.5)
        target = tmp_path / "tui_after.svg"
        target.parent.mkdir(parents=True, exist_ok=True)
        app.save_screenshot(str(target))
        bubble = app.query_one("#msg-1 .bubble")
        assert bubble.region.height <= 3, f"one-line bubble took {bubble.region.height} rows"
        assert app.query_one("#msg-1").region.width == app.chat.scrollable_content_region.width


async def test_screens_and_socket_requests(tmp_path, monkeypatch):
    async with messenger(tmp_path, monkeypatch) as (app, pilot, ops, *_):
        for key, cls in [
            ("ctrl+g", GalleryScreen),
            ("ctrl+e", MemoriesScreen),
            ("ctrl+w", WorldScreen),
            ("ctrl+s", SettingsScreen),
        ]:
            app.set_focus(None)
            await pilot.press(key)
            await pilot.pause(0.08)
            assert isinstance(app.screen, cls)
            await pilot.press("escape")
            await pilot.pause(0.02)
            assert not isinstance(app.screen, cls)
        await app.submit_text("/help")
        await pilot.pause(0.05)
        assert isinstance(app.screen, HelpScreen)
        await pilot.press("escape")
        for op in ("gallery", "memories", "world"):
            assert any(item["op"] == op for item in ops)


async def test_spicy_blur_reveal_gallery_and_preferences(tmp_path, monkeypatch):
    image_path = tmp_path / "photo.png"
    image = Image.new("RGB", (80, 80), "black")
    for x in range(40):
        for y in range(80):
            image.putpixel((x, y), (255, 255, 255))
    image.save(image_path)
    photo = {"id": 3, "path": str(image_path), "spice": 2, "favorite": False}
    initial = [{"id": 1, "ts": time.time(), "role": "her", "text": "for you", "image": photo}]
    async with messenger(tmp_path, monkeypatch, initial=initial, photo=photo) as (app, pilot, ops, *_):
        widget = app.query_one(Photo)
        assert widget.blurred
        await pilot.pause(0.4)
        assert widget.loaded
        blurred = await asyncio.to_thread(thumbnail, str(image_path), True, app.thumb_dir)
        plain = await asyncio.to_thread(thumbnail, str(image_path), False, app.thumb_dir)
        assert blurred.tobytes() != plain.tobytes()
        await widget.action_view()
        assert not widget.blurred
        await widget.action_view()
        await pilot.pause(0.05)
        assert isinstance(app.screen, ImageViewer)
        await pilot.press("escape")
        await app.set_blur(False)
        assert json.loads((tmp_path / "tui.json").read_text())["blur_spicy"] is False
        await app.submit_text("/gallery")
        await pilot.pause(0.1)
        assert len(app.screen.query(Photo)) == 1
        await pilot.press("f")
        await pilot.pause(0.1)
        assert any(item["op"] == "image_fav" for item in ops)


async def test_client_reconnect_and_limits(tmp_path):
    path = tmp_path / "retry.sock"
    client = Client(path, retry_delay=0.01)
    stream = client.events()
    assert await anext(stream) == {"ev": "connection", "connected": False}
    hello = []

    async def serve(reader, writer):
        hello.append(json.loads(await reader.readline()))
        writer.write(b'{"ev":"welcome"}\n')
        await writer.drain()
        writer.close()

    server = await asyncio.start_unix_server(serve, path=path)
    try:
        assert (await anext(stream))["connected"]
        assert (await anext(stream))["ev"] == "welcome"
        assert not (await anext(stream))["connected"]
        assert (await anext(stream))["connected"]
        assert hello[0] == {"op": "hello", "client": "tui"}
    finally:
        await client.close()
        await stream.aclose()
        server.close()
        await server.wait_closed()


async def test_message_cap_history_and_deletion(tmp_path, monkeypatch):
    initial = [
        {"id": i, "ts": time.time() + i, "role": "her", "text": str(i), "image": None} for i in range(1, 305)
    ]
    async with messenger(tmp_path, monkeypatch, initial=initial) as (app, pilot, ops, writers, emit):
        assert len(app.messages) == 300
        assert len(app.chat.query(Bubble)) == 300
        await emit(writers[0], {"ev": "deleted", "ids": [304]})
        await pilot.pause(0.1)
        assert 304 not in [msg["id"] for msg in app.messages]
        await app.load_history()
        await pilot.pause(0.05)
        assert any(op["op"] == "history" for op in ops)
        assert app.history_exhausted


async def test_mutations_and_history_window(tmp_path, monkeypatch):
    initial = [
        {"id": i, "ts": time.time() + i, "role": "her", "text": str(i), "image": None} for i in range(61, 361)
    ]
    async with messenger(tmp_path, monkeypatch, initial=initial) as (app, pilot, ops, writers, emit):
        await wait_until(pilot, lambda: len(app.chat.query(Bubble)) == 300 and app.messages[0]["id"] == 61)
        older = [
            {"id": i, "ts": time.time() + i, "role": "her", "text": str(i), "image": None}
            for i in range(1, 61)
        ]
        await emit(writers[0], {"ev": "history", "messages": older})
        await wait_until(pilot, lambda: app.messages and app.messages[0]["id"] == 1 and app.newer_messages)
        assert app.messages[0]["id"] == 1
        assert len(app.chat.query(Bubble)) == 300
        assert app.newer_messages[-1]["id"] == 360
        # Paging forward restores messages displaced while browsing old history.
        await app.page_forward()
        await wait_until(
            pilot,
            lambda: (
                len(app.chat.query(Bubble)) == 300
                and app.messages[-1]["id"] == 360
                and not app.newer_messages
            ),
        )
        assert app.messages[-1]["id"] == 360
        assert not app.newer_messages
        await app.submit_text("/memories")
        await wait_until(pilot, lambda: isinstance(app.screen, MemoriesScreen))
        await pilot.press("p", "+", "delete")
        await wait_until(
            pilot,
            lambda: (
                all(
                    any(op["op"] == "memory_edit" and op.get(k) == v for op in ops)
                    for k, v in (("pinned", True), ("importance", 4))
                )
                and any(op["op"] == "memory_delete" for op in ops)
            ),
        )
        assert any(op["op"] == "memory_edit" and op.get("pinned") is True for op in ops)
        assert any(op["op"] == "memory_edit" and op.get("importance") == 4 for op in ops)
        await pilot.press("escape")
        await app.submit_text("/settings")
        await wait_until(
            pilot,
            lambda: isinstance(app.screen, SettingsScreen) and bool(app.screen.query("#tui--blur_spicy")),
        )
        from textual.widgets import Switch

        switch = app.screen.query_one("#tui--blur_spicy", Switch)
        switch.value = False
        await wait_until(
            pilot,
            lambda: (
                not app.blur_spicy
                and any(
                    op["op"] == "set" and op.get("section") == "tui" and op.get("value") is False
                    for op in ops
                )
            ),
        )
        assert not app.blur_spicy
        assert any(
            op["op"] == "set" and op.get("section") == "tui" and op.get("value") is False for op in ops
        )


async def test_missing_daemon_keeps_ui_alive(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "SOCKET_PATH", tmp_path / "missing.sock")
    cfg = config.Config(copy.deepcopy(config.DEFAULTS))
    cfg.data["companion"]["home_dir"] = str(tmp_path)
    app = ShioriApp(cfg=cfg, preferences_path=tmp_path / "prefs.json")
    async with app.run_test() as pilot:
        await pilot.pause(0.1)
        assert not app.client.connected
        assert "reconnecting" in str(app.header.render())
        assert not await app.submit_text("keep this")
        assert app.is_running


async def test_markup_memory_header_and_render_lock(tmp_path, monkeypatch):
    initial = [{"id": 1, "ts": time.time(), "role": "her", "text": "x [/bad] y", "image": None}]
    async with messenger(tmp_path, monkeypatch, initial=initial) as (app, pilot, _ops, writers, emit):
        await emit(
            writers[0],
            {
                "ev": "state",
                "status": "busy",
                "mood": {"label": "x [/bad] y"},
                "world": {"detail": "x [/bad] y"},
            },
        )
        await pilot.pause(0.1)
        assert app.is_running
        assert len(app.query(Bubble)) == 1
        app.messages.append(dict(app.messages[0]))
        await asyncio.gather(app.render_messages(), app.render_messages())
        assert len(app.chat.query(Bubble)) == 1
        await app.submit_text("/memories")
        await pilot.pause(0.1)
        await emit(
            writers[0],
            {
                "ev": "memories",
                "memories": [{"id": 2, "category": "life", "text": "[/bad]", "importance": 1}],
            },
        )
        await pilot.pause(0.1)
        assert app.is_running


async def test_settings_types_error_toast_and_tui_request(tmp_path, monkeypatch):
    async with messenger(tmp_path, monkeypatch) as (app, pilot, ops, _writers, _emit):
        screen = SettingsScreen()
        await app.push_screen(screen)
        await pilot.pause(0.1)

        class Widget:
            id = "autonomy--min_gap_minutes"

        async def fake_request(op, **fields):
            ops.append({"op": op, **fields})
            return {"ev": "error", "message": "bad [/detail]"}

        original = app.request
        original_gap = app.cfg.get("autonomy", "min_gap_minutes")
        app.request = fake_request
        await screen.save(Widget(), 3.0)
        assert app.is_running
        assert app.cfg.data["autonomy"]["min_gap_minutes"] == original_gap
        assert any(
            op["op"] == "set" and op["key"] == "min_gap_minutes" and type(op["value"]) is int for op in ops
        )
        app.request = original
        await screen.save(type("W", (), {"id": "tui--blur_spicy"})(), False)
        await pilot.pause(0.05)
        assert any(
            op["op"] == "set" and op.get("section") == "tui" and op.get("value") is False for op in ops
        )


async def test_gallery_move_during_remount_and_disconnect_toast_throttle(tmp_path, monkeypatch):
    async with messenger(tmp_path, monkeypatch) as (app, pilot, _ops, writers, emit):
        await app.submit_text("/gallery")
        await pilot.pause(0.1)
        gallery = app.screen
        await gallery.query_one("#gallery-grid").remove_children()
        gallery.action_move(1)
        await emit(writers[0], {"ev": "connection", "connected": False})
        await emit(writers[0], {"ev": "connection", "connected": False})
        await pilot.pause(0.1)
        assert app.is_running
        assert app._last_disconnect_toast > 0


async def test_thinking_indicator_and_reset_event(tmp_path, monkeypatch):
    async with messenger(tmp_path, monkeypatch) as (app, pilot, _ops, writers, emit):
        await emit(writers[0], {"ev": "typing", "on": True, "what": "thinking"})
        await wait_until(pilot, lambda: app.typing_what == "thinking")
        await pilot.pause(0.5)
        assert len(str(app.typing_row.render()).split()) == 3
        assert app.typing_what == "thinking"
        app.newer_messages = [{"id": 99, "ts": time.time(), "role": "her", "text": "stale"}]
        await emit(writers[0], {"ev": "chat_wiped"})
        await wait_until(pilot, lambda: not app.messages and not app.chat.query(Bubble))
        assert not app.newer_messages and not app.typing_what
        assert app.photo_pct is None and app.history_exhausted


@pytest.mark.parametrize("extras", [False, True])
async def test_settings_crisis_thinking_and_wipe_confirmation(tmp_path, monkeypatch, extras):
    from textual.widgets import Button, Checkbox, Switch

    from shiori.tui.screens import WipeChatModal

    async with messenger(tmp_path, monkeypatch) as (app, pilot, ops, *_):
        await app.push_screen(SettingsScreen())
        await pilot.pause(0.1)
        screen = app.screen
        for section, key in (("models", "chat_think"), ("safety", "crisis_detection")):
            flipped = not app.cfg.get(section, key)
            screen.query_one(f"#{section}--{key}", Switch).value = flipped
            await wait_until(
                pilot,
                lambda section=section, key=key, flipped=flipped: any(
                    op["op"] == "set"
                    and op.get("section") == section
                    and op.get("key") == key
                    and op.get("value") is flipped
                    for op in ops
                ),
            )
            assert app.cfg.get(section, key) is flipped
        screen.query_one("#clear-crisis", Button).press()
        await wait_until(pilot, lambda: any(op["op"] == "clear_crisis" for op in ops))
        screen.query_one("#wipe-chat", Button).press()
        await wait_until(pilot, lambda: isinstance(app.screen, WipeChatModal))
        assert not any(op["op"] == "wipe_chat" for op in ops)
        await pilot.press("escape")
        await wait_until(pilot, lambda: app.screen is screen)
        assert not any(op["op"] == "wipe_chat" for op in ops)
        screen.query_one("#wipe-chat", Button).press()
        await wait_until(pilot, lambda: isinstance(app.screen, WipeChatModal))
        app.screen.query_one("#wipe-extras", Checkbox).value = extras
        app.screen.query_one("#confirm-wipe", Button).press()
        await wait_until(pilot, lambda: any(op["op"] == "wipe_chat" for op in ops))
        assert next(op for op in ops if op["op"] == "wipe_chat")["also_delete_photos"] is extras


@pytest.mark.parametrize("size", [(100, 30), (160, 45)])
async def test_terminal_transcript_alignment_and_status(tmp_path, monkeypatch, size):
    from textual_image._terminal import get_cell_size
    from textual_image.widget import Image as ImageWidget

    path = tmp_path / "portrait.png"
    Image.new("RGB", (240, 360), "#537060").save(path)
    now = time.time()
    initial = [
        {"id": 1, "ts": now - 4, "role": "user", "text": "A wrapped question " * 18},
        {"id": 2, "ts": now - 3, "role": "her", "text": "First line."},
        {
            "id": 3,
            "ts": now - 2,
            "role": "her",
            "text": "Second line.",
            "image": {"path": str(path), "spice": 0},
        },
    ]
    async with messenger(tmp_path, monkeypatch, initial=initial, size=size) as (app, pilot, *_):
        app.chat.scroll_home(animate=False)
        await pilot.pause(0.4)
        first, second = app.chat.query_one("#msg-2"), app.chat.query_one("#msg-3")
        assert not app.chat.query(".group-heading")
        user = app.chat.query_one("#msg-1 .message-text")
        assert user.region.height > 1
        assert user.region.right == app.chat.query_one("#msg-1").region.right
        assert (
            first.query_one(".message-text").region.x
            == second.query_one(".message-text").region.x
            == first.region.x
        )
        assert second.region.y == first.region.bottom
        assert user.region.width <= app.chat.content_size.width * 0.7
        photo = second.query_one(Photo)
        await wait_until(pilot, lambda: photo.loaded)
        frame, image = photo.query_one(".photo-frame"), photo.query_one(ImageWidget)
        assert frame.region.height == 18
        assert photo.region.x == first.region.x
        assert image.region.width <= frame.region.width and image.region.height <= frame.region.height
        cell = get_cell_size()
        assert abs(image.region.width * cell.width / (image.region.height * cell.height) - 240 / 360) < 0.1
        app.state["mood"]["label"] = "very " * 100
        app.cfg.data["models"]["chat"] = "model-" * 80
        app.update_header()
        await pilot.pause()
        left, right = app.status_left.region, app.status_right.region
        assert left.height == right.height == 1 and left.right <= right.x
        assert right.right <= app.query_one("#input-box").region.right
        assert not app.sidebar.display
        await pilot.press("ctrl+b")
        assert app.sidebar.display == (size[0] >= 110)
        await pilot.resize_terminal(100, 30)
        assert not app.sidebar.display


async def test_slash_autocomplete_keyboard_and_newline(tmp_path, monkeypatch):
    async with messenger(tmp_path, monkeypatch) as (app, pilot, ops, *_):
        app.composer.insert("/")
        await pilot.pause()
        assert app.commands_open and len(app.command_matches) == len(app.SLASH_COMMANDS)
        await pilot.press("down", "down", "down", "down")
        assert app.selected_command() == "/gallery"
        await pilot.press("enter")  # argument-free commands run straight from the popup
        await wait_until(pilot, lambda: isinstance(app.screen, GalleryScreen))
        assert not app.commands_open
        await pilot.press("escape")
        app.composer.load_text("/se")
        await pilot.pause()
        assert app.command_matches == ["/settings", "/search"]
        await pilot.press("escape")
        assert not app.commands_open
        app.composer.load_text("/dn")
        await pilot.pause()
        await pilot.press("tab")
        assert app.composer.text == "/dnd " and not app.commands_open
        app.composer.clear()
        app.composer.insert("one")
        await pilot.press("shift+enter")
        app.composer.insert("two")
        await pilot.press("enter")
        await wait_until(pilot, lambda: any(op["op"] == "send" and op["text"] == "one\ntwo" for op in ops))
        await app.submit_text("/wipe")
        from shiori.tui.screens import WipeChatModal

        await wait_until(pilot, lambda: isinstance(app.screen, WipeChatModal))
        await pilot.press("escape")
        assert not any(op["op"] == "wipe_chat" for op in ops)
        await app.submit_text("/clear-crisis")
        assert any(op["op"] == "clear_crisis" for op in ops)


@pytest.mark.parametrize("key", ["likes", "dislikes", "romance", "limits", "extra_tags", "blocked_tags"])
async def test_preferences_list_edit_save_delete_reset(tmp_path, monkeypatch, key):
    from textual.widgets import Button, Input

    from shiori.tui.screens import EditModal, PreferenceListScreen

    async with messenger(tmp_path, monkeypatch) as (app, pilot, ops, *_):
        await app.push_screen(SettingsScreen())
        await pilot.pause()
        settings = app.screen
        # Arrow keys move between aligned config values.
        first = app.focused
        await pilot.press("down")
        assert app.focused is not first
        settings.query_one(f"#pref-{key}", Button).press()
        await wait_until(pilot, lambda: isinstance(app.screen, PreferenceListScreen))
        screen = app.screen
        other_key = "limits" if key == "likes" else "likes"
        screen.preferences[other_key] = ["preserve this other list"]
        original = copy.deepcopy(screen.preferences)
        await pilot.press("a")
        await wait_until(pilot, lambda: isinstance(app.screen, EditModal))
        app.screen.query_one(Input).value = "new item"
        await pilot.press("enter")
        await wait_until(pilot, lambda: app.screen is screen and "new item" in screen.items)
        await pilot.press("enter")
        await wait_until(pilot, lambda: isinstance(app.screen, EditModal))
        app.screen.query_one(Input).value = "edited item"
        await pilot.press("enter")
        await wait_until(pilot, lambda: app.screen is screen and "edited item" in screen.items)
        await pilot.press("ctrl+s")
        await wait_until(pilot, lambda: not screen.dirty)
        assert app.screen is screen
        save = next(op for op in reversed(ops) if op["op"] == "set_preferences")
        saved_items = save["image"][key] if key in ("extra_tags", "blocked_tags") else save[key]
        assert "edited item" in saved_items
        await pilot.press("d")
        await wait_until(pilot, lambda: isinstance(app.screen, EditModal))
        await pilot.press("escape")
        assert "edited item" in screen.items
        await pilot.press("d")
        await wait_until(pilot, lambda: isinstance(app.screen, EditModal))
        app.screen.query_one("#save", Button).press()
        await wait_until(pilot, lambda: app.screen is screen and "edited item" not in screen.items)
        assert screen.dirty
        await pilot.press("r")
        await wait_until(pilot, lambda: isinstance(app.screen, EditModal))
        assert not any(op["op"] == "reset_preferences" for op in ops)
        await pilot.press("escape")
        await pilot.press("r")
        await wait_until(pilot, lambda: isinstance(app.screen, EditModal))
        app.screen.query_one("#save", Button).press()
        await wait_until(pilot, lambda: app.screen is screen and not screen.dirty)
        assert screen.preferences == original
        assert any(op["op"] == "reset_preferences" for op in ops)
        await pilot.press("escape")
        assert app.screen is settings


async def test_old_daemon_preferences_and_failed_save_are_toasts(tmp_path, monkeypatch):
    from shiori.tui.screens import PreferenceListScreen

    async with messenger(tmp_path, monkeypatch) as (app, pilot, *_):
        notices = []
        original_notify = app.notify

        def notify(message, **kwargs):
            notices.append(message)
            original_notify(message, **kwargs)

        monkeypatch.setattr(app, "notify", notify)

        async def old_daemon(op, **fields):
            return {"ev": "error", "message": "Unknown command: " + op}

        monkeypatch.setattr(app, "request", old_daemon)
        settings = SettingsScreen()
        await app.push_screen(settings)
        await pilot.pause()
        assert settings.preferences is None
        assert any("Unknown command: get_preferences" in item for item in notices)
        assert app.is_running
        prefs = {
            "likes": [],
            "dislikes": [],
            "romance": [],
            "limits": [],
            "image": {"extra_tags": [], "blocked_tags": []},
        }
        editor = PreferenceListScreen("likes", prefs)
        await app.push_screen(editor)
        editor.items.append("keep this")
        editor.dirty = True
        await editor.action_save()
        assert editor.dirty and editor.items == ["keep this"]
        assert any("Unknown command: set_preferences" in item for item in notices)
        await editor.reset_confirmed("yes")
        assert editor.items == ["keep this"] and app.is_running
        assert any("Unknown command: reset_preferences" in item for item in notices)


async def test_preferences_save_button_and_discard(tmp_path, monkeypatch):
    from textual.widgets import Button, Static

    from shiori.tui.screens import EditModal, PreferenceListScreen

    async with messenger(tmp_path, monkeypatch) as (app, pilot, _ops, *_):
        settings = SettingsScreen()
        await app.push_screen(settings)
        await pilot.pause()
        # Every config control shares one value column.
        controls = [row.children[1] for row in settings.query(".setting")]
        assert len({control.content_region.x for control in controls}) == 1
        settings.query_one("#pref-likes", Button).press()
        await wait_until(pilot, lambda: isinstance(app.screen, PreferenceListScreen))
        editor = app.screen
        editor.items.append("saved with enter")
        editor.dirty = True
        save = editor.query_one("#save-preferences", Button)
        state = editor.query_one("#preference-state", Static)
        # on_mount fills the list, writes this status line, then focuses the list. Under load that
        # can land after our focus(), so wait for the status line before moving focus.
        await wait_until(pilot, lambda: bool(str(state.render())))
        save.focus()
        await wait_until(pilot, lambda: app.focused is save)
        await pilot.press("enter")
        await wait_until(pilot, lambda: not editor.dirty)
        editor.items.append("unsaved")
        editor.dirty = True
        await pilot.press("escape")
        await wait_until(pilot, lambda: isinstance(app.screen, EditModal))
        await pilot.press("escape")
        assert app.screen is editor and editor.dirty
        await pilot.press("escape")
        await wait_until(pilot, lambda: isinstance(app.screen, EditModal))
        app.screen.query_one("#save", Button).press()
        await wait_until(pilot, lambda: app.screen is settings)
        await wait_until(
            pilot, lambda: "saved with enter" in str(settings.query_one("#pref-likes", Button).label)
        )
        assert "unsaved" not in str(settings.query_one("#pref-likes", Button).label)


def test_asset_cache_keys_include_mtime_and_size(tmp_path):
    import os

    from shiori.tui.appearance import asset_pixels

    path = tmp_path / "face.png"
    Image.new("RGB", (80, 120), "red").save(path)
    first, _ = asset_pixels((path,), (40, 40))
    again, _ = asset_pixels((path,), (40, 40))
    small, _ = asset_pixels((path,), (20, 20))
    assert again is first and small.size != first.size
    mtime = path.stat().st_mtime_ns
    Image.new("RGB", (80, 120), "blue").save(path)
    os.utime(path, ns=(mtime + 1_000_000, mtime + 1_000_000))
    updated, _ = asset_pixels((path,), (40, 40))
    assert updated.getpixel((0, 0)) != first.getpixel((0, 0))


async def test_no_face_and_typing_camera_states(tmp_path, monkeypatch):
    assert not hasattr(tui_widgets, "FaceIcon")
    async with messenger(tmp_path, monkeypatch) as (app, _pilot, *_):
        assert not app.chat.query(".group-heading, .speaker, .timestamp, .receipt")
        assert app.typing_row.parent is app.chat
        assert app.chat.children[-1] is app.typing_row
        for what in ("thinking", "typing"):
            await app.handle_event({"ev": "typing", "on": True, "what": what})
            frames = set()
            for _ in range(6):
                app.typing_row.animate_dots()
                frames.add(str(app.typing_row.render()))
            # Each dot hops in turn: three distinct frames per cycle.
            assert len(frames) == 3 and app.typing_row.display
            assert all(len(frame.split()) == 3 for frame in frames)
        await app.handle_event({"ev": "typing", "on": True, "what": "taking a photo"})
        assert str(app.typing_row.render()) == "[taking a pic]"
        await app.handle_event({"ev": "image_progress", "pct": 40})
        assert str(app.typing_row.render()) == "[taking a pic]"
        await app.handle_event({"ev": "typing", "on": False})
        assert not app.typing_row.display and app.photo_pct is None


@pytest.mark.parametrize("reading_history", [False, True])
async def test_autoscroll_after_late_growing_photo(tmp_path, monkeypatch, reading_history):
    started, release = Event(), Event()

    def delayed_thumbnail(*args, **kwargs):
        started.set()
        assert release.wait(15)
        return Image.new("RGB", (80, 120), "grey")

    original_load = Photo.load_image

    async def grow_after_loading(photo):
        await original_load(photo)
        if photo.is_mounted:
            photo.query_one(".photo-frame").styles.height = 32

    monkeypatch.setattr(tui_widgets, "thumbnail", delayed_thumbnail)
    monkeypatch.setattr(Photo, "load_image", grow_after_loading)
    now = time.time()
    initial = [{"id": i, "ts": now + i * 130, "role": "her", "text": f"Message {i}"} for i in range(1, 25)]
    try:
        async with messenger(tmp_path, monkeypatch, initial=initial) as (app, pilot, *_):
            await wait_until(pilot, lambda: app.typing_what == "typing" and len(app.chat.query(Bubble)) == 24)
            await app.handle_event({"ev": "typing", "on": False})
            await pilot.pause()
            app.chat.scroll_to(y=app.chat.max_scroll_y - 2, animate=False)
            await pilot.pause()
            assert app.chat.near_bottom
            await app.handle_event(
                {
                    "ev": "message",
                    "msg": {
                        "id": 25,
                        "ts": now + 25 * 130,
                        "role": "her",
                        "text": "Here is a photo",
                        "image": {"path": "delayed.png", "spice": 0},
                    },
                }
            )
            await wait_until(pilot, started.is_set)
            if reading_history:
                app.chat.scroll_to(y=app.chat.scroll_y - 12, animate=False)
                await pilot.pause()
            old_y = app.chat.scroll_y
            release.set()
            photo = app.chat.query_one(Photo)
            await wait_until(pilot, lambda: photo.loaded)
            await pilot.pause()
            if reading_history:
                assert app.chat.scroll_y == old_y
                await app.handle_event(
                    {
                        "ev": "message",
                        "msg": {"id": 26, "ts": now + 26 * 130, "role": "her", "text": "Another thought"},
                    }
                )
                await pilot.pause()
                assert app.chat.scroll_y == old_y and app.new_messages_hint.display
                await pilot.click("#new-messages")
            else:
                assert app.chat.is_vertical_scroll_end
                app.chat.scroll_to(y=app.chat.scroll_y - 12, animate=False)
                await pilot.pause()
                await pilot.press("end")
            await pilot.pause()
            assert app.chat.is_vertical_scroll_end and not app.new_messages_hint.display
    finally:
        release.set()


def r5_screenshot(app, name, tmp_path):
    target = tmp_path / "ui_r5"
    target.mkdir(parents=True, exist_ok=True)
    app.save_screenshot(f"{name}.svg", path=str(target))
    return target / f"{name}.svg"


async def test_photos_outside_chat_viewport_load_only_when_visible(tmp_path, monkeypatch):
    calls = []

    def record_thumbnail(path, *args, **kwargs):
        calls.append(path)
        return Image.new("RGB", (80, 120), "grey")

    monkeypatch.setattr(tui_widgets, "thumbnail", record_thumbnail)
    now = time.time()
    initial = [
        {
            "id": i,
            "ts": now + i,
            "role": "her",
            "text": str(i),
            "image": {"path": f"photo-{i}.png", "spice": 0},
        }
        for i in range(1, 21)
    ]
    async with messenger(tmp_path, monkeypatch, initial=initial) as (app, pilot, *_):
        await pilot.pause(0.4)
        assert 0 < len(calls) < 10
        first = app.chat.query_one("#msg-1 Photo", Photo)
        assert not first.loaded
        app.chat.scroll_to_widget(first, animate=False)
        await wait_until(pilot, lambda: first.loaded)
        assert "photo-1.png" in calls


async def test_short_chat_and_staged_history_unread_hint(tmp_path, monkeypatch):
    async with messenger(tmp_path, monkeypatch) as (app, pilot, *_):
        await app.handle_event({"ev": "typing", "on": False})
        await pilot.pause()
        assert app.chat.near_bottom
        await app.handle_event(
            {"ev": "message", "msg": {"id": 2, "ts": time.time(), "role": "her", "text": "Still here"}}
        )
        await pilot.pause()
        assert not app.new_messages_hint.display
        # Reading an older, staged window must not jump when either role sends.
        app.newer_messages = [{"id": 3, "ts": time.time(), "role": "her", "text": "Later"}]
        for role, ident in (("her", 4), ("user", 5)):
            await app.handle_event(
                {"ev": "message", "msg": {"id": ident, "ts": time.time(), "role": role, "text": "New"}}
            )
            assert app.messages[-1]["id"] == 2 and app.new_messages_hint.display
        await pilot.press("end")
        await pilot.pause()
        assert app.messages[-1]["id"] == 5 and not app.newer_messages
        assert not app.new_messages_hint.display


@pytest.mark.parametrize("no_color", [False, True])
async def test_transparent_uses_terminal_default_in_rendered_cells(tmp_path, monkeypatch, no_color):
    if no_color:
        monkeypatch.setenv("NO_COLOR", "1")
    else:
        monkeypatch.delenv("NO_COLOR", raising=False)
    async with messenger(tmp_path, monkeypatch) as (app, pilot, *_):
        app.cfg.data["tui"]["background"] = "transparent"
        app.apply_look()
        await pilot.pause()
        assert app.native_ansi_color
        strips = app.screen._compositor.render_strips()
        backgrounds = [
            segment.style.bgcolor
            for strip in strips
            for segment in strip
            if segment.style and segment.style.bgcolor
        ]
        assert backgrounds and all(color.is_default for color in backgrounds)
        app.cfg.data["tui"]["background"] = "solid"
        app.apply_look()
        await pilot.pause()
        assert not app.native_ansi_color


async def test_default_config_is_ready_before_mount(tmp_path, monkeypatch):
    cfg = config.Config(copy.deepcopy(config.DEFAULTS))
    cfg.data["companion"]["home_dir"] = str(tmp_path)
    loads = []

    def load_config():
        loads.append(True)
        return cfg

    monkeypatch.setattr(config, "load_config", load_config)
    app = ShioriApp(
        cfg=None,
        socket_path=tmp_path / "missing.sock",
        preferences_path=tmp_path / "prefs.json",
        thumb_dir=tmp_path / "thumbs",
    )
    assert app.cfg is cfg and len(loads) == 1
    async with app.run_test():
        assert app.is_running and len(loads) == 1
        assert not app.query("FaceIcon")


@pytest.mark.parametrize("error", [Image.DecompressionBombError, RuntimeError])
async def test_decode_exceptions_fall_back_without_worker_crash(tmp_path, monkeypatch, error):
    from shiori.tui.appearance import asset_pixels

    monkeypatch.setattr(config, "CONFIG_DIR", tmp_path / "config")
    monkeypatch.setattr(config, "CONFIG_FILE", tmp_path / "config/config.toml")
    monkeypatch.setattr(config, "DATA_DIR", tmp_path / "data")
    daemon_cfg = config.Config(copy.deepcopy(config.DEFAULTS))
    daemon_cfg.data["companion"]["home_dir"] = str(tmp_path / "home")
    home = tmp_path / "home"
    home.mkdir()
    path = home / "face.png"
    path.write_bytes(b"fake image")

    def broken(*args, **kwargs):
        raise error("decode failed")

    monkeypatch.setattr(Image, "open", broken)
    assert asset_pixels((path,), (64, 64)) is None
    async with messenger(tmp_path, monkeypatch, persisted_cfg=daemon_cfg) as (app, pilot, _ops, *_):
        photo = Photo({"path": str(path), "spice": 0})
        await app.chat.mount(photo, before=app.typing_row)
        await wait_until(pilot, lambda: photo.loaded)
        assert "Photo unavailable" in str(photo.query_one(".photo-label").render())
        assert not hasattr(photo, "_visibility_timer")


async def test_appending_message_preserves_existing_bubbles(tmp_path, monkeypatch):
    async with messenger(tmp_path, monkeypatch) as (app, _pilot, *_):
        before = list(app.chat.query(Bubble))
        await app.handle_event(
            {
                "ev": "message",
                "msg": {"id": 2, "ts": time.time(), "role": "her", "text": "another line", "image": None},
            }
        )
        after = list(app.chat.query(Bubble))
        assert len(after) == len(before) + 1
        assert all(old is new for old, new in zip(before, after, strict=False))


async def test_photo_visibility_has_no_per_photo_timers(tmp_path, monkeypatch):
    path = tmp_path / "photo.png"
    Image.new("RGB", (40, 40), "pink").save(path)
    async with messenger(tmp_path, monkeypatch) as (app, pilot, *_):
        photo = Photo({"path": str(path), "spice": 0})
        await app.chat.mount(photo, before=app.typing_row)
        await wait_until(pilot, lambda: photo.loaded)
        assert not hasattr(photo, "_visibility_timer")
        waiting = Photo({"path": str(path), "spice": 0})
        monkeypatch.setattr(waiting, "load_visible", lambda: None)
        await app.chat.mount(waiting, before=app.typing_row)
        assert not hasattr(waiting, "_visibility_timer")
        await waiting.remove()


async def test_separators_grouping_and_system_lines(tmp_path, monkeypatch):
    from datetime import timedelta

    now = datetime.now().replace(hour=12, minute=0, second=0, microsecond=0)
    dates = [
        now - timedelta(days=1),
        now - timedelta(days=1, seconds=-20),
        now - timedelta(days=1, hours=-2),
        now,
        now.replace(year=now.year - 1),
    ]
    rows = [
        {"id": i + 1, "ts": stamp.timestamp(), "role": "her", "text": f"Line {i}"}
        for i, stamp in enumerate(dates)
    ]
    rows.append({"id": 6, "ts": now.timestamp(), "role": "system", "text": "Chat restored"})
    async with messenger(tmp_path, monkeypatch, initial=rows) as (app, _pilot, *_):
        assert str(app.chat.query_one("#msg-1 .day").render()) == "Yesterday, 12:00"
        assert not app.chat.query_one("#msg-2").query(".day")
        assert str(app.chat.query_one("#msg-3 .day").render()) == "Yesterday, 14:00"
        assert str(app.chat.query_one("#msg-4 .day").render()) == "Today, 12:00"
        assert str(now.year - 1) in str(app.chat.query_one("#msg-5 .day").render())
        system = app.chat.query_one("#msg-6")
        assert not system.query(".bubble")
        assert str(system.query_one(".system-line").render()) == "Chat restored"


@pytest.mark.parametrize("size", [(160, 48), (100, 40)])
async def test_fitted_bubbles_photo_controls_and_width_stability(tmp_path, monkeypatch, size):
    from textual_image.widget import Image as ImageWidget

    path = tmp_path / "portrait.png"
    Image.new("RGB", (240, 360), "grey").save(path)
    now = time.time()
    rows = [
        {"id": 1, "ts": now, "role": "user", "text": "a long question " * 30},
        {"id": 2, "ts": now + 1, "role": "her", "text": "Short."},
        {"id": 3, "ts": now + 2, "role": "her", "text": "For you", "image": {"path": str(path), "spice": 2}},
    ]
    async with messenger(tmp_path, monkeypatch, initial=rows, size=size) as (app, pilot, *_):
        photo = app.chat.query_one(Photo)
        # The fixture sends typing immediately after welcome; let its layout settle
        # before targeting a one-row overlay with the mouse.
        await wait_until(pilot, lambda: photo.loaded and app.typing_what == "typing")
        await pilot.pause()
        for ident in (1, 2):
            row = app.chat.query_one(f"#msg-{ident}")
            bubble = row.query_one(".message-text")
            assert bubble.region.width <= row.region.width * 0.7
            assert bubble.region.right == row.region.right if ident == 1 else bubble.region.x == row.region.x
        # Text, 1 cell of padding and the half-block pill edge on each side.
        assert app.chat.query_one("#msg-2 .message-text").region.width == len("Short.") + 4
        text = app.chat.query_one("#msg-3 .message-text")
        assert photo.region.bottom == text.region.y
        assert photo.region.width == photo.query_one(ImageWidget).region.width + 4
        show, hide = photo.query_one(".photo-show"), photo.query_one(".photo-hide")
        assert show.display and not hide.display
        assert abs(show.region.center[0] - photo.region.center[0]) <= 1
        assert abs(show.region.center[1] - photo.region.center[1]) <= 1
        assert await pilot.click(show)
        await wait_until(pilot, lambda: photo.loaded and not photo.blurred)
        assert not show.display and hide.display
        assert app.screen is app.screen_stack[0]
        frame = photo.query_one(".photo-frame").region
        # The corner button sits inside the picture, at the top-right of the frame.
        assert hide.region.right == frame.right and hide.region.y == frame.y
        await pilot.click(hide)
        await wait_until(pilot, lambda: photo.loaded and photo.blurred)
        photo.focus()
        await pilot.press("enter")
        await wait_until(pilot, lambda: photo.loaded and not photo.blurred)
        await pilot.press("h")
        await wait_until(pilot, lambda: photo.loaded and photo.blurred)
        await app.set_blur(False)
        await wait_until(pilot, lambda: photo.loaded and not photo.blurred)
        await app.set_blur(True)
        await wait_until(pilot, lambda: photo.loaded and photo.blurred)
        app.composer.focus()
        width = app.query_one("#conversation").region.width
        app.composer.load_text("/")
        await pilot.pause()
        assert app.commands_open and app.query_one("#conversation").region.width == width
        app.close_commands()
        app.action_sidebar()
        await pilot.pause()
        assert app.sidebar.display == (size[0] >= 110)
        if size[0] >= 110:
            assert app.query_one("#conversation").region.width < width
            app.action_sidebar()
            await pilot.pause()
            assert app.query_one("#conversation").region.width == width
        await pilot.resize_terminal(110, 40)
        if not app.sidebar_manual:
            app.action_sidebar()
        await pilot.pause()
        assert app.sidebar.display


async def test_history_prepend_keeps_visible_message_and_scrollbar_drag(tmp_path, monkeypatch):
    rows = [{"id": i, "ts": time.time() + i, "role": "her", "text": f"Line {i}"} for i in range(61, 161)]
    async with messenger(tmp_path, monkeypatch, initial=rows) as (app, pilot, *_):
        await app.handle_event({"ev": "typing", "on": False})
        app.chat.scroll_to(y=12, animate=False)
        await pilot.pause()
        visible = next(row for row in app.chat.query(Bubble) if row.region.bottom > app.chat.content_region.y)
        ident, offset = visible.id, visible.region.y
        older = [
            {"id": i, "ts": rows[0]["ts"] - 60 + i, "role": "her", "text": f"Older {i}"} for i in range(1, 61)
        ]
        await app.handle_event({"ev": "history", "messages": older})
        await pilot.pause()
        assert app.chat.query_one(f"#{ident}").region.y == offset
        bar = app.chat.vertical_scrollbar
        # Grab the actual thumb and move it using the normal Textual mouse path.
        thumb_y = round(bar.position / bar.window_virtual_size * bar.region.height)
        await pilot.mouse_down(bar, offset=(0, thumb_y))
        await pilot.hover(bar, offset=(0, min(bar.region.height - 1, thumb_y + 5)))
        await pilot.pause(0.2)
        grabbed_y = app.chat.scroll_y
        await app.tick()
        assert app.chat.scroll_y == grabbed_y
        await pilot.mouse_up(bar, offset=(0, min(bar.region.height - 1, thumb_y + 5)))
        await pilot.pause()
        assert app.chat.scroll_y > 12


async def test_message_replaces_typing_in_batch_and_stops_animation(tmp_path, monkeypatch):
    async with messenger(tmp_path, monkeypatch) as (app, pilot, *_):
        await pilot.pause(0.2)
        before = list(app.chat.query(Bubble))
        await app.handle_event(
            {"ev": "message", "msg": {"id": 2, "ts": time.time(), "role": "her", "text": "Here I am"}}
        )
        await pilot.pause()
        assert not app.typing_row.display and app.typing_what == ""
        assert app.chat.children[-1] is app.typing_row
        assert next(iter(app.chat.query(Bubble))) is before[0]
        frame = app.typing_row.frame
        await pilot.pause(0.4)
        assert app.typing_row.frame == frame
        assert app.chat.near_bottom


async def test_tile_and_viewer_controls_follow_picture(tmp_path, monkeypatch):
    from textual_image.widget import Image as ImageWidget

    path = tmp_path / "tile.png"
    Image.new("RGB", (160, 240), "grey").save(path)
    async with messenger(tmp_path, monkeypatch, size=(160, 48)) as (app, pilot, *_):
        tile = Photo({"path": str(path), "spice": 2}, tile=True)
        tile.styles.width = 60
        await app.chat.mount(tile, before=app.typing_row)
        await wait_until(pilot, lambda: tile.loaded, timeout=10)
        await pilot.pause()
        assert tile.has_class("tile") and tile.region.height == 18
        image = tile.query_one(ImageWidget)
        assert image.region.width < tile.region.width
        assert abs(image.region.center[0] - tile.region.center[0]) <= 1
        await tile.set_blurred(False)
        await wait_until(pilot, lambda: tile.loaded and not tile.blurred, timeout=10)
        await pilot.pause()
        # Re-query inside the wait: a reload can remount the controls, leaving old references stale.
        await wait_until(
            pilot,
            lambda: tile.query_one(".photo-hide").region.right == tile.query_one(ImageWidget).region.right,
            timeout=10,
        )
        hide = tile.query_one(".photo-hide")
        assert hide.region.right == tile.query_one(ImageWidget).region.right
        assert hide.region.y == tile.query_one(ImageWidget).region.y
        await tile.action_view()
        await pilot.pause()
        assert isinstance(app.screen, ImageViewer)
        full = app.screen.query_one(Photo)
        await wait_until(pilot, lambda: full.loaded, timeout=10)
        await pilot.pause()
        assert full.full and full.region.height > 18
        await wait_until(
            pilot,
            lambda: full.query_one(".photo-hide").region.right == full.query_one(ImageWidget).region.right,
            timeout=10,
        )
        hide = full.query_one(".photo-hide")
        image = full.query_one(ImageWidget)
        assert hide.region.right == image.region.right and hide.region.y == image.region.y
        await full.action_hide()
        await wait_until(pilot, lambda: full.loaded and full.blurred, timeout=10)
        await full.action_view()
        await wait_until(pilot, lambda: full.loaded and not full.blurred, timeout=10)
        assert isinstance(app.screen, ImageViewer)


async def test_full_transcript_stages_new_messages_without_moving_reader(tmp_path, monkeypatch):
    rows = [{"id": i, "ts": time.time() + i, "role": "her", "text": f"Message {i}"} for i in range(1, 301)]
    async with messenger(tmp_path, monkeypatch, initial=rows) as (app, pilot, *_):
        app.chat.scroll_to(y=80, animate=False)
        await pilot.pause()
        before, old_y = list(app.chat.query(Bubble)), app.chat.scroll_y
        for i in range(301, 304):
            await app.handle_event(
                {"ev": "message", "msg": {"id": i, "ts": time.time() + i, "role": "her", "text": "Later"}}
            )
        await app.tick()
        await pilot.pause()
        assert app.chat.scroll_y == old_y
        assert list(app.chat.query(Bubble)) == before and len(before) == 300
        assert app.new_messages_hint.display
        await app.action_latest()
        await pilot.pause()
        assert app.messages[-1]["id"] == 303 and len(app.chat.query(Bubble)) == 300
        assert app.chat.is_vertical_scroll_end


async def test_up_arrow_edits_last_message_and_resends(tmp_path, monkeypatch):
    async with messenger(tmp_path, monkeypatch) as (app, pilot, ops, writers, emit):
        app.composer.insert("helo")
        await pilot.press("enter")
        await wait_until(pilot, lambda: any(m["text"] == "helo" for m in app.messages))
        app.composer.focus()
        await pilot.press("up")
        assert app.editing_id is not None and app.composer.text == "helo"
        await pilot.press("escape")
        assert app.editing_id is None and app.composer.text == ""
        await pilot.press("up")
        app.composer.load_text("hello")
        await pilot.press("enter")
        await wait_until(pilot, lambda: any(op["op"] == "edit_last" for op in ops))
        assert [op["text"] for op in ops if op["op"] == "edit_last"] == ["hello"]
        assert app.editing_id is None and app.composer.text == ""
        edited = next(m for m in app.messages if m["text"] == "helo")
        await emit(writers[0], {"ev": "edited", "id": edited["id"], "text": "hello"})
        await wait_until(pilot, lambda: any(b.msg["text"] == "hello" for b in app.query(Bubble)))


async def test_ctrl_p_does_not_crash_on_the_slash_command_table(tmp_path, monkeypatch):
    # The app's own slash commands must not be mistaken for Textual command-palette providers.
    async with messenger(tmp_path, monkeypatch) as (app, pilot, *_):
        await pilot.press("ctrl+p")
        await pilot.pause()
        assert app.is_running and app._exception is None


async def test_a_fast_burst_of_keys_is_sent_whole(tmp_path, monkeypatch):
    # Keys that arrive together (dictation tools, xdotool, a quick typist) must reach the box
    # before Enter sends it.
    from textual import events

    async with messenger(tmp_path, monkeypatch) as (app, pilot, ops, *_):
        app.composer.focus()
        await pilot.pause()
        for char in "hi shiori":
            app.post_message(events.Key(char if char != " " else "space", char))
        app.post_message(events.Key("enter", "\r"))
        await wait_until(pilot, lambda: any(op["op"] == "send" for op in ops))
        assert [op["text"] for op in ops if op["op"] == "send"] == ["hi shiori"]
        assert app.composer.text == ""


async def test_typing_while_a_message_is_sent_is_kept(tmp_path, monkeypatch):
    async with messenger(tmp_path, monkeypatch) as (app, pilot, ops, *_):
        app.composer.load_text("first")
        sent = asyncio.Event()
        original = app.submit_text

        async def slow_submit(text):
            app.composer.insert("second")  # he keeps typing while the first one goes out
            sent.set()
            return await original(text)

        app.submit_text = slow_submit
        await pilot.press("enter")
        await asyncio.wait_for(sent.wait(), 5)
        await wait_until(pilot, lambda: any(op["op"] == "send" for op in ops))
        await pilot.pause()
        assert app.composer.text == "second"


async def test_a_failed_send_puts_the_text_back(tmp_path, monkeypatch):
    async with messenger(tmp_path, monkeypatch) as (app, pilot, *_):
        app.composer.load_text("/remember")  # usage error: nothing is sent
        await pilot.press("enter")
        await pilot.pause()
        assert app.composer.text.strip() == "/remember"


@pytest.mark.parametrize(
    ("missing", "expected"),
    [
        ({"ollama_down": True, "names": []}, "ollama serve"),
        ({"ollama_down": False, "names": ["qwen3.5:2b"]}, "qwen3.5:2b"),
        ({"ollama_down": False, "names": ["hf.co/x/y:Q4"], "labels": ["Y 12B"]}, "Y 12B"),
        ({"ollama_down": False, "names": []}, None),
    ],
)
async def test_welcome_warns_about_missing_models(tmp_path, monkeypatch, missing, expected):
    async with messenger(tmp_path, monkeypatch) as (app, _pilot, *_):
        shown = []
        app.notify = lambda message, **kwargs: shown.append(message)
        app.warn_missing_models(missing)
        assert (expected in shown[0]) if expected else shown == []
