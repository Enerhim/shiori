"""Regression coverage for gallery, completion, formatting, and photo grounding."""

import ast
import asyncio
import inspect
import logging
import textwrap
import threading
import time
from datetime import datetime, timedelta
from pathlib import Path
from unittest.mock import AsyncMock

import pytest
from PIL import Image

from shiori import persona
from shiori.tui import attach
from shiori.tui.app import ShioriApp
from shiori.tui.screens import GalleryScreen, ImageViewer
from shiori.tui.widgets import Photo, inline_text
from test_chat import engine
from test_daemon import operation, service
from test_tui_look import look_messenger


def test_command_registry_matches_dispatch():
    tree = ast.parse(textwrap.dedent(inspect.getsource(ShioriApp.submit_text)))
    handled = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Compare) and isinstance(node.left, ast.Name) and node.left.id == "command":
            value = ast.literal_eval(node.comparators[0])
            handled.update(value if isinstance(value, set) else [value])
    assert set(ShioriApp.SLASH_COMMANDS) == {"/" + command for command in handled}
    assert all(
        description and isinstance(hint, str) for description, hint in ShioriApp.SLASH_COMMANDS.values()
    )


@pytest.mark.parametrize("op", ["gallery", "hello"])
async def test_missing_images_are_pruned_before_delivery(service, tmp_path, op):
    existing = tmp_path / "exists.png"
    existing.touch()
    good = service.db.add_image(str(existing), "", "", 0, {}, 1)
    missing = service.db.add_image(str(tmp_path / "missing.png"), "", "", 0, {}, 2)
    msg = service.db.add_message("her", "look", image_id=missing)
    reply = await operation(service, op)
    assert service.db.get_image(missing) is None
    assert service.db.get_message(msg["id"])["image_id"] is None
    assert service.db.get_image(good) is not None
    if op == "gallery":
        assert [image["id"] for image in reply["images"]] == [good]
    else:
        assert (reply.get("history") or reply.get("messages"))[0]["image"] is None


async def test_paths_order_hidden_cache_and_thread(tmp_path):
    (tmp_path / "z directory").mkdir()
    (tmp_path / "a.txt").touch()
    (tmp_path / ".secret").touch()
    completer = attach.PathCompleter()
    main_thread = threading.get_ident()
    scan = completer.scan
    calls = []

    def checked(directory):
        calls.append(directory)
        assert threading.get_ident() != main_thread
        return scan(directory)

    completer.scan = checked
    prefix = str(tmp_path) + "/"
    assert await completer.matches(prefix) == [prefix + "z directory/", prefix + "a.txt"]
    assert await completer.matches(prefix + ".") == [prefix + ".secret"]
    assert len(calls) == 1
    assert attach.completion_token('hello @"a b/c" tail', 13) == (6, 14, "a b/c")


async def test_path_popup_keys_cursor_and_quoted_directories(tmp_path, monkeypatch):
    directory = tmp_path / "with spaces"
    directory.mkdir()
    (directory / "file.txt").touch()
    async with look_messenger(tmp_path, monkeypatch) as (app, pilot):
        app.composer.insert("see @" + str(tmp_path) + "/with")
        await pilot.pause(0.2)
        assert app.commands_open
        await pilot.press("enter")
        await pilot.pause(0.2)
        assert app.composer.text == f'see @"{directory}/"'
        assert app.commands_open and app.command_matches == [str(directory / "file.txt")]
        assert not any(op["op"] == "send" for op in app.operations)
        await pilot.press("tab")
        await pilot.pause(0.2)
        assert app.composer.text == f'see @"{directory}/file.txt" '
        assert not app.commands_open
        app.composer.load_text("@" + str(tmp_path) + "/")
        app.composer.move_cursor((0, len(app.composer.text)))
        await pilot.pause(0.2)
        assert app.commands_open
        await pilot.press("down", "up", "escape")
        assert not app.commands_open


async def test_gallery_geometry_clicks_and_in_place_changes(tmp_path, monkeypatch):
    async with look_messenger(tmp_path, monkeypatch, size=(140, 44)) as (app, pilot):
        path = app.photo_rows[0]["path"]
        now = datetime.now()
        app.photo_rows = [
            {
                "id": i + 1,
                "path": path,
                "spice": 2,
                "favorite": False,
                "ts": (now - timedelta(days=i // 6, minutes=i)).timestamp(),
            }
            for i in range(13)
        ]
        gallery = GalleryScreen()
        await app.push_screen(gallery)
        await pilot.pause(0.3)
        photos = list(gallery.query(Photo))
        assert photos[0].parent.columns == 4
        gallery.action_move(2)
        await pilot.press("down")
        assert gallery.index == 5  # short row chooses its nearest column
        await pilot.press("down")
        assert gallery.index == 7  # next day's first row
        await pilot.press("up")
        assert gallery.index == 5
        gallery.action_move(-5)
        await pilot.pause()
        await pilot.click(photos[1], offset=(2, 2))
        assert app.focused is photos[1] and photos[1].blurred
        await pilot.press("f")
        await pilot.pause()
        assert list(gallery.query(Photo)) == photos
        assert app.focused is photos[1] and "♥" in photos[1].footer_text()
        await pilot.press("enter")
        await pilot.pause()
        assert isinstance(app.screen, ImageViewer)
        await pilot.press("f", "escape")
        await pilot.pause()
        assert not photos[1].row["favorite"] and "♡" in photos[1].footer_text()
        await gallery.delete_row(photos[1].row["id"])
        await pilot.pause()
        assert gallery.index == 1 and app.focused is photos[2]
        assert list(gallery.query(Photo)) == [photos[0], *photos[2:]]
        gallery.action_move(-1)
        await pilot.press("up")
        assert gallery.index == 0
        await pilot.press("tab")
        assert gallery.favorites
        await pilot.press("tab")
        assert not gallery.favorites
        assert sum(op["op"] == "gallery" for op in app.operations) == 3


async def test_missing_photo_is_one_muted_line(tmp_path, monkeypatch, caplog):
    async with look_messenger(tmp_path, monkeypatch) as (app, pilot):
        app.photo_rows = [{"id": 1, "path": str(tmp_path / "gone.png"), "spice": 2}]
        await app.push_screen(GalleryScreen())
        await pilot.pause(0.3)
        photo = app.screen.query_one(Photo)
        assert photo.has_class("deleted") and photo.region.height == 1
        assert photo.query_one(".photo-label").render().plain == "photo deleted"
        await photo.load_image()
        warnings = [record for record in caplog.records if "Could not load photo" in record.message]
        assert len(warnings) == 1 and warnings[0].exc_info is None


def test_inline_styles_literal_markup_unmatched_and_cache():
    source = "**bold** *italic* _also_ `code [red]` ~~gone~~ [blue] **open"
    rendered = inline_text(source, "#112233")
    assert rendered.plain == "bold italic also code [red] gone [blue] **open"
    assert inline_text(source, "#112233") is rendered
    styles = [span.style for span in rendered.spans]
    assert "bold" in styles and "italic" in styles and "strike" in styles
    assert any(getattr(style, "bgcolor", None) for style in styles)


async def test_sent_photo_caption_is_background_and_preserves_meta(engine, tmp_path):
    chat, events = engine
    path = tmp_path / "actual.png"
    Image.new("RGB", (8, 8), "blue").save(path)
    image_id = chat.db.add_image(str(path), "", "", 0, {}, 1)
    chat.images.make_photo.return_value = chat.db.get_image(image_id)
    started, release = asyncio.Event(), asyncio.Event()

    async def caption(encoded):
        assert not chat.llm.gpu_lock.locked()
        assert encoded
        started.set()
        await release.wait()
        return "A blue picture."

    chat.llm.caption_image = caption
    assert await asyncio.wait_for(
        chat._photo(persona.PicRequest(0, "requested scene"), chat._revision, proactive=False), 1
    )
    assert any(event["ev"] == "message" for event in events)
    await asyncio.wait_for(started.wait(), 1)
    message = chat.db.last_message("her")
    assert "pic_seen" not in message["meta"]
    release.set()
    await asyncio.gather(*list(chat._background))
    message = chat.db.get_message(message["id"])
    assert message["meta"] == {"pic_desc": "requested scene", "pic_spice": 0, "pic_seen": "A blue picture."}
    history = persona._history_to_messages(chat.cfg, [message])
    assert (
        "[photo you sent him: requested scene | how it actually came out: A blue picture.]"
        in history[0]["content"]
    )
    await chat.close()


async def test_gallery_show_double_click_and_favourite_filter_removal(tmp_path, monkeypatch):
    async with look_messenger(tmp_path, monkeypatch) as (app, pilot):
        for row in app.photo_rows:
            row.update(spice=2, favorite=True)
        gallery = GalleryScreen()
        await app.push_screen(gallery)
        await pilot.pause(0.2)
        photo = gallery.query_one(Photo)
        await pilot.click(photo.query_one(".photo-show"))
        await pilot.pause(0.2)
        assert not photo.blurred and app.screen is gallery
        await pilot.click(photo, offset=(2, 2), times=2)
        await pilot.pause()
        assert isinstance(app.screen, ImageViewer)
        await pilot.press("escape", "tab")
        await pilot.pause()
        photos = list(gallery.query(Photo))
        gallery.action_move(1)
        await pilot.press("enter", "f", "escape")
        await pilot.pause()
        assert len(gallery.query(Photo)) == len(photos) - 1
        assert gallery.index == 1 and app.focused is photos[2]
        await pilot.press("d")
        await pilot.click("#save")
        await pilot.pause(0.2)
        assert gallery.index == 1 and app.focused is photos[3]
        assert any(op["op"] == "image_delete" for op in app.operations)


async def test_path_limit_and_tilde_is_preserved(tmp_path, monkeypatch):
    for i in range(20):
        (tmp_path / f"file{i:02}.txt").touch()
    expanduser = Path.expanduser
    monkeypatch.setattr(Path, "expanduser", lambda path: tmp_path if str(path) == "~" else expanduser(path))
    assert await attach.PathCompleter().matches("~/") == [f"~/file{i:02}.txt" for i in range(12)]
