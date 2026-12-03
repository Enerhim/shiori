"""Pictures and files he shares: @path references, pasted [Image #n] placeholders, captions."""

import asyncio
import shutil
from pathlib import Path

import pytest
from PIL import Image

from shiori import persona, shared
from shiori.protocol import msg_to_wire
from shiori.tui import attach
from test_chat import engine, finish


def make_image(path: Path, mode: str = "RGB", fmt: str | None = None, **save) -> Path:
    colour = (200, 40, 90, 128) if mode == "RGBA" else (200, 40, 90)
    Image.new(mode, (64, 40), colour).save(path, fmt, **save)
    return path


@pytest.mark.parametrize(
    "name,kind",
    [
        ("a.PNG", "Image"),
        ("b.heic", "Image"),
        ("c.svg", "Image"),
        ("d.mkv", "Video"),
        ("e.mp3", "Audio"),
        ("f.pdf", "PDF"),
        ("g.docx", "Document"),
        ("h.py", "Text"),
        ("i.zip", "Archive"),
        ("j.weird", "File"),
    ],
)
def test_kind_of(name, kind):
    assert shared.kind_of(Path(name)) == kind


@pytest.mark.parametrize(
    "name,mode,expected",
    [
        ("photo.webp", "RGB", ".jpg"),
        ("pic.bmp", "RGB", ".jpg"),
        ("pic.tiff", "RGB", ".jpg"),
        ("clear.png", "RGBA", ".png"),
        ("anim.gif", "RGB", ".jpg"),
        ("pic.avif", "RGB", ".jpg"),
    ],
)
def test_import_image_converts_to_a_format_the_tui_shows(tmp_path, name, mode, expected):
    src = make_image(tmp_path / name, mode)
    out = shared.import_image(src, tmp_path / "home" / "shared")
    assert out.suffix == expected and out.parent.parent == tmp_path / "home" / "shared"
    with Image.open(out) as img:
        assert img.size == (64, 40)
    assert src.exists()  # his original is untouched


def test_import_heic_and_svg(tmp_path):
    from pillow_heif import from_pillow

    heif = from_pillow(Image.new("RGB", (64, 40), (10, 200, 30)))
    heif.save(tmp_path / "phone.heic")
    assert shared.import_image(tmp_path / "phone.heic", tmp_path / "out").suffix == ".jpg"
    if shutil.which("rsvg-convert"):
        (tmp_path / "logo.svg").write_text(
            '<svg xmlns="http://www.w3.org/2000/svg" width="20" height="10">'
            '<rect width="20" height="10" fill="red"/></svg>'
        )
        assert shared.import_image(tmp_path / "logo.svg", tmp_path / "out").exists()


def test_collect_attaches_only_placeholders_still_in_the_text(tmp_path):
    one, two = make_image(tmp_path / "1.png"), make_image(tmp_path / "2.png")
    text, attachments, missing = attach.collect("look [Image #2] cute right", {1: one, 2: two})
    assert text == "look cute right"
    assert attachments == [{"path": str(two), "source": "paste"}] and missing == []


def test_collect_at_paths_in_order_and_unknown_paths_stay_text(tmp_path):
    spaced = make_image(tmp_path / "my pic.png")
    video = tmp_path / "clip.mp4"
    video.write_bytes(b"0")
    text, attachments, missing = attach.collect(f'see @"{spaced}" and @{video} plus @~/nope.png @someone', {})
    assert [a["path"] for a in attachments] == [str(spaced), str(video)]
    assert all(a["source"] == "path" for a in attachments)
    assert text == "see and plus @~/nope.png @someone"
    assert missing == ["~/nope.png"]


def test_collect_leaves_plain_text_untouched():
    assert attach.collect("hi   there  [Image #9]", {}) == ("hi   there  [Image #9]", [], [])


def test_dropped_paths_and_tokens(tmp_path):
    img = make_image(tmp_path / "x y.png")
    assert attach.resolve(f"'{img}'") == img
    assert attach.resolve("file://" + str(img).replace(" ", "%20")) == img
    assert attach.resolve(str(tmp_path / "missing.png")) is None
    assert attach.at_token(img) == f'@"{img}"'


def test_upload_note_tells_her_what_he_shared():
    note = persona.upload_note({"kind": "Image", "source": "paste", "caption": "a grey cat on a desk"})
    assert "uploaded an image" in note and "a grey cat on a desk" in note
    note = persona.upload_note(
        {"kind": "Image", "source": "path", "original": "~/Pictures/cat.png", "caption": ""}
    )
    assert "~/Pictures/cat.png" in note and "couldn't make it out" in note
    note = persona.upload_note(
        {"kind": "Text", "source": "path", "original": "~/todo.md", "excerpt": "buy milk"}
    )
    assert "buy milk" in note
    assert "can't open it" in persona.upload_note({"kind": "PDF", "source": "path", "name": "cv.pdf"})
    assert "under 18" in persona.upload_note(
        {"kind": "Image", "source": "path", "caption": "a child playing"}
    )


@pytest.mark.asyncio
async def test_shared_image_is_copied_captioned_shown_and_described(engine, tmp_path):
    chat, events = engine
    captions = []

    async def caption_image(encoded):
        captions.append(encoded)
        await asyncio.sleep(0.05)  # the reply must wait for this
        return "a grey   cat on a desk"

    chat.llm.caption_image = caption_image
    src = make_image(tmp_path / "cat.webp")
    await chat.on_user_message("meet my cat", [{"path": str(src), "source": "path"}])
    await finish(chat)

    shown = [e["msg"] for e in events if e["ev"] == "message" and e["msg"]["role"] == "user"]
    assert shown[0]["image"]["shared"] and shown[0]["image"]["id"] is None and shown[0]["image"]["spice"] == 0
    copy = Path(shown[0]["image"]["path"])
    assert copy.is_file() and copy.is_relative_to(chat.cfg.home_dir / "shared") and copy.suffix == ".jpg"
    assert shown[1]["text"] == "meet my cat"
    assert len(captions) == 1
    prompt_user = [m["content"] for m in chat.llm.calls[0] if m["role"] == "user"][-1]
    assert "a grey cat on a desk" in prompt_user and "uploaded an image" in prompt_user
    row = chat.db.recent_messages()[0]
    assert msg_to_wire(row)["image"]["path"] == str(copy)
    assert chat.db.list_images() == []  # not in her gallery
    await chat.close()


@pytest.mark.asyncio
async def test_non_image_file_shows_a_label_not_a_photo(engine, tmp_path):
    chat, events = engine
    doc = tmp_path / "notes.md"
    doc.write_text("remember to sleep")
    await chat.on_user_message("", [{"path": str(doc), "source": "path"}])
    await finish(chat)
    msg = next(e["msg"] for e in events if e["ev"] == "message" and e["msg"]["role"] == "user")
    assert msg["text"] == "[Text] notes.md" and msg["image"] is None
    assert any("remember to sleep" in m["content"] for m in chat.llm.calls[0] if m["role"] == "user")
    await chat.close()


@pytest.mark.asyncio
async def test_missing_file_reports_and_sends_nothing(engine, tmp_path):
    chat, events = engine
    await chat.on_user_message("", [{"path": str(tmp_path / "gone.png"), "source": "paste"}])
    assert any(e["ev"] == "error" and "gone.png" in e["message"] for e in events)
    assert chat.db.recent_messages() == [] and chat._reply_task is None
    await chat.close()


@pytest.mark.skipif(not shutil.which("ffmpeg"), reason="ffmpeg not installed")
def test_video_frame_payload(tmp_path):
    import subprocess

    clip = tmp_path / "clip.mp4"
    subprocess.run(
        [
            "ffmpeg",
            "-v",
            "error",
            "-f",
            "lavfi",
            "-i",
            "testsrc=size=64x48:rate=5",
            "-t",
            "2",
            "-pix_fmt",
            "yuv420p",
            str(clip),
        ],
        check=True,
        timeout=60,
    )
    assert shared.video_frame_payload(clip)
    assert shared.video_frame_payload(tmp_path / "missing.mp4") is None


# ---- TUI ---------------------------------------------------------------------------------

from test_tui import messenger, wait_until  # noqa: E402


async def test_tui_paste_drop_and_send_only_kept_placeholders(tmp_path, monkeypatch):
    one, two = make_image(tmp_path / "one.png"), make_image(tmp_path / "two.png")
    clipboard = iter([("image", one), ("image", two)])

    async def fake_read(paste_dir):
        return next(clipboard)

    monkeypatch.setattr(attach, "read_clipboard", fake_read)
    doc = tmp_path / "plan.pdf"
    doc.write_bytes(b"%PDF")
    async with messenger(tmp_path, monkeypatch) as (app, pilot, ops, *_):
        app.composer.focus()
        await pilot.press("ctrl+v")
        await wait_until(pilot, lambda: "[Image #1]" in app.composer.text)
        await pilot.press("ctrl+v")
        await wait_until(pilot, lambda: "[Image #2]" in app.composer.text)
        assert app.paste_files(str(doc)) and f"@{doc}" in app.composer.text
        assert not app.paste_files("just some words")
        # He deletes the first placeholder: only image 2 and the PDF go out.
        app.composer.load_text(app.composer.text.replace("[Image #1]", "") + "look")
        await pilot.press("enter")
        await wait_until(pilot, lambda: any(op["op"] == "send" for op in ops))
        sent = next(op for op in ops if op["op"] == "send")
        assert sent["text"] == "look"
        assert sent["attachments"] == [
            {"path": str(two), "source": "paste"},
            {"path": str(doc), "source": "path"},
        ]
        assert app.pasted == {} and app.composer.text == ""


async def test_tui_shared_photo_is_a_bubble_on_his_side(tmp_path, monkeypatch):
    from shiori.tui.widgets import Bubble, Photo

    img = make_image(tmp_path / "cat.png")
    history = [
        {
            "id": 5,
            "ts": __import__("time").time(),
            "role": "user",
            "text": "",
            "seen": True,
            "image": {"id": None, "path": str(img), "spice": 0, "shared": True},
        }
    ]
    async with messenger(tmp_path, monkeypatch, initial=history) as (app, _pilot, *_):
        bubble = app.query_one(Bubble)
        photo = bubble.query_one(Photo)
        assert "user" in bubble.classes and not photo.blurred
        assert photo.region.right > app.chat.region.width // 2  # right-hand side


@pytest.mark.asyncio
async def test_image_attached_while_editing_follows_the_edited_message(engine, tmp_path):
    chat, events = engine

    async def caption_image(encoded):
        return "a grey cat"

    chat.llm.caption_image = caption_image
    await chat.on_user_message("look at this")
    await finish(chat)
    edited = chat.db.last_message("user")
    src = make_image(tmp_path / "cat.png")
    await chat.edit_last("look at my cat", [{"path": str(src), "source": "paste"}])
    await finish(chat)
    users = [r for r in chat.db.recent_messages() if r["role"] == "user"]
    assert next(r["text"] for r in users) == "look at my cat" and users[0]["id"] == edited["id"]
    assert len(users) == 2 and users[1]["id"] > edited["id"]
    assert msg_to_wire(users[1])["image"]["shared"]
    assert {"ev": "edited", "id": edited["id"], "text": "look at my cat"} in events
    await chat.close()
