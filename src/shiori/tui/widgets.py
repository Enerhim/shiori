"""Chat, privacy-aware photos, and compact live status widgets."""

from __future__ import annotations

import asyncio
import hashlib
import logging
import re
import tempfile
import weakref
from datetime import datetime
from functools import lru_cache
from pathlib import Path

from PIL import Image as PILImage
from PIL import ImageFilter, ImageOps
from rich.style import Style
from rich.text import Text
from textual import events
from textual._border import BORDER_CHARS
from textual.binding import Binding
from textual.containers import Vertical, VerticalScroll
from textual.message import Message
from textual.widget import Widget
from textual.widgets import Button, Static, TextArea
from textual_image._terminal import get_cell_size
from textual_image.widget import Image

from .appearance import asset_pixels
from .typed import ShioriNode

# Bubbles use the `inner` border. Its stock quarter-block corners line up into a plain
# rectangle; blank corners cut a half-cell notch instead, so bubbles read as rounded.
# Nothing else in the app (or in Textual's own widgets) uses `inner`.
BORDER_CHARS["inner"] = ((" ", "▄", " "), ("▐", " ", "▌"), (" ", "▀", " "))

log = logging.getLogger(__name__)

_INLINE = re.compile(
    r"`([^`\n]+)`|\*\*(?=\S)(.+?)(?<=\S)\*\*|~~(?=\S)(.+?)(?<=\S)~~|"
    r"(?<!\*)\*(?!\*|\s)(.+?)(?<=\S)\*(?!\*)|"
    r"(?<!\w)_(?!\s)(.+?)(?<=\S)_(?!\w)"
)


@lru_cache(maxsize=1024)
def inline_text(text: str, raised: str) -> Text:
    """Small inline formatter; plain Text never interprets Rich markup."""
    result = Text()
    end = 0
    for match in _INLINE.finditer(text):
        result.append(text[end : match.start()])
        group = match.lastindex or 0
        content = match.group(group)
        if group == 1:
            result.append(content, Style(bgcolor=raised))
        else:
            part = inline_text(content, raised).copy()
            part.stylize({2: "bold", 3: "strike", 4: "italic", 5: "italic"}[group])
            result.append_text(part)
        end = match.end()
    result.append(text[end:])
    return result


def thumbnail(path: str, blurred: bool, cache_dir: Path, *, full: bool = False) -> PILImage.Image:
    """Decode and cache a detached RGB thumbnail (call from a thread)."""
    source = Path(path)
    key = hashlib.sha256(f"v2:{source}:{source.stat().st_mtime_ns}:{blurred}:{full}".encode()).hexdigest()
    cache_dir.mkdir(parents=True, exist_ok=True)
    target = cache_dir / f"{key}.png"
    if target.exists():
        with PILImage.open(target) as image:
            return image.convert("RGB")
    with PILImage.open(source) as image:
        result = ImageOps.exif_transpose(image).convert("RGB")
        result.thumbnail((1800, 1800) if full else (360, 520))
        if blurred:
            result = result.filter(ImageFilter.GaussianBlur(24))
        with tempfile.NamedTemporaryFile(dir=cache_dir, suffix=".png", delete=False) as temporary:
            temporary_path = Path(temporary.name)
        try:
            result.save(temporary_path)
            temporary_path.replace(target)
        finally:
            temporary_path.unlink(missing_ok=True)
        return result


class ChatLog(ShioriNode, VerticalScroll):
    """Native scrolling, with one coalesced visibility pass for the whole log."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._visibility_pending = False

    def on_mount(self) -> None:
        self.watch(self, "scroll_y", self.scrolled, init=False)
        self.watch(self, "virtual_size", self.check_photos, init=False)
        self.check_photos()

    @property
    def near_bottom(self) -> bool:
        return self.max_scroll_y == 0 or self.max_scroll_y - self.scroll_y <= 2

    def follow_latest(self) -> None:
        if self.near_bottom and not self.is_vertical_scrollbar_grabbed:
            self.anchor()

    def scrolled(self, old: float, new: float) -> None:
        self.check_photos()
        if hasattr(self.app, "new_messages_hint") and self.near_bottom and not self.app.newer_messages:
            self.app.new_messages_hint.display = False
        if hasattr(self.app, "chat"):
            self.app.chat_scrolled(old, new)

    def check_photos(self, *args) -> None:
        if not self._visibility_pending:
            self._visibility_pending = True
            self.call_after_refresh(self.load_visible_photos)

    def load_visible_photos(self) -> None:
        self._visibility_pending = False
        for photo in self.query(Photo):
            photo.load_visible()

    def on_resize(self) -> None:
        self.check_photos()


class BubbleText(ShioriNode, Static):
    """Fitted text fill; no borders to steal space from wrapped content."""


class TypingBubble(BubbleText):
    def __init__(self, **kwargs):
        super().__init__("", markup=False, classes="bubble typing-bubble", **kwargs)
        self.what = ""
        self.frame = 0
        self.animation = None
        self.speaker_name = ""

    def on_mount(self) -> None:
        self.animation = self.set_interval(0.15, self.animate_dots, pause=True)

    def animate_dots(self) -> None:
        self.frame += 1
        self.draw_activity()

    def draw_activity(self) -> None:
        camera = self.what in {"taking a photo", "taking a pic", "camera"}
        if camera:
            self.update("[taking a pic]")
        else:
            # Three square dots bounce in a wave: each one hops up for two frames of six.
            dots = " ".join("▘" if (self.frame - 2 * dot) % 6 < 2 else "▖" for dot in range(3))
            self.update((f"{self.speaker_name} is typing  " if self.speaker_name else "") + dots)

    def update_activity(self, what: str, pct=None, frame=None) -> None:
        if what == self.what:
            return
        self.what = what
        self.display = bool(what)
        if self.animation:
            if what and what not in {"taking a photo", "taking a pic", "camera"}:
                self.animation.resume()
            else:
                self.animation.pause()
        self.draw_activity()


class Composer(ShioriNode, TextArea):
    BINDINGS = [
        Binding("enter", "submit", "Send"),  # handled in _on_key; listed for the key help
        Binding("ctrl+j", "newline", "Newline", priority=True),
        Binding("shift+enter", "newline", "Newline", priority=True),
        Binding("up", "suggest(-1)", show=False, priority=True),
        Binding("down", "suggest(1)", show=False, priority=True),
        Binding("tab", "complete", show=False, priority=True),
        Binding("escape", "dismiss", show=False, priority=True),
    ]

    class Submitted(Message):
        def __init__(self, text: str):
            super().__init__()
            self.text = text

    async def _on_key(self, event: events.Key) -> None:
        # Enter sends. It is handled here, in key order, rather than as a priority binding:
        # a priority binding runs before the characters typed just ahead of it reach the box,
        # so a fast burst (dictation, xdotool, a quick typist) lost its last letters.
        if event.key == "enter":
            event.stop()
            event.prevent_default()
            self.action_submit()
            return
        await super()._on_key(event)

    def action_submit(self) -> None:
        if self.app.commands_open:
            line = self.app.submits_on_enter()
            if not line:
                self.app.complete_suggestion()
                return
            self.load_text(line)
        text = self.text.strip()
        if text:
            self.app.close_commands()
            self.post_message(self.Submitted(text))

    def action_suggest(self, delta: int) -> None:
        if self.app.commands_open:
            self.app.move_command(delta)
        elif delta < 0 and not self.text and self.app.start_edit():
            pass  # Up on an empty box edits his last message
        elif delta < 0:
            self.action_cursor_up()
        else:
            self.action_cursor_down()

    def action_complete(self) -> None:
        if self.app.commands_open:
            self.app.complete_suggestion()
        else:
            self.screen.focus_next()

    def action_dismiss(self) -> None:
        if self.app.editing_id is not None and not self.app.commands_open:
            self.app.cancel_edit(clear=True)
        else:
            self.app.close_commands()

    def action_newline(self) -> None:
        self.insert("\n")

    def action_paste(self) -> None:
        # Ctrl+V reads the system clipboard, so copied images become [Image #n].
        self.run_worker(self.app.paste_clipboard(), group="paste")

    async def _on_paste(self, event: events.Paste) -> None:
        # Terminal paste or a file dropped on the window: file paths become attachments.
        if self.app.paste_files(event.text):
            event.prevent_default()


# Scroll containers that already run the shared photo-visibility watcher.
_WATCHED_VIEWPORTS: weakref.WeakSet[Widget] = weakref.WeakSet()


# textual_image picks the renderer through a class keyword its type hints do not declare.
class PhotoImage(Image, Renderable=Image._Renderable):  # pyright: ignore[reportGeneralTypeIssues, reportCallIssue]
    """The picture inside a Photo; its own layout pass places the overlay controls."""

    def on_resize(self) -> None:
        # The picture often settles a layout pass after the Photo itself, with no Photo resize to follow.
        photo = next((node for node in self.ancestors if isinstance(node, Photo)), None)
        if photo is not None:
            photo.call_after_refresh(photo.position_controls)


class PhotoControl(ShioriNode, Button, can_focus=False):
    """Mouse controls keep focus on the photo, avoiding focus-driven scrolling."""


class Photo(ShioriNode, Vertical, can_focus=True):
    """Lazily decoded picture with privacy controls on a separate overlay layer."""

    BINDINGS = [("enter", "view", "Reveal / view"), ("h", "hide", "Hide photo")]

    def __init__(
        self,
        row: dict,
        *,
        blur: bool = True,
        full: bool = False,
        tile: bool = False,
        candidates: tuple[Path, ...] = (),
        **kwargs,
    ):
        super().__init__(**kwargs)
        self.row = row
        self.blurred = blur and int(row.get("spice", 0)) >= 2
        self.full, self.tile = full, tile
        self.set_class(tile, "tile")
        self.set_class(full, "full")
        self.loaded = False
        self._image_loading = False
        self.candidates = candidates
        self._source_version = 0
        self._picture_width = 22
        self._warned = False

    def get_content_width(self, container, viewport) -> int:
        if not self.full and not self.tile:
            return self._picture_width
        return super().get_content_width(container, viewport)

    def compose(self):
        with Vertical(classes="photo-frame"):
            yield Static("Loading photo…", classes="photo-label", markup=False)
            yield PhotoControl("\uf06e Show", classes="photo-show")
            yield PhotoControl("\uf070", classes="photo-hide")
        if self.tile:
            yield Static(self.footer_text(), classes="photo-footer", markup=False)

    def footer_text(self) -> str:
        stamp = datetime.fromtimestamp(float(self.row.get("ts", 0))).strftime("%H:%M")
        return f"{'♥' if self.row.get('favorite') else '♡'}  spice {self.row.get('spice', 0)}  {stamp}"

    def update_footer(self) -> None:
        if self.tile:
            self.query_one(".photo-footer", Static).update(self.footer_text())

    def on_mount(self) -> None:
        self.update_controls()
        if self.id == "avatar":
            self._image_loading = True
            self.run_worker(self.load_image(), exclusive=True, group="photo")
        else:
            self.call_after_refresh(self.load_visible)
            # Utility screens share one scroll watcher too; tiles never poll.
            viewport = next(
                (parent for parent in self.ancestors if isinstance(parent, VerticalScroll)), self.screen
            )
            if not isinstance(viewport, ChatLog) and viewport not in _WATCHED_VIEWPORTS:
                _WATCHED_VIEWPORTS.add(viewport)
                pending = False

                def check(*args):
                    nonlocal pending
                    if pending:
                        return
                    pending = True

                    def load():
                        nonlocal pending
                        pending = False
                        for photo in viewport.query(Photo):
                            photo.load_visible()

                    viewport.call_after_refresh(load)

                for name in ("scroll_y", "virtual_size"):
                    viewport.watch(viewport, name, check, init=False)

    def on_show(self) -> None:
        self.call_after_refresh(self.load_visible)

    def on_resize(self) -> None:
        self.call_after_refresh(self.load_visible)
        self.call_after_refresh(self.position_controls)

    def position_controls(self) -> None:
        if not self.is_mounted or not self.query(".photo-frame"):
            return
        frame = self.query_one(".photo-frame")
        picture = next(iter(self.query(Image)), None)
        box = picture.region if picture and picture.region else frame.content_region
        left, top = box.x - frame.content_region.x, box.y - frame.content_region.y
        show, hide = self.query_one(".photo-show"), self.query_one(".photo-hide")
        if show.display:
            show.styles.offset = (
                left + max(0, (box.width - show.outer_size.width) // 2),
                top + max(0, (box.height - show.outer_size.height) // 2),
            )
        if hide.display:
            hide.styles.offset = (left + max(0, box.width - hide.outer_size.width), top)

    def load_visible(self) -> None:
        if not self.is_attached:  # removed before a queued after-refresh callback ran
            return
        viewport = next(
            (parent for parent in self.ancestors if isinstance(parent, VerticalScroll)), self.screen
        )
        if (
            not self.loaded
            and not self._image_loading
            and self.is_on_screen
            and self.region.overlaps(viewport.region)
        ):
            self._image_loading = True
            self.run_worker(self.load_image(), exclusive=True, group="photo")

    def update_controls(self) -> None:
        self.set_class(self.blurred, "blurred")
        self.query_one(".photo-show").display = self.blurred
        self.query_one(".photo-hide").display = not self.blurred and int(self.row.get("spice", 0)) >= 2
        self.call_after_refresh(self.position_controls)

    async def set_blurred(self, value: bool) -> None:
        value = value and int(self.row.get("spice", 0)) >= 2
        if self.blurred == value:
            return
        self.blurred = value
        self._source_version += 1
        self.loaded = False
        # Remove revealed pixels immediately when concealing an offscreen image.
        await self.query(Image).remove()
        self.update_controls()
        self._image_loading = False
        self.load_visible()

    def set_candidates(self, candidates: tuple[Path, ...]) -> None:
        self.candidates = candidates
        self._source_version += 1
        self.loaded = False
        self._image_loading = True
        self.run_worker(self.load_image(), exclusive=True, group="photo")

    async def load_image(self) -> None:
        version = self._source_version
        try:
            blurred = self.blurred
            if self.candidates:
                result = await asyncio.to_thread(asset_pixels, self.candidates, (360, 520))
                if result is None:
                    raise OSError("no portrait available")
                pixels, path = result
            else:
                pixels = await asyncio.to_thread(
                    thumbnail, self.row["path"], blurred, self.app.thumb_dir, full=self.full
                )
                path = self.row["path"]
            if not self.is_mounted or blurred != self.blurred or version != self._source_version:
                return
            viewport = next((parent for parent in self.ancestors if isinstance(parent, ChatLog)), None)
            if viewport:
                viewport.follow_latest()
            self.row["path"] = str(path)
            self.display = True
            cell = get_cell_size()
            self._picture_width = max(1, round(pixels.width / pixels.height * 18 * cell.height / cell.width))
            self.refresh(layout=True)
            await self.query(Image).remove()
            self.query_one(".photo-label").display = False
            picture = PhotoImage(pixels, classes="photo-image")
            await self.query_one(".photo-frame").mount(picture, before=0)
            self.update_controls()
            self.loaded = True
        except Exception as exc:
            if not self._warned:
                log.warning("Could not load photo %s: %s", self.row.get("path"), exc)
                self._warned = True
            if not self.is_mounted or version != self._source_version:
                return
            label = self.query_one(".photo-label", Static)
            missing = isinstance(exc, FileNotFoundError)
            await self.query(Image).remove()
            self.set_class(missing, "deleted")
            label.update("photo deleted" if missing else "Photo unavailable")
            label.display = True
            self.query_one(".photo-show").display = False
            self.query_one(".photo-hide").display = False
            if self.id == "avatar":
                self.display = False
            self.loaded = True
        finally:
            if version == self._source_version:
                self._image_loading = False

    async def action_view(self) -> None:
        if self.tile:
            from .screens import ImageViewer

            self.app.push_screen(ImageViewer(self.row))
        elif self.blurred:
            await self.set_blurred(False)
        elif not self.full:
            from .screens import ImageViewer

            self.app.push_screen(ImageViewer(self.row))

    async def action_hide(self) -> None:
        await self.set_blurred(True)

    async def on_button_pressed(self, event: Button.Pressed) -> None:
        event.stop()
        self.focus()
        if event.button.has_class("photo-show"):
            await self.set_blurred(False)
        else:
            await self.action_hide()

    async def on_click(self, event: events.Click) -> None:
        event.stop()
        # Button clicks are handled by Button.Pressed, once.
        if not isinstance(event.widget, Button):
            self.focus()
            if not self.tile or event.chain >= 2:
                await self.action_view()


class Bubble(ShioriNode, Vertical):
    """One message; its photo and text occupy separate fitted bubbles."""

    def __init__(
        self,
        msg: dict,
        *,
        grouped: bool = False,
        day: str = "",
        group_last: bool = True,
        blur: bool = True,
        name: str = "Shiori",
    ):
        super().__init__(classes=f"bubble-row {msg['role']}", id=f"msg-{msg['id']}")
        self.msg, self.grouped, self.day, self.blur_photo = msg, grouped, day, blur
        self.speaker_name = name
        self.set_class(not grouped and not day, "turn-start")

    def compose(self):
        if self.day:
            yield Static(self.day, classes="day", markup=False)
        if self.msg["role"] == "system":
            if self.msg.get("kind") in {"rp_start", "rp_end"}:
                meta = self.msg.get("meta") or {}
                ended = self.msg["kind"] == "rp_end"
                with Vertical(classes="scene-separator"):
                    yield Static(
                        (
                            "Scene ended: "
                            if ended
                            else "Continued: "
                            if self.msg.get("text") == "Continued"
                            else ""
                        )
                        + str(meta.get("title", "Role-play")),
                        classes="scene-title",
                        markup=False,
                    )
                    if not ended:
                        yield Static(str(meta.get("character", "")), classes="scene-character", markup=False)
                    yield Static(
                        inline_text(
                            str(meta.get("summary" if ended else "user_pov", "")), self.app.palette.raised
                        ).copy(),
                        classes="scene-description",
                        markup=False,
                    )
                return
            yield Static(self.msg.get("text") or "", classes="system-line", markup=False)
            return
        if self.msg["role"] == "her" and not self.grouped:
            yield Static(self.speaker_name, classes="bubble-name", markup=False)
        if self.msg.get("image"):
            with Vertical(classes="bubble-line"):
                yield Photo(self.msg["image"], blur=self.blur_photo, classes="photo-bubble")
        if self.msg.get("text"):
            mine = " mine" if self.msg["role"] == "user" else ""
            with Vertical(classes="bubble-line"):
                yield BubbleText(
                    inline_text(self.msg["text"], self.app.palette.raised).copy(),
                    classes="bubble message-text" + mine,
                    markup=False,
                )
