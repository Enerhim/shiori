"""Palette-backed terminal backgrounds with cached, segment-level compositing."""

from __future__ import annotations

import logging
from functools import lru_cache
from pathlib import Path
from threading import RLock
from typing import cast

from PIL import Image, ImageOps
from rich.cells import cell_len
from rich.segment import Segment
from rich.style import Style
from textual import events
from textual._compositor import Compositor
from textual.color import Color
from textual.screen import Screen
from textual.strip import Strip
from textual.widgets import Static

from .palette import BACKGROUND_STYLES, DEFAULT_PALETTE, Palette
from .typed import ShioriNode

# Retained for the app import while the three workers' changes are integrated.
WALLPAPERS = BACKGROUND_STYLES
_asset_lock = RLock()
log = logging.getLogger(__name__)


@lru_cache(maxsize=96)
def _asset(path: str, mtime: int, size: tuple[int, int]) -> Image.Image:
    with Image.open(path) as source:
        image = ImageOps.exif_transpose(source)
        if image.mode in ("RGBA", "LA", "P"):
            image = image.convert("RGBA")
            result = Image.new("RGB", image.size, DEFAULT_PALETTE.bg)
            result.paste(image, mask=image.getchannel("A"))
        else:
            result = image.convert("RGB")
        result.thumbnail(size, Image.Resampling.LANCZOS)
        return result


def asset_pixels(paths: tuple[Path, ...], size: tuple[int, int]):
    """Read shared face assets in a worker, skipping corrupt candidates."""
    for path in paths:
        try:
            with _asset_lock:
                pixels = _asset(str(path), path.stat().st_mtime_ns, size)
            return pixels, path
        except FileNotFoundError:
            continue  # optional assets (mood portraits, avatar) may simply not exist
        except Exception:
            log.warning("Could not load asset %s", path, exc_info=True)
    return None


@lru_cache(maxsize=512)
def _background_row(y: int, width: int, height: int, palette: Palette) -> Strip:
    """The palette is part of the key, so live edits cannot reuse stale colours."""
    if palette.style == "gradient":
        color = (
            Color.parse(palette.gradient_top)
            .blend(Color.parse(palette.gradient_bottom), y / max(1, height - 1))
            .hex
        )
        return Strip([Segment(" " * width, Style(bgcolor=color))], width)
    line = " " * width
    if palette.style == "hearts" and y % 6 == 1:
        offset = (y // 6 % 2) * 9
        line = "".join("♥" if x % 18 == offset else " " for x in range(width))
    return Strip([Segment(line, Style(color=palette.border, bgcolor=palette.bg))], width)


class Wallpaper(ShioriNode, Static):
    """Procedural backgrounds only; solid and transparent have no overlay work."""

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.palette = DEFAULT_PALETTE
        self.mode = "solid"

    def configure(self, palette: Palette | str, accent: str = "", path: str = "") -> None:
        # The old app passes (mode, accent, path). Ignore its removed image path;
        # the integration version passes the Palette directly.
        self.palette = palette if isinstance(palette, Palette) else self.app.palette
        self.mode = self.palette.style
        self.refresh()

    async def persist_fallback(self) -> None:
        """Compatibility with the app's former image-wallpaper retry hook."""

    def on_resize(self, event: events.Resize) -> None:
        self.refresh()

    def render_line(self, y: int) -> Strip:
        return _background_row(
            y,
            self.size.width or self.screen.size.width or 1,
            self.size.height or self.screen.size.height or 1,
            self.palette,
        )


def _matches_background(style: Style | None, base: tuple[int, int, int]) -> bool:
    bg = style.bgcolor if style else None
    return bool(bg and not bg.is_default and bg.get_truecolor() == base)


# Keep input strips alive with cached output to make identity keys safe.
# Bounded storage also prevents a long scrolling session retaining old frames.
_painted_strips: dict[tuple, tuple[Strip, Strip]] = {}


def _paint_strip(
    strip: Strip, x: int, y: int, width: int, height: int, palette: Palette, no_color: bool
) -> Strip:
    key = (id(strip), x, y, width, height, palette, no_color)
    if cached := _painted_strips.get(key):
        return cached[1]
    row = _background_row(y, width, height, palette)
    background = next(iter(row)).style or Style()
    if no_color:
        from textual.filter import monochrome_style

        background = monochrome_style(background)
    base = Color.parse(palette.bg).rgb
    # A gradient is constant across the row. Preserve entire segments, links,
    # controls and glyph widths rather than allocating a segment per character.
    plain_row = palette.style == "gradient" or y % 6 != 1
    segments = []
    column = x
    for text, style, control in strip:
        if control or not _matches_background(style, base):
            segments.append(Segment(text, style, control))
        elif plain_row or text.strip():
            segments.append(Segment(text, (style or Style()) + Style(bgcolor=background.bgcolor)))
        else:
            # Only hearts rows need individual cells. Wide characters retain
            # their width, and only actual blank cells acquire a pattern glyph.
            for char in text:
                heart = char == " " and column % 18 == (y // 6 % 2) * 9
                segments.append(
                    Segment(
                        "♥" if heart else char,
                        (style or Style()) + (background if heart else Style(bgcolor=background.bgcolor)),
                    )
                )
                column += cell_len(char)
            continue
        if not control:
            column += cell_len(text)
    painted = Strip(segments, strip.cell_length).simplify()
    if len(_painted_strips) >= 8192:
        _painted_strips.clear()
    _painted_strips[key] = (strip, painted)
    return painted


class WallpaperCompositor(Compositor):
    def __init__(self, screen):
        super().__init__()
        self.screen = screen

    def _render_chops(self, crop, is_rendered_line):
        chops = super()._render_chops(crop, is_rendered_line)
        palette = self.screen.app.palette
        if palette.style not in {"gradient", "hearts"}:
            return chops
        width, height = self.screen.size
        for y, line in enumerate(chops):
            if not line or not is_rendered_line(y):
                continue
            for x, strip in line.items():
                if strip is not None:
                    # The compositor hands out plain dicts, typed as read-only mappings.
                    cast("dict[int, Strip | None]", line)[x] = _paint_strip(
                        strip, x, y, width, height, palette, self.screen.app.no_color
                    )
        return chops


class ChatScreen(ShioriNode, Screen):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self._compositor = WallpaperCompositor(self)


def apply_look(app) -> None:
    """App integration point: ShioriApp.apply_look delegates here after merging."""
    app.install_palette()
    palette = app.palette
    app.ansi_color = True if palette.style == "transparent" else None
    wallpaper = app.screen_stack[0].query_one(Wallpaper)
    wallpaper.configure(palette)
    wallpaper.display = palette.style in {"gradient", "hearts"}
    app.set_class(palette.style in {"gradient", "hearts"}, "wallpaper-active")
    app.set_class(palette.style == "transparent", "terminal-transparent")
    app.refresh_css(animate=False)
    for screen in app.screen_stack:
        if refresh := getattr(screen, "refresh_palette", None):
            refresh()
        screen.refresh()
    if hasattr(app, "header"):
        app.update_header()
        app.sidebar.update_state(app.state)
        if app.commands_open:
            app.render_commands()
