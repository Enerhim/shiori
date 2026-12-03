"""Look contracts, app-integration handoff, and reproducible visual fixtures."""

from __future__ import annotations

import copy
import os
import time
from contextlib import asynccontextmanager
from datetime import datetime, timedelta
from pathlib import Path

import pytest
from PIL import Image, ImageDraw
from rich.segment import Segment
from rich.style import Style
from textual._compositor import Compositor
from textual.geometry import Region
from textual.strip import Strip
from textual.widgets import Button, Input, Static

from shiori import config
from shiori.tui.app import ShioriApp
from shiori.tui.appearance import Wallpaper, _background_row, _paint_strip, apply_look
from shiori.tui.palette import (
    ACCENTS,
    BACKGROUND_STYLES,
    DEFAULT_PALETTE,
    GRADIENTS,
    SOLIDS,
    palette_from_config,
    theme_variables,
)
from shiori.tui.phrases import ACTIVITY_PHRASES, activity_phrase
from shiori.tui.screens import (
    ActivityRow,
    ColourChip,
    EditModal,
    GalleryGrid,
    GalleryScreen,
    HelpScreen,
    ImageViewer,
    MemoriesScreen,
    PreferenceListScreen,
    SettingsScreen,
    WipeChatModal,
    WorldScreen,
)
from shiori.tui.widgets import Photo

PREFERENCES = {
    "likes": ["Rain on the windows", "Quiet evenings", "Sharing music"],
    "dislikes": ["Being rushed"],
    "romance": ["Teasing"],
    "limits": ["Respect boundaries"],
    "image": {"extra_tags": ["soft light"], "blocked_tags": ["watermark"]},
}


class LookApp(ShioriApp):
    CSS_PATH = [Path(__file__).resolve().parents[1] / "src/shiori/tui" / css for css in ShioriApp.CSS_PATH]
    # This is the exact handoff for app.py, which belongs to the chat worker.
    apply_look = apply_look

    def __init__(self, *args, photo_rows=(), **kwargs):
        super().__init__(*args, **kwargs)
        self.operations = []
        self.photo_rows = list(photo_rows)
        self.preferences = copy.deepcopy(PREFERENCES)

    async def listen(self):
        pass

    async def request(self, op, **fields):
        self.operations.append({"op": op, **fields})
        if op == "set":
            self.cfg.set(fields["section"], fields["key"], fields["value"])
            return {"ev": "ok"}
        if op in {"get_preferences", "set_preferences", "reset_preferences"}:
            if op == "set_preferences":
                self.preferences = fields
            elif op == "reset_preferences":
                self.preferences = copy.deepcopy(PREFERENCES)
            return {"ev": "preferences", **self.preferences}
        if op == "gallery":
            return {
                "images": [
                    row for row in self.photo_rows if not fields.get("favorites") or row.get("favorite")
                ]
            }
        if op == "memories":
            return {
                "memories": [
                    {
                        "id": 1,
                        "category": "likes",
                        "importance": 4,
                        "text": "He likes the sound of rain while he works.",
                        "pinned": True,
                    },
                    {
                        "id": 2,
                        "category": "life",
                        "importance": 3,
                        "text": "We listen to music after dinner.",
                        "pinned": False,
                    },
                ]
            }
        if op == "world":
            now = time.time()
            return {
                "room": "/private/home/secret-room.md",
                "current": {"activity": "shell", "detail": "/private/history.txt", "since": now - 125},
                "log": [
                    {"activity": key, "ts": now - 600 - i * 300, "detail": "/private/files/secret.txt"}
                    for i, key in enumerate(("commits", "edits", "music", "gallery"))
                ],
            }
        return {"ev": "ok"}


@asynccontextmanager
async def look_messenger(tmp_path, monkeypatch, size=(100, 40)):
    monkeypatch.delenv("NO_COLOR", raising=False)
    # Headless SVGs cannot embed Kitty's out-of-band image payloads. The
    # half-cell renderer uses the same image geometry and exports actual pixels.
    from textual_image.widget import HalfcellImage

    from shiori.tui import widgets as tui_widgets

    monkeypatch.setattr(tui_widgets, "Image", HalfcellImage)
    monkeypatch.setattr(config, "CONFIG_DIR", tmp_path / "config")
    monkeypatch.setattr(config, "CONFIG_FILE", tmp_path / "config/config.toml")
    monkeypatch.setattr(config, "DATA_DIR", tmp_path / "data")
    cfg = config.Config(copy.deepcopy(config.DEFAULTS))
    home = tmp_path / "home"
    home.mkdir(exist_ok=True)
    cfg.data["companion"]["home_dir"] = str(home)
    Image.new("RGB", (32, 32), "grey").save(home / "face.png")
    photo_rows = []
    today = datetime.now().replace(hour=12, minute=0, second=0, microsecond=0)
    for i, days in enumerate((1, 0, 2, 0, 1, 0)):
        path = tmp_path / f"photo-{i}.png"
        image = Image.new("RGB", (240, 160), (40 + i * 15, 55, 90))
        draw = ImageDraw.Draw(image)
        draw.ellipse((120, 15, 190, 85), fill=(190, 155 + i * 10, 145))
        draw.polygon(((0, 160), (75, 60), (180, 160)), fill=(60, 100, 100 + i * 10))
        image.save(path)
        photo_rows.append(
            {
                "id": i + 1,
                "path": str(path),
                "ts": (today - timedelta(days=days, minutes=i)).timestamp(),
                "spice": 0,
                "favorite": i % 2 == 0,
            }
        )
    app = LookApp(
        cfg=cfg, photo_rows=photo_rows, preferences_path=tmp_path / "tui.json", thumb_dir=tmp_path / "thumbs"
    )
    async with app.run_test(size=size) as pilot:
        await pilot.pause()
        yield app, pilot


def test_palette_presets_custom_and_invalid_fallbacks():
    assert "wallpaper_image" not in config.DEFAULTS["tui"]
    assert "wallpaper" not in config.DEFAULTS["tui"]
    for key in (
        "accent_hex",
        "background",
        "solid",
        "solid_hex",
        "gradient",
        "gradient_top",
        "gradient_bottom",
    ):
        assert isinstance(config.DEFAULTS["tui"][key], str)
    for name, colour in ACCENTS.items():
        assert palette_from_config({"accent": name}).accent == colour
    for name, colour in SOLIDS.items():
        assert palette_from_config({"solid": name}).bg == colour
    custom = palette_from_config(
        {
            "accent": "custom",
            "accent_hex": "#FF66AA",
            "solid": "custom",
            "solid_hex": "#102030",
            "background": "gradient",
            "gradient": "custom",
            "gradient_top": "#445566",
            "gradient_bottom": "#111222",
        }
    )
    assert (
        custom.accent == "#ff66aa"
        and custom.gradient_top == "#445566"
        and custom.gradient_bottom == "#111222"
    )
    assert palette_from_config({"accent": "custom", "accent_hex": "red"}).accent == ACCENTS["pink"]
    assert palette_from_config({"solid": "custom", "solid_hex": None}).bg == SOLIDS["charcoal"]
    invalid = palette_from_config({"gradient": "custom", "gradient_top": "#12", "gradient_bottom": "oops"})
    assert (invalid.gradient_top, invalid.gradient_bottom) == GRADIENTS["dusk"]
    assert theme_variables(custom)["shiori-accent"] == custom.accent


@pytest.mark.parametrize(
    "legacy, expected",
    [
        ("none", "solid"),
        ("image", "solid"),
        ("gradient", "gradient"),
        ("hearts", "hearts"),
        ("transparent", "transparent"),
    ],
)
def test_legacy_wallpaper_palette_mapping(legacy, expected):
    assert palette_from_config({"wallpaper": legacy}).style == expected
    assert palette_from_config({"background": "hearts", "wallpaper": legacy}).style == "hearts"


async def test_settings_hex_validation_persistence_and_errors(tmp_path, monkeypatch):
    async with look_messenger(tmp_path, monkeypatch) as (app, pilot):
        screen = SettingsScreen()
        await app.push_screen(screen)
        await pilot.pause()
        for key, value, preset in (
            ("accent_hex", "#FF66AA", "accent"),
            ("solid_hex", "#112233", "solid"),
            ("gradient_top", "#556677", "gradient"),
            ("gradient_bottom", "#090A0B", "gradient"),
        ):
            field = screen.query_one(f"#tui--{key}", Input)
            field.value = "#12"
            await pilot.pause()
            assert "Use a colour like #ff66aa" in str(screen.query_one(f"#error-{key}").render())
            count = len(app.operations)
            await screen.on_input_submitted(Input.Submitted(field, field.value))
            assert len(app.operations) == count
            field.value = value
            await pilot.pause()
            await screen.on_input_submitted(Input.Submitted(field, field.value))
            assert app.cfg.get("tui", key) == value.lower()
            assert app.cfg.get("tui", preset) == "custom"
            assert any(
                op == {"op": "set", "section": "tui", "key": key, "value": value.lower()}
                for op in app.operations
            )
        restarted = config.load_config()
        assert restarted.get("tui", "accent") == "custom"
        assert restarted.get("tui", "accent_hex") == "#ff66aa"
        assert palette_from_config(restarted.data["tui"]).accent == app.palette.accent
        old = app.palette.accent
        original = app.request

        async def reject(op, **fields):
            return {"ev": "error", "message": "Could not save"}

        app.request = reject
        assert not await screen.save_value("tui", "accent", "blue")
        assert app.palette.accent == old
        app.request = original


async def test_style_switching_keyboard_mouse_and_custom_endpoint(tmp_path, monkeypatch):
    async with look_messenger(tmp_path, monkeypatch) as (app, pilot):
        screen = SettingsScreen()
        await app.push_screen(screen)
        await pilot.pause()
        for mode in BACKGROUND_STYLES:
            button = screen.query_one(f"#chip-background-{mode}", Button)
            button.focus()
            await pilot.press("enter")
            await pilot.pause()
            assert app.palette.style == mode
            assert str(screen.query_one(f"#chip-background-{mode}", Button).label).startswith("✓")
            assert screen.query_one("#solid-options").display == (mode in {"solid", "hearts"})
            assert screen.query_one("#gradient-options").display == (mode == "gradient")
            assert app.has_class("terminal-transparent") == (mode == "transparent")
        await pilot.click("#chip-background-gradient")
        await pilot.pause()
        await pilot.click("#chip-gradient-ocean")
        await pilot.pause()
        old_bottom = app.palette.gradient_bottom
        field = screen.query_one("#tui--gradient_top", Input)
        field.value = "#bb7799"
        await screen.on_input_submitted(Input.Submitted(field, field.value))
        assert app.palette.gradient_bottom == old_bottom
        assert app.palette.gradient_top == "#bb7799"
        assert app.screen_stack[0].query_one(Wallpaper).palette == app.palette
        assert app.blur_spicy


def test_background_rows_and_segments_preserve_content_and_palette():
    palette = palette_from_config(
        {
            "background": "gradient",
            "gradient": "custom",
            "gradient_top": "#662255",
            "gradient_bottom": "#061020",
        }
    )
    top = _background_row(0, 160, 48, palette)
    bottom = _background_row(47, 160, 48, palette)
    assert top._segments[0].style.bgcolor != bottom._segments[0].style.bgcolor
    style = Style(color=palette.text, bgcolor=palette.bg, bold=True, link="https://example.test")
    other = Style(bgcolor=palette.surface)
    strip = Strip([Segment("Text 界 ", style), Segment("filled", other), Segment("\x1b[0m", None, [(0,)])])
    painted = _paint_strip(strip, 0, 0, 160, 48, palette, False)
    assert painted.text == strip.text
    assert len(list(painted)) == 3  # no per-character allocation for gradients
    assert next(iter(painted)).style.bold and next(iter(painted)).style.link == style.link
    assert list(painted)[1].style == other
    assert list(painted)[2] == list(strip)[2]
    hearts = palette_from_config({"background": "hearts", "solid": "forest"})
    heart_strip = Strip([Segment(" " * 80, Style(bgcolor=hearts.bg))], 80)
    assert "♥" in _paint_strip(heart_strip, 0, 1, 80, 40, hearts, False).text
    # A different base must not be painted, even when it was the old default.
    untouched = Strip([Segment(" " * 80, Style(bgcolor=DEFAULT_PALETTE.bg))], 80)
    assert _paint_strip(untouched, 0, 1, 80, 40, hearts, False).text == untouched.text


async def test_gradient_compositor_timing_and_solid_bypass(tmp_path, monkeypatch):
    async with look_messenger(tmp_path, monkeypatch, size=(160, 48)) as (app, pilot):
        for i in range(40):
            await app.handle_event(
                {
                    "ev": "message",
                    "msg": {
                        "id": i,
                        "ts": time.time(),
                        "role": "her" if i % 2 else "user",
                        "text": "A quiet evening in the terminal. " * 2,
                    },
                }
            )
        app.cfg.data["tui"]["background"] = "gradient"
        app.apply_look()
        await pilot.pause()
        compositor = app.screen._compositor
        crop = Region(0, 0, 160, 48)
        compositor._render_chops(crop, lambda y: True)
        elapsed = 0.0
        for i in range(300):
            if i % 30 == 0:
                app.chat.scroll_to(y=app.chat.max_scroll_y * i / 300, animate=False)
                await pilot.pause(0.01)
            started = time.perf_counter()
            compositor._render_chops(crop, lambda y: True)
            elapsed += time.perf_counter() - started
        average_ms = elapsed * 1000 / 300
        print(f"Gradient compositor: {average_ms:.3f} ms per 160x48 frame")
        assert average_ms < 3
        painted = compositor._render_chops(crop, lambda y: True)

        def bg(chops, y):
            return next(
                segment.style.bgcolor
                for strip in chops[y].values()
                if strip
                for segment in strip
                if segment.style and segment.style.bgcolor
            )

        assert bg(painted, 0) != bg(painted, 47)
        app.cfg.data["tui"]["background"] = "solid"
        app.apply_look()
        await pilot.pause()
        from shiori.tui import appearance

        def no_paint(*args, **kwargs):
            pytest.fail("Solid backgrounds must not paint strips")

        monkeypatch.setattr(appearance, "_paint_strip", no_paint)
        compositor._render_chops(crop, lambda y: True)


async def test_gallery_days_order_adaptive_columns_and_world_privacy(tmp_path, monkeypatch):
    async with look_messenger(tmp_path, monkeypatch) as (app, pilot):
        gallery = GalleryScreen()
        await app.push_screen(gallery)
        await pilot.pause()
        assert [str(w.render()) for w in gallery.query(".day-heading")] == [
            "Today",
            "Yesterday",
            GalleryScreen.day_heading((datetime.now() - timedelta(days=2)).date()),
        ]
        assert [row["ts"] for row in gallery.rows] == sorted(
            [row["ts"] for row in app.photo_rows], reverse=True
        )
        assert len(gallery.query(Photo)) == 6
        assert all(grid.columns == 3 for grid in gallery.query(GalleryGrid))
        await pilot.resize_terminal(160, 48)
        await pilot.pause()
        assert all(grid.columns == 5 for grid in gallery.query(GalleryGrid))
        assert GalleryScreen.day_heading(datetime(2024, 11, 9).date()) == "Sat 9 Nov 2024"
        await pilot.press("escape")
        world = WorldScreen()
        await app.push_screen(world)
        await pilot.pause()
        assert len(world.query(ActivityRow)) == 5
        rendered = " ".join(str(widget.render()) for widget in world.query(Static))
        assert "scrolling your shell history" in rendered
        assert "reading your commits" in rendered
        assert "/private" not in rendered and "secret" not in rendered
        assert "for 2m" in rendered
        assert set(ACTIVITY_PHRASES) == {
            "commits",
            "edits",
            "processes",
            "pacman",
            "shell",
            "pictures",
            "downloads",
            "music",
            "vitals",
            "network",
            "gallery",
            "sleep",
        }
        assert "/" not in activity_phrase("/home/private.txt")


@pytest.mark.parametrize("size", [(160, 48), (100, 40)])
async def test_look_screenshots_and_alignment(tmp_path, monkeypatch, size):
    """Set LOOK_SHOTS to a workspace directory to also retain all visual fixtures."""
    async with look_messenger(tmp_path, monkeypatch, size=size) as (app, pilot):
        target = Path(os.environ["LOOK_SHOTS"]) if os.environ.get("LOOK_SHOTS") else tmp_path / "shots"
        target.mkdir(exist_ok=True, parents=True)

        async def shot(name):
            await pilot.pause(0.1)
            # Wait for visible lazy images, not the off-screen gallery tiles.
            deadline = time.monotonic() + 3
            while any(
                not photo.loaded and photo.region.overlaps(app.screen.region)
                for photo in app.screen.query(Photo)
            ):
                assert time.monotonic() < deadline, "Visible photo did not finish loading"
                await pilot.pause(0.05)
            await pilot.pause()
            app.save_screenshot(f"{name}-{size[0]}x{size[1]}.svg", path=str(target))

        settings = SettingsScreen()
        await app.push_screen(settings)
        await pilot.pause()
        for mode in BACKGROUND_STYLES:
            await settings.save_value("tui", "background", mode)
            settings.refresh_look_controls()
            await shot(f"settings-{mode}")
        await settings.save_value("tui", "background", "solid")
        settings.refresh_look_controls()
        field = settings.query_one("#tui--gradient_top", Input)
        field.value = "#oops"
        field.focus()
        await shot("settings-invalid-colour")
        # All labels and controls share one left edge, and there is no
        # accidental horizontal scrolling at either target terminal size.
        assert len({row.children[1].region.x for row in settings.query(".setting")}) == 1
        assert settings.query_one("#settings-content").max_scroll_x == 0
        await pilot.press("escape")
        for name, screen in (
            ("gallery", GalleryScreen()),
            ("memories", MemoriesScreen()),
            ("preferences", PreferenceListScreen("limits", PREFERENCES)),
            ("help", HelpScreen()),
            ("world", WorldScreen()),
            ("viewer", ImageViewer(app.photo_rows[0])),
            ("edit-modal", EditModal("Edit memory", "He likes rainy evenings.")),
            ("wipe-modal", WipeChatModal()),
        ):
            await app.push_screen(screen)
            await shot(name)
            if not isinstance(screen, (EditModal, WipeChatModal)):
                header = screen.query_one(".screen-header")
                assert header.region.x == 2 and header.region.y == 1
                assert screen.max_scroll_x == 0
            await pilot.press("escape")


@pytest.mark.parametrize("no_color", [False, True])
async def test_transparent_palette_uses_terminal_default_and_no_overlay(tmp_path, monkeypatch, no_color):
    from shiori.tui import appearance

    async with look_messenger(tmp_path, monkeypatch) as (app, pilot):
        app.no_color = no_color
        app.cfg.data["tui"]["background"] = "transparent"
        app.apply_look()
        await pilot.pause()
        assert app.native_ansi_color

        def no_paint(*args, **kwargs):
            pytest.fail("Transparent backgrounds must not paint strips")

        monkeypatch.setattr(appearance, "_paint_strip", no_paint)
        for screen in (app.screen, SettingsScreen(), EditModal("Edit", "value")):
            if screen is not app.screen:
                await app.push_screen(screen)
                await pilot.pause()
            backgrounds = [
                segment.style.bgcolor
                for strip in app.screen._compositor.render_strips()
                for segment in strip
                if segment.style and segment.style.bgcolor
            ]
            assert backgrounds and all(colour.is_default for colour in backgrounds)
        app.cfg.data["tui"]["background"] = "solid"
        app.apply_look()
        assert not app.native_ansi_color


@pytest.mark.parametrize("error", [Image.DecompressionBombError, RuntimeError])
def test_asset_failures_and_removed_image_wallpaper(tmp_path, monkeypatch, error):
    from shiori.tui import appearance

    path = tmp_path / "broken.png"
    path.write_bytes(b"broken")

    def broken(*args, **kwargs):
        raise error("Decode failed")

    monkeypatch.setattr(Image, "open", broken)
    assert appearance.asset_pixels((path,), (64, 64)) is None
    assert not hasattr(appearance, "wallpaper_pixels")
    assert "image" not in appearance.WALLPAPERS
    assert palette_from_config({"wallpaper": "image", "wallpaper_image": str(path)}).style == "solid"


async def test_settings_arrows_move_rows_and_choose_within_a_row(tmp_path, monkeypatch):
    async with look_messenger(tmp_path, monkeypatch) as (app, pilot):
        screen = SettingsScreen()
        await app.push_screen(screen)
        await pilot.pause()
        screen.query_one("#chip-accent-pink", Button).focus()
        await pilot.press("right")
        assert app.focused.id == "chip-accent-purple"
        await pilot.press("left", "left")
        assert app.focused.id == "chip-accent-mono"  # wraps within the row
        await pilot.press("down")
        assert app.focused.id == "chip-background-solid"  # next row, on its chosen option
        await pilot.press("down")
        assert app.focused.id == "chip-solid-charcoal"
        await pilot.press("down")
        assert app.focused.id == "tui--accent_hex"  # hidden gradient row is skipped
        await pilot.press("up", "up")
        assert app.focused.id == "chip-background-solid"
        await pilot.press("up")
        assert app.focused.id == "chip-accent-pink"
        field = screen.query_one("#tui--accent_hex", Input)
        field.focus()
        await pilot.press("end", "left")
        assert (
            app.focused is field and field.cursor_position == len(field.value) - 1
        )  # inputs keep cursor keys


@pytest.mark.parametrize("style", ["solid", "gradient", "hearts", "transparent"])
async def test_edit_modal_input_keeps_its_fill_when_text_overflows(tmp_path, monkeypatch, style):
    """Typing past the box width scrolls the text; every cell inside the box keeps the input fill."""
    from shiori.tui.screens import EditModal
    from test_tui import messenger

    async with messenger(tmp_path, monkeypatch) as (app, pilot, *_):
        app.cfg.data["tui"]["background"] = style
        app.apply_look()
        await app.push_screen(EditModal("Add a like"))
        await pilot.pause()
        field = app.screen.query_one(Input)
        field.focus()
        await pilot.press(
            *"long walks in the rain at night while listening to music and talking about everything"
        )
        await pilot.pause(0.2)
        inner = field.content_region
        strips = app.screen._compositor.render_strips()
        backgrounds = set()
        for x in range(inner.x, inner.right):
            cells = Strip(strips[inner.y]).crop(x, x + 1)
            for seg in cells:
                if seg.style and seg.style.bgcolor and not seg.style.reverse:
                    backgrounds.add(seg.style.bgcolor.get_truecolor())
                elif not seg.style or not seg.style.bgcolor:
                    backgrounds.add(None)
        assert len(backgrounds) <= 2, backgrounds  # fill (+ cursor at most)
        visible = "".join(seg.text for seg in Strip(strips[inner.y]).crop(inner.x, inner.right))
        assert "talking about everything" in visible  # the end of the text stays in view
