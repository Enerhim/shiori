"""Profile card contracts and inspectable screenshots."""

import copy
import time
from pathlib import Path
from types import SimpleNamespace

import pytest
from PIL import Image as PILImage
from textual.app import App

from shiori import config
from shiori.tui.app import ShioriApp
from shiori.tui.palette import palette_from_config
from shiori.tui.sidebar import Sidebar, level, mood_word


class ProfileApp(App):
    CSS_PATH = [Path(__file__).resolve().parents[1] / "src/shiori/tui/sidebar.tcss"]

    def __init__(self, home):
        self.palette = palette_from_config({})
        super().__init__()
        self.cfg = SimpleNamespace(home_dir=home)
        self.palette = palette_from_config({})
        self.client = SimpleNamespace(connected=True)
        self.her_name = "Shiori"

    def get_theme_variable_defaults(self):
        from dataclasses import fields

        return {
            "shiori-" + field.name.replace("_", "-"): str(getattr(self.palette, field.name))
            for field in fields(self.palette)
            if field.name != "style"
        }

    def compose(self):
        yield Sidebar(id="sidebar")

    def on_mount(self):
        self.query_one(Sidebar).display = True


def sample():
    return {
        "status": "awake",
        "mood": {
            "label": "happy",
            "emotions": {"affection": 0.85, "joy": 60, "playfulness": 0.45, "worry": 0.1},
            "needs": {"energy": 0.7, "connection": 80, "desire": 0.4},
        },
        "world": {
            "activity": "shell",
            "detail": "/home/private/secrets/history.txt",
            "since": time.time() - 720,
        },
    }


async def settle(pilot, condition):
    for _ in range(100):
        if condition():
            return
        await pilot.pause(0.02)
    pytest.fail("portrait did not settle")


async def test_portrait_swaps_with_fallback_and_keeps_widgets(tmp_path):
    (tmp_path / "moods").mkdir()
    PILImage.new("RGB", (120, 160), "pink").save(tmp_path / "moods/happy.png")
    PILImage.new("RGB", (120, 160), "purple").save(tmp_path / "avatar.png")
    app = ProfileApp(tmp_path)
    async with app.run_test() as pilot:
        card = app.query_one(Sidebar)
        state = sample()
        card.update_state(state)
        await settle(pilot, lambda: card.portrait.loaded)
        portrait, image = card.portrait, card.portrait.image
        assert portrait.path == tmp_path / "moods/happy.png"
        card.update_state(state)
        assert card.portrait is portrait and card.portrait.image is image
        state["mood"]["label"] = "sleepy"
        card.update_state(state)
        await settle(pilot, lambda: portrait.loaded)
        assert portrait.path == tmp_path / "avatar.png"
        assert card.portrait.image is image
        state["mood"]["label"] = "../../private"
        card.update_state(state)
        await settle(pilot, lambda: portrait.loaded)
        assert portrait.path == tmp_path / "avatar.png"


@pytest.mark.parametrize("kind", ["missing", "broken"])
async def test_unavailable_portrait_and_empty_state_collapse(tmp_path, kind):
    if kind == "broken":
        (tmp_path / "avatar.png").write_bytes(b"broken")
    app = ProfileApp(tmp_path)
    async with app.run_test() as pilot:
        card = app.query_one(Sidebar)
        card.update_state(sample())
        await settle(pilot, lambda: card.portrait.loaded)
        assert not card.portrait.display
        card.update_state({})
        await pilot.pause()
        assert "waiting for her" in str(card.status.render())
        assert not any(
            widget.display for widget in (card.portrait, card.activity, card.mood, card.needs, card.chips)
        )
        assert card.display_name.region.y == card.content_region.y


async def test_activity_bars_chips_and_status(tmp_path):
    app = ProfileApp(tmp_path)
    async with app.run_test() as pilot:
        card = app.query_one(Sidebar)
        state = sample()
        card.update_state(state)
        assert str(card.activity.render()) == "scrolling your shell history\nfor 12m"
        assert "private" not in " ".join(str(w.render()) for w in card.query("Static"))
        assert "online" in str(card.status.render())
        assert not card.chips.display
        # "happy" is the heading, so the bars show the next three feelings.
        mood_text = str(card.mood.render())
        assert mood_text.startswith("Happy") and "85%" in mood_text and "happy " not in mood_text
        assert "energy       ██████░░░  70%" in str(card.needs.render())
        assert "connection   ███████░░  80%" in str(card.needs.render())
        state.update(crisis=True, dnd_until=time.time() + 1800, user_activity={"category": "coding"})
        card.update_state(state)
        assert "do not disturb" in str(card.status.render())
        for chip in ("crisis care", "do not disturb until", "watching you code"):
            assert chip in str(card.chips.render())
        state.pop("dnd_until")
        state["world"]["activity"] = "sleep"
        card.update_state(state)
        assert "asleep" in str(card.status.render())
        app.client.connected = False
        card.update_state(state)
        assert "reconnecting" in str(card.status.render())
        state.update(crisis=False, user_activity={})
        card.update_state(state)
        assert not card.chips.display
        await pilot.pause()
        assert card.mood.region.height == 4
        assert card.needs.region.height == 3


async def test_unchanged_update_is_noop_but_palette_rerenders(tmp_path, monkeypatch):
    app = ProfileApp(tmp_path)
    async with app.run_test():
        card = app.query_one(Sidebar)
        state = sample()
        card.update_state(state)
        updates = []
        original = card.mood.update
        monkeypatch.setattr(card.mood, "update", lambda value: (updates.append(value), original(value)))
        card.update_state(copy.deepcopy(state))
        state["world"]["detail"] = "/another/private/path"
        card.update_state(state)
        assert not updates
        app.palette = palette_from_config({"accent": "cyan"})
        card.update_state(state)
        assert len(updates) == 1
        assert any(app.palette.accent in str(span.style) for span in updates[0].spans)


def test_normalisation_and_labels():
    assert level(0.8) == level(80) == 0.8
    assert level(None) is None and level(float("nan")) is None
    assert level(-5) == 0 and level(120) == 1
    assert mood_word("jealousy") == "jealous"
    assert mood_word("embarrassment") == "embarrassed"
    assert mood_word("desire") == "heated"


@pytest.mark.parametrize("size", [(160, 48), (100, 40)])
async def test_profile_screenshots(tmp_path, size, monkeypatch):
    monkeypatch.delenv("NO_COLOR", raising=False)
    # SVG export cannot capture Kitty graphics; use its color cell fallback.
    from textual_image.widget import HalfcellImage

    from shiori.tui import sidebar

    monkeypatch.setattr(sidebar, "Image", HalfcellImage)
    cfg = config.Config(copy.deepcopy(config.DEFAULTS))
    cfg.data["companion"]["home_dir"] = str(tmp_path)
    # A local geometric portrait fixture: the screenshot checks layout, not artwork.
    image = PILImage.new("RGB", (240, 320), "slategray")
    from PIL import ImageDraw

    draw = ImageDraw.Draw(image)
    draw.ellipse((55, 35, 185, 180), fill="bisque")
    draw.ellipse((35, 165, 205, 380), fill="rosybrown")
    image.save(tmp_path / "avatar.png")
    app = ShioriApp(
        cfg=cfg,
        socket_path=tmp_path / "absent.sock",
        preferences_path=tmp_path / "prefs.json",
        thumb_dir=tmp_path / "thumbs",
    )
    shots = tmp_path / "shots"  # rendering is what is tested; keep the files out of the repo
    shots.mkdir()
    async with app.run_test(size=size) as pilot:
        await pilot.press("ctrl+b")
        # The chat worker owns the current <120-column toggle restriction.
        # Force visibility here so the 100-column profile can still be reviewed.
        app.sidebar.display = True
        monkeypatch.setattr(type(app.client), "connected", property(lambda self: True))
        for variant in ("online", "asleep", "dnd-crisis", "waiting", "cyan"):
            state = sample()
            if variant == "asleep":
                state["status"] = "asleep"
                state["world"]["activity"] = "sleep"
            elif variant == "dnd-crisis":
                state.update(crisis=True, dnd_until=time.time() + 1800, user_activity={"category": "coding"})
            elif variant == "waiting":
                state = {}
            elif variant == "cyan":
                app.cfg.data["tui"]["accent"] = "cyan"
                app.apply_look()
            app.state = state
            app.sidebar.update_state(state)
            if state:
                await settle(pilot, lambda: app.sidebar.portrait.loaded)
            await pilot.pause(0.1)
            assert app.sidebar.region.width == 36
            assert app.sidebar.max_scroll_y == 0
            app.save_screenshot(f"sidebar-{size[0]}-{variant}.svg", path=str(shots))
