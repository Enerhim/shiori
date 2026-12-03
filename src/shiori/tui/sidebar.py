"""Compact profile card; daemon details deliberately never enter the UI."""

from __future__ import annotations

import asyncio
import logging
import math
import time
from datetime import datetime
from functools import partial
from pathlib import Path

from rich.text import Text
from textual.containers import Vertical
from textual.widgets import Static
from textual_image.widget import Image

from ..shared import as_dict
from .appearance import asset_pixels
from .phrases import activity_phrase
from .typed import ShioriNode

log = logging.getLogger(__name__)


EMOTION_WORDS = {
    "joy": "happy",
    "affection": "affectionate",
    "playfulness": "playful",
    "desire": "heated",
    "sadness": "hurt",
    "loneliness": "lonely",
    "irritation": "annoyed",
    "worry": "worried",
    "jealousy": "jealous",
    "embarrassment": "embarrassed",
    "pride": "proud",
    "boredom": "bored",
}


def mood_word(key: str) -> str:
    return EMOTION_WORDS.get(key, key)


def level(value) -> float | None:
    try:
        number = float(value)
    except (ValueError, TypeError):
        return None
    if not math.isfinite(number):
        return None
    return max(0, min(1, number / (100 if number > 1 else 1)))


def elapsed(since) -> str:
    try:
        minutes = max(0, int((time.time() - float(since)) / 60))
    except (TypeError, ValueError, OverflowError):
        return ""
    return f"for {minutes}m" if minutes < 60 else f"for {minutes // 60}h"


class Portrait(ShioriNode, Vertical):
    """One image widget for the lifetime of the card, decoded off the UI loop."""

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.label = None
        self.path = None
        self.loaded = False
        self.source = None
        self.image = Image(None, classes="portrait-image")
        self.display = False

    def compose(self):
        yield self.image

    def set_mood(self, label: str | None) -> None:
        identity = getattr(self.app, "identity", {})
        source = (identity.get("mode"), identity.get("portraits_dir"), identity.get("roleplay_id"))
        if label == self.label and source == self.source:
            return
        self.source = source
        self.label = label
        self.loaded = False
        self.run_worker(partial(self.load_portrait, label), group="portrait", exclusive=True)

    async def load_portrait(self, label: str | None) -> None:
        identity = getattr(self.app, "identity", {})
        source = self.source
        directory = identity.get("portraits_dir")
        # An unknown role-play directory must never show Shiori's face.
        home = (
            Path(directory)
            if directory
            else Path(self.app.cfg.home_dir)
            if identity.get("mode") != "roleplay"
            else None
        )
        # Mood labels are asset names, never arbitrary daemon-supplied paths.
        safe = bool(label) and all(c.isalnum() or c in "_-" for c in label)
        paths: tuple[Path, ...] = ()
        if home:
            moods = home if identity.get("mode") == "roleplay" else home / "moods"
            paths = ((moods / f"{label}.png",) if safe else ()) + (home / "avatar.png",)
        try:
            result = await asyncio.to_thread(asset_pixels, paths, (360, 420)) if label is not None else None
        except Exception as exc:
            log.warning("portrait %s could not be loaded: %s", label, exc)
            result = None
        if self.label != label or source != self.source or not self.is_mounted:
            return
        self.path = result[1] if result else None
        self.image.image = result[0] if result else None
        self.display = result is not None
        self.loaded = True


class Sidebar(ShioriNode, Vertical):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self._last_state = None
        self.portrait = Portrait(id="avatar")
        self.activity = Static("", id="profile-activity", markup=False)
        self.display_name = Static("", id="profile-name", markup=False)
        self.status = Static("", id="profile-status", markup=False)
        self.mood = Static("", id="profile-mood", classes="profile-panel", markup=False)
        self.needs = Static("", id="profile-needs", classes="profile-panel", markup=False)
        self.chips = Static("", id="profile-chips", markup=False)

    def compose(self):
        yield self.portrait
        with Vertical(id="profile-identity"):
            yield self.display_name
            yield self.status
        yield self.activity
        yield self.mood
        yield self.needs
        yield self.chips

    def rows(self, entries, *, emotions=False) -> Text:
        palette = self.app.palette
        result = Text()
        for index, (key, value) in enumerate(entries):
            if index:
                result.append("\n")
            name = mood_word(key) if emotions else key
            result.append(f"{name:<12.12} ", palette.muted)
            amount = level(value)
            count = round((amount or 0) * 9)
            result.append("█" * count, palette.accent)
            result.append("░" * (9 - count), palette.border)
            result.append(f" {amount:>4.0%}" if amount is not None else "    —", palette.text)
        return result

    def update_state(self, state: dict) -> None:
        state = state if isinstance(state, dict) else {}
        mood = as_dict(state.get("mood"))
        world = as_dict(state.get("world"))
        raw_emotions = as_dict(mood.get("emotions"))
        raw_needs = as_dict(mood.get("needs"))
        label_word = mood_word(str(mood.get("label", "")))
        # The mood word is already the panel's heading; don't repeat it as a bar.
        raw_emotions = {k: v for k, v in raw_emotions.items() if mood_word(str(k)) != label_word}
        emotions = tuple(sorted(raw_emotions.items(), key=lambda item: level(item[1]) or 0, reverse=True)[:3])
        needs = tuple((key, raw_needs.get(key)) for key in ("energy", "connection", "desire"))
        connected = self.app.client.connected
        dnd = state.get("dnd_until")
        duration = elapsed(world.get("since"))
        user_activity = as_dict(state.get("user_activity"))
        category = user_activity.get("category")
        category = category if isinstance(category, str) else None
        signature = (
            bool(state),
            mood.get("label"),
            emotions,
            needs,
            world.get("activity"),
            duration,
            state.get("status"),
            dnd,
            bool(state.get("crisis")),
            category,
            connected,
            self.app.her_name,
            repr(getattr(self.app, "identity", {})),
            self.app.palette,
        )
        if signature == self._last_state:
            return
        self._last_state = signature
        palette = self.app.palette
        self.portrait.set_mood(str(mood.get("label", "")) if state else None)
        self.display_name.update(Text(self.app.her_name, style=f"bold {palette.accent}"))
        status = (
            "waiting for her"
            if not state
            else "reconnecting"
            if not connected
            else "do not disturb"
            if dnd
            else "asleep"
            if state.get("status") in {"sleep", "asleep", "sleeping"} or world.get("activity") == "sleep"
            else "online"
        )
        self.status.update(
            Text.assemble(
                ("● ", palette.accent if status == "online" else palette.muted),
                (status, palette.faint if not state else palette.muted),
            )
        )
        self.activity.display = self.mood.display = self.needs.display = bool(state)
        if not state:
            self.chips.display = False
            return
        activity = Text(activity_phrase(str(world.get("activity") or "")), style=palette.text)
        if duration:
            activity.append("\n" + duration, palette.faint)
        self.activity.update(activity)
        feelings = Text()
        feelings.append(mood_word(str(mood.get("label", ""))).capitalize(), f"bold {palette.accent}")
        if emotions:
            feelings.append("\n")
            feelings.append_text(self.rows(emotions, emotions=True))
        self.mood.update(feelings)
        self.needs.update(self.rows(needs))
        chips = []
        if state.get("crisis"):
            chips.append("crisis care")
        if dnd:
            try:
                until = datetime.fromtimestamp(float(dnd)).strftime("%H:%M")
            except (ValueError, TypeError, OverflowError, OSError):
                until = "later"
            chips.append(f"do not disturb until {until}")
        if category:
            chips.append(
                {
                    "coding": "watching you code",
                    "code": "watching you code",
                    "gaming": "watching you play",
                    "game": "watching you play",
                    "browsing": "keeping you company",
                    "working": "keeping you company",
                    "idle": "quiet company",
                    "media": "watching with you",
                    "video": "watching with you",
                    "music": "listening with you",
                }.get(category, "keeping you company")
            )
        text = Text()
        shown = chips[:3] + ([f"+{len(chips) - 3}"] if len(chips) > 3 else [])
        for index, chip in enumerate(shown):
            if index:
                text.append("\n")
            text.append(" ● ", f"{palette.accent} on {palette.raised}")
            text.append(chip + " ", f"{palette.muted} on {palette.raised}")
        self.chips.update(text)
        self.chips.display = bool(chips)
