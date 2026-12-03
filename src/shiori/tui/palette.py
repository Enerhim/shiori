"""Colour tokens for the TUI, derived from the `tui` config section.

Every colour the interface draws comes from one Palette. CSS reads the tokens as
Textual theme variables ($shiori-bg, $shiori-her, ...); Python code that builds Rich
Text reads `app.palette`.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, fields
from typing import TypeGuard

from textual.color import Color

ACCENTS = {
    "pink": "#ee91b4",
    "purple": "#b480ed",
    "lavender": "#c4b5fd",
    "blue": "#80aaff",
    "cyan": "#70d9e6",
    "teal": "#64c7b5",
    "green": "#91c788",
    "orange": "#eead76",
    "red": "#ee8080",
    "gold": "#dfc373",
    "mono": "#c6c6c6",
}
SOLIDS = {
    "charcoal": "#171717",
    "midnight": "#11141f",
    "plum": "#1b1320",
    "forest": "#111a16",
    "espresso": "#1c1714",
    "slate": "#1a1d22",
}
GRADIENTS = {
    "dusk": ("#3a1f3d", "#0e0d14"),
    "ocean": ("#123047", "#090c12"),
    "ember": ("#40201a", "#0f0b0b"),
    "aurora": ("#163a35", "#120f1f"),
    "accent": ("", "#111111"),  # top colour comes from the accent
}
BACKGROUND_STYLES = ("solid", "gradient", "hearts", "transparent")
_HEX = re.compile(r"^#[0-9a-fA-F]{6}$")


def valid_hex(value: object) -> TypeGuard[str]:
    return isinstance(value, str) and bool(_HEX.match(value.strip()))


def _hex(value: object, fallback: str) -> str:
    return value.strip().lower() if valid_hex(value) else fallback


def _mix(a: str, b: str, amount: float) -> str:
    return Color.parse(a).blend(Color.parse(b), amount).hex.lower()


def _luminance(color: str) -> float:
    def channel(value: int) -> float:
        c = value / 255
        return c / 12.92 if c <= 0.03928 else ((c + 0.055) / 1.055) ** 2.4

    r, g, b = Color.parse(color).rgb
    return 0.2126 * channel(r) + 0.7152 * channel(g) + 0.0722 * channel(b)


def _text_on(color: str) -> str:
    return "#151515" if _luminance(color) > 0.35 else "#ececec"


@dataclass(frozen=True)
class Palette:
    style: str  # solid | gradient | hearts | transparent
    bg: str  # screen background (gradient: the mid colour)
    surface: str  # panels, modals, sidebar cards
    raised: str  # hover / selected rows, inputs
    border: str  # idle borders and rules
    text: str  # main text
    muted: str  # secondary text
    faint: str  # hints, separators
    accent: str
    on_accent: str  # text drawn on an accent fill
    her: str  # her bubble fill
    her_text: str
    me: str  # his bubble fill
    me_text: str
    gradient_top: str
    gradient_bottom: str


def palette_from_config(tui: dict | None) -> Palette:
    tui = tui or {}
    accent_key = tui.get("accent", "pink")
    accent = (
        _hex(tui.get("accent_hex"), ACCENTS["pink"])
        if accent_key == "custom"
        else ACCENTS.get(accent_key, ACCENTS["pink"])
    )
    style = tui.get("background", "")
    if style not in BACKGROUND_STYLES:
        # Older configs used `wallpaper` (none / gradient / hearts / transparent / image).
        legacy = tui.get("wallpaper", "none")
        style = legacy if legacy in BACKGROUND_STYLES else "solid"
    solid_key = tui.get("solid", "charcoal")
    solid = (
        _hex(tui.get("solid_hex"), SOLIDS["charcoal"])
        if solid_key == "custom"
        else SOLIDS.get(solid_key, SOLIDS["charcoal"])
    )
    gradient_key = tui.get("gradient", "dusk")
    if gradient_key == "custom":
        top = _hex(tui.get("gradient_top"), GRADIENTS["dusk"][0])
        bottom = _hex(tui.get("gradient_bottom"), GRADIENTS["dusk"][1])
    else:
        top, bottom = GRADIENTS.get(gradient_key, GRADIENTS["dusk"])
        top = top or _mix("#111111", accent, 0.65)
    bg = _mix(top, bottom, 0.5) if style == "gradient" else solid
    light = _luminance(bg) > 0.35
    text = "#1a1a1a" if light else "#e4e4e4"
    toward = "#000000" if light else "#ffffff"
    # Her bubbles stand out in the accent; his stay a quiet raised grey. Either can be overridden.
    her = _hex(tui.get("her_bubble_hex"), accent)
    me = _hex(tui.get("my_bubble_hex"), _mix(bg, toward, 0.16))
    return Palette(
        style=style,
        bg=bg,
        surface=_mix(bg, toward, 0.05),
        raised=_mix(bg, toward, 0.10),
        border=_mix(bg, toward, 0.22),
        text=text,
        muted=_mix(bg, text, 0.68),
        faint=_mix(bg, text, 0.42),
        accent=accent,
        on_accent=_text_on(accent),
        her=her,
        her_text=_text_on(her),
        me=me,
        me_text=_text_on(me),
        gradient_top=top,
        gradient_bottom=bottom,
    )


def theme_variables(palette: Palette) -> dict[str, str]:
    """Textual theme variables, e.g. {'shiori-bg': '#171717', 'shiori-her-text': ...}."""
    return {
        "shiori-" + f.name.replace("_", "-"): getattr(palette, f.name)
        for f in fields(palette)
        if f.name != "style"
    }


DEFAULT_PALETTE = palette_from_config({})
DEFAULT_VARIABLES = theme_variables(DEFAULT_PALETTE)
