"""Privacy-aware foreground activity summaries."""

from __future__ import annotations

import re
import time
from collections import defaultdict
from typing import Any


def category_for(app: str | None, title: str | None) -> str:
    """Classify a window using ordered local rules."""
    a, t = (app or "").lower(), (title or "").lower()
    both = a + " " + t
    if any(x in both for x in ("coursera", "arxiv")):
        return "learning"
    if any(x in a for x in ("steam", "minecraft", "wine", "lutris", "heroic")):
        return "gaming"
    if any(x in a for x in ("code", "zed", "jetbrains", "godot")) or re.search(r"\b(n?vim)\b", t):
        return "coding"
    if any(x in a for x in ("firefox", "chromium", "chrome", "zen", "brave")):
        for key, terms in [
            ("YouTube", ("youtube",)),
            ("GitHub", ("github",)),
            ("Reddit", ("reddit",)),
            ("docs", ("documentation", "docs.", " docs")),
            ("AI chat", ("chatgpt", "claude")),
            ("anime", ("crunchyroll", "hianime", "anime")),
            ("dating", ("bumble", "tinder")),
        ]:
            if any(x in t for x in terms):
                return key
        return "browsing"
    for cat, terms in [
        ("terminal", ("kitty", "alacritty", "foot", "konsole")),
        ("chatting", ("discord", "vesktop", "whatsapp", "telegram", "zoom")),
        ("media", ("mpv", "vlc", "spotify")),
        ("reading", ("zathura", "okular", "pdf")),
    ]:
        if any(x in a for x in terms):
            return cat
    return "other"


def duration(seconds: float) -> str:
    minutes = max(0, int(seconds / 60))
    return f"{minutes // 60}h{minutes % 60:02d}m" if minutes >= 60 else f"{minutes} min"


class ActivityTracker:
    def __init__(self, db: Any, cfg: Any) -> None:
        self.db, self.cfg = db, cfg
        self._now = time.time()
        self._current: dict = {}
        self._present = False
        self._recent_shell: list[str] = []
        self._shell_seen: dict[str, float] = {}  # command -> when she first saw it
        self._shell_primed = False
        self._now_playing: str | None = None
        self._processes: list[str] = []
        self.image_perception: Any = None

    def user_present(self, snap: Any) -> bool:
        return (
            snap.idle_seconds < self.cfg["sensors"]["idle_minutes"] * 60
            if snap.idle_seconds is not None
            else bool(snap.active_class)
        )

    def record(self, snap: Any) -> None:
        self._now = snap.ts
        self._recent_shell = list(snap.recent_shell)
        for cmd in self._recent_shell:
            # Commands already in history at startup count as old news.
            self._shell_seen.setdefault(cmd, snap.ts if self._shell_primed else 0.0)
        self._shell_primed = True
        self._now_playing = snap.now_playing
        self._processes = list(snap.notable_procs)
        self._present = self.user_present(snap)
        app = snap.active_class or "unknown"
        title = " ".join((snap.active_title or "").split())[:240]
        if any(x.lower() in (app + " " + title).lower() for x in self.cfg["sensors"]["privacy_ignore"]):
            title = "(private)"
        category = category_for(app, title)
        gap = 2 * self.cfg["sensors"]["poll_seconds"]
        last = self._current
        since = (
            last.get("since", snap.ts)
            if (last.get("current_app"), last.get("current_title")) == (app, title)
            and snap.ts - last.get("last", 0) <= gap
            else snap.ts
        )
        self._current = {
            "current_app": app,
            "current_title": title,
            "category": category,
            "since": since,
            "last": snap.ts,
        }
        if self._present:
            self.db.extend_or_add_activity(app, title, category, snap.ts, gap=gap)

    def _totals(self, start: float, end: float) -> tuple[dict, list[str]]:
        totals: dict[str, float] = defaultdict(float)
        titles = []
        for row in self.db.activity_since(start):
            if row["start_ts"] >= end:
                continue
            totals[row["category"]] += max(0, min(end, row["end_ts"]) - max(start, row["start_ts"]))
            if row["title"] and row["title"] != "(private)" and row["title"] not in titles:
                titles.append(row["title"])
        return totals, titles

    def summary(self, fresh_since: float | None = None) -> str:
        """What he's doing. With fresh_since, things that appeared after it are marked (new)."""

        def new(ts: float) -> str:
            return " (new)" if fresh_since is not None and ts > fresh_since else ""

        c = self._current
        prefix = "Right now" if self._present else "He appears idle; focused window"
        right = (
            f"{prefix}: {c['current_app']} — {c['current_title']} ({duration(self._now - c['since'])}){new(c['since'])}."
            if c
            else "No focused window observation yet."
        )
        media = f" Now playing: {self._now_playing}." if self._now_playing else ""
        totals, _ = self._totals(self._now - 10800, self._now)
        top = sorted(totals, key=lambda name: totals[name], reverse=True)[:3]
        recent: dict[tuple[str, str], float] = {}
        first_seen: dict[tuple[str, str], float] = {}
        start = self._now - 2700
        for row in reversed(self.db.activity_since(start)):
            if row["title"] == "(private)":
                continue
            key = (row["app"], row["title"])
            if key not in recent and len(recent) >= 10:
                continue
            recent[key] = recent.get(key, 0) + max(
                0, min(self._now, row["end_ts"]) - max(start, row["start_ts"])
            )
            first_seen[key] = min(first_seen.get(key, row["start_ts"]), row["start_ts"])
        windows = (
            (
                " Recent windows (last 45 min, newest first): "
                + "; ".join(
                    f"{app} — {title} ({duration(seconds)}){new(first_seen[(app, title)])}"
                    for (app, title), seconds in recent.items()
                )
                + "."
            )
            if recent
            else ""
        )
        processes = " Running apps/games: " + ", ".join(self._processes) + "." if self._processes else ""
        images = self.image_perception.describe() if self.image_perception else ""
        return (
            right
            + (" Last 3h: " + ", ".join(f"{k} {duration(totals[k])}" for k in top) + "." if top else "")
            + windows
            + media
            + processes
            + ("\n" + images if images else "")
        )

    def fresh(self, since: float) -> list[str]:
        """Windows that first appeared after `since` (what's new since her last text).

        Raw shell commands are left out on purpose: shown every turn, she fixated on them.
        """
        items: list[str] = []
        first: dict[tuple[str, str], float] = {}
        for row in self.db.activity_since(since - 6 * 3600):
            key = (row["app"], row["title"])
            first[key] = min(first.get(key, row["start_ts"]), row["start_ts"])
        own = self.cfg["companion"].get("name", "Shiori").lower()
        for (app, title), start in sorted(first.items(), key=lambda kv: kv[1]):
            # Skip the chat window itself: he's talking to her there.
            if start > since and title not in ("(private)", "") and title.lower() != own:
                items.append(f"{app} — {title[:100]}")
        return items[-5:]

    def current(self) -> dict:
        return {k: self._current.get(k) for k in ("current_app", "current_title", "category", "since")} | {
            "summary": self.summary()
        }
