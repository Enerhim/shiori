"""Her life inside the PC: she wanders the real machine and notices real things.

Every activity looks at something that actually exists on his computer (read-only):
his latest commits and edits, running processes, pacman upgrades, shell history,
his Pictures/Downloads/Music, system vitals, and her own gallery. The
finding becomes something she can bring up in chat.
"""

from __future__ import annotations

import logging
import os
import random
import re
import time
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

import psutil

from .activity import duration

log = logging.getLogger("shiori.world")
HOME = Path.home()
IMAGE_EXT = {".png", ".jpg", ".jpeg", ".webp", ".gif"}
MUSIC_EXT = {".mp3", ".flac", ".ogg", ".opus", ".m4a", ".wav"}
SKIP_DIRS = {".git", ".venv", "venv", "node_modules", "__pycache__", "target", "build", "dist", ".cache"}


def _ago(ts: float) -> str:
    return duration(max(0, time.time() - ts)) + " ago"


def _walk(root: Path, max_depth: int, limit: int = 4000):
    """Yield files under root without descending into heavy or hidden dirs."""
    if not root.is_dir():
        return
    seen = 0
    for dirpath, dirnames, filenames in os.walk(root):
        depth = len(Path(dirpath).relative_to(root).parts)
        dirnames[:] = (
            [d for d in dirnames if d not in SKIP_DIRS and not d.startswith(".")] if depth < max_depth else []
        )
        for name in filenames:
            seen += 1
            if seen > limit:
                return
            yield Path(dirpath) / name


class Explorer:
    """Read-only looks at the machine. Each returns a short finding or None."""

    def __init__(self, cfg: Any, rng: random.Random, home: Path = HOME) -> None:
        self.cfg, self.rng, self.home = cfg, rng, home
        self.projects = home / "Programming"

    def commits(self) -> str | None:
        best = None
        for head in self.projects.glob("*/.git/logs/HEAD"):
            try:
                mtime = head.stat().st_mtime
                if best is None or mtime > best[0]:
                    best = (mtime, head)
            except OSError:
                continue
        if not best:
            return None
        try:
            last = best[1].read_text(errors="replace").strip().splitlines()[-1]
        except (OSError, IndexError):
            return None
        message = last.split("\t", 1)[1] if "\t" in last else ""
        message = re.sub(r"^(commit( \(\w+\))?|checkout|merge [^:]*|rebase[^:]*):\s*", "", message)[:120]
        repo = best[1].parents[2].name
        return (
            f'reading his latest git activity in {repo}: "{message}" ({_ago(best[0])})' if message else None
        )

    def edits(self) -> str | None:
        files = []
        try:
            projects = [p for p in self.projects.iterdir() if p.is_dir() and not p.name.startswith(".")]
        except OSError:
            return None
        # Scan each project on its own so one huge repo can't hide the others; logs are noise.
        for project in projects:
            for path in _walk(project, 4, limit=1500):
                if path.suffix in {".log", ".pyc", ".lock"}:
                    continue
                try:
                    files.append((path.stat().st_mtime, path))
                except OSError:
                    continue
        if not files:
            return None
        files.sort(reverse=True)
        named = ", ".join(f"{p.relative_to(self.projects)} ({_ago(t)})" for t, p in files[:3])
        return f"peeking at the files he edited most recently: {named}"

    def processes(self) -> str | None:
        procs = []
        for proc in psutil.process_iter(["name", "memory_info"]):
            try:
                procs.append((proc.info["memory_info"].rss, proc.info["name"]))
            except (psutil.Error, AttributeError, TypeError):
                continue
        top, names = [], set()
        for rss, name in sorted(procs, key=lambda p: p[0], reverse=True):
            if name and name not in names:
                names.add(name)
                top.append(f"{name} ({rss / 2**30:.1f} GB)")
            if len(top) == 3:
                break
        return f"people-watching his processes; the biggest right now: {', '.join(top)}" if top else None

    def pacman(self) -> str | None:
        try:
            lines = Path("/var/log/pacman.log").read_text(errors="replace").splitlines()[-400:]
        except OSError:
            return None
        ups = [
            m
            for m in (re.search(r"^\[([^\]]+)\] \[ALPM\] upgraded (\S+) \((.+)\)", line) for line in lines)
            if m
        ]
        if not ups:
            return None
        when = ups[-1].group(1)
        recent = [m.group(2) for m in ups if m.group(1)[:10] == when[:10]]
        return (
            f"reading pacman.log: on {when[:10]} he upgraded {len(recent)} packages, "
            f"including {', '.join(recent[-4:])}"
        )

    def shell(self) -> str | None:
        path = Path(self.cfg["sensors"].get("shell_history_file", self.home / ".zsh_history")).expanduser()
        try:
            with path.open("rb") as f:
                f.seek(max(0, path.stat().st_size - 4000))
                tail = f.read().decode(errors="replace").splitlines()
        except OSError:
            return None
        cmds = [re.sub(r"^: \d+:\d+;", "", line).strip() for line in tail if line.strip()]
        cmds = [c[:80] for c in cmds if c and not re.search(r"(?i)pass|token|secret|key=", c)]
        return (
            f"scrolling his shell history; the last things he ran: {' · '.join(cmds[-3:])}" if cmds else None
        )

    def pictures(self) -> str | None:
        files = [p for p in _walk(self.home / "Pictures", 3) if p.suffix.lower() in IMAGE_EXT]
        if not files:
            return None
        return f"flipping through his Pictures folder; stopped at {self.rng.choice(files).relative_to(self.home)}"

    def downloads(self) -> str | None:
        files = []
        for path in (self.home / "Downloads").glob("*"):
            try:
                files.append((path.stat().st_mtime, path.name))
            except OSError:
                continue
        if not files:
            return None
        files.sort(reverse=True)
        return "snooping through his Downloads; newest: " + ", ".join(
            f"{n} ({_ago(t)})" for t, n in files[:3]
        )

    def music(self) -> str | None:
        files = [p for p in _walk(self.home / "Music", 4) if p.suffix.lower() in MUSIC_EXT]
        if not files:
            return None
        return f"digging through his music folder; found {self.rng.choice(files).stem}"

    def vitals(self) -> str | None:
        try:
            up = duration(time.time() - psutil.boot_time())
            disk = psutil.disk_usage(str(self.home)).percent
            ram = psutil.virtual_memory().percent
        except (OSError, psutil.Error):
            return None
        return f"stretching inside the machine: up for {up}, RAM {ram:.0f}% used, disk {disk:.0f}% full"

    def network(self) -> str | None:
        try:
            io = psutil.net_io_counters()
        except (OSError, psutil.Error):
            return None
        return f"watching packets go by: {io.bytes_recv / 2**30:.1f} GB down and {io.bytes_sent / 2**30:.1f} GB up since boot"

    def gallery(self) -> str | None:
        photos = sorted((self.cfg.home_dir / "gallery").rglob("*.png"))
        if not photos:
            return None
        return f"going through your gallery of {len(photos)} photos of yourself, deciding which ones he hasn't seen"


@dataclass(frozen=True)
class Activity:
    key: str
    status: str = "online"
    minimum: int = 12
    maximum: int = 45


ACTIVITIES = [
    Activity(k)
    for k in (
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
    )
]
ACTIVITIES.append(Activity("sleep", "asleep", 40, 120))
SLEEP_TEXT = "dozing in swap while the PC idles"


class World:
    def __init__(self, db: Any, cfg: Any, home: Path = HOME) -> None:
        self.db, self.cfg = db, cfg
        self.rng = random.Random(time.time_ns())
        self.explorer = Explorer(cfg, self.rng, home)
        saved = db.kv_get("world_state", {})
        self._activity = next((a for a in ACTIVITIES if a.key == saved.get("activity")), None)
        self._detail = saved.get("detail", "") if self._activity else ""
        self._since = saved.get("since", 0)
        self._until = saved.get("until", 0)
        self._now = time.time()

    def _weight(self, activity: Activity, mood: Any) -> float:
        e = mood.state.emotions
        if activity.key in ("commits", "edits", "shell"):
            return 2.0  # what he's working on is the most interesting thing in here
        if activity.key in ("pictures", "downloads"):
            return 1 + 3 * e.get("jealousy", 0) + e.get("boredom", 0)
        if activity.key == "gallery":
            return 1 + 2 * e.get("loneliness", 0)
        return 1.0

    def _explore(self, activity: Activity) -> str | None:
        if activity.status == "asleep":
            return SLEEP_TEXT
        probe: Callable[[], str | None] = getattr(self.explorer, activity.key)
        try:
            return probe()
        except Exception:
            log.exception("exploring %s failed", activity.key)
            return None

    def tick(self, now: float, mood: Any, user_present: bool) -> list[tuple[str, dict]]:
        self._now = now
        hour = datetime.fromtimestamp(now).hour
        asleep = bool(self._activity and self._activity.status == "asleep")
        sleep = 4 <= hour < 10 and not user_present
        if (
            self._activity
            and now < self._until
            and not (asleep and user_present)
            and not (sleep and not asleep)
        ):
            return []
        pool = [a for a in ACTIVITIES if (a.status == "asleep") == sleep and a != self._activity]
        activity = detail = None
        while pool:
            pick = self.rng.choices(pool, weights=[self._weight(a, mood) for a in pool])[0]
            pool.remove(pick)
            detail = self._explore(pick)
            if detail:
                activity = pick
                break
        if activity is None:
            return []
        self._activity, self._detail = activity, detail
        self._since, self._until = now, now + self.rng.uniform(activity.minimum, activity.maximum) * 60
        self.db.log_world(activity.key, detail)
        self.db.kv_set("world_state", self.current() | {"until": self._until})
        return [("world_activity", self.current())]

    def current(self) -> dict:
        return {
            "activity": self._activity.key if self._activity else "",
            "detail": self._detail,
            "since": self._since,
            "status": self.status(),
        }

    def status(self) -> str:
        return self._activity.status if self._activity else "online"

    def describe(self) -> str:
        return f"You were {self._detail} (for {duration(self._now - self._since)})" if self._detail else ""

    def room_text(self) -> str:
        """Her home is a real folder; describe what is actually in it."""
        home = self.cfg.home_dir
        counts = {
            sub: sum(1 for p in (home / sub).rglob("*") if p.is_file()) if (home / sub).is_dir() else 0
            for sub in ("gallery", "notes")
        }
        return (
            f"Your home is {home}: {counts['gallery']} photos in your gallery, "
            f"{counts['notes']} notes. Everything else on this PC is his, and you can look at all of it.\n"
        )

    def log(self, now: float) -> list:
        return self.db.world_since(now - 86400)
