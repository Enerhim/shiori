"""Read-only discovery and local captioning of images he saves or opens."""

from __future__ import annotations

import asyncio
import base64
import logging
import re
import time
from collections import deque
from pathlib import Path
from typing import Any
from urllib.parse import unquote, urlsplit

from . import safety

log = logging.getLogger("shiori.perception")
EXTENSIONS = {".png", ".jpg", ".jpeg", ".webp", ".gif"}
VIEWERS = ("imv", "feh", "eog", "loupe", "gwenview", "firefox")


class ImagePerception:
    def __init__(self, cfg: Any, llm: Any) -> None:
        self.cfg, self.llm = cfg, llm
        self._known: dict[Path, tuple[int, int]] | None = None
        self._captions: dict[tuple[Path, tuple[int, int]], str] = {}
        self._recent: deque[tuple[float, str]] = deque(maxlen=5)
        self._viewer: tuple[str, str] | None = None
        self._queue: deque[tuple[Path, tuple[int, int], str]] = deque(maxlen=60)
        self._unresolved: deque[str] = deque(maxlen=10)

    def _files(self) -> dict[Path, tuple[int, int]]:
        files = {}
        limit = min(20, max(1, self.cfg["sensors"]["image_max_mb"])) * 1024 * 1024
        for folder in self.cfg["sensors"]["image_watch_dirs"]:
            root = Path(folder).expanduser()
            try:
                for path in root.iterdir():
                    try:
                        if path.suffix.lower() not in EXTENSIONS or path.is_symlink() or not path.is_file():
                            continue
                        stat = path.stat()
                        if 0 < stat.st_size <= limit:
                            files[path.resolve()] = (stat.st_mtime_ns, stat.st_size)
                    except OSError:
                        continue
            except OSError:
                continue
        return files

    def _opened(self, snap: Any, files: dict) -> Path | None:
        app, title = (
            str(getattr(snap, "active_class", "") or "").lower(),
            str(getattr(snap, "active_title", "") or ""),
        )
        if not any(viewer in app for viewer in VIEWERS) or title == "(private)":
            self._viewer = None
            return None
        identity = (app, title)
        if identity == self._viewer:
            return None
        self._viewer = identity
        # Prefer a local path from the title; browser URLs are never downloaded.
        candidates = [title, *re.findall(r"(?:file://)?/[^\n]*?\.(?:png|jpe?g|webp|gif)", title, re.I)]
        for candidate in candidates:
            if candidate.startswith("file://"):
                parsed = urlsplit(candidate)
                if parsed.netloc not in ("", "localhost"):
                    continue
                candidate = unquote(parsed.path)
            path = Path(candidate).expanduser()
            if path.is_absolute():
                try:
                    if path.suffix.lower() in EXTENSIONS and path.is_file() and not path.is_symlink():
                        return path.resolve()
                except OSError:
                    pass
        # Viewers commonly expose just the basename followed by their application name.
        matches = [path for path in files if path.name in title]
        return max(matches, key=lambda p: len(p.name)) if matches else None

    def _discover(self, snap: Any) -> None:
        files = self._files()
        if self._known is not None:
            for path, signature in sorted(files.items(), key=lambda p: p[1][0]):
                if signature != self._known.get(path):
                    self._queue.append((path, signature, "saved"))
        self._known = files
        previous_viewer = self._viewer
        opened = self._opened(snap, files)
        if opened is None and self._viewer is not None and self._viewer != previous_viewer:
            match = re.search(r"([^/\n]+?\.(?:png|jpe?g|webp|gif))(?=$|[\s?#])", self._viewer[1], re.I)
            if match:
                # A basename-only or remote browser title still supplies context.
                # Never fetch a URL or guess a local path outside the watched dirs.
                self._unresolved.append(match.group(1).strip()[:240])
        if opened is not None:
            try:
                stat = opened.stat()
                if 0 < stat.st_size <= min(20, max(1, self.cfg["sensors"]["image_max_mb"])) * 1024 * 1024:
                    self._queue.append((opened, (stat.st_mtime_ns, stat.st_size), "opened"))
            except OSError:
                pass

    def _read(self, path: Path, signature: tuple[int, int]) -> str:
        limit = min(20, max(1, self.cfg["sensors"]["image_max_mb"])) * 1024 * 1024
        with path.open("rb") as stream:
            data = stream.read(limit + 1)
        stat = path.stat()
        if not data or len(data) > limit or (stat.st_mtime_ns, stat.st_size) != signature:
            raise ValueError("image changed or exceeds the size limit")
        return base64.b64encode(data).decode("ascii")

    async def poll(self, snap: Any = None) -> list[tuple[str, dict]]:
        if not self.cfg["sensors"]["watch_images"]:
            return []
        await asyncio.to_thread(self._discover, snap)
        events = []
        while self._unresolved:
            filename = self._unresolved.popleft()
            observation = f"he just opened an image: {filename} (filename only; local image unavailable)"
            self._recent.append((time.time(), observation))
            events.append(("image_seen", {"observation": observation}))
        # Bound CPU work per poll. The separate loop never delays sensor snapshots.
        for _ in range(min(3, len(self._queue))):
            path, signature, action = self._queue.popleft()
            key = (path, signature)
            caption = self._captions.get(key)
            if caption is None:
                caption = path.name
                try:
                    encoded = await asyncio.to_thread(self._read, path, signature)
                    text = await asyncio.wait_for(self.llm.caption_image(encoded), timeout=45)
                    if isinstance(text, str) and text.strip():
                        caption = " ".join(text.split())[:600]
                except Exception:
                    log.warning("Image caption unavailable for %s; using filename", path.name, exc_info=True)
                self._captions[key] = caption
                if len(self._captions) > 100:
                    self._captions.pop(next(iter(self._captions)))
            now = time.time()
            observation = f"he just {action} an image: {caption} (filename: {path.name})"
            if safety.description_blocked(caption):
                observation += " [if anyone in it could be under 18: nothing sexual about them, ever]"
            self._recent.append((now, observation))
            events.append(("image_seen", {"observation": observation}))
        return events

    def describe(self) -> str:
        now = time.time()
        return "\n".join(
            f"{int(max(0, now - ts) / 60)} minutes ago: {text}"
            for ts, text in self._recent
            if now - ts < 2700
        )
