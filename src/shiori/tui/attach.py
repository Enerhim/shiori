"""Attachments typed into the composer: pasted images ([Image #n]) and @path file references."""

from __future__ import annotations

import asyncio
import os
import re
import time
import uuid
from pathlib import Path
from typing import Any
from urllib.parse import unquote, urlparse

from shiori.shared import kind_of

# One pass over both forms keeps attachments in the order he wrote them.
TOKEN = re.compile(r'\[Image #(?P<n>\d+)\]|(?<!\S)@(?:"(?P<quoted>[^"]+)"|(?P<bare>(?:\\ |\S)+))')
_PATHLIKE = ("~", "/", "./", "../")
_IMAGE_TYPES = ("image/png", "image/jpeg", "image/webp", "image/gif", "image/avif", "image/bmp", "image/tiff")

_COMPLETION_TOKEN = re.compile(r'(?<!\S)@(?:"[^"\n]*"?|(?:\\ |[^\s"])*)')


def completion_token(text: str, cursor: int) -> tuple[int, int, str] | None:
    for match in _COMPLETION_TOKEN.finditer(text):
        if match.start() < cursor <= match.end():
            typed = text[match.start() + 1 : cursor].strip('"').replace("\\ ", " ")
            return match.start(), match.end(), typed
    return None


class PathCompleter:
    """Cache directory metadata briefly; scanning never runs on the UI thread."""

    def __init__(self):
        self.cache: dict[str, tuple[float, list[tuple[str, bool]]]] = {}

    @staticmethod
    def scan(directory: str) -> list[tuple[str, bool]]:
        try:
            with os.scandir(directory) as entries:
                return sorted(
                    ((entry.name, entry.is_dir()) for entry in entries),
                    key=lambda entry: (not entry[1], entry[0].casefold()),
                )
        except OSError:
            return []

    async def matches(self, typed: str) -> list[str]:
        if typed == "~":
            typed = "~/"
        parent, _, segment = typed.rpartition("/")
        prefix = parent + "/" if "/" in typed else ""
        try:
            directory = str(Path(prefix or ".").expanduser())
        except (OSError, RuntimeError):
            return []
        cached = self.cache.get(directory)
        if cached is None or time.monotonic() - cached[0] > 5:
            entries = await asyncio.to_thread(self.scan, directory)
            if len(self.cache) >= 64:
                self.cache.clear()
            self.cache[directory] = time.monotonic(), entries
        else:
            entries = cached[1]
        return [
            prefix + name + ("/" if is_dir else "")
            for name, is_dir in entries
            if name.startswith(segment) and (not name.startswith(".") or segment.startswith("."))
        ][:12]


def resolve(text: str) -> Path | None:
    """An existing file from a typed, dropped or URI form of a path, else None."""
    text = text.strip().strip("'\"")
    if text.startswith("file://"):
        text = unquote(urlparse(text).path)
    path = Path(text.replace("\\ ", " ")).expanduser()
    try:
        return path if path.is_file() else None
    except OSError:
        return None


def collect(text: str, pasted: dict[int, Path]) -> tuple[str, list[dict], list[str]]:
    """Split a composer message into (text, attachments, unknown paths).

    Only placeholders still present in the text are attached, so deleting "[Image #2]"
    drops that image. An @path that doesn't name a file stays in the text as typed.
    """
    attachments: list[dict] = []
    missing: list[str] = []

    def take(match: re.Match) -> str:
        if match["n"] is not None:
            path = pasted.get(int(match["n"]))
            if path is None:
                return match[0]
            attachments.append({"path": str(path), "source": "paste"})
            return _GAP
        typed = match["quoted"] or match["bare"]
        path = resolve(typed)
        if path is None:
            if typed.startswith(_PATHLIKE):
                missing.append(typed)
            return match[0]
        attachments.append({"path": typed.replace("\\ ", " "), "source": "path"})
        return _GAP

    cleaned = TOKEN.sub(take, text)
    if not attachments:
        return text, attachments, missing
    # Tidy only the lines a token was taken from, so indented code next to an image survives.
    lines = []
    for line in cleaned.splitlines():
        if _GAP in line:
            line = re.sub(rf"[ \t]*{_GAP}[ \t]*", " ", line).strip()
            if not line:
                continue
        lines.append(line)
    return "\n".join(lines).strip("\n").rstrip(), attachments, missing


_GAP = "\0"  # marks where an attachment token was removed


def at_token(path: Path | str) -> str:
    text = str(path)
    home = str(Path.home())
    if text.startswith(home + "/"):
        text = "~" + text[len(home) :]
    return f'@"{text}"' if " " in text else f"@{text}"


def is_image(path: Path) -> bool:
    return kind_of(path) == "Image"


async def _wl_paste(*args: str, limit: int = 60 * 1024 * 1024) -> bytes | None:
    try:
        proc = await asyncio.create_subprocess_exec(
            "wl-paste", *args, stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.DEVNULL
        )
    except OSError:
        return None
    try:
        out, _ = await asyncio.wait_for(proc.communicate(), timeout=5)
    except TimeoutError:
        # A stuck clipboard owner must not leave wl-paste running forever.
        if proc.returncode is None:
            proc.kill()
            await proc.wait()
        return None
    if proc.returncode != 0 or len(out) > limit:
        return None
    return out


async def read_clipboard(paste_dir: Path) -> tuple[str, Any] | None:
    """('image', saved path) | ('files', [paths]) | ('text', str) | None, from the Wayland clipboard."""
    types_raw = await _wl_paste("--list-types")
    if types_raw is None:
        return None
    types = types_raw.decode(errors="replace").split()
    image_type = next((t for t in _IMAGE_TYPES if t in types), None) or next(
        (t for t in types if t.startswith("image/")), None
    )
    if image_type:
        data = await _wl_paste("--no-newline", "--type", image_type)
        if data:
            paste_dir.mkdir(parents=True, exist_ok=True)
            suffix = "." + image_type.split("/", 1)[1].split(";")[0].replace("jpeg", "jpg").replace(
                "svg+xml", "svg"
            )
            target = paste_dir / f"{time.strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:8]}{suffix}"
            await asyncio.to_thread(target.write_bytes, data)
            return "image", target
    if "text/uri-list" in types:
        data = await _wl_paste("--no-newline", "--type", "text/uri-list")
        files = [
            p
            for line in (data or b"").decode(errors="replace").splitlines()
            if line.strip() and not line.startswith("#") and (p := resolve(line))
        ]
        if files:
            return "files", files
    text_type = next((t for t in types if t.startswith("text/plain")), None) or (
        "UTF8_STRING" if "UTF8_STRING" in types else None
    )
    if text_type:
        data = await _wl_paste("--no-newline", "--type", text_type, limit=4 * 1024 * 1024)
        if data is not None:
            return "text", data.decode(errors="replace")
    return None
