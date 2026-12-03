"""Files he shares with her: pasted images and files pointed at with @path.

Everything here only reads his files. Images are decoded (any format Pillow, pillow-heif
or rsvg-convert can open), converted to PNG/JPEG and copied into her home so the TUI can
show them and they stay after he moves the original. Other files are described, not copied.
"""

from __future__ import annotations

import base64
import hashlib
import io
import mimetypes
import subprocess
import time
from pathlib import Path
from typing import Any, cast

from PIL import Image, ImageOps

try:  # HEIC/HEIF phone photos
    from pillow_heif import register_heif_opener

    register_heif_opener()
except ImportError:  # pragma: no cover - optional
    pass

IMAGE_MAX_BYTES = 60 * 1024 * 1024
TEXT_MAX_BYTES = 64 * 1024
STORED_MAX_SIDE = 2560
CAPTION_MAX_SIDE = 1024

IMAGE_SUFFIXES = {
    ".png",
    ".jpg",
    ".jpeg",
    ".jpe",
    ".jfif",
    ".webp",
    ".gif",
    ".bmp",
    ".dib",
    ".tif",
    ".tiff",
    ".ico",
    ".icns",
    ".avif",
    ".heic",
    ".heif",
    ".tga",
    ".ppm",
    ".pgm",
    ".pbm",
    ".pnm",
    ".qoi",
    ".dds",
    ".psd",
    ".pcx",
    ".sgi",
    ".xbm",
    ".jp2",
    ".j2k",
    ".svg",
    ".svgz",
}
_KINDS = [  # (label, suffixes); first match wins
    (
        "Video",
        {".mp4", ".mkv", ".webm", ".mov", ".avi", ".m4v", ".wmv", ".flv", ".mpg", ".mpeg", ".3gp", ".ts"},
    ),
    ("Audio", {".mp3", ".flac", ".wav", ".ogg", ".opus", ".m4a", ".aac", ".wma", ".aiff"}),
    ("PDF", {".pdf"}),
    ("Archive", {".zip", ".tar", ".gz", ".xz", ".zst", ".7z", ".rar", ".bz2"}),
    (
        "Document",
        {".doc", ".docx", ".odt", ".rtf", ".xls", ".xlsx", ".ods", ".ppt", ".pptx", ".odp", ".epub"},
    ),
]
TEXT_SUFFIXES = {
    ".txt",
    ".md",
    ".rst",
    ".log",
    ".csv",
    ".tsv",
    ".json",
    ".toml",
    ".yaml",
    ".yml",
    ".ini",
    ".cfg",
    ".conf",
    ".xml",
    ".html",
    ".css",
    ".py",
    ".js",
    ".ts",
    ".tsx",
    ".jsx",
    ".rs",
    ".go",
    ".c",
    ".h",
    ".cpp",
    ".hpp",
    ".java",
    ".kt",
    ".lua",
    ".sh",
    ".zsh",
    ".fish",
    ".sql",
    ".tex",
    ".srt",
}


def as_dict(value: Any) -> dict:
    """The value if it is a dict, else an empty one (for loosely shaped JSON)."""
    return value if isinstance(value, dict) else {}


def kind_of(path: Path) -> str:
    """'Image', 'Video', 'Audio', 'PDF', 'Archive', 'Document', 'Text' or 'File'."""
    suffix = path.suffix.lower()
    if suffix in IMAGE_SUFFIXES:
        return "Image"
    for label, suffixes in _KINDS:
        if suffix in suffixes:
            return label
    if suffix in TEXT_SUFFIXES:
        return "Text"
    mime = mimetypes.guess_type(path.name)[0] or ""
    if mime.startswith("image/"):
        return "Image"
    if mime.startswith("video/"):
        return "Video"
    if mime.startswith("audio/"):
        return "Audio"
    if mime.startswith("text/"):
        return "Text"
    return "File"


def _open_image(path: Path) -> Image.Image:
    if path.stat().st_size > IMAGE_MAX_BYTES:
        raise ValueError("image is too large")
    if path.suffix.lower() in {".svg", ".svgz"}:
        png = subprocess.run(
            ["rsvg-convert", "-w", "1600", "--keep-aspect-ratio", str(path)],
            capture_output=True,
            timeout=20,
            check=True,
        ).stdout
        image = Image.open(io.BytesIO(png))
    else:
        image = Image.open(path)
    image.seek(0)  # first frame of GIF/APNG/WebP animations
    image = ImageOps.exif_transpose(image)
    image.load()
    return image


def _flatten(image: Image.Image) -> tuple[Image.Image, bool]:
    """RGB or RGBA copy; True when it has real transparency."""
    if image.mode in ("RGBA", "LA", "PA") or (image.mode == "P" and "transparency" in image.info):
        rgba = image.convert("RGBA")
        low, _high = cast(tuple[int, int], rgba.getchannel("A").getextrema())
        if low < 255:
            return rgba, True
        return rgba.convert("RGB"), False
    return image.convert("RGB"), False


def import_image(path: Path, dest_root: Path) -> Path:
    """Decode an image of almost any format and store a PNG/JPEG copy in dest_root/YYYY-MM/."""
    image, alpha = _flatten(_open_image(path))
    image.thumbnail((STORED_MAX_SIDE, STORED_MAX_SIDE))
    digest = hashlib.sha1(f"{path}:{time.time_ns()}".encode()).hexdigest()[:10]
    folder = dest_root / time.strftime("%Y-%m")
    folder.mkdir(parents=True, exist_ok=True)
    stem = time.strftime("%Y%m%d_%H%M%S_") + digest
    if alpha:
        target = folder / f"{stem}.png"
        image.save(target, "PNG", optimize=True)
    else:
        target = folder / f"{stem}.jpg"
        image.save(target, "JPEG", quality=92)
    return target


def caption_payload(path: Path) -> str:
    """Base64 JPEG, downscaled, for the local vision model."""
    image, _ = _flatten(_open_image(path))
    image = image.convert("RGB")
    image.thumbnail((CAPTION_MAX_SIDE, CAPTION_MAX_SIDE))
    buffer = io.BytesIO()
    image.save(buffer, "JPEG", quality=88)
    return base64.b64encode(buffer.getvalue()).decode("ascii")


def video_frame_payload(path: Path) -> str | None:
    """Base64 JPEG of one frame a second in, or None when ffmpeg can't read it."""
    for seek in ("1", "0"):
        try:
            data = subprocess.run(
                [
                    "ffmpeg",
                    "-v",
                    "error",
                    "-nostdin",
                    "-ss",
                    seek,
                    "-i",
                    str(path),
                    "-frames:v",
                    "1",
                    "-vf",
                    f"scale='min({CAPTION_MAX_SIDE},iw)':-2",
                    "-f",
                    "image2pipe",
                    "-vcodec",
                    "mjpeg",
                    "-",
                ],
                capture_output=True,
                timeout=30,
            ).stdout
        except (OSError, subprocess.TimeoutExpired):
            return None
        if data:
            return base64.b64encode(data).decode("ascii")
    return None


def text_excerpt(path: Path, limit: int = 3000) -> str:
    with path.open("rb") as stream:
        data = stream.read(TEXT_MAX_BYTES)
    if b"\0" in data[:4096]:
        return ""
    text = data.decode("utf-8", errors="replace").strip()
    return text[:limit] + ("\n[...]" if len(text) > limit else "")


def human_size(n: float) -> str:
    for unit in ("B", "KB", "MB", "GB"):
        if n < 1024 or unit == "GB":
            return f"{n:.0f} {unit}" if unit == "B" else f"{n:.1f} {unit}"
        n /= 1024
    return f"{n} B"
