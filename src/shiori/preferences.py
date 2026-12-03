"""Reloadable persona defaults and user preferences, independent of configuration."""

from __future__ import annotations

import copy
import logging
import os
import tempfile
import tomllib
from functools import lru_cache
from pathlib import Path
from typing import Any

import tomli_w

from . import config

log = logging.getLogger("shiori.preferences")
SECTIONS = ("likes", "dislikes", "romance", "limits")
IMAGE_KEYS = ("extra_tags", "blocked_tags")
LEGACY = {"romance": "kinks"}


def validate(value: Any) -> dict:
    """Validate the complete socket shape; empty lists deliberately clear defaults."""
    if not isinstance(value, dict) or set(value) != {*SECTIONS, "image"}:
        raise ValueError("preferences must contain likes, dislikes, romance, limits and image")
    if not isinstance(value["image"], dict) or set(value["image"]) != set(IMAGE_KEYS):
        raise ValueError("image must contain extra_tags and blocked_tags")

    def items(raw: Any) -> list[str]:
        if not isinstance(raw, list) or len(raw) > 60:
            raise ValueError("each preference list must contain at most 60 items")
        if any(not isinstance(s, str) or not s.strip() or len(s) > 200 for s in raw):
            raise ValueError("preferences must be non-empty strings of at most 200 characters")
        return [s.strip() for s in raw]

    return {k: items(value[k]) for k in SECTIONS} | {
        "image": {k: items(value["image"][k]) for k in IMAGE_KEYS}
    }


@lru_cache(maxsize=8)
def _read(path: str, mtime_ns: int, size: int) -> dict:
    with Path(path).open("rb") as stream:
        return tomllib.load(stream)


def _file(path: Path) -> dict:
    try:
        stat = path.stat()
        return _read(str(path), stat.st_mtime_ns, stat.st_size)
    except FileNotFoundError:
        return {}
    except (OSError, ValueError):
        log.exception("Cannot load preferences from %s", path)
        return {}


def load() -> dict:
    """Merge defaults with any lists explicitly supplied in the user's file."""
    result: dict[str, Any] = {k: [] for k in SECTIONS} | {"image": {k: [] for k in IMAGE_KEYS}}
    for path in (config.persona_path("preferences.toml"), config.CONFIG_DIR / "preferences.toml"):
        raw = _file(path)
        candidate = copy.deepcopy(result)
        for key in SECTIONS:
            # Older files call the romance list "kinks".
            value = raw.get(key, raw.get(LEGACY.get(key, ""), None))
            if value is not None:
                candidate[key] = value.get("items") if isinstance(value, dict) else value
        if "image" in raw:
            if not isinstance(raw["image"], dict):
                log.warning("Invalid image preferences in %s", path)
                continue
            candidate["image"].update(raw["image"])
        try:
            result = validate(candidate)
        except ValueError:
            log.warning("Ignoring invalid preferences in %s", path)
    return result


def save(value: dict) -> dict:
    """Atomically save a complete set of overrides and return the normalized values."""
    prefs = validate(value)
    config.CONFIG_DIR.mkdir(parents=True, exist_ok=True)
    path = config.CONFIG_DIR / "preferences.toml"
    data = {k: {"items": prefs[k]} for k in SECTIONS} | {"image": prefs["image"]}
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=config.CONFIG_DIR,
            prefix=".preferences-",
            suffix=".toml",
            delete=False,
        ) as stream:
            temporary = Path(stream.name)
            stream.write(tomli_w.dumps(data))
        os.replace(temporary, path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
    _read.cache_clear()
    return prefs


def reset() -> dict:
    """Remove overrides so subsequent edits to the defaults are reflected too."""
    (config.CONFIG_DIR / "preferences.toml").unlink(missing_ok=True)
    _read.cache_clear()
    return load()


def render() -> list[str]:
    titles = (
        "Things you like",
        "Things you dislike",
        "How you like to flirt",
        "Your limits (say no warmly, in character)",
    )
    prefs = load()
    return [
        "# " + title + "\n" + "\n".join("- " + s for s in prefs[key])
        for key, title in zip(SECTIONS, titles, strict=True)
        if prefs[key]
    ]
