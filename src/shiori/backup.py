"""Offline CLI backups using SQLite's online snapshot API."""

from __future__ import annotations

import json
import shutil
import sqlite3
from contextlib import closing
from datetime import UTC, datetime
from pathlib import Path

from . import config


def create_backup(out: Path | None = None, *, cfg=None) -> Path:
    """Copy a consistent database and selected assets without contacting the daemon."""
    cfg = cfg or config.load_config()
    timestamp = datetime.now().astimezone()
    destination = (
        (out or Path.home() / "ShioriBackups" / timestamp.strftime("%Y-%m-%d_%H%M")).expanduser().resolve()
    )
    sources = (cfg.home_dir.resolve(), config.DATA_DIR.resolve(), config.CONFIG_DIR.resolve())
    if any(destination == source or destination.is_relative_to(source) for source in sources):
        raise ValueError("backup destination must be outside the source directories")
    if destination.exists():
        raise ValueError("backup destination already exists; choose a new directory")
    if not config.DB_FILE.is_file():
        raise ValueError("database does not exist")
    destination.mkdir(parents=True, mode=0o700)
    try:
        data = destination / "data"
        data.mkdir()
        with (
            closing(sqlite3.connect(config.DB_FILE.resolve().as_uri() + "?mode=ro", uri=True)) as source,
            closing(sqlite3.connect(data / "shiori.db")) as target,
        ):
            source.backup(target)
            counts = {
                table: target.execute(f'SELECT count(*) FROM "{table}"').fetchone()[0]
                for table in ("messages", "images", "memories", "promises", "roleplays", "rp_sessions")
            }

        def copy_tree(source: Path, target: Path, excluded: set[str]) -> None:
            if not source.is_dir() or source.is_symlink():
                return
            target.mkdir(parents=True, exist_ok=True)
            for child in source.iterdir():
                if child.name in excluded or child.is_symlink():
                    continue
                if child.is_dir():
                    copy_tree(child, target / child.name, excluded)
                elif child.is_file():
                    shutil.copy2(child, target / child.name)

        copy_tree(cfg.home_dir, destination / "home", {"shared", ".trash"})
        for name in ("roleplays", "roleplay_defaults"):
            copy_tree(config.DATA_DIR / name, data / name, set())
        copy_tree(config.CONFIG_DIR, destination / "config", {"discord.toml"})
        files = {
            str(path.relative_to(destination)): path.stat().st_size
            for path in destination.rglob("*")
            if path.is_file()
        }
        manifest = {
            "timestamp": timestamp.astimezone(UTC).isoformat(),
            "counts": counts,
            "file_count": len(files),
            "bytes": sum(files.values()),
            "files": files,
            "sources": {
                "home": str(cfg.home_dir),
                "data": str(config.DATA_DIR),
                "config": str(config.CONFIG_DIR),
            },
        }
        (destination / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
        # Backups contain personal conversation and configuration data.
        destination.chmod(0o700)
        return destination
    except BaseException:
        shutil.rmtree(destination)
        raise
