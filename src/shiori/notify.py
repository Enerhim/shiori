"""Desktop notifications and an optional action to open the conversation."""

from __future__ import annotations

import asyncio
import logging
import sys
from pathlib import Path

from .config import Config

log = logging.getLogger("shiori.notify")


async def notify(cfg: Config, title: str, body: str, icon: Path | None, image: Path | None = None) -> None:
    """Wait for notify-send's Open action; callers must supply only safe previews."""
    command = ["notify-send", "-a", cfg.name, "--action=open=Open", "--wait", "-t", "15000"]
    if icon:
        command += ["-i", str(icon)]
    if image:
        command += ["-h", "string:image-path:" + str(image)]
    command += ["--", title, body]
    process = None
    try:
        process = await asyncio.create_subprocess_exec(
            *command, stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.DEVNULL
        )
        output, _ = await asyncio.wait_for(process.communicate(), timeout=120)
        if output.decode().strip() == "open":
            terminal = await asyncio.create_subprocess_exec(
                "kitty",
                "--class",
                "shiori",
                "-e",
                sys.executable,
                "-m",
                "shiori.cli",
                stdout=asyncio.subprocess.DEVNULL,
                stderr=asyncio.subprocess.DEVNULL,
                start_new_session=True,
            )
            await terminal.wait()
    except asyncio.CancelledError:
        raise
    except FileNotFoundError:
        log.warning("desktop notification tool or kitty is unavailable")
    except Exception:
        log.exception("desktop notification failed")
    finally:
        if process is not None and process.returncode is None:
            process.kill()
            await process.wait()
