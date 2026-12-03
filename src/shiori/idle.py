"""Wayland input-idle notifications without collecting keys or requiring privileges.

Only wl_display, wl_registry, wl_seat and ext_idle_notifier_v1 are used. These
objects exchange scalar/string messages and never transfer file descriptors.
The wire definitions follow the installed Wayland core and ext-idle-notify XML.
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
import os
import struct
import time
from pathlib import Path

log = logging.getLogger("shiori.idle")


def _uint(value: int) -> bytes:
    return struct.pack("=I", value)


def _string(value: str) -> bytes:
    data = value.encode() + b"\0"
    return _uint(len(data)) + data + b"\0" * (-len(data) % 4)


def _message(object_id: int, opcode: int, payload: bytes = b"") -> bytes:
    return struct.pack("=II", object_id, ((8 + len(payload)) << 16) | opcode) + payload


async def _frame(reader: asyncio.StreamReader) -> tuple[int, int, bytes]:
    object_id, header = struct.unpack("=II", await reader.readexactly(8))
    size, opcode = header >> 16, header & 0xFFFF
    if size < 8 or size % 4:
        raise ValueError("invalid Wayland frame")
    return object_id, opcode, await reader.readexactly(size - 8)


class WaylandIdleMonitor:
    """Monitor compositor-level input idleness; None means use the sensor fallback."""

    def __init__(self) -> None:
        self.ready = False
        self._idled_at: float | None = None

    def seconds(self) -> float | None:
        if not self.ready:
            return None
        return max(0, time.monotonic() - self._idled_at) if self._idled_at is not None else 0.0

    async def _session(self, path: Path) -> None:
        reader, writer = await asyncio.wait_for(asyncio.open_unix_connection(str(path)), 3)
        globals_: dict[str, tuple[int, int]] = {}
        try:
            # Object IDs: display=1, registry=2, sync callback=3, notifier=4,
            # seat=5, notification=6. No surfaces or keyboard objects are created.
            writer.write(_message(1, 1, _uint(2)) + _message(1, 0, _uint(3)))
            await writer.drain()
            async with asyncio.timeout(3):
                while True:
                    obj, opcode, data = await _frame(reader)
                    if obj == 2 and opcode == 0:
                        name, length = struct.unpack_from("=II", data)
                        interface = data[8 : 8 + length - 1].decode()
                        version = struct.unpack_from("=I", data, 8 + (length + 3) // 4 * 4)[0]
                        globals_[interface] = (name, version)
                    elif obj == 3 and opcode == 0:
                        break
                    elif obj == 1 and opcode == 0:
                        raise RuntimeError("Wayland rejected idle discovery")
            if "wl_seat" not in globals_ or "ext_idle_notifier_v1" not in globals_:
                raise RuntimeError("compositor has no ext-idle-notify support")
            name, advertised = globals_["ext_idle_notifier_v1"]
            version = min(2, advertised)
            writer.write(
                _message(2, 0, _uint(name) + _string("ext_idle_notifier_v1") + _uint(version) + _uint(4))
            )
            writer.write(
                _message(2, 0, _uint(globals_["wl_seat"][0]) + _string("wl_seat") + _uint(1) + _uint(5))
            )
            # v2 ignores idle inhibitors, so a video cannot mask hours of absence.
            writer.write(_message(4, 2 if version >= 2 else 1, _uint(6) + _uint(1000) + _uint(5)))
            await writer.drain()
            self.ready = True
            while True:
                obj, opcode, data = await _frame(reader)
                if obj == 6 and opcode == 0:
                    self._idled_at = time.monotonic() - 1
                elif obj == 6 and opcode == 1:
                    self._idled_at = None
                elif obj == 1 and opcode == 0:
                    raise RuntimeError("Wayland rejected idle notification")
                elif (
                    obj == 2
                    and opcode == 1
                    and struct.unpack("=I", data)[0] in (name, globals_["wl_seat"][0])
                ):
                    raise RuntimeError("Wayland idle global disappeared")
        finally:
            self.ready = False
            self._idled_at = None
            writer.close()
            with contextlib.suppress(OSError, TimeoutError):
                await asyncio.wait_for(writer.wait_closed(), 3)

    async def run(self) -> None:
        warned = False
        while True:
            try:
                display = os.environ.get("WAYLAND_DISPLAY")
                if not display:
                    raise RuntimeError("WAYLAND_DISPLAY is unset")
                path = Path(display)
                if not path.is_absolute():
                    path = Path(os.environ.get("XDG_RUNTIME_DIR", "/run/user/" + str(os.getuid()))) / path
                await self._session(path)
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                # Retried every minute; on X11 or a headless box that would flood the log.
                if not warned:
                    log.warning("Wayland idle unavailable (%s); using window/cursor activity", exc)
                    warned = True
                else:
                    log.debug("Wayland idle still unavailable: %s", exc)
            else:
                warned = False  # the session ended after working; say so again if it cannot come back
            await asyncio.sleep(60)
