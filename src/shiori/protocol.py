"""Newline JSON transport shared by the daemon, TUI, and command line.

Preferences operations (ordinary rid request/reply via Client.request):
  get_preferences: no fields
  set_preferences: likes=[...], dislikes=[...], romance=[...], limits=[...],
      image={extra_tags: [...], blocked_tags: [...]}
      The complete shape may also be nested under "preferences".
  reset_preferences: no fields; removes the override file and reloads defaults.
All three return {"ev": "preferences", "likes": [...], "dislikes": [...],
    "romance": [...], "limits": [...], "image": {...}, "rid": ...}.
Every list allows 0..60 non-empty strings, each at most 200 characters.
Invalid values return the usual {"ev": "error", "message": ..., "rid": ...}.

wipe_chat: also_delete_photos: bool (default False); resets chat and learned memories.
Returns ok and broadcasts {"ev": "chat_wiped", "also_delete_photos": bool}.

Role-play and Image Studio operations/events are documented in SPEC.md, phase 2.
Messages include session; transition markers additionally include their public meta.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import logging
import math
from collections.abc import AsyncIterator
from pathlib import Path
from typing import Any
from uuid import uuid4

from .config import SOCKET_PATH

log = logging.getLogger("shiori.protocol")
MAX_LINE = 4 * 1024 * 1024


def encode(obj: dict) -> bytes:
    """Encode one JSON object, including its terminating newline."""

    def sanitize(value: Any) -> Any:
        if isinstance(value, float) and not math.isfinite(value):
            return None
        if isinstance(value, dict):
            return {sanitize(k): sanitize(v) for k, v in value.items()}
        if isinstance(value, (list, tuple)):
            return [sanitize(v) for v in value]
        return value

    data = (
        json.dumps(sanitize(obj), ensure_ascii=False, separators=(",", ":"), allow_nan=False) + "\n"
    ).encode("utf-8")
    if len(data) > MAX_LINE:
        raise ValueError("socket message exceeds 4 MB")
    return data


async def read_obj(reader: asyncio.StreamReader) -> dict | None:
    """Read an object, returning None on EOF; reject malformed frames."""
    try:
        line = await reader.readline()
    except (ValueError, asyncio.LimitOverrunError) as exc:
        raise ValueError("socket message exceeds stream limit") from exc
    if not line:
        return None
    if len(line) > MAX_LINE or not line.endswith(b"\n"):
        raise ValueError("oversized or incomplete socket message")
    obj = json.loads(line.decode("utf-8"))
    if not isinstance(obj, dict):
        raise ValueError("socket message must be an object")
    return obj


def msg_to_wire(db_row: dict) -> dict:
    """Expose only the message fields defined by the socket protocol."""
    image = None
    if (
        db_row.get("image_id") is not None
        and db_row.get("image_path")
        and Path(db_row["image_path"]).is_file()
    ):
        image = {
            "id": db_row["image_id"],
            "path": str(db_row["image_path"]),
            "spice": db_row.get("image_spice", 0),
        }
    meta = db_row.get("meta")
    if not isinstance(meta, dict):
        meta = {}
    upload = meta.get("upload")
    if not isinstance(upload, dict):
        upload = {}
    if (
        image is None
        and upload.get("kind") == "Image"
        and upload.get("path")
        and Path(upload["path"]).is_file()
    ):
        # A picture he shared: a copy in her home, never blurred, not in her gallery.
        image = {"id": None, "path": str(upload["path"]), "spice": 0, "shared": True}
    return {
        "id": db_row["id"],
        "ts": db_row["ts"],
        "role": db_row["role"],
        "text": db_row.get("text", ""),
        "kind": db_row.get("kind", "chat"),
        "seen": bool(db_row.get("seen", False)),
        "image": image,
        **({"session": db_row["session"]} if "session" in db_row else {}),
        **(
            {
                "meta": {
                    k: meta[k]
                    for k in ("title", "character", "summary", "user_pov", "roleplay_id")
                    if k in meta
                }
            }
            if db_row.get("kind") in ("rp_start", "rp_end")
            else {}
        ),
    }


class Client:
    """One reader routes rid replies and queues broadcasts, reconnecting on EOF."""

    def __init__(self, path: Path | str = SOCKET_PATH):
        self.path = Path(path)
        self._reader: asyncio.StreamReader | None = None
        self._writer: asyncio.StreamWriter | None = None
        self._task: asyncio.Task | None = None
        self._connected = asyncio.Event()
        self._connect_lock = asyncio.Lock()
        self._send_lock = asyncio.Lock()
        self._queue: asyncio.Queue = asyncio.Queue()
        self._pending: dict[str, asyncio.Future] = {}
        self._closed = False
        self._hello: dict | None = None

    async def connect(self, path: Path | str | None = None) -> Client:
        """Connect initially (raising OSError if unavailable); then reconnect automatically."""
        if path is not None:
            self.path = Path(path)
        async with self._connect_lock:
            if self._connected.is_set():
                return self
            self._closed = False
            self._reader, self._writer = await asyncio.open_unix_connection(str(self.path), limit=MAX_LINE)
            self._connected.set()
            if self._task is None or self._task.done():
                self._task = asyncio.create_task(self._receive(), name="shiori-client")
        return self

    async def send(self, op: str, **kw: Any) -> None:
        """Send an operation; never replay a possibly committed mutation."""
        if self._closed:
            raise ConnectionError("client is closed")
        if self._task is None:
            await self.connect()
        await self._connected.wait()
        if self._closed:
            raise ConnectionError("client is closed")
        data = encode({**kw, "op": op})
        async with self._send_lock:
            writer = self._writer
            if writer is None or writer.is_closing():
                raise ConnectionError("socket disconnected")
            writer.write(data)
            await writer.drain()
            if op == "hello":
                self._hello = {k: v for k, v in kw.items() if k != "rid"}

    async def request(self, op: str, **kw: Any) -> dict:
        """Wait for this request's matching rid, independently of events()."""
        rid = str(kw.pop("rid", uuid4().hex))
        if rid in self._pending:
            raise ValueError("request id already pending")
        future = asyncio.get_running_loop().create_future()
        self._pending[rid] = future
        try:
            await self.send(op, rid=rid, **kw)
            return await asyncio.wait_for(future, timeout=120)
        finally:
            self._pending.pop(rid, None)
            if not future.done():
                future.cancel()
            elif not future.cancelled():
                future.exception()  # also consume a disconnect concurrent with send failure

    async def events(self) -> AsyncIterator[dict]:
        """Yield broadcasts until close; request replies go to request()."""
        while True:
            event = await self._queue.get()
            if event is None:
                return
            yield event

    def _fail_pending(self) -> None:
        for future in self._pending.values():
            if not future.done():
                future.set_exception(ConnectionError("socket disconnected"))

    async def _receive(self) -> None:
        delay = 0.25
        while not self._closed:
            try:
                assert self._reader is not None, "connect() sets the reader before receiving"
                obj = await read_obj(self._reader)
                if obj is None:
                    raise ConnectionError("daemon closed connection")
                future = self._pending.get(str(obj.get("rid", "")))
                if future is not None and not future.done():
                    future.set_result(obj)
                else:
                    await self._queue.put(obj)
                delay = 0.25
                continue
            except asyncio.CancelledError:
                raise
            except (OSError, ValueError, ConnectionError):
                self._connected.clear()
                self._fail_pending()
                if self._writer:
                    self._writer.close()
                    with contextlib.suppress(OSError):
                        await self._writer.wait_closed()
            while not self._closed:
                try:
                    await asyncio.sleep(delay)
                    self._reader, self._writer = await asyncio.open_unix_connection(
                        str(self.path), limit=MAX_LINE
                    )
                    if self._hello is not None:
                        self._writer.write(encode({"op": "hello", **self._hello}))
                        await self._writer.drain()
                    self._connected.set()
                    break
                except asyncio.CancelledError:
                    raise
                except OSError:
                    delay = min(delay * 2, 10)

    async def close(self) -> None:
        """Stop reconnecting and release the socket and pending requests."""
        self._closed = True
        self._connected.set()  # release senders so they can observe closure
        if self._task:
            self._task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await self._task
        self._fail_pending()
        if self._writer:
            self._writer.close()
            with contextlib.suppress(OSError):
                await self._writer.wait_closed()
        await self._queue.put(None)
