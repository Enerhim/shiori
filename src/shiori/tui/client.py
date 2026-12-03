"""Independent newline-JSON socket client; never imports daemon protocol code."""

from __future__ import annotations

import asyncio
import json
import logging
from collections.abc import AsyncIterator
from pathlib import Path
from typing import Any

from shiori import config

log = logging.getLogger("shiori.tui.client")
MAX_LINE = 4 * 1024 * 1024


class Client:
    """Reconnect automatically; never replay messages after an uncertain delivery."""

    def __init__(self, path: Path | str | None = None, *, retry_delay: float = 0.5):
        self.path = Path(path) if path is not None else config.SOCKET_PATH
        self.retry_delay = retry_delay
        self.writer: asyncio.StreamWriter | None = None
        self.closed = False
        self._lock = asyncio.Lock()
        self._pending: dict[str, asyncio.Future] = {}
        self._serial = 0

    @property
    def connected(self) -> bool:
        return self.writer is not None and not self.writer.is_closing()

    async def send(self, op: str, **fields: Any) -> None:
        """Send one request, or raise ConnectionError while disconnected."""
        async with self._lock:
            if self.writer is None or self.writer.is_closing():
                raise ConnectionError("daemon not connected")
            line = (json.dumps({"op": op, **fields}, ensure_ascii=False) + "\n").encode()
            if len(line) > MAX_LINE:
                raise ValueError("request exceeds 4 MB")
            self.writer.write(line)
            await self.writer.drain()

    async def request(self, op: str, **fields: Any) -> dict:
        """Await a correlated daemon reply (15 second timeout)."""
        self._serial += 1
        rid = f"tui-{self._serial}"
        future = asyncio.get_running_loop().create_future()
        self._pending[rid] = future
        try:
            await self.send(op, rid=rid, **fields)
            return await asyncio.wait_for(future, 15)
        finally:
            self._pending.pop(rid, None)

    async def events(self) -> AsyncIterator[dict]:
        """Yield daemon events and local connection events until closed."""
        delay = self.retry_delay
        while not self.closed:
            try:
                reader, self.writer = await asyncio.open_unix_connection(str(self.path), limit=MAX_LINE)
                await self.send("hello", client="tui")
                delay = self.retry_delay
                yield {"ev": "connection", "connected": True}
                while not self.closed:
                    line = await reader.readline()
                    if not line:
                        raise ConnectionError("daemon disconnected")
                    if len(line) > MAX_LINE:
                        raise ValueError("daemon line exceeds 4 MB")
                    obj = json.loads(line)
                    if not isinstance(obj, dict):
                        raise ValueError("daemon event must be an object")
                    pending = self._pending.get(str(obj.get("rid")))
                    if pending is not None and not pending.done():
                        pending.set_result(obj)
                    if obj.get("ev") != "error" or "rid" not in obj:
                        yield obj
            except (OSError, ConnectionError, ValueError) as exc:
                log.debug("socket reconnect: %s", exc)
                yield {"ev": "connection", "connected": False}
            finally:
                if self.writer:
                    self.writer.close()
                    try:
                        await self.writer.wait_closed()
                    except OSError:
                        pass
                self.writer = None
                for future in self._pending.values():
                    if not future.done():
                        future.set_exception(ConnectionError("daemon disconnected"))
            if not self.closed:
                await asyncio.sleep(delay)
                delay = min(delay * 2, 15)

    async def close(self) -> None:
        self.closed = True
        if self.writer:
            self.writer.close()
