"""Single-loop local companion service and socket operation dispatch."""

from __future__ import annotations

import asyncio
import contextlib
import json
import logging
import math
import shutil
import signal
import time
from collections.abc import Coroutine
from dataclasses import dataclass, field
from logging.handlers import RotatingFileHandler
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

from . import config, notify, preferences, safety
from .chat import ChatEngine
from .identity import Identity, roleplay_identity, shiori_identity
from .llm import missing_model
from .model_service import ModelService
from .perception import ImagePerception
from .protocol import MAX_LINE, encode, msg_to_wire, read_obj
from .roleplay import Roleplays, generate_text, run_io
from .studio import Studio

log = logging.getLogger("shiori.daemon")


ID_MAX = 2**63 - 1
# Ops that need no {"ev": "ok"} unless the client asked for a reply with a rid.
QUIET_OPS = frozenset({"send", "typing", "focus", "pic", "regen", "edit_last"})
# Ops after which every client gets a fresh state snapshot.
STATE_CHANGING_OPS = frozenset({"dnd", "set", "focus", "clear_crisis", "wipe_chat"})
REQUIRED_MODEL_KEYS = frozenset(
    {
        ("models", "chat"),
        ("models", "helper"),
        ("models", "embed"),
        ("models", "vision"),
        ("image", "checkpoint"),
        ("image", "controlnet"),
    }
)
POSITIVE_KEYS = frozenset(
    {"poll_seconds", "tick_seconds", "typing_cps", "history_messages", "glance_minutes", "image_max_mb"}
)


class Request:
    """One client request with typed, validated field access."""

    def __init__(self, data: dict) -> None:
        self.data = data

    def __contains__(self, key: str) -> bool:
        return key in self.data

    def get(self, key: str, default: Any = None) -> Any:
        return self.data.get(key, default)

    def integer(self, key: str, default: int, low: int, high: int) -> int:
        """An int clamped to [low, high]; booleans are rejected."""
        value = self.data.get(key, default)
        if isinstance(value, bool) or not isinstance(value, int):
            raise ValueError(f"{key} must be an integer")
        return max(low, min(high, value))

    def ident(self, key: str = "id") -> int:
        """A database row id."""
        return self.integer(key, 0, 1, ID_MAX)

    def boolean(self, key: str, default: bool = False) -> bool:
        value = self.data.get(key, default)
        if not isinstance(value, bool):
            raise ValueError(f"{key} must be a boolean")
        return value

    def text(self, key: str, default: str = "") -> str:
        value = self.data.get(key, default)
        if not isinstance(value, str):
            raise ValueError(f"{key} must be text")
        return value.strip()


@dataclass(eq=False)
class Connection:
    writer: asyncio.StreamWriter
    focused: bool = False
    typing: bool = False
    lock: asyncio.Lock = field(default_factory=asyncio.Lock)
    queue: asyncio.Queue = field(default_factory=lambda: asyncio.Queue(maxsize=500))
    writer_task: asyncio.Task | None = None


class Daemon:
    """Injectable service core; main() owns process resources and shutdown."""

    def __init__(
        self,
        cfg: config.Config,
        db: Any,
        llm: Any,
        sensors: Any,
        activity: Any,
        mood: Any,
        world: Any,
        autonomy: Any,
        images: Any,
        memory: Any,
        chat: ChatEngine | None = None,
    ) -> None:
        self.cfg, self.db, self.llm = cfg, db, llm
        db.kv_set("crisis_detection", cfg.get("safety", "crisis_detection", True))
        safety.crisis_active(db, cfg)
        self.sensors, self.activity, self.mood, self.world = sensors, activity, mood, world
        self.autonomy, self.images, self.memory = autonomy, images, memory
        self.clients: set[Connection] = set()
        self.snapshot = None
        self.pending_events: list[tuple[str, dict]] = []
        self.perception = ImagePerception(cfg, llm)
        self.activity.image_perception = self.perception
        self.tasks: set[asyncio.Task] = set()
        self._client_tasks: set[asyncio.Task] = set()
        self.chat = chat or ChatEngine(
            cfg,
            db,
            llm,
            memory,
            mood,
            world,
            activity,
            sensors,
            images,
            self.broadcast,
            lambda: self.snapshot,
        )
        self.chat.on_user_activity = autonomy.on_user_message
        self.roleplays = getattr(self.chat, "roleplays", None) or Roleplays(db)
        try:
            self.roleplays.seed_defaults()
        except (OSError, ValueError):
            log.exception("could not install the default role-play scenes")
        self.studio = Studio(cfg, db, llm, images, self.roleplays, self.broadcast)
        self._rp_jobs: dict[int, asyncio.Task] = {}
        self._rp_generation_lock = asyncio.Lock()
        self.models = ModelService(cfg, self.broadcast)

    @property
    def identity(self) -> Identity:
        return getattr(self.chat, "identity", None) or shiori_identity(self.cfg)

    @property
    def session_id(self) -> int | None:
        return getattr(self.chat, "session_id", None)

    async def _generate_roleplay(self, rid: int, what: str) -> None:
        try:
            async with self._rp_generation_lock:
                row = self.roleplays.get(rid)
                if what in ("text", "both"):
                    await self.broadcast(
                        {"ev": "rp_progress", "id": rid, "stage": "text", "index": 0, "total": 1, "pct": 0}
                    )
                    fields = await generate_text(
                        row["inputs"], row["title"], row["character"], row["use_her_face"], llm=self.llm
                    )
                    row = self.roleplays.update(rid, fields)
                    await self.broadcast(
                        {"ev": "rp_progress", "id": rid, "stage": "text", "index": 1, "total": 1, "pct": 100}
                    )
                    await self.broadcast({"ev": "rp_updated", "row": row})
                if what in ("portraits", "both"):

                    async def progress(index, total, pct, path):
                        await self.broadcast(
                            {
                                "ev": "rp_progress",
                                "id": rid,
                                "stage": "portraits",
                                "index": index,
                                "total": total,
                                "pct": pct,
                            }
                        )

                    row = await self.roleplays.portraits(rid, self.images, progress)
                    await self.broadcast({"ev": "rp_updated", "row": row})
        except asyncio.CancelledError:
            await self.broadcast({"ev": "rp_error", "id": rid, "message": "cancelled"})
            raise
        except Exception as exc:
            log.exception("role-play generation failed")
            await self.broadcast({"ev": "rp_error", "id": rid, "message": str(exc)})
        finally:
            self._rp_jobs.pop(rid, None)

    def spawn(self, coro: Coroutine[Any, Any, Any], name: str) -> asyncio.Task:
        task = asyncio.create_task(coro, name=name)
        self.tasks.add(task)

        def finished(done: asyncio.Task) -> None:
            self.tasks.discard(done)
            if not done.cancelled() and (exc := done.exception()) is not None:
                log.error("background task %s failed", name, exc_info=(type(exc), exc, exc.__traceback__))

        task.add_done_callback(finished)
        return task

    def state(self) -> dict:
        """Build the exact state event used for welcome and periodic updates."""
        dnd = self.db.kv_get("dnd_until")
        return {
            "ev": "state",
            "identity": self.identity_wire(),
            "mood": self.mood.to_wire(),
            "world": self.world.current() if self.identity.activity else {},
            "user_activity": self.activity.current() if self.identity.activity else {},
            "system": self.sensors.to_wire(self.snapshot)
            if self.snapshot is not None and self.identity.activity
            else {},
            "status": self.world.status() if self.identity.activity else "online",
            "crisis": safety.crisis_active(self.db, self.cfg),
            "dnd_until": dnd if dnd and dnd > time.time() else None,
        }

    def identity_wire(self) -> dict:
        """Publish asset locations so clients don't guess the daemon's data root."""
        identity = self.identity
        directory = self.cfg.home_dir
        if identity.mode == "roleplay" and (session := self.roleplays.active()):
            directory = self.roleplays.root / session["snapshot"]["slug"]
        return identity.to_wire() | {"portraits_dir": str(directory)}

    def history_wire(self, limit: int, before: int | None = None) -> list[dict]:
        """Normal chat keeps scene boundary cards, without exposing scene turns."""
        if self.session_id is not None:
            rows = self.db.recent_messages(limit, before, session=self.session_id)
        else:
            params = []
            where = "(m.session IS NULL OR (m.role='system' AND m.kind='rp_start'))"
            if before is not None:
                where += " AND m.id < ?"
                params.append(before)
            rows = list(
                reversed(
                    self.db.query(
                        "SELECT m.*, i.path AS image_path, i.spice AS image_spice FROM messages m "
                        "LEFT JOIN images i ON i.id=m.image_id WHERE "
                        + where
                        + " ORDER BY m.id DESC LIMIT ?",
                        (*params, limit),
                    )
                )
            )
        return [msg_to_wire(row) for row in rows]

    async def _send(self, client: Connection, event: dict) -> None:
        try:
            async with client.lock:
                client.writer.write(encode(event))
                await asyncio.wait_for(client.writer.drain(), timeout=5)
        except ConnectionError as exc:
            log.info("client gone: %s", type(exc).__name__)
            self._drop_client(client)
        except TimeoutError:
            log.warning("client send timed out; dropping client")
            self._drop_client(client)
        except Exception:
            log.exception("client send failed")
            self._drop_client(client)

    def _drop_client(self, client: Connection) -> None:
        self.clients.discard(client)
        if client.writer_task and client.writer_task is not asyncio.current_task():
            client.writer_task.cancel()
        try:
            client.writer.close()
        except Exception:
            log.exception("client close failed")

    async def _write_events(self, client: Connection) -> None:
        try:
            while client in self.clients:
                event = await client.queue.get()
                try:
                    await self._send(client, event)
                finally:
                    client.queue.task_done()
        finally:
            self._drop_client(client)

    def _enqueue(self, client: Connection, event: dict) -> None:
        try:
            client.queue.put_nowait(event)
        except asyncio.QueueFull:
            log.warning("dropping client with full event queue")
            self._drop_client(client)
            return
        if client.writer_task is None:
            task = asyncio.create_task(self._write_events(client), name="shiori-client-writer")
            client.writer_task = task
            self._client_tasks.add(task)
            task.add_done_callback(self._client_tasks.discard)

    async def broadcast(self, event: dict) -> None:
        """Drop dead clients without letting one reader stall every other client."""
        if event.get("ev") == "message" and event["msg"]["role"] == "her":
            if any(c.focused for c in self.clients):
                self.db.mark_seen("her", event["msg"]["id"], session=event["msg"].get("session"))
                event = {**event, "msg": {**event["msg"], "seen": True}}
            else:
                self.spawn(self._notify_message(event["msg"]), "shiori-notify")
        for client in list(self.clients):
            self._enqueue(client, event)
        if event.get("ev") == "message":
            await self.broadcast(self.state())

    async def _notify_message(self, msg: dict) -> None:
        image = msg.get("image")
        preview = None
        body = msg.get("text", "")
        if image:
            limit = int(self.cfg["image"]["notify_preview_max_spice"])
            if image["spice"] <= limit:
                preview = Path(image["path"])
            else:
                body = "sent you a photo"
        identity = shiori_identity(self.cfg)
        session = None
        if msg.get("session") is not None:
            session = self.db.one("SELECT * FROM rp_sessions WHERE id=?", (msg["session"],))
            if session:
                identity = roleplay_identity(session)
        icon = (
            self.roleplays.root / session["snapshot"]["slug"] / "avatar.png"
            if identity.mode == "roleplay" and msg.get("session") is not None and session
            else self.cfg.home_dir / "avatar.png"
        )
        await notify.notify(
            self.cfg, identity.name, body or "sent you a photo", icon if icon.exists() else None, preview
        )

    async def handle_op(self, client: Connection, request: dict) -> None:
        """Validate and dispatch one socket operation, echoing a supplied rid."""

        async def reply(event: dict) -> None:
            if "rid" in request:
                event = {**event, "rid": request["rid"]}
            await self._send(client, event)

        op = request.get("op")
        try:
            handler = getattr(self, f"_op_{op}", None) if isinstance(op, str) and op.isidentifier() else None
            if handler is None:
                raise ValueError(f"unknown op: {op}")
            if op in ("hello", "gallery", "studio_history"):
                await asyncio.to_thread(self.db.prune_missing_images)
            result = await handler(client, Request(request))
            if result is not None:
                await reply(result)
            elif "rid" in request or op not in QUIET_OPS:
                await reply({"ev": "ok"})
            if op in STATE_CHANGING_OPS:
                await self.broadcast(self.state())
        except asyncio.CancelledError:
            raise
        except (ValueError, TypeError, KeyError) as exc:
            await reply({"ev": "error", "message": str(exc)})
        except Exception:
            log.exception("operation failed: %s", op)
            await reply({"ev": "error", "message": "operation failed; see daemon log"})

    # ---- operations ---------------------------------------------------------------
    # Each _op_<name> handles {"op": "<name>"}. It returns the reply event, or None for a
    # plain {"ev": "ok"}. ValueError, TypeError and KeyError become {"ev": "error"} replies.

    async def _op_hello(self, client: Connection, req: Request) -> dict | None:
        return {
            "ev": "welcome",
            "name": self.identity.name,
            "identity": self.identity_wire(),
            "user": self.cfg.user_name,
            "state": self.state(),
            "history": self.history_wire(60),
            "missing_models": await self.models.missing(),
        }

    async def _op_send(self, client: Connection, req: Request) -> dict | None:
        message, attachments = await self._incoming_message(client, req)
        await self.chat.on_user_message(message, attachments)
        return None

    async def _op_edit_last(self, client: Connection, req: Request) -> dict | None:
        message, attachments = await self._incoming_message(client, req)
        self.spawn(self.chat.edit_last(message, attachments), "shiori-edit-request")
        return None

    async def _incoming_message(self, client: Connection, req: Request) -> tuple[str, list[dict]]:
        message = req.text("text")
        attachments = req.get("attachments") or []
        if (
            not isinstance(attachments, list)
            or len(attachments) > 20
            or not all(isinstance(a, dict) and isinstance(a.get("path"), str) for a in attachments)
        ):
            raise ValueError("attachments must be a list of {path, source}")
        if not message and not attachments:
            raise ValueError("message is empty")
        if client.typing:  # sending ends typing
            client.typing = False
            await self.chat.on_typing(any(c.typing for c in self.clients))
        return message, attachments

    async def _op_typing(self, client: Connection, req: Request) -> dict | None:
        client.typing = req.boolean("on")
        await self.chat.on_typing(any(c.typing for c in self.clients))
        return None

    async def _op_focus(self, client: Connection, req: Request) -> dict | None:
        client.focused = req.boolean("focused")
        if client.focused:
            self.db.mark_seen("her", session=self.session_id)
        return None

    async def _op_history(self, client: Connection, req: Request) -> dict | None:
        before = req.integer("before_id", 0, 0, ID_MAX) if req.get("before_id") is not None else None
        return {
            "ev": "history",
            "session": self.session_id,
            "messages": self.history_wire(req.integer("limit", 60, 1, 500), before),
        }

    async def _op_search(self, client: Connection, req: Request) -> dict | None:
        rows = self.db.search_messages(req.text("text"), req.integer("limit", 100, 1, 100))

        def scene_title(row: dict) -> str:
            return json.loads(row["scene_snapshot"]).get("title", "") if row.get("scene_snapshot") else ""

        return {
            "ev": "search",
            "messages": [msg_to_wire(row) | {"scene_title": scene_title(row)} for row in rows],
        }

    async def _op_history_around(self, client: Connection, req: Request) -> dict | None:
        mid = req.ident()
        rows = self.db.history_around(mid, req.integer("limit", 60, 1, 500))
        return {"ev": "history_around", "id": mid, "messages": [msg_to_wire(row) for row in rows]}

    async def _op_state(self, client: Connection, req: Request) -> dict | None:
        return self.state()

    async def _op_gallery(self, client: Connection, req: Request) -> dict | None:
        images = self.db.list_images(
            req.integer("limit", 500, 1, 1000),
            req.boolean("favorites"),
            req.text("source") or "all",
            req.integer("before_id", ID_MAX, 1, ID_MAX),
        )
        return {"ev": "gallery", "images": images}

    async def _op_image_fav(self, client: Connection, req: Request) -> dict | None:
        self.db.set_image(req.ident(), favorite=int(req.boolean("favorite")))
        return None

    async def _op_image_delete(self, client: Connection, req: Request) -> dict | None:
        image_id = req.ident()
        image = self.db.get_image(image_id)
        if not image:
            return None
        source = Path(image["path"]).resolve()
        gallery = (self.cfg.home_dir / "gallery").resolve()
        if not source.is_relative_to(gallery) or source == gallery:
            raise ValueError("image is outside her gallery")

        def move() -> None:  # deleted photos go to a trash folder, never straight to oblivion
            trash = gallery / ".trash"
            trash.mkdir(parents=True, exist_ok=True)
            if source.exists():
                source.rename(trash / f"{image_id}-{time.time_ns()}-{source.name}")

        await asyncio.to_thread(move)
        self.db.delete_image(image_id)
        return None

    async def _op_image_info(self, client: Connection, req: Request) -> dict | None:
        row = self.db.get_image(req.ident())
        if not row:
            raise ValueError("image does not exist")
        return {"ev": "image_info", "image": row}

    async def _op_image_reroll(self, client: Connection, req: Request) -> dict | None:
        return {"ev": "studio_started", "job_id": self.studio.reroll(req.ident(), self.spawn)}

    async def _op_memories(self, client: Connection, req: Request) -> dict | None:
        return {"ev": "memories", "memories": self.db.list_memories(active_only=True)}

    async def _op_memory_add(self, client: Connection, req: Request) -> dict | None:
        value = req.text("text")
        if not value or len(value) > 30000:
            raise ValueError("memory text must be 1..30000 characters")
        importance = req.integer("importance", 3, 1, 5)
        pinned = req.boolean("pinned", True)
        embedding = (await self.llm.embed(["search_document: " + value]))[0]
        mid = self.db.add_memory("life", value, importance, embedding, pinned=pinned, source="user")
        return {"ev": "ok", "id": mid}

    async def _op_memory_delete(self, client: Connection, req: Request) -> dict | None:
        self.db.delete_memory(req.ident())
        return None

    async def _op_memory_edit(self, client: Connection, req: Request) -> dict | None:
        memory_id = req.ident()
        fields: dict[str, Any] = {}
        if "text" in req:
            value = req.text("text")
            if not value:
                raise ValueError("memory text is empty")
            fields.update(text=value, embedding=(await self.llm.embed(["search_document: " + value]))[0])
        if "importance" in req:
            fields["importance"] = req.integer("importance", 2, 1, 5)
        for key in ("pinned", "active"):
            if key in req:
                fields[key] = req.boolean(key)
        self.db.update_memory(memory_id, **fields)
        return None

    async def _op_world(self, client: Connection, req: Request) -> dict | None:
        return {
            "ev": "world",
            "room": self.world.room_text(),
            "log": self.world.log(time.time()),
            "current": self.world.current(),
        }

    async def _op_pic(self, client: Connection, req: Request) -> dict | None:
        description = req.text("description")
        if not description:
            raise ValueError("description is empty")
        await self.chat.request_photo(description, req.integer("spice", 0, 0, 3))
        return None

    async def _op_regen(self, client: Connection, req: Request) -> dict | None:
        self.spawn(self.chat.regen(), "shiori-regen-request")
        return None

    # ---- role-play operations ---------------------------------------------------------

    async def _op_rp_list(self, client: Connection, req: Request) -> dict | None:
        return {"ev": "rp_list", "roleplays": self.roleplays.list()}

    async def _op_rp_get(self, client: Connection, req: Request) -> dict | None:
        return {"ev": "rp_get", "row": self.roleplays.get(req.ident())}

    async def _op_rp_create(self, client: Connection, req: Request) -> dict | None:
        row = self.roleplays.create(
            req.text("title"), req.text("character"), req.get("inputs", {}), req.boolean("use_her_face", True)
        )
        await self.broadcast({"ev": "rp_updated", "row": row})
        return {"ev": "rp_created", "row": row}

    async def _op_rp_update(self, client: Connection, req: Request) -> dict | None:
        fields = req.get("fields", {k: v for k, v in req.data.items() if k not in ("op", "rid", "id")})
        if not isinstance(fields, dict):
            raise ValueError("fields must be an object")
        result = {"ev": "rp_updated", "row": self.roleplays.update(req.ident(), fields)}
        await self.broadcast(result)
        return result

    async def _op_rp_delete(self, client: Connection, req: Request) -> dict | None:
        rid = req.ident()
        active = self.roleplays.active()
        if active and active["roleplay_id"] == rid:
            raise ValueError("cannot delete the active role-play")
        if task := self._rp_jobs.get(rid):
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)
        await run_io(self.roleplays.delete, rid)
        await self.broadcast({"ev": "rp_deleted", "id": rid})
        return None

    async def _op_rp_set_ready(self, client: Connection, req: Request) -> dict | None:
        result = {"ev": "rp_updated", "row": self.roleplays.ready(req.ident())}
        await self.broadcast(result)
        return result

    async def _op_rp_generate(self, client: Connection, req: Request) -> dict | None:
        rid = req.ident()
        self.roleplays.get(rid)  # raises for an unknown id
        what = req.text("what") or "both"
        if what not in ("text", "portraits", "both"):
            raise ValueError("what must be text, portraits or both")
        if rid in self._rp_jobs:
            raise ValueError("generation is already running for this role-play")
        if what != "text" and not self.cfg["image"]["enabled"]:
            raise ValueError("image generation is disabled")
        task = self.spawn(self._generate_roleplay(rid, what), "shiori-rp-generate")
        self._rp_jobs[rid] = task

        def cancelled_before_start(done: asyncio.Task) -> None:
            if self._rp_jobs.pop(rid, None) is not None and done.cancelled():
                self.spawn(
                    self.broadcast({"ev": "rp_error", "id": rid, "message": "cancelled"}),
                    "shiori-rp-cancelled",
                )

        task.add_done_callback(cancelled_before_start)
        return None

    async def _op_rp_sessions(self, client: Connection, req: Request) -> dict | None:
        rid = req.ident()
        sessions = self.db.query(
            "SELECT s.*, (SELECT count(*) FROM messages m WHERE m.session=s.id) AS length "
            "FROM rp_sessions s WHERE s.roleplay_id=? AND s.ended IS NOT NULL ORDER BY s.started DESC",
            (rid,),
        )
        return {"ev": "rp_sessions", "roleplay_id": rid, "sessions": sessions}

    async def _op_rp_continue(self, client: Connection, req: Request) -> dict | None:
        sid = req.ident("session_id")
        old = self.db.one("SELECT * FROM rp_sessions WHERE id=? AND ended IS NOT NULL", (sid,))
        if not old:
            raise ValueError("past scene does not exist")
        if self.chat.session_id is not None:
            raise ValueError("end the active scene first")
        self.spawn(self._transition_roleplay(old["roleplay_id"], sid), "shiori-rp-continue")
        return None

    async def _op_rp_start(self, client: Connection, req: Request) -> dict | None:
        rid = req.ident()
        if self.roleplays.get(rid)["status"] != "ready":
            raise ValueError("role-play is not ready")
        self.spawn(self._transition_roleplay(rid), "shiori-rp-transition")
        return None

    async def _op_rp_end(self, client: Connection, req: Request) -> dict | None:
        if self.chat.session_id is None:
            raise ValueError("no role-play is running")
        self.spawn(self._transition_roleplay(None), "shiori-rp-transition")
        return None

    async def _op_rp_reset(self, client: Connection, req: Request) -> dict | None:
        if self.roleplays.active():
            raise ValueError("cannot reset role-plays during an active session")
        tasks = list(self._rp_jobs.values())
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        result = {"ev": "rp_list", "roleplays": await run_io(self.roleplays.reset)}
        await self.broadcast(result)
        return result

    async def _op_roleplay_freeze_defaults(self, client: Connection, req: Request) -> dict | None:
        async with self._rp_generation_lock:
            await run_io(self.roleplays.freeze_defaults)
        return None

    # ---- studio --------------------------------------------------------------------

    async def _op_studio_generate(self, client: Connection, req: Request) -> dict | None:
        result: dict[str, Any] = {"ev": "studio_started", "job_id": self.studio.start(req.data, self.spawn)}
        cap = safety.spice_allowed(self.db)
        result["spice_cap"] = cap
        if req.get("spice", 0) > cap:
            result["message"] = f"Spice capped at {cap} for the current safety setting"
        return result

    async def _op_studio_cancel(self, client: Connection, req: Request) -> dict | None:
        self.studio.cancel(req.text("job_id"))
        return None

    async def _op_studio_history(self, client: Connection, req: Request) -> dict | None:
        return {"ev": "studio_history", "jobs": self.db.studio_history(req.integer("limit", 20, 1, 100))}

    # ---- preferences and settings ------------------------------------------------------

    async def _op_get_preferences(self, client: Connection, req: Request) -> dict | None:
        return {"ev": "preferences", **await asyncio.to_thread(preferences.load)}

    async def _op_set_preferences(self, client: Connection, req: Request) -> dict | None:
        value = req.get("preferences", {k: v for k, v in req.data.items() if k not in ("op", "rid")})
        return {"ev": "preferences", **await asyncio.to_thread(preferences.save, value)}

    async def _op_reset_preferences(self, client: Connection, req: Request) -> dict | None:
        return {"ev": "preferences", **await asyncio.to_thread(preferences.reset)}

    async def _op_set(self, client: Connection, req: Request) -> dict | None:
        section, key = req.text("section"), req.text("key")
        if section not in config.DEFAULTS or key not in config.DEFAULTS[section]:
            raise ValueError("unknown configuration key")
        value = req.get("value")
        default = config.DEFAULTS[section][key]
        if type(value) is not type(default) and not (type(default) is float and type(value) is int):
            raise ValueError("configuration value has the wrong type")
        if isinstance(value, float) and not math.isfinite(value):
            raise ValueError("configuration value must be finite")
        if type(default) is float:
            value = float(value)
        if isinstance(value, str):
            if (section, key) in REQUIRED_MODEL_KEYS and not value.strip():
                raise ValueError("model name must not be empty")
            if key in ("ollama_url", "comfy_url"):
                _local_url(value)
        if isinstance(value, int | float) and not isinstance(value, bool):
            if key in POSITIVE_KEYS and value <= 0:
                raise ValueError("configuration value must be positive")
            if key == "min_gap_minutes" and value < 0:
                raise ValueError("min_gap_minutes must be non-negative")
        await asyncio.to_thread(self.cfg.set, section, key, value)
        if (section, key) == ("safety", "crisis_detection"):
            self.db.kv_set("crisis_detection", value)
            safety.crisis_active(self.db, self.cfg)
        return None

    # ---- model picker ----------------------------------------------------------------

    async def _op_models_list(self, client: Connection, req: Request) -> dict | None:
        return await self.models.state()

    async def _op_models_assign(self, client: Connection, req: Request) -> dict | None:
        await asyncio.to_thread(self.models.assign, req.text("role"), req.text("name"))
        return await self.models.state()

    async def _op_models_image(self, client: Connection, req: Request) -> dict | None:
        await asyncio.to_thread(self.models.assign_image, req.text("key"), req.text("name"))
        self.images.forget_capabilities()
        return await self.models.state()

    async def _op_models_preset(self, client: Connection, req: Request) -> dict | None:
        await asyncio.to_thread(self.models.apply_preset, req.text("preset"), req.text("content", "censored"))
        self.images.forget_capabilities()
        return await self.models.state()

    async def _op_models_get(self, client: Connection, req: Request) -> dict | None:
        names, files = req.get("names", []), req.get("files", [])
        if not all(isinstance(v, list) and all(isinstance(i, str) for i in v) for v in (names, files)):
            raise ValueError("names and files must be lists of strings")
        self.models.start(names, files)
        return await self.models.state()

    async def _op_models_cancel(self, client: Connection, req: Request) -> dict | None:
        await self.models.cancel()
        return None

    # ---- promises, safety, housekeeping ----------------------------------------------

    async def _op_promises(self, client: Connection, req: Request) -> dict | None:
        return {"ev": "promises", "promises": self.db.open_promises()}

    async def _op_promise_close(self, client: Connection, req: Request) -> dict | None:
        self.db.close_promise(req.ident())
        return None

    async def _op_clear_crisis(self, client: Connection, req: Request) -> dict | None:
        safety.clear_crisis(self.db)
        return None

    async def _op_wipe_chat(self, client: Connection, req: Request) -> dict | None:
        await self.wipe_chat(req.boolean("also_delete_photos"))
        return None

    async def _op_dnd(self, client: Connection, req: Request) -> dict | None:
        minutes = req.integer("minutes", 0, 0, 10080)
        self.db.kv_set("dnd_until", time.time() + minutes * 60 if minutes else None)
        return None

    async def _transition_roleplay(self, rid: int | None, continuation: int | None = None) -> None:
        try:
            if rid is None:
                await self.chat.end_roleplay()
            else:
                if continuation is not None:
                    await self.chat.start_roleplay(rid, continuation=continuation)
                else:
                    await self.chat.start_roleplay(rid)
            self.pending_events.clear()
            await self.broadcast(self.state())
        except Exception as exc:
            log.exception("role-play transition failed")
            await self.broadcast({"ev": "error", "message": str(exc)})

    async def wipe_chat(self, also_delete_photos: bool = False) -> None:
        """Reset chat with all chat-derived writers paused; optional files stay in her home."""

        async def reset() -> None:
            was_roleplay = self.session_id is not None
            if was_roleplay:
                await self.chat._end_roleplay(summarize=False)
            if also_delete_photos:
                tasks = list(self.studio.jobs.values())  # portrait batches yield to the wipe between renders
                for task in tasks:
                    task.cancel()
                await asyncio.gather(*tasks, return_exceptions=True)
                async with self.images._job():
                    await asyncio.to_thread(self._delete_gallery)
                    await asyncio.to_thread(self.images.clear_outputs)
                    self.db.wipe_chat(also_delete_photos=True)
            else:
                self.db.wipe_chat()
            # Feelings and their reasons came from the wiped chat, and so did the pictures he shared.
            if not was_roleplay:
                self.mood.reset()
            await asyncio.to_thread(self._delete_home_dirs, ("shared",))
            for client in self.clients:
                client.typing = False
            await self.broadcast({"ev": "chat_wiped", "also_delete_photos": also_delete_photos})

        await self.chat.reset(reset)

    def _delete_gallery(self) -> None:
        self._delete_home_dirs(("gallery",))

    def _delete_home_dirs(self, names: tuple[str, ...]) -> None:
        home = self.cfg.home_dir.resolve()
        directories = [home / name for name in names]
        for directory in directories:
            if directory.is_symlink():
                raise ValueError(f"refusing to wipe linked {directory.name} directory")
        for directory in directories:
            if directory.exists():
                shutil.rmtree(directory)
            directory.mkdir(parents=True, exist_ok=True)

    async def accept(self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        client = Connection(writer)
        task = asyncio.current_task()
        assert task is not None
        self._client_tasks.add(task)
        self.clients.add(client)
        try:
            while True:
                obj = await read_obj(reader)
                if obj is None:
                    break
                await self.handle_op(client, obj)
        except asyncio.CancelledError:
            raise
        except (ValueError, UnicodeError) as exc:
            await self._send(client, {"ev": "error", "message": str(exc)})
        except (OSError, ConnectionError):
            pass
        except Exception:
            log.exception("client handler failed")
        finally:
            self._drop_client(client)
            self._client_tasks.discard(task)
            if client.typing:
                await self.chat.on_typing(any(c.typing for c in self.clients))
            writer.close()
            with contextlib.suppress(OSError):
                await writer.wait_closed()

    async def sensor_loop(self) -> None:
        while True:
            try:
                if not self.identity.activity:
                    self.pending_events.clear()
                    self.mood.tick(time.time(), None, True)
                    await asyncio.sleep(max(0.1, float(self.cfg["sensors"]["poll_seconds"])))
                    continue
                previous = self.snapshot
                snap = await self.sensors.snapshot()
                now = time.time()
                if not self.identity.activity:
                    self.snapshot = snap
                    self.pending_events.clear()
                    self.mood.tick(now, None, True)
                    await asyncio.sleep(max(0.1, float(self.cfg["sensors"]["poll_seconds"])))
                    continue
                self.activity.record(snap)
                present = self.activity.user_present(snap)
                events = self.sensors.detect_events(previous, snap)
                for kind, data in events:
                    self.db.add_event(kind, data)
                    self.mood.apply_event(kind, data)
                world_events = self.world.tick(now, self.mood, present)
                for kind, data in world_events:
                    self.db.add_event(kind, data)
                    self.mood.apply_event(kind, data)
                events += world_events
                self.mood.tick(now, snap, present)
                self.snapshot = snap
                self.pending_events.extend(events)
                # Bound downtime accumulation without losing recent events.
                self.pending_events = self.pending_events[-1000:]
            except asyncio.CancelledError:
                raise
            except Exception:
                log.exception("sensor tick failed")
            await asyncio.sleep(max(0.1, float(self.cfg["sensors"]["poll_seconds"])))

    async def image_perception_loop(self) -> None:
        while True:
            try:
                if self.identity.activity:
                    self.pending_events.extend(await self.perception.poll(self.snapshot))
                self.pending_events = self.pending_events[-1000:]
            except asyncio.CancelledError:
                raise
            except Exception:
                log.exception("image perception tick failed")
            await asyncio.sleep(max(1, float(self.cfg["sensors"]["poll_seconds"])))

    async def state_loop(self) -> None:
        while True:
            try:
                await self.broadcast(self.state())
            except asyncio.CancelledError:
                raise
            except Exception:
                log.exception("state broadcast failed")
            await asyncio.sleep(15)

    async def autonomy_loop(self) -> None:
        while True:
            try:
                now = time.time()
                events, self.pending_events = self.pending_events, []
                if not self.identity.autonomy:
                    await asyncio.sleep(max(0.1, float(self.cfg["autonomy"]["tick_seconds"])))
                    continue
                intent = self.autonomy.decide(
                    now,
                    self.snapshot,
                    typing=self.chat.typing,
                    dnd_until=self.db.kv_get("dnd_until"),
                    events=events,
                )
                if intent and intent.kind in ("message", "photo", "glance"):
                    sent = await self.chat.proactive(intent)
                    self.autonomy.record_sent(intent, delivered=sent)
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                if name := missing_model(exc):
                    log.error("autonomy tick failed: model %s is not downloaded", name)
                else:
                    log.exception("autonomy tick failed")
            await asyncio.sleep(max(0.1, float(self.cfg["autonomy"]["tick_seconds"])))

    async def startup_models(self) -> None:
        try:
            async with self.llm.gpu_lock:
                if not await self.llm.reload_if_split():
                    await self.llm.warm()
        except Exception:
            log.exception("startup model warm failed")
        try:
            avatar = await self.images.ensure_avatar() if self.cfg["image"]["enabled"] else None
        except Exception:
            avatar = None
            log.exception("startup avatar failed")
        try:
            if avatar:
                await self.images.ensure_mood_portraits()
        except Exception:
            log.exception("startup mood portraits failed")

    async def shutdown(self) -> None:
        """Stop all users of the DB before its owner closes it."""
        await self.models.cancel()
        tasks = list(self.tasks | self._client_tasks)
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        await self.chat.close()
        for client in list(self.clients):
            client.writer.close()
        self.clients.clear()
        try:
            await self.images.shutdown()
        finally:
            self.mood.save()


def _local_url(url: str) -> None:
    parsed = urlsplit(url)
    if parsed.scheme != "http" or parsed.hostname != "127.0.0.1" or parsed.username or parsed.password:
        raise ValueError("model services must use http://127.0.0.1")


async def main() -> None:
    """Run until SIGINT/SIGTERM, with a private socket and orderly shutdown."""
    # Import other workers' modules only when actually starting the service.
    from .activity import ActivityTracker
    from .autonomy import Autonomy
    from .db import DB
    from .imagegen import ImageService
    from .llm import LLM
    from .memory import Memory
    from .mood import MoodEngine
    from .sensors import Sensors
    from .world import World

    cfg = config.load_config()
    config.LOG_FILE.parent.mkdir(parents=True, exist_ok=True)
    logging.getLogger("httpx").setLevel(logging.WARNING)
    logging.getLogger("httpcore").setLevel(logging.WARNING)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(name)s %(levelname)s %(message)s",
        handlers=[
            RotatingFileHandler(config.LOG_FILE, maxBytes=2 * 1024 * 1024, backupCount=3),
            logging.StreamHandler(),
        ],
    )
    _local_url(cfg["models"]["ollama_url"])
    _local_url(cfg["image"]["comfy_url"])
    path = config.SOCKET_PATH
    path.parent.mkdir(parents=True, exist_ok=True)
    # A separate flock closes the probe/bind race between simultaneous launchers.
    import fcntl

    lockfile = (config.DATA_DIR / "daemon.lock").open("a")
    try:
        fcntl.flock(lockfile, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        lockfile.close()
        log.error("daemon already running")
        raise SystemExit(1) from None
    db = llm = service = server = None
    owns_socket = False
    loop = asyncio.get_running_loop()
    stop = asyncio.Event()
    installed_signals = []
    try:
        try:
            _, writer = await asyncio.wait_for(asyncio.open_unix_connection(str(path)), timeout=1)
        except OSError:
            if path.exists():
                if not path.is_socket():
                    raise RuntimeError("refusing to remove a non-socket at SOCKET_PATH") from None
                path.unlink()
        else:
            writer.close()
            await writer.wait_closed()
            log.error("socket is already accepting connections")
            raise SystemExit(1)
        db, llm = DB(config.DB_FILE), LLM(cfg)
        sensors = Sensors(cfg)
        activity = ActivityTracker(db, cfg)
        mood = MoodEngine(db, cfg)
        world = World(db, cfg)
        autonomy = Autonomy(db, cfg, mood, activity, world)
        images = ImageService(cfg, db, llm)
        memory = Memory(db, llm, cfg)
        # No seed import: persona/user_profile.md is in every prompt, so memory only holds what she learns in chat.
        service = Daemon(cfg, db, llm, sensors, activity, mood, world, autonomy, images, memory)
        # Set umask across bind so the socket is never briefly world-readable.
        import os

        old_umask = os.umask(0o177)
        try:
            try:
                server = await asyncio.start_unix_server(service.accept, str(path), limit=MAX_LINE)
            except OSError as exc:
                # Logged so `daemon did not start; check daemon.log` finds the reason there.
                log.error("cannot listen on %s: %s", path, exc)
                raise
            owns_socket = True
            path.chmod(0o600)
        finally:
            os.umask(old_umask)
        for signum in (signal.SIGINT, signal.SIGTERM):
            loop.add_signal_handler(signum, stop.set)
            installed_signals.append(signum)
        service.spawn(service.sensor_loop(), "shiori-sensors")
        service.spawn(sensors.idle.run(), "shiori-input-idle")
        service.spawn(service.state_loop(), "shiori-state")
        service.spawn(service.image_perception_loop(), "shiori-image-perception")
        service.spawn(service.autonomy_loop(), "shiori-autonomy")
        service.spawn(service.startup_models(), "shiori-warm")
        log.info("%s is listening on %s", cfg.name, path)
        await stop.wait()
    finally:
        for signum in installed_signals:
            loop.remove_signal_handler(signum)
        if server:
            server.close()
        try:
            if service:
                await service.shutdown()
        finally:
            try:
                # Python 3.12 waits for active connections here; close clients
                # first or shutdown would wait forever for a connected TUI.
                if server:
                    await server.wait_closed()
            finally:
                try:
                    if llm:
                        await llm.close()
                finally:
                    if db:
                        db.close()
                    if owns_socket:
                        path.unlink(missing_ok=True)
                    lockfile.close()
