"""Texting cadence, reply generation, photo delivery, and turn bookkeeping."""

from __future__ import annotations

import asyncio
import inspect
import json
import logging
import re
import time
import unicodedata
from collections.abc import Awaitable, Callable, Coroutine
from datetime import datetime
from difflib import SequenceMatcher
from pathlib import Path
from typing import TYPE_CHECKING, Any

from . import persona, preferences, safety, shared
from .identity import Identity, roleplay_identity, shiori_identity
from .llm import missing_model
from .protocol import msg_to_wire
from .roleplay import Roleplays

if TYPE_CHECKING:
    from .activity import ActivityTracker
    from .autonomy import Intent
    from .config import Config
    from .db import DB
    from .imagegen import ImageService
    from .llm import LLM
    from .memory import Memory
    from .mood import MoodEngine
    from .sensors import Sensors, SystemSnapshot
    from .world import World

log = logging.getLogger("shiori.chat")


def filter_repeated_bubbles(bubbles: list[str], history: list[dict]) -> list[str]:
    """Discard echoes of his latest text, her recent lines, and this draft."""

    def normalized(text: str) -> str:
        return "".join(c for c in unicodedata.normalize("NFKC", text).casefold() if c.isalnum())

    # Any of his recent lines, not only the latest: the model sometimes replays an older one as hers.
    his = [m.get("text", "") or "" for m in history if m["role"] == "user"][-8:]
    hers = [
        line for m in history if m["role"] == "her" for line in m.get("text", "").splitlines() if line.strip()
    ][-12:]

    def words(text: str) -> set[str]:
        return set(
            re.findall(r"[a-z0-9']+", unicodedata.normalize("NFKC", text).casefold().replace("’", "'"))
        )

    def negations(bag: set[str]) -> set[str]:
        return {w for w in bag if w in {"not", "no", "never"} or w.endswith("n't")}

    # Older lines only count when long: "hey" back to an earlier "hey" is a greeting, not a replay.
    latest_values = [
        normalized(s)
        for i, text in enumerate(reversed(his))
        for s in [text, *text.splitlines()]
        if normalized(s) and (i == 0 or len(s.split()) >= 5)
    ]
    known = [(normalized(s), words(s)) for s in hers if normalized(s)]
    kept = []
    for bubble in bubbles:
        value, bag = normalized(bubble), words(bubble)
        # His words often belong in an answer. Only discard near-exact parroting.
        if value and any(
            SequenceMatcher(None, value, old, autojunk=False).ratio() >= 0.9 for old in latest_values
        ):
            continue
        repeated = False
        for old, old_bag in known:
            # A changed negation can reverse the meaning even with high character overlap.
            if negations(bag) != negations(old_bag):
                continue
            if (value and SequenceMatcher(None, value, old, autojunk=False).ratio() >= 0.85) or (
                len(bag) >= 4 and len(old_bag) >= 4 and len(bag & old_bag) / len(bag) >= 0.75
            ):
                repeated = True
                break
        if repeated:
            continue
        kept.append(bubble)
        if value:
            known.append((value, bag))
    return kept


_PROMISE_HINT = re.compile(r"\b(promis\w*|remind me|don't let me forget)\b", re.I)


OOC = re.compile(r"\(\(\s*(.+?)\s*\)\)", re.S)
RECALL_QUESTION = re.compile(
    r"\b(do|did|what do|how much do|can|have) you (still |even )?"
    r"(remember|recall|know about|forg[eo]t)\b",
    re.I,
)


class ChatEngine:
    def __init__(
        self,
        cfg: Config,
        db: DB,
        llm: LLM,
        memory: Memory,
        mood: MoodEngine,
        world: World,
        activity: ActivityTracker,
        sensors: Sensors,
        images: ImageService,
        broadcast: Callable[[dict], Awaitable[None]],
        get_snapshot: Callable[[], SystemSnapshot | None],
    ) -> None:
        self.cfg, self.db, self.llm, self.memory = cfg, db, llm, memory
        self.mood, self.world, self.activity, self.sensors = mood, world, activity, sensors
        self.images, self.broadcast, self.get_snapshot = images, broadcast, get_snapshot
        self.on_user_activity: Callable | None = None
        self._reply_task: asyncio.Task | None = None
        self._generation_task: asyncio.Task | None = None
        self._background: set[asyncio.Task] = set()
        self._uploads: set[asyncio.Task] = set()  # captions she waits for before replying
        self._response_lock = asyncio.Lock()
        self._reset_lock = asyncio.Lock()
        self._wake = asyncio.Event()
        self._revision = 0
        self._pending = False
        self._last_input = 0.0
        self._typing_since: float | None = None
        self._closed = False
        self.roleplays = Roleplays(db)
        self._rp_session = self.roleplays.active()
        if self._rp_session is None and db.kv_get("active_rp_session") is not None:
            db.kv_set("active_rp_session", None)
        self._photo_waiting = False
        self.images.chat_pending = lambda: self.busy and not self._photo_waiting
        self.images.yield_to_chat = self._yield_to_chat
        if self._rp_session:
            self.mood.set_baseline(self.identity.baseline)

    @property
    def session_id(self) -> int | None:
        return self._rp_session["id"] if self._rp_session else None

    @property
    def identity(self) -> Identity:
        return roleplay_identity(self._rp_session) if self._rp_session else shiori_identity(self.cfg)

    async def _yield_to_chat(self) -> None:
        while self.busy and not self._photo_waiting and not self._closed:
            await asyncio.sleep(0.01)

    def conversation(self, where: str = "1", params: tuple = (), *, order: str = "id") -> list[dict]:
        return self.db.conversation(where, params, session=self.session_id, order=order)

    def recent_messages(self, limit: int = 40, before_id: int | None = None) -> list[dict]:
        return self.db.recent_messages(limit, before_id, session=self.session_id)

    def last_message(self, role: str | None = None) -> dict | None:
        return self.db.last_message(role, session=self.session_id)

    def add_message(self, role: str, text: str, **kwargs: Any) -> dict:
        return self.db.add_message(role, text, session=self.session_id, **kwargs)

    async def start_roleplay(self, rid: int, *, continuation: int | None = None) -> None:
        async def start() -> None:
            old = (
                self.db.one("SELECT * FROM rp_sessions WHERE id=? AND ended IS NOT NULL", (continuation,))
                if continuation
                else None
            )
            if continuation and (not old or self._rp_session):
                raise ValueError("past scene missing or another scene is active")
            row = old["snapshot"] if old else self.roleplays.get(rid)
            if not old and row["status"] != "ready":
                raise ValueError("role-play is not ready")
            if self._rp_session:
                await self._end_roleplay()
            snapshot = {k: v for k, v in row.items() if k != "portraits"}
            last_line = ""
            if old:
                previous = [
                    m for m in self.db.recent_messages(10, session=old["id"]) if m["role"] != "system"
                ]
                speaker = {"her": f"You ({snapshot.get('character') or 'her'})", "user": "He"}
                snapshot["continuation_context"] = (
                    "This continues an earlier scene; pick up where it stopped, without retelling it."
                    + (f"\nWhat happened: {old['summary']}" if old.get("summary") else "")
                )
                # The old tail only matters until she has picked the scene up; kept longer, she re-answers it.
                snapshot["continuation_tail"] = "How it ended:\n" + "\n".join(
                    f"{speaker[m['role']]}: {m['text']}" for m in previous
                )
                # Her last line opens the new session, so the chat shows where the scene stopped;
                # when he had the last word, she answers his next message instead.
                last_line = previous[-1]["text"] if previous and previous[-1]["role"] == "her" else ""
            mood_snapshot = self.mood.snapshot()
            # The pointer, mood, and opening become durable as one transition.
            self.db.begin()
            try:
                sid = self.db.execute(
                    "INSERT INTO rp_sessions(roleplay_id,started,snapshot,mood_snapshot) VALUES(?,?,?,?)",
                    (rid, time.time(), json.dumps(snapshot), json.dumps(mood_snapshot)),
                ).lastrowid
                self.db.kv_set("active_rp_session", sid)
                self._rp_session = self.roleplays.active()
                self.mood.set_baseline(self.identity.baseline)
                self.mood.reset()
                self.mood.state.emotions["desire"] = max(0.65, self.mood.state.emotions["desire"])
                self.mood.state.needs["desire"] = max(0.65, self.mood.state.needs["desire"])
                self.mood._refresh()
                self.mood.save()
                marker = self.add_message(
                    "system",
                    "Continued" if old else "",
                    kind="rp_start",
                    meta={k: snapshot[k] for k in ("title", "character", "user_pov")} | {"roleplay_id": rid},
                )
                opening = (
                    self.add_message("her", last_line)
                    if old and last_line
                    else None
                    if old
                    else self.add_message("her", snapshot["opening"])
                )
                self.db.commit()
            except BaseException:
                self.db.rollback()
                self._rp_session = None
                self.mood.set_baseline(self.identity.baseline)
                self.mood.restore(mood_snapshot)
                raise
            await self.broadcast({"ev": "message", "msg": msg_to_wire(marker)})
            if opening:
                await self.broadcast({"ev": "message", "msg": msg_to_wire(opening)})

        await self.reset(start)

    async def end_roleplay(self) -> None:
        if not self._rp_session:
            raise ValueError("no role-play is running")

        async def end() -> None:
            if not self._rp_session:
                raise ValueError("no role-play is running")
            await self._end_roleplay()

        await self.reset(end)

    async def _end_roleplay(self, *, summarize: bool = True) -> None:
        session = self._rp_session
        if not session:
            return
        row = session["snapshot"]
        summary = ""
        if summarize:
            history = self.conversation("role IN ('user','her')")
            transcript = "\n".join(
                ("him" if m["role"] == "user" else row["character"]) + ": " + m["text"] for m in history
            )
            try:
                async with self.llm.gpu_lock:
                    summary = await self.llm.chat(
                        [
                            {
                                "role": "system",
                                "content": f"Summarize this role-play scene in at most 2 sentences of plain text "
                                f'(no markdown, no quotes), past tense. Call her character {row["character"]} and him "he". '
                                "Say what actually happened in this transcript, as a scene they played, not as real events.",
                            },
                            {"role": "user", "content": transcript[-24000:]},
                        ],
                        max_tokens=180,
                    )
                summary = " ".join(re.sub(r"[*_`#]+", "", summary).strip().split())
                summary = " ".join(re.split(r"(?<=[.!?])\s+", summary)[:2])
                if not summary:
                    log.warning("scene summary was empty; ending without a summary")
            except Exception:
                log.warning("scene summary failed; ending without a summary", exc_info=True)
                summary = ""
        scene_mood = self.mood.snapshot()
        self.db.begin()
        try:
            self.db.execute(
                "UPDATE rp_sessions SET ended=?,summary=? WHERE id=?", (time.time(), summary, session["id"])
            )
            self.db.kv_set("active_rp_session", None)
            marker = None
            if summarize:
                marker = self.db.add_message(
                    "system",
                    "",
                    kind="rp_end",
                    meta={k: row[k] for k in ("title", "character")} | {"summary": summary},
                )
                self.db.add_memory(
                    "relationship", f"We role-played '{row['title']}': {summary}", 2, None, source="roleplay"
                )
            self._rp_session = None
            self.mood.set_baseline(self.identity.baseline)
            self.mood.restore(session["mood_snapshot"])
            self.db.commit()
        except BaseException:
            self.db.rollback()
            self._rp_session = session
            self.mood.set_baseline(self.identity.baseline)
            self.mood.restore(scene_mood)
            raise
        if marker is not None:
            await self.broadcast({"ev": "message", "msg": msg_to_wire(marker)})

    @property
    def typing(self) -> bool:
        # The transport clears this on typing-off, send, or disconnect. The reply
        # debounce has a ceiling, but initiative must wait for an explicit stop.
        return self._typing_since is not None

    @property
    def busy(self) -> bool:
        return self._pending or self._response_lock.locked()

    def _background_task(self, coro: Coroutine[Any, Any, None]) -> None:
        # Schedule the coroutine itself so cancellation before its first step
        # closes it too (a wrapper would leave an unawaited inner coroutine).
        task = asyncio.create_task(coro, name="shiori-memory")
        self._background.add(task)

        def finished(done: asyncio.Task) -> None:
            self._background.discard(done)
            if not done.cancelled() and (exc := done.exception()) is not None:
                log.error("post-reply memory task failed", exc_info=(type(exc), exc, exc.__traceback__))

        task.add_done_callback(finished)

    async def on_user_message(self, text: str, attachments: list[dict] | None = None) -> None:
        """Persist immediately, then debounce the burst into one response."""
        async with self._reset_lock:
            await self._on_user_message(text, attachments or [])

    async def _on_user_message(self, text: str, attachments: list[dict]) -> None:
        if self._closed:
            return
        rows = [row for item in attachments if (row := await self._share(item)) is not None]
        if text.strip():
            rows.append(self.add_message("user", text.strip()))
            if self.cfg.get("safety", "crisis_detection", True) and safety.quick_risk(text) >= 2:
                safety.set_crisis(self.db, 24)
        if not rows:
            return
        self._revision += 1
        if self._generation_task and not self._generation_task.done():
            self._generation_task.cancel()
        self._pending = True
        self._last_input = time.monotonic()
        self.mood.on_user_message()
        for row in rows:
            await self.broadcast({"ev": "message", "msg": msg_to_wire(row)})
        if self.identity.autonomy and self.on_user_activity is not None:
            result = self.on_user_activity()
            if inspect.isawaitable(result):
                await result
        self._wake.set()
        if self._reply_task is None or self._reply_task.done():
            self._reply_task = asyncio.create_task(self._run_reply(), name="shiori-reply")

    async def _share(self, item: dict) -> dict | None:
        """Store one file he shared as its own message; describe it in the background.

        Images are copied (converted to PNG/JPEG) into her home and shown as photo bubbles;
        other files become a "[Video] name" style line. His original is only read.
        """
        typed = str(item.get("path") or "")
        path = Path(typed).expanduser()
        source = "paste" if item.get("source") == "paste" else "path"
        try:
            if not path.is_file():
                raise FileNotFoundError("no such file")
            kind = shared.kind_of(path)
            upload: dict[str, Any] = {"kind": kind, "source": source, "name": path.name, "caption": ""}
            if source == "path":
                upload["original"] = typed
            if kind == "Image":
                copy = await asyncio.to_thread(shared.import_image, path, self.cfg.home_dir / "shared")
                upload["path"] = str(copy)
                row = self.add_message("user", "", meta={"upload": upload})
                read_from = copy
            else:
                upload["size"] = path.stat().st_size
                row = self.add_message("user", f"[{kind}] {path.name}", meta={"upload": upload})
                read_from = path
        except Exception as exc:
            log.warning("could not share %s: %s", path.name, exc)
            await self.broadcast({"ev": "error", "message": f"couldn't share {path.name or typed}: {exc}"})
            return None
        task = asyncio.create_task(self._describe_upload(row["id"], read_from, upload), name="shiori-upload")
        self._uploads.add(task)
        task.add_done_callback(self._uploads.discard)
        return row

    async def _describe_upload(self, msg_id: int, path: Path, upload: dict) -> None:
        kind = upload["kind"]
        try:
            if kind == "Text":
                upload["excerpt"] = await asyncio.to_thread(shared.text_excerpt, path)
            elif kind in ("Image", "Video"):
                reader = shared.caption_payload if kind == "Image" else shared.video_frame_payload
                encoded = await asyncio.to_thread(reader, path)
                if encoded:
                    text = await asyncio.wait_for(self.llm.caption_image(encoded), timeout=90)
                    upload["caption"] = " ".join(text.split())[:800]
        except Exception:
            log.warning("could not describe shared %s", upload.get("name"), exc_info=True)
        self.db.update_message_meta(msg_id, {"upload": upload})

    async def _wait_for_uploads(self) -> None:
        if self._uploads:
            await asyncio.gather(*list(self._uploads), return_exceptions=True)

    async def on_typing(self, on: bool) -> None:
        """Hold a pending reply during typing, with a 25-second ceiling."""
        if on:
            if self._typing_since is None:
                self._typing_since = time.monotonic()
        else:
            self._typing_since = None
            self._last_input = time.monotonic()
        self._wake.set()

    async def _debounce(self) -> None:
        while True:
            self._wake.clear()
            deadline = self._last_input + float(self.cfg["chat"]["debounce_seconds"])
            if self._typing_since is not None:
                deadline = max(deadline, self._typing_since + 25)
            delay = deadline - time.monotonic()
            if delay <= 0:
                return
            try:
                await asyncio.wait_for(self._wake.wait(), timeout=delay)
            except TimeoutError:
                return

    async def _run_reply(self) -> None:
        try:
            while self._pending:
                await self._debounce()
                await self._wait_for_uploads()
                async with self._response_lock:
                    version = self._revision
                    self._pending = False
                    await self._respond()
                    if version != self._revision:
                        self._pending = True
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            if name := missing_model(exc):
                log.error("reply failed: model %s is not downloaded", name)
                message = f"Her model {name} is not downloaded yet. Open /models or run `shiori setup`."
            else:
                log.exception("reply failed")
                message = "couldn't finish that reply; please try again"
            await self.broadcast({"ev": "error", "message": message})
        finally:
            await self.broadcast({"ev": "typing", "on": False, "what": "typing"})
            if self._pending and not self._closed:
                self._reply_task = asyncio.create_task(self._run_reply(), name="shiori-reply-retry")

    def _continuation_note(self) -> str:
        snapshot = (self._rp_session or {}).get("snapshot") or {}
        note = snapshot.get("continuation_context", "")
        if note and snapshot.get("continuation_tail") and self.session_id is not None:
            # Her replies after his first message in this session (none yet: she still needs the tail).
            replies = self.db.one(
                "SELECT count(*) AS n FROM messages WHERE session=? AND role='her' AND id>"
                "(SELECT min(id) FROM messages WHERE session=? AND role='user')",
                (self.session_id, self.session_id),
            )
            if not replies or not replies["n"]:
                note += "\n" + snapshot["continuation_tail"]
        return note

    def _context(self, memories: list[str], risk: int = 0, reason: str = "") -> persona.ChatContext:
        identity = self.identity
        if not identity.activity:
            photo = self.db.last_sent_photo(session=self.session_id)
            his = self.last_message("user")
            aside = OOC.search((his or {}).get("text") or "") if not reason else None
            return persona.ChatContext(
                now=datetime.now().astimezone(),
                identity=identity,
                mood_text=self.mood.describe(),
                crisis_risk=risk,
                summary=self._continuation_note(),
                crisis_active=safety.crisis_active(self.db, self.cfg),
                last_photo_minutes=max(0, int((time.time() - photo["ts"]) / 60)) if photo else None,
                photos_enabled=bool(self.cfg["image"]["enabled"]),
                ooc=aside.group(1).strip() if aside else "",
                last_opening=" ".join(((self.last_message("her") or {}).get("text") or "").split()[:9]),
            )
        snap = self.get_snapshot()
        summary = self.db.latest_summary()
        crisis = safety.crisis_active(self.db, self.cfg)
        ctx = persona.ChatContext(
            now=datetime.now().astimezone(),
            identity=identity,
            mood_text=self.mood.describe(),
            world_text=self.world.describe(),
            activity_text=self._activity_text(),
            system_text=self.sensors.describe_for_her(snap) if snap is not None else "",
            memories=memories,
            summary=summary["text"] if summary else "",
            promises=[f"{p['who']}: {p['text']}" for p in self.db.open_promises()],
            crisis_risk=risk,
            crisis_active=crisis,
            proactive_reason=reason,
            notes=["Crisis mode: no sexual content or flirting; gentle check-ins only."]
            if crisis or risk >= 2
            else [],
        )
        ctx.max_spice = self.cfg["autonomy"]["max_autonomous_spice"] if reason else 3
        ctx.photos_enabled = bool(self.cfg["image"]["enabled"])
        photo = self.db.last_sent_photo(session=self.session_id)
        if photo and datetime.fromtimestamp(photo["ts"]).date() == ctx.now.date():
            ctx.last_photo_minutes = max(0, int((ctx.now.timestamp() - photo["ts"]) / 60))
        first = {"ts": self.db.first_message_ts(session=self.session_id)}
        if first and first["ts"]:
            start = datetime.fromtimestamp(first["ts"]).astimezone(ctx.now.tzinfo)
            days = (ctx.now.date() - start.date()).days
            ctx.first_chat = (
                f"today at {start:%H:%M}"
                if days <= 0
                else f"yesterday at {start:%H:%M}"
                if days == 1
                else f"on {start.day} {start:%B} ({days} days ago)"
            )
        her = self.last_message("her")
        if her and hasattr(self.activity, "fresh"):
            ctx.fresh_seen = self.activity.fresh(her["ts"])
        ctx.notes.append(
            f"Time since your last message: {int((time.time() - her['ts']) / 60)} minutes"
            if her
            else "You have not messaged him yet."
        )
        scene = self.db.one("SELECT ts, meta FROM messages WHERE kind='rp_end' ORDER BY id DESC LIMIT 1")
        if scene and time.time() - scene["ts"] < 3 * 3600:
            meta = json.loads(scene["meta"]) if isinstance(scene["meta"], str) else (scene["meta"] or {})
            ctx.notes.append(
                f"About {max(1, int((time.time() - scene['ts']) / 60))} minutes ago you two finished "
                f"a role-play scene, '{meta.get('title', '')}', where you played "
                f"{meta.get('character', '')}: {meta.get('summary', '')} You remember it; it was a "
                "game you played together, not real life."
            )
        his = self.last_message("user")
        if his and RECALL_QUESTION.search(his.get("text") or ""):
            # Small models answer recall questions with a plausible invented past.
            ctx.notes.append(
                'He is asking what you remember or know. Answer only from "Things you remember", '
                "the summary and this chat, and be specific about those. Add nothing else: no "
                "other past conversations, quotes or habits of his."
            )
        return ctx

    def _activity_text(self) -> str:
        her = self.last_message("her")
        try:
            return self.activity.summary(fresh_since=her["ts"] if her else None)
        except TypeError:  # trackers without freshness support
            return self.activity.summary()

    async def _respond(self) -> bool:
        """Generate one draft; a changed revision invalidates it before delivery."""
        version = self._revision
        started = time.monotonic()
        history_limit = int(self.cfg["chat"]["history_messages"])
        history = self.recent_messages(history_limit)
        # Unread messages plus everything since her last reply: a draft cancelled by a newer message
        # (or a regeneration) already marked its burst seen, but it still needs an answer.
        last_her = self.last_message("her")
        unseen = self.conversation("role='user' AND (seen=0 OR id>?)", (last_her["id"] if last_her else 0,))
        if not unseen:
            last = self.last_message("user")
            unseen = [last] if last else []
        if not unseen:
            return False
        text = "\n".join(r["text"] for r in unseen)
        self.db.mark_seen("user", unseen[-1]["id"], session=self.session_id)
        await self.broadcast({"ev": "seen", "role": "user", "upto": unseen[-1]["id"]})
        await self.broadcast({"ev": "typing", "on": True, "what": "thinking"})
        recent = [
            ("him: " if r["role"] == "user" else f"{self.identity.name}: ") + (r["text"] or "[photo]")
            for r in history[-8:]
            if r["role"] in ("user", "her")
        ]
        identity = self.identity
        prefs = {k: getattr(identity, k) for k in preferences.SECTIONS}
        results = await asyncio.gather(
            self.mood.appraise(
                self.llm,
                text,
                recent,
                name=identity.name,
                user="the man in the scene" if identity.mode == "roleplay" else self.cfg.user_name,
                dislikes=prefs["dislikes"],
                romance=prefs["romance"],
                **({"identity": identity} if identity.mode == "roleplay" else {}),
            ),
            safety.assess(self.llm, text, recent, cfg=self.cfg),
            self.memory.retrieve([r["text"] for r in unseen], int(self.cfg["chat"]["memory_top_k"]))
            if identity.memories
            else asyncio.sleep(0, result=[]),
            return_exceptions=True,
        )
        for result in results:
            if isinstance(result, BaseException):
                log.error("turn context failed: %s", result)
        risk = results[1] if isinstance(results[1], int) else safety.quick_risk(text)
        if not self.cfg.get("safety", "crisis_detection", True):
            risk = 0
            safety.clear_crisis(self.db)
        if risk >= 2:
            safety.set_crisis(self.db, 24)
        memories = results[2] if isinstance(results[2], list) else []
        appraisal = results[0] if isinstance(results[0], dict) else {}
        if version != self._revision:
            return False
        async with self.llm.gpu_lock:
            # History is re-read inside the lock, but stale drafts are still discarded.
            ctx = self._context(memories, risk)
            self._apply_appraisal(ctx, appraisal, prefs)
            ctx.serious = identity.serious_detection and persona.sounds_serious(unseen[-1]["text"] or "")
            history = self.recent_messages(max(history_limit, 60))
            aside = await self._ooc_aside(ctx) if ctx.ooc else ""
            ctx.ooc_answered = bool(aside)
            messages = persona.build_chat_messages(self.cfg, ctx, history[-history_limit:])
            self._generation_task = asyncio.create_task(self._generate_reply(messages, ctx, history, version))
            try:
                reply = await self._generation_task
            except asyncio.CancelledError:
                task = asyncio.current_task()
                if task is not None and task.cancelling():
                    raise
                return False
            finally:
                self._generation_task = None
        if version != self._revision:
            return False
        if aside:
            reply.bubbles = [aside, *reply.bubbles]
        reply.bubbles = safety.ensure_helpline(
            self.db,
            reply.bubbles,
            self.cfg["safety"]["helplines"],
            risk,
            self.cfg["safety"]["emergency_number"],
        )
        reply = persona.apply_pic_policy(reply, ctx)
        delivered = await self._deliver(
            reply, version, proactive=False, generation_seconds=time.monotonic() - started
        )
        if delivered and identity.memories:
            exchange = unseen + self.conversation("role='her' AND id>?", (unseen[-1]["id"],))
            self._background_task(self._remember(exchange))
        return delivered

    async def _ooc_aside(self, ctx: persona.ChatContext) -> str:
        """Answer his ((aside)) as the writer; small models otherwise reply in character."""
        session = self._rp_session or {}
        title = (session.get("snapshot") or {}).get("title", "")
        try:
            text = await self.llm.chat(
                [
                    {
                        "role": "system",
                        "content": (
                            f"You write the character {ctx.identity.name if ctx.identity else 'her'} in a role-play scene, '{title}', that you "
                            "and he play together by choice. He just stepped out of the scene to talk to you directly. "
                            "Reply out of character, as his partner in the role-play: one or two short, warm, honest "
                            "sentences that answer him (if he checks on you, reassure him and check on him too; if he "
                            "wants to change or stop something, agree). The scene carries on right after this unless he asked to "
                            "stop. No role-play, no actions, no asterisks, plain text."
                        ),
                    },
                    {"role": "user", "content": ctx.ooc},
                ],
                max_tokens=160,
                think=False,
                temperature=0.6,
            )
        except Exception:
            log.exception("out-of-character reply failed")
            return ""
        text = " ".join(re.sub(r"[()*]", "", text or "").split())
        return f"(({text}))" if text else ""

    def _apply_appraisal(self, ctx: persona.ChatContext, appraisal: dict, prefs: dict) -> None:
        """Turn her read of his message into guidance: how she feels and whether he wants a photo."""
        ctx.feeling = self.mood.feeling(appraisal)
        ctx.photo_requested = bool(appraisal.get("asked_for_photo"))
        ctx.asked_question = bool(appraisal.get("asked_question"))

    async def _generate_reply(
        self, messages: list[dict], ctx: persona.ChatContext, history: list[dict], version: int
    ) -> persona.Reply:
        """Retry empty drafts or missing photo attachments once, then keep available words."""
        best_bubbles: list[str] = []
        photo_claim_re = re.compile(
            r"\b(?:sends?|sending|sent)\s+(?:(?:you|him)\s+)?"
            r"(?:(?:a|the|my|this|that)\s+)?(?:photo|picture|pic|selfie)\b"
            r"|\bhere(?:'s|’s| is)\s+(?:(?:a|the|my)\s+)?(?:photo|picture|pic|selfie)\b"
            r"|\bsending\s+(?:it|one)\s+now\b",
            re.I,
        )
        reply = persona.Reply([])
        for attempt in range(2):
            text = await self.llm.chat(
                messages, max_tokens=1200, think=self.cfg.get("models", "chat_think", True)
            )
            parsed = persona.parse_reply(
                text, self.identity.name, strip_narration=self.identity.strip_narration
            )
            missing_photo = parsed.pic is None and photo_claim_re.search(text) is not None
            reply = persona.apply_pic_policy(parsed, ctx)
            # Save a copy: repetition filtering replaces the bubbles on this Reply.
            # Prefer the draft with the most text, keeping the first on ties.
            if sum(map(len, reply.bubbles)) > sum(map(len, best_bubbles)):
                best_bubbles = list(reply.bubbles)
            reply.bubbles = filter_repeated_bubbles(reply.bubbles, history)
            photo_only = (
                reply.pic is not None
                and not reply.bubbles
                and not ctx.proactive_reason
                and (ctx.asked_question or not ctx.photo_requested)
            )
            if version != self._revision:
                return reply
            if (reply.bubbles or reply.pic) and not photo_only and not missing_photo:
                return reply
            if attempt == 0:
                messages = [dict(m) for m in messages]
                if missing_photo:
                    nudge = (
                        "[if you're sending a photo, include it as <pic spice=N>what it shows</pic>; "
                        "otherwise don't say you sent one]"
                    )
                elif photo_only:
                    nudge = "[say something to him in words this time; respond to what he just said]"
                else:
                    nudge = "[don't repeat earlier lines; respond to what he just said]"
                messages[-1]["content"] += "\n" + nudge
        if not reply.bubbles and reply.pic is None:
            reply.bubbles = best_bubbles
        return reply

    async def _remember(self, exchange: list[dict]) -> None:
        # Her mood follows her own reply in every mode (role-play included), within this scope.
        session = next((m.get("session") for m in exchange if m.get("session") is not None), None)
        her_text = "\n".join(r.get("text") or "" for r in exchange if r.get("role") == "her")
        reflect = getattr(self.mood, "reflect", None)
        if her_text.strip() and reflect is not None:
            first = min((r["id"] for r in exchange if r.get("id")), default=None)
            earlier = (
                [
                    r["text"]
                    for r in reversed(
                        self.db.conversation(
                            "role='her' AND text != '' AND id<?",
                            (first,),
                            session=session,
                            order="id DESC LIMIT 12",
                        )
                    )
                ]
                if first
                else []
            )
            await reflect(
                self.llm, her_text, earlier
            )  # the daemon's state loop pushes the new mood to the TUI
        if not self.identity.memories or session is not None:
            return
        await self._maybe_extract(exchange)
        await self.memory.maybe_summarize(int(self.cfg["chat"]["history_messages"]))

    async def _maybe_extract(self, exchange: list[dict]) -> None:
        """Save memories in batches: every memory_every messages, or sooner when a promise is likely."""
        if not self.identity.memories:
            return
        upto = int(self.db.kv_get("memory_upto") or 0)
        pending = self.db.conversation("id>?", (upto,))
        if not pending:
            return
        every = int(self.cfg["chat"].get("memory_every", 12))
        hint = any(_PROMISE_HINT.search(m.get("text") or "") for m in exchange)
        if len(pending) < every and not hint:
            return
        await self.memory.extract(pending[-30:])
        self.db.kv_set("memory_upto", pending[-1]["id"])

    async def _resolve_promise(self, promise_id: int, exchange: list[dict]) -> None:
        """Let the helper judge actual follow-through, including real attachments."""
        promise = next((p for p in self.db.open_promises("her") if p["id"] == promise_id), None)
        if promise is None:
            return
        delivered = []
        for row in exchange:
            if row["role"] != "her":
                continue
            delivered.append(row.get("text", ""))
            if row.get("image_id"):
                delivered.append(
                    "[Actual photo attached: " + (row.get("meta") or {}).get("pic_desc", "") + "]"
                )
        result = await self.llm.structured(
            "Did her delivered messages fulfill this promise? A promise to do it later or a refusal does not "
            "fulfill it. A photo is delivered only if an actual attachment is recorded.\nPromise: "
            + promise["text"]
            + "\nDelivered:\n"
            + "\n".join(delivered),
            {
                "type": "object",
                "properties": {"fulfilled": {"type": "boolean"}},
                "required": ["fulfilled"],
                "additionalProperties": False,
            },
            max_tokens=30,
        )
        if isinstance(result, dict) and result.get("fulfilled") is True:
            self.db.close_promise(promise_id)

    async def _bubble(self, text: str, *, proactive: bool = False) -> None:
        row = self.add_message(
            "her",
            text,
            kind="auto" if proactive else "chat",
            meta={"proactive_turn": self._proactive_turn} if proactive else None,
        )
        self.mood.on_her_message()
        await self.broadcast({"ev": "message", "msg": msg_to_wire(row)})

    async def _deliver(
        self,
        reply: persona.Reply,
        version: int,
        *,
        proactive: bool,
        require_photo: bool = False,
        generation_seconds: float = 0,
    ) -> bool:
        delivered = False
        if proactive:
            self._proactive_turn = f"{time.time_ns()}"
        try:
            for index, bubble in enumerate(reply.bubbles):
                await self.broadcast({"ev": "typing", "on": True, "what": "typing"})
                delay = min(
                    len(bubble) / max(1, float(self.cfg["chat"]["typing_cps"])),
                    float(self.cfg["chat"]["max_bubble_delay"]),
                )
                await asyncio.sleep(max(0, delay - (generation_seconds if index == 0 else 0)))
                if version != self._revision or (proactive and self.typing):
                    return delivered and not require_photo
                await self._bubble(bubble, proactive=proactive)
                delivered = True
            if reply.pic and version == self._revision and not (proactive and self.typing):
                photo_delivered = await self._photo(
                    reply.pic, version, proactive=proactive, announced=delivered
                )
                return photo_delivered if require_photo else photo_delivered or delivered
            return delivered and not require_photo
        finally:
            await self.broadcast({"ev": "typing", "on": False, "what": "typing"})

    async def _photo(
        self, pic: persona.PicRequest, version: int, *, proactive: bool, announced: bool = False
    ) -> bool:
        if len(pic.description.split()) < 4 and self.session_id is not None:
            # A placeholder ("what he sees"): describe the shot from her latest scene text instead.
            her = self.last_message("her")
            pic.description = ((her or {}).get("text") or "")[-600:] or pic.description
        if safety.request_blocked(pic.description):
            log.warning("photo description blocked by the adults-only floor; no photo sent")
            return False
        if (
            not self.cfg["image"]["enabled"]
            or not pic.description.strip()
            or safety.crisis_active(self.db, self.cfg)
        ):
            return False
        cap = self.cfg["autonomy"]["max_autonomous_spice"] if proactive else 3
        spice = min(max(0, pic.spice), safety.spice_allowed(self.db, cap))
        await self.broadcast({"ev": "typing", "on": True, "what": "taking a photo"})

        async def progress(pct: int, stage: str) -> None:
            await self.broadcast({"ev": "image_progress", "pct": max(0, min(100, int(pct))), "stage": stage})

        try:
            # Only his latest message: what he asked to see now. Her own lines ("my white bra") and his
            # older requests overrode the description of a different, later photo.
            context = (
                next(
                    (
                        r["text"]
                        for r in reversed(self.recent_messages(6))
                        if r["role"] == "user" and r["text"]
                    ),
                    "",
                )
                if not proactive
                else ""
            )
            self._photo_waiting = True
            try:
                extra = {"identity": self.identity} if self.session_id is not None else {}
                image = await self.images.make_photo(
                    pic.description,
                    spice,
                    mood_label=self.mood.label(),
                    context=context,
                    progress=progress,
                    **extra,
                )
            finally:
                self._photo_waiting = False
        except asyncio.CancelledError:
            raise
        except Exception:
            log.exception("photo generation failed")
            image = None
        if safety.crisis_active(self.db, self.cfg) or (
            not announced and (version != self._revision or (proactive and self.typing))
        ):
            return False
        if not image:
            if self.cfg["image"]["enabled"]:
                await self._bubble("ugh, my camera glitched. give me a minute?", proactive=proactive)
            return False
        row = self.add_message(
            "her",
            "",
            kind="auto" if proactive else "chat",
            image_id=image["id"],
            meta={
                "pic_desc": pic.description,
                "pic_spice": spice,
                **({"proactive_turn": self._proactive_turn} if proactive else {}),
            },
        )
        self.db.set_image(image["id"], sent=1)
        self.mood.on_her_message()
        await self.broadcast({"ev": "message", "msg": msg_to_wire(row)})
        if self.identity.activity:
            self._background_task(self._see_photo(row["id"], Path(image["path"])))
        return True

    async def _see_photo(self, msg_id: int, path: Path) -> None:
        """Look at the delivered picture on CPU, outside the generation lock."""
        try:
            encoded = await asyncio.to_thread(shared.caption_payload, path)
            caption = await self.llm.caption_image(encoded)
            if caption.strip() and (row := self.db.get_message(msg_id)) is not None:
                self.db.update_message_meta(msg_id, {**row["meta"], "pic_seen": caption.strip()})
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            log.warning("Could not caption sent photo: %s", exc)

    async def proactive(self, intent: Intent) -> bool:
        """Send an autonomous turn only while the conversation is idle."""
        if (
            not self.identity.autonomy
            or self._closed
            or self._reset_lock.locked()
            or self.typing
            or self.busy
        ):
            return False
        async with self._response_lock:
            version = self._revision
            started = time.monotonic()
            await self.broadcast({"ev": "typing", "on": True, "what": "thinking"})
            try:
                memories = await self.memory.retrieve([intent.reason], int(self.cfg["chat"]["memory_top_k"]))
                ctx = self._context(memories, reason=intent.reason)
                history = self.recent_messages(int(self.cfg["chat"]["history_messages"]))
                if intent.kind == "glance":
                    about = await self._glance_decision(ctx, history)
                    if not about or version != self._revision or self.typing:
                        return False
                    ctx.proactive_reason = about
                async with self.llm.gpu_lock:
                    reply = await self._generate_reply(
                        persona.build_proactive_messages(self.cfg, ctx, history), ctx, history, version
                    )
                if version != self._revision or self.typing:
                    return False
                reply = persona.apply_pic_policy(reply, ctx)
                before = (self.last_message() or {}).get("id", 0)
                delivered = await self._deliver(
                    reply,
                    version,
                    proactive=True,
                    require_photo=intent.kind == "photo",
                    generation_seconds=time.monotonic() - started,
                )
                if delivered:
                    exchange = self.conversation("id>?", (before,))
                    self._background_task(self._remember(exchange))
                    promise_id = getattr(intent, "promise_id", None)
                    if promise_id is not None:
                        self._background_task(self._resolve_promise(promise_id, exchange))
                return delivered
            finally:
                await self.broadcast({"ev": "typing", "on": False, "what": "typing"})

    async def _glance_decision(self, ctx: persona.ChatContext, history: list[dict]) -> str:
        """Ask her, as a separate yes/no, whether anything is worth texting about; returns the topic or ''."""
        lines = [
            ("him: " if m["role"] == "user" else f"{self.identity.name}: ") + (m.get("text") or "[photo]")
            for m in history[-8:]
            if m["role"] in ("user", "her")
        ]
        last = history[-1] if history else None
        waiting = (
            f"Your last text to him was {int((time.time() - last['ts']) / 60)} minutes ago and he "
            "hasn't replied yet."
            if last and last["role"] == "her"
            else f"He last texted {int((time.time() - last['ts']) / 60)} minutes ago."
            if last
            else "You haven't talked yet."
        )
        prompt = (
            f"You are {self.identity.name}, {self.cfg.user_name}'s girlfriend, living in his PC. Decide whether to text him "
            "right now, the way a real girlfriend would. Text him only if there's a real reason: something new and "
            "interesting on his screen, something you feel strongly, a plan, or you've missed him for a while. "
            "Don't double-text about nothing, don't continue an old conversation that already ended, and don't "
            "text if you messaged recently and he hasn't answered.\n\n"
            f"Time: {ctx.now.strftime('%H:%M')}. {waiting}\nYour mood: {ctx.mood_text}\n"
            f"New on his screen since your last text: {'; '.join(ctx.fresh_seen) or 'nothing'}\n"
            f"What he's doing: {ctx.activity_text[:600]}\n\nRecent chat:\n"
            + "\n".join(lines)
            + "\n\nIf yes, say in a few words what you'd text him about."
        )
        schema = {
            "type": "object",
            "properties": {"text_him": {"type": "boolean"}, "about": {"type": "string"}},
            "required": ["text_him", "about"],
            "additionalProperties": False,
        }
        async with self.llm.gpu_lock:
            out = await self.llm.structured(
                prompt, schema, use_chat_model=True, max_tokens=200, temperature=0.4
            )
        if not isinstance(out, dict) or out.get("text_him") is not True:
            return ""
        return " ".join(str(out.get("about") or "").split())[:200] or "you felt like texting him"

    async def regen(self) -> None:
        """Remove her bubbles after his last message and regenerate that turn."""
        async with self._reset_lock:
            await self._regen()

    async def _cancel_reply(self) -> None:
        self._pending = False
        if self._reply_task and not self._reply_task.done():
            self._reply_task.cancel()
            await asyncio.gather(self._reply_task, return_exceptions=True)

    async def _regen(self) -> None:
        user = self.last_message("user")
        if not user:
            return
        self._revision += 1
        await self._cancel_reply()
        async with self._response_lock:
            ids = self.db.delete_replies(user["id"], session=self.session_id)
            await self.broadcast({"ev": "deleted", "ids": ids})
        self._pending = True
        self._last_input = time.monotonic()
        self._wake.set()
        if self._reply_task is None or self._reply_task.done():
            self._reply_task = asyncio.create_task(self._run_reply(), name="shiori-regen")

    async def edit_last(self, text: str, attachments: list[dict] | None = None) -> None:
        """Replace the text of his last message, drop her reply to it, and answer the edited version.

        Files attached while editing are added as new messages right after the edited one."""
        text = text.strip()
        attachments = attachments or []
        if not text and not attachments:
            return
        async with self._reset_lock:
            user = self.last_message("user")
            meta = user.get("meta") if user else None
            shared = isinstance(meta, dict) and "upload" in meta
            if not user or shared or not (user["text"] or "").strip() or not text:
                # Nothing editable (no message yet, a shared file, or only files): send it as a new message.
                await self._on_user_message(text, attachments)
                return
            self._revision += 1
            await self._cancel_reply()
            async with self._response_lock:
                self.db.update_message_text(user["id"], text)
                self.db.execute("UPDATE messages SET seen=0 WHERE id=?", (user["id"],))
                ids = self.db.delete_replies(user["id"], session=self.session_id)
                await self.broadcast({"ev": "edited", "id": user["id"], "text": text})
                if ids:
                    await self.broadcast({"ev": "deleted", "ids": ids})
            for item in attachments:
                if (row := await self._share(item)) is not None:
                    await self.broadcast({"ev": "message", "msg": msg_to_wire(row)})
            self._pending = True
            self._last_input = time.monotonic()
            self._wake.set()
            if self._reply_task is None or self._reply_task.done():
                self._reply_task = asyncio.create_task(self._run_reply(), name="shiori-edit")

    async def request_photo(self, description: str, spice: int) -> None:
        """Record a photo request as a conversational turn with a generated caption."""
        await self.on_user_message(f"send me a photo: {description} (spice {max(0, min(3, spice))})")

    async def close(self) -> None:
        """Cancel owned work before the daemon closes its database."""
        self._closed = True
        tasks = list(self._background | self._uploads)
        if self._reply_task:
            tasks.append(self._reply_task)
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)

    async def reset(self, action: Callable[[], Awaitable[None]]) -> None:
        """Quiesce generation and memory writes while resetting conversation data."""
        async with self._reset_lock:
            self._revision += 1
            self._pending = False
            self._typing_since = None
            if self._reply_task and not self._reply_task.done():
                self._reply_task.cancel()
                await asyncio.gather(self._reply_task, return_exceptions=True)
            async with self._response_lock:
                tasks = list(self._background | self._uploads)
                for task in tasks:
                    task.cancel()
                await asyncio.gather(*tasks, return_exceptions=True)
                await action()
            await self.broadcast({"ev": "typing", "on": False, "what": "typing"})
