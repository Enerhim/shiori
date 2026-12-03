"""SQLite storage. One connection, WAL mode, guarded by a lock.

All calls are synchronous and fast (sub-millisecond on this data size), so the
asyncio daemon calls them directly. Only the daemon process writes; the TUI
talks to the daemon over the socket and never opens the DB.
"""

from __future__ import annotations

import json
import sqlite3
import threading
import time
from collections.abc import Iterable
from pathlib import Path
from typing import Any, overload

import numpy as np

SCHEMA = """
CREATE TABLE IF NOT EXISTS messages (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    ts REAL NOT NULL,
    role TEXT NOT NULL CHECK(role IN ('user','her','system')),
    text TEXT NOT NULL DEFAULT '',
    image_id INTEGER,
    session INTEGER,
    kind TEXT NOT NULL DEFAULT 'chat',      -- chat | auto | event
    seen INTEGER NOT NULL DEFAULT 0,        -- user has seen her message / she has seen his
    meta TEXT NOT NULL DEFAULT '{}'
);
CREATE INDEX IF NOT EXISTS idx_messages_ts ON messages(ts);

CREATE TABLE IF NOT EXISTS memories (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    ts REAL NOT NULL,
    updated REAL NOT NULL,
    category TEXT NOT NULL,                 -- identity|preference|life|people|health|work|relationship|her
    text TEXT NOT NULL,
    importance INTEGER NOT NULL DEFAULT 2,  -- 1..5
    embedding BLOB,
    pinned INTEGER NOT NULL DEFAULT 0,
    active INTEGER NOT NULL DEFAULT 1,
    hits INTEGER NOT NULL DEFAULT 0,
    source TEXT NOT NULL DEFAULT 'chat'
);

CREATE TABLE IF NOT EXISTS promises (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    ts REAL NOT NULL,
    who TEXT NOT NULL,                      -- her | user
    text TEXT NOT NULL,
    due_ts REAL,
    done INTEGER NOT NULL DEFAULT 0
);

CREATE TABLE IF NOT EXISTS kv (
    key TEXT PRIMARY KEY,
    value TEXT NOT NULL,
    updated REAL NOT NULL
);

CREATE TABLE IF NOT EXISTS mood_log (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    ts REAL NOT NULL,
    state TEXT NOT NULL,
    reason TEXT NOT NULL DEFAULT ''
);

CREATE TABLE IF NOT EXISTS diary (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    date TEXT NOT NULL UNIQUE,              -- YYYY-MM-DD (her day)
    text TEXT NOT NULL,
    mood TEXT NOT NULL DEFAULT '{}',
    created REAL NOT NULL
);

CREATE TABLE IF NOT EXISTS images (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    ts REAL NOT NULL,
    path TEXT NOT NULL,
    prompt TEXT NOT NULL,
    negative TEXT NOT NULL DEFAULT '',
    spice INTEGER NOT NULL DEFAULT 0,
    caption TEXT NOT NULL DEFAULT '',
    spec TEXT NOT NULL DEFAULT '{}',
    seed INTEGER,
    favorite INTEGER NOT NULL DEFAULT 0,
    roleplay_id INTEGER,
    session INTEGER,
    source TEXT NOT NULL DEFAULT 'chat',
    sent INTEGER NOT NULL DEFAULT 0
);

CREATE TABLE IF NOT EXISTS activity (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    start_ts REAL NOT NULL,
    end_ts REAL NOT NULL,
    app TEXT NOT NULL,
    title TEXT NOT NULL DEFAULT '',
    category TEXT NOT NULL DEFAULT 'other'
);
CREATE INDEX IF NOT EXISTS idx_activity_end ON activity(end_ts);

CREATE TABLE IF NOT EXISTS events (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    ts REAL NOT NULL,
    kind TEXT NOT NULL,
    data TEXT NOT NULL DEFAULT '{}',
    handled INTEGER NOT NULL DEFAULT 0
);
CREATE INDEX IF NOT EXISTS idx_events_ts ON events(ts);

CREATE TABLE IF NOT EXISTS summaries (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    ts REAL NOT NULL,
    upto_msg_id INTEGER NOT NULL,
    text TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS roleplays (
    id INTEGER PRIMARY KEY AUTOINCREMENT, slug TEXT NOT NULL UNIQUE,
    title TEXT NOT NULL, character TEXT NOT NULL DEFAULT '', inputs TEXT NOT NULL DEFAULT '{}',
    persona TEXT NOT NULL DEFAULT '', scene TEXT NOT NULL DEFAULT '', user_pov TEXT NOT NULL DEFAULT '',
    look TEXT NOT NULL DEFAULT '', setting TEXT NOT NULL DEFAULT '', opening TEXT NOT NULL DEFAULT '',
    use_her_face INTEGER NOT NULL DEFAULT 1, builtin INTEGER NOT NULL DEFAULT 0,
    status TEXT NOT NULL DEFAULT 'draft' CHECK(status IN ('draft','ready')),
    portrait_seed INTEGER, created REAL NOT NULL, updated REAL NOT NULL
);
CREATE TABLE IF NOT EXISTS rp_sessions (
    id INTEGER PRIMARY KEY AUTOINCREMENT, roleplay_id INTEGER NOT NULL,
    started REAL NOT NULL, ended REAL, snapshot TEXT NOT NULL,
    mood_snapshot TEXT NOT NULL, summary TEXT
);

CREATE TABLE IF NOT EXISTS world_log (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    ts REAL NOT NULL,
    activity TEXT NOT NULL,
    detail TEXT NOT NULL DEFAULT ''
);
"""


@overload
def _row(r: sqlite3.Row) -> dict[str, Any]: ...
@overload
def _row(r: None) -> None: ...
def _row(r: sqlite3.Row | None) -> dict[str, Any] | None:
    if r is None:
        return None
    d = dict(r)
    for k in ("meta", "spec", "data", "state", "mood", "inputs", "snapshot", "mood_snapshot"):
        if k in d and isinstance(d[k], str):
            try:
                d[k] = json.loads(d[k])
            except json.JSONDecodeError:
                pass
    d.pop("embedding", None)
    return d


class DB:
    def __init__(self, path: Path | str):
        self.path = str(path)
        self._lock = threading.RLock()
        self.conn = sqlite3.connect(self.path, check_same_thread=False, isolation_level=None)
        self.conn.row_factory = sqlite3.Row
        self.conn.execute("PRAGMA journal_mode=WAL")
        self.conn.execute("PRAGMA synchronous=NORMAL")
        self.conn.execute("PRAGMA foreign_keys=ON")
        self.conn.executescript(SCHEMA)
        if "source" not in {r[1] for r in self.conn.execute("PRAGMA table_info(memories)")}:
            self.conn.execute("ALTER TABLE memories ADD COLUMN source TEXT NOT NULL DEFAULT 'chat'")

        for table, columns in {
            "messages": {"session": "INTEGER"},
            "images": {
                "roleplay_id": "INTEGER",
                "session": "INTEGER",
                "source": "TEXT NOT NULL DEFAULT 'chat'",
            },
        }.items():
            present = {r[1] for r in self.conn.execute(f"PRAGMA table_info({table})")}
            for column, declaration in columns.items():
                if column not in present:
                    self.conn.execute(f"ALTER TABLE {table} ADD COLUMN {column} {declaration}")
        self.conn.execute("CREATE INDEX IF NOT EXISTS idx_messages_session ON messages(session,id)")
        # Unread counts and "mark seen" run on every focus change; only unread rows are indexed.
        self.conn.execute(
            "CREATE INDEX IF NOT EXISTS idx_messages_unseen ON messages(session,role) WHERE seen=0"
        )
        self.conn.execute("CREATE INDEX IF NOT EXISTS idx_messages_session_ts ON messages(session,ts)")
        self._init_search()

    def _init_search(self) -> None:
        """Install an external-content index once, keeping edits and deletes in sync."""
        self.fts = False
        try:
            exists = self.one("SELECT name FROM sqlite_master WHERE name='messages_fts'")
            self.conn.executescript("""
                CREATE VIRTUAL TABLE IF NOT EXISTS messages_fts USING fts5(text, content='messages', content_rowid='id');
                CREATE TRIGGER IF NOT EXISTS messages_fts_insert AFTER INSERT ON messages BEGIN
                    INSERT INTO messages_fts(rowid,text) VALUES(new.id,new.text); END;
                CREATE TRIGGER IF NOT EXISTS messages_fts_delete AFTER DELETE ON messages BEGIN
                    INSERT INTO messages_fts(messages_fts,rowid,text) VALUES('delete',old.id,old.text); END;
                CREATE TRIGGER IF NOT EXISTS messages_fts_update AFTER UPDATE OF text ON messages BEGIN
                    INSERT INTO messages_fts(messages_fts,rowid,text) VALUES('delete',old.id,old.text);
                    INSERT INTO messages_fts(rowid,text) VALUES(new.id,new.text); END;
            """)
            if not exists:
                self.conn.execute("INSERT INTO messages_fts(messages_fts) VALUES('rebuild')")
            self.fts = True
        except sqlite3.OperationalError as exc:
            if "fts5" not in str(exc).lower():
                raise
            # A database indexed by an FTS5 build, opened without FTS5: the triggers would break every write.
            for name in ("insert", "delete", "update"):
                self.conn.execute(f"DROP TRIGGER IF EXISTS messages_fts_{name}")

    def search_messages(self, text: str, limit: int = 100) -> list[dict]:
        words = text.split()
        if not words:
            return []
        if self.fts:
            # Prefix queries, so "rain" also finds "rainy" like the LIKE fallback does.
            expression = " AND ".join('"' + word.replace('"', '""') + '"*' for word in words)
            clause, params = (
                "m.id IN (SELECT rowid FROM messages_fts WHERE messages_fts MATCH ?)",
                [expression],
            )
        else:
            clause = " AND ".join("m.text LIKE ? ESCAPE '\\'" for _ in words)
            params = [
                "%" + w.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_") + "%" for w in words
            ]
        return self.query(
            "SELECT m.*, s.snapshot AS scene_snapshot FROM messages m "
            "LEFT JOIN rp_sessions s ON s.id=m.session WHERE " + clause + " ORDER BY m.id DESC LIMIT ?",
            (*params, min(100, max(1, limit))),
        )

    def history_around(self, msg_id: int, limit: int = 60) -> list[dict]:
        target = self.get_message(msg_id)
        if target is None:
            raise ValueError("message does not exist")
        before = self.recent_messages(limit // 2, msg_id, session=target["session"])
        after = self.query(
            "SELECT m.*, i.path AS image_path, i.spice AS image_spice FROM messages m "
            "LEFT JOIN images i ON i.id=m.image_id WHERE m.session IS ? AND m.id>=? "
            "ORDER BY m.id LIMIT ?",
            (target["session"], msg_id, limit - len(before)),
        )
        return before + after

    # ---- low level -------------------------------------------------------
    def execute(self, sql: str, params: Iterable[Any] = ()) -> sqlite3.Cursor:
        with self._lock:
            return self.conn.execute(sql, tuple(params))

    # A transaction on the shared connection holds the lock from BEGIN to COMMIT/ROLLBACK,
    # so worker threads (portrait publishing) cannot run statements inside it.
    def begin(self) -> None:
        self._lock.acquire()
        try:
            self.conn.execute("BEGIN IMMEDIATE")
        except BaseException:
            self._lock.release()
            raise

    def commit(self) -> None:
        self.conn.execute("COMMIT")  # on failure the caller rolls back, which releases the lock
        self._lock.release()

    def rollback(self) -> None:
        try:
            self.conn.execute("ROLLBACK")
        finally:
            self._lock.release()

    def query(self, sql: str, params: Iterable[Any] = ()) -> list[dict[str, Any]]:
        with self._lock:
            return [_row(r) for r in self.conn.execute(sql, tuple(params)).fetchall()]

    def one(self, sql: str, params: Iterable[Any] = ()) -> dict[str, Any] | None:
        with self._lock:
            return _row(self.conn.execute(sql, tuple(params)).fetchone())

    def value(self, sql: str, params: Iterable[Any] = ()) -> Any:
        """The first column of an aggregate query that always returns one row."""
        with self._lock:
            return self.conn.execute(sql, tuple(params)).fetchone()[0]

    def insert(self, sql: str, params: Iterable[Any] = ()) -> int:
        """Run an INSERT and return the new row id."""
        rowid = self.execute(sql, params).lastrowid
        assert rowid is not None, "INSERT did not produce a row id"
        return rowid

    def close(self) -> None:
        with self._lock:
            self.conn.close()

    # ---- kv --------------------------------------------------------------
    def kv_get(self, key: str, default: Any = None) -> Any:
        r = self.one("SELECT value FROM kv WHERE key=?", (key,))
        return json.loads(r["value"]) if r else default

    def kv_set(self, key: str, value: Any) -> None:
        self.execute(
            "INSERT INTO kv(key,value,updated) VALUES(?,?,?) "
            "ON CONFLICT(key) DO UPDATE SET value=excluded.value, updated=excluded.updated",
            (key, json.dumps(value), time.time()),
        )

    # ---- messages --------------------------------------------------------
    def add_message(
        self,
        role: str,
        text: str,
        *,
        kind: str = "chat",
        image_id: int | None = None,
        meta: dict | None = None,
        ts: float | None = None,
        seen: bool = False,
        session: int | None = None,
    ) -> dict[str, Any]:
        rowid = self.insert(
            "INSERT INTO messages(ts,role,text,image_id,kind,seen,meta,session) VALUES(?,?,?,?,?,?,?,?)",
            (ts or time.time(), role, text, image_id, kind, int(seen), json.dumps(meta or {}), session),
        )
        message = self.get_message(rowid)
        assert message is not None
        return message

    def get_message(self, msg_id: int) -> dict[str, Any] | None:
        return self.one(
            "SELECT m.*, i.path AS image_path, i.spice AS image_spice FROM messages m "
            "LEFT JOIN images i ON i.id = m.image_id WHERE m.id=?",
            (msg_id,),
        )

    def conversation(
        self, where: str = "1", params: Iterable[Any] = (), *, session: int | None = None, order: str = "id"
    ) -> list[dict[str, Any]]:
        """One explicit conversation scope; NULL always means normal Shiori chat."""
        return self.query(
            f"SELECT * FROM messages WHERE session IS ? AND ({where}) ORDER BY {order}", (session, *params)
        )

    def recent_messages(
        self, limit: int = 40, before_id: int | None = None, *, session: int | None = None
    ) -> list[dict[str, Any]]:
        sql = (
            "SELECT m.*, i.path AS image_path, i.spice AS image_spice FROM messages m "
            "LEFT JOIN images i ON i.id = m.image_id WHERE m.session IS ? "
        )
        params: list[Any] = [session]
        if before_id is not None:
            sql += "AND m.id < ? "
            params.append(before_id)
        return list(reversed(self.query(sql + "ORDER BY m.id DESC LIMIT ?", [*params, limit])))

    def messages_since(self, ts: float, *, session: int | None = None) -> list[dict[str, Any]]:
        return self.conversation("ts >= ?", (ts,), session=session)

    def mark_seen(self, role: str, upto_id: int | None = None, *, session: int | None = None) -> int:
        sql = "UPDATE messages SET seen=1 WHERE session IS ? AND role=? AND seen=0"
        params: list[Any] = [session, role]
        if upto_id is not None:
            sql += " AND id<=?"
            params.append(upto_id)
        return self.execute(sql, params).rowcount

    def unseen_count(self, role: str = "her", *, session: int | None = None) -> int:
        return self.value(
            "SELECT COUNT(*) FROM messages WHERE session IS ? AND role=? AND seen=0", (session, role)
        )

    def last_message(self, role: str | None = None, *, session: int | None = None) -> dict[str, Any] | None:
        rows = self.conversation(
            "role=?" if role else "1", (role,) if role else (), session=session, order="id DESC LIMIT 1"
        )
        return rows[0] if rows else None

    def first_message_ts(self, *, session: int | None = None) -> float | None:
        return self.value("SELECT MIN(ts) FROM messages WHERE session IS ?", (session,))

    def delete_replies(self, after_id: int, *, session: int | None = None) -> list[int]:
        ids = [m["id"] for m in self.conversation("role='her' AND id>?", (after_id,), session=session)]
        self.execute("DELETE FROM messages WHERE session IS ? AND role='her' AND id>?", (session, after_id))
        return ids

    def last_sent_photo(self, *, session: int | None = None) -> dict | None:
        return self.one(
            "SELECT * FROM images WHERE sent=1 AND session IS ? ORDER BY ts DESC LIMIT 1", (session,)
        )

    def update_message_meta(self, msg_id: int, meta: dict) -> None:
        self.execute("UPDATE messages SET meta=? WHERE id=?", (json.dumps(meta), msg_id))

    def update_message_text(self, msg_id: int, text: str) -> None:
        self.execute("UPDATE messages SET text=? WHERE id=?", (text, msg_id))

    # ---- memories --------------------------------------------------------
    def add_memory(
        self,
        category: str,
        text: str,
        importance: int,
        embedding: np.ndarray | None,
        pinned: bool = False,
        *,
        source: str = "chat",
    ) -> int:
        now = time.time()
        blob = embedding.astype(np.float32).tobytes() if embedding is not None else None
        return self.insert(
            "INSERT INTO memories(ts,updated,category,text,importance,embedding,pinned,source) VALUES(?,?,?,?,?,?,?,?)",
            (now, now, category, text, int(importance), blob, int(pinned), source),
        )

    def update_memory(
        self,
        mem_id: int,
        *,
        text: str | None = None,
        importance: int | None = None,
        embedding: np.ndarray | None = None,
        active: bool | None = None,
        pinned: bool | None = None,
        category: str | None = None,
    ) -> None:
        sets: list[str] = ["updated=?"]
        params: list[Any] = [time.time()]
        if text is not None:
            sets.append("text=?")
            params.append(text)
        if importance is not None:
            sets.append("importance=?")
            params.append(int(importance))
        if embedding is not None:
            sets.append("embedding=?")
            params.append(embedding.astype(np.float32).tobytes())
        if active is not None:
            sets.append("active=?")
            params.append(int(active))
        if pinned is not None:
            sets.append("pinned=?")
            params.append(int(pinned))
        if category is not None:
            sets.append("category=?")
            params.append(category)
        params.append(mem_id)
        self.execute(f"UPDATE memories SET {', '.join(sets)} WHERE id=?", params)

    def delete_memory(self, mem_id: int) -> None:
        self.execute("DELETE FROM memories WHERE id=?", (mem_id,))

    def list_memories(self, active_only: bool = True) -> list[dict[str, Any]]:
        sql = "SELECT * FROM memories"
        if active_only:
            sql += " WHERE active=1"
        return self.query(sql + " ORDER BY importance DESC, updated DESC")

    def memory_matrix(self) -> tuple[list[dict[str, Any]], np.ndarray | None]:
        """Active memories with embeddings, plus an (n, d) float32 matrix of unit vectors."""
        with self._lock:
            rows = self.conn.execute(
                "SELECT * FROM memories WHERE active=1 AND embedding IS NOT NULL"
            ).fetchall()
        if not rows:
            return [], None
        vecs = np.stack([np.frombuffer(r["embedding"], dtype=np.float32) for r in rows])
        norms = np.linalg.norm(vecs, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        return [_row(r) for r in rows], vecs / norms

    def bump_memory_hits(self, ids: Iterable[int]) -> None:
        ids = list(ids)
        if ids:
            self.execute(f"UPDATE memories SET hits=hits+1 WHERE id IN ({','.join('?' * len(ids))})", ids)

    # ---- promises --------------------------------------------------------
    def add_promise(self, who: str, text: str, due_ts: float | None) -> int:
        return self.insert(
            "INSERT INTO promises(ts,who,text,due_ts) VALUES(?,?,?,?)", (time.time(), who, text, due_ts)
        )

    def open_promises(self, who: str | None = None) -> list[dict[str, Any]]:
        self.execute("UPDATE promises SET done=1 WHERE done=0 AND ts<?", (time.time() - 3 * 86400,))
        if who:
            return self.query("SELECT * FROM promises WHERE done=0 AND who=? ORDER BY ts", (who,))
        return self.query("SELECT * FROM promises WHERE done=0 ORDER BY ts")

    def close_promise(self, pid: int) -> None:
        self.execute("UPDATE promises SET done=1 WHERE id=?", (pid,))

    def wipe_chat(self, *, also_delete_photos: bool = False) -> None:
        """Atomically reset conversation data, preserving imported seed facts."""
        with self._lock:
            self.conn.execute("BEGIN IMMEDIATE")
            try:
                for table in ("messages", "summaries", "mood_log"):
                    self.conn.execute(f"DELETE FROM {table}")
                self.conn.execute("DELETE FROM rp_sessions WHERE ended IS NOT NULL")
                self.conn.execute("DELETE FROM promises WHERE done=0")
                self.conn.execute("DELETE FROM memories WHERE source IN ('chat','roleplay')")
                self.conn.execute(
                    "DELETE FROM kv WHERE key IN ('crisis_until', 'crisis_helpline_sent_until')"
                )
                if not self.conn.execute("SELECT 1 FROM rp_sessions WHERE ended IS NULL").fetchone():
                    self.conn.execute("DELETE FROM kv WHERE key='active_rp_session'")
                self.conn.execute("DELETE FROM events WHERE kind='crisis'")
                if also_delete_photos:
                    self.conn.execute("DELETE FROM images")
                self.conn.execute("COMMIT")
            except BaseException:
                self.conn.execute("ROLLBACK")
                raise

    # ---- mood ------------------------------------------------------------
    def log_mood(self, state: dict, reason: str = "") -> None:
        self.execute(
            "INSERT INTO mood_log(ts,state,reason) VALUES(?,?,?)", (time.time(), json.dumps(state), reason)
        )

    def mood_history(self, since_ts: float) -> list[dict[str, Any]]:
        return self.query("SELECT * FROM mood_log WHERE ts>=? ORDER BY ts", (since_ts,))

    # ---- images ----------------------------------------------------------
    def add_image(
        self,
        path: str,
        prompt: str,
        negative: str,
        spice: int,
        spec: dict,
        seed: int | None,
        caption: str = "",
        *,
        roleplay_id: int | None = None,
        session: int | None = None,
        source: str = "chat",
    ) -> int:
        return self.insert(
            "INSERT INTO images(ts,path,prompt,negative,spice,caption,spec,seed,roleplay_id,session,source) VALUES(?,?,?,?,?,?,?,?,?,?,?)",
            (
                time.time(),
                path,
                prompt,
                negative,
                int(spice),
                caption,
                json.dumps(spec),
                seed,
                roleplay_id,
                session,
                source,
            ),
        )

    def get_image(self, image_id: int) -> dict[str, Any] | None:
        return self.one("SELECT * FROM images WHERE id=?", (image_id,))

    def prune_missing_images(self) -> None:
        """Forget missing files and detach their messages; never remove files."""
        for image in self.query("SELECT id, path FROM images"):
            if not Path(image["path"]).is_file():
                self.delete_image(image["id"])

    def list_images(
        self,
        limit: int = 500,
        favorites_only: bool = False,
        source: str = "all",
        before_id: int | None = None,
    ) -> list[dict[str, Any]]:
        if source not in ("all", "chat", "studio", "roleplay"):
            raise ValueError("unknown gallery source")
        conditions, params = ["1"], []
        if before_id is not None:
            conditions.append("id<?")
            params.append(before_id)
        if favorites_only:
            conditions.append("favorite=1")
        if source != "all":
            conditions.append("source=?")
            params.append(source)
        return self.query(
            "SELECT * FROM images WHERE " + " AND ".join(conditions) + " ORDER BY id DESC LIMIT ?",
            [*params, limit],
        )

    def studio_history(self, limit: int = 20) -> list[dict]:
        rows = self.query("SELECT * FROM images WHERE source='studio' ORDER BY id DESC")
        jobs: dict[str, dict] = {}
        for row in rows:
            spec = row["spec"]
            key = spec.get("job_id", str(row["id"]))
            if key not in jobs:
                if len(jobs) >= limit:
                    continue
                jobs[key] = {"job_id": key, "prompt": spec.get("prompt", row["caption"]), "images": []}
            jobs[key]["images"].append(row)
        return list(jobs.values())

    def set_image(self, image_id: int, **fields: Any) -> None:
        allowed = {"caption", "favorite", "sent"}
        keys = [k for k in fields if k in allowed]
        if keys:
            self.execute(
                f"UPDATE images SET {', '.join(k + '=?' for k in keys)} WHERE id=?",
                [fields[k] for k in keys] + [image_id],
            )

    def delete_image(self, image_id: int) -> str | None:
        img = self.get_image(image_id)
        if not img:
            return None
        self.execute("UPDATE messages SET image_id=NULL WHERE image_id=?", (image_id,))
        self.execute("DELETE FROM images WHERE id=?", (image_id,))
        return img["path"]

    def images_since(
        self, ts: float, min_spice: int = 0, sent_only: bool = True, *, session: int | None = None
    ) -> int:
        sql = "SELECT COUNT(*) AS n FROM images WHERE ts>=? AND spice>=? AND session IS ?"
        if sent_only:
            sql += " AND sent=1"
        r = self.one(sql, (ts, min_spice, session))
        return r["n"] if r else 0

    # ---- activity --------------------------------------------------------
    def extend_or_add_activity(self, app: str, title: str, category: str, now: float, gap: float) -> None:
        """Extend the latest activity row if it is the same window and recent, else insert."""
        last = self.one("SELECT * FROM activity ORDER BY id DESC LIMIT 1")
        if last and last["app"] == app and last["title"] == title and now - last["end_ts"] <= gap:
            self.execute("UPDATE activity SET end_ts=? WHERE id=?", (now, last["id"]))
        else:
            self.execute(
                "INSERT INTO activity(start_ts,end_ts,app,title,category) VALUES(?,?,?,?,?)",
                (now, now, app, title, category),
            )

    def activity_since(self, ts: float) -> list[dict[str, Any]]:
        return self.query("SELECT * FROM activity WHERE end_ts>=? ORDER BY start_ts", (ts,))

    # ---- events ----------------------------------------------------------
    def add_event(self, kind: str, data: dict | None = None) -> int:
        return self.insert(
            "INSERT INTO events(ts,kind,data) VALUES(?,?,?)", (time.time(), kind, json.dumps(data or {}))
        )

    def events_since(self, ts: float, kind: str | None = None) -> list[dict[str, Any]]:
        if kind:
            return self.query("SELECT * FROM events WHERE ts>=? AND kind=? ORDER BY ts", (ts, kind))
        return self.query("SELECT * FROM events WHERE ts>=? ORDER BY ts", (ts,))

    def unhandled_events(self) -> list[dict[str, Any]]:
        return self.query("SELECT * FROM events WHERE handled=0 ORDER BY ts")

    def mark_event_handled(self, event_id: int) -> None:
        self.execute("UPDATE events SET handled=1 WHERE id=?", (event_id,))

    # ---- summaries -------------------------------------------------------
    def latest_summary(self) -> dict[str, Any] | None:
        return self.one("SELECT * FROM summaries ORDER BY id DESC LIMIT 1")

    def add_summary(self, upto_msg_id: int, text: str) -> None:
        self.execute(
            "INSERT INTO summaries(ts,upto_msg_id,text) VALUES(?,?,?)", (time.time(), upto_msg_id, text)
        )

    # ---- world -----------------------------------------------------------
    def log_world(self, activity: str, detail: str = "") -> None:
        self.execute(
            "INSERT INTO world_log(ts,activity,detail) VALUES(?,?,?)", (time.time(), activity, detail)
        )

    def world_since(self, ts: float) -> list[dict[str, Any]]:
        return self.query("SELECT * FROM world_log WHERE ts>=? ORDER BY ts", (ts,))
