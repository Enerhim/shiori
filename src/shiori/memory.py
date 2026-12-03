"""Durable facts, promises, and a compact rolling conversation summary."""

from __future__ import annotations

import asyncio
import json
import logging
import math
import re
import time
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from .config import Config
    from .db import DB
    from .llm import LLM

log = logging.getLogger("shiori.memory")
CATEGORIES = ["identity", "preference", "life", "people", "health", "work", "relationship", "her"]
_FACT = {
    "type": "object",
    "properties": {
        "text": {"type": "string"},
        "category": {"type": "string", "enum": CATEGORIES},
        "importance": {"type": "integer", "minimum": 1, "maximum": 5},
    },
    "required": ["text", "category", "importance"],
}
_PROMISE = {
    "type": "object",
    "properties": {
        "text": {"type": "string"},
        "due_minutes": {"type": "integer", "minimum": -1, "maximum": 10080},
    },
    "required": ["text", "due_minutes"],
}
EXTRACTION_SCHEMA = {
    "type": "object",
    "properties": {
        "facts": {"type": "array", "items": _FACT},
        "her_promises": {"type": "array", "items": _PROMISE},
        "user_promises": {"type": "array", "items": _PROMISE},
    },
    "required": ["facts", "her_promises", "user_promises"],
}
_EXTRACT_SYSTEM = (
    "You maintain a long-term notebook about the user. Read the chat excerpt and return only what is worth "
    "remembering for months.\n"
    "facts: things the user himself said about his life, written in third person ('he ...'): people, preferences, "
    "history, plans with dates, achievements, worries, habits. Only what he stated or clearly showed; never "
    "anything she claimed, imagined or role-played, and never facts about her. Be stingy: at most 3, and most of "
    "the time 0 or 1. Skip small talk, jokes, moods, what either of them is doing right now, sexual role-play, "
    "and anything under 'Already remembered' (don't repeat, rephrase or slightly extend it).\n"
    "her_promises: concrete real things she said she will do later in the chat (e.g. remind him, check on him "
    "after his exam). Not role-play or sex-scene actions, not orders she gave him.\n"
    "user_promises: things he explicitly committed to himself ('I will', 'I promise'). Her orders or requests "
    "to him are not his promises unless he agreed.\n"
    "A time word alone ('tonight', 'tomorrow') is not a promise.\n"
    "Never store anything about minors or sexual content involving real people. "
    "Importance is 1..5; 3 means worth remembering, 5 means foundational; anything below 3 is dropped. "
    "due_minutes is -1 for no deadline, otherwise 0..10080. Return empty lists when there is nothing durable."
)
_UNSAFE = re.compile(
    r"\b(minors?|underage|children|child|kids?|teen(?:ager)?s?|[1-9]\s*(?:yo|years? old)|1[0-7]\s*(?:yo|years? old)|"
    r"nudes?|topless|sexual|sex|porn|masturbat\w*|genitals?)\b",
    re.I,
)


def _unit(vector: np.ndarray) -> np.ndarray:
    vector = np.asarray(vector, dtype=np.float32)
    return vector / (np.linalg.norm(vector) or 1.0)


_TRANSIENT = re.compile(
    r"\b(photos?|pictures?|pics?|selfies?|tits|boobs|naked|nudes?)\b|"
    r"\b(?:promis\w*|swore|won't|wouldn't|not to)\b.{0,60}\blaugh\b|"
    r"\blaugh\b.{0,60}\bpromis\w*\b",
    re.I,
)
# A fact pinned to this moment ("he just got back", "today", "right now") isn't durable.
_MOMENTARY = re.compile(
    r"\b(just|right now|rn|tonight|today|currently|at the moment|this (?:evening|morning))\b", re.I
)


SUMMARY_SYSTEM = (
    "Write one updated summary of this relationship chat in at most 180 words of plain prose. "
    "Start from the previous summary: keep its durable facts, plans and open topics, then add what is new "
    "in the newer messages without repeating anything. If they role-played, say it was role-play. "
    "Only what was actually said; no invented details."
)

# Cosine similarity (nomic-embed-text) below which a memory is unrelated to his message.
MIN_RELEVANCE = 0.54

_FRAMING = {
    "he",
    "his",
    "him",
    "she",
    "her",
    "the",
    "and",
    "for",
    "with",
    "that",
    "this",
    "was",
    "will",
    "has",
    "have",
    "about",
    "from",
    "but",
    "not",
    "likes",
    "prefers",
    "enjoys",
    "loves",
    "wants",
    "thinks",
    "feels",
    "really",
    "very",
    "user",
    "shiori",
    "promised",
    "promises",
    "going",
    "would",
    "into",
}


def _words(text: str) -> set[str]:
    return set(re.findall(r"[a-z0-9+#]+", text.lower()))


def _overlap(a: set[str], b: set[str]) -> float:
    a, b = {w[:5] for w in a if len(w) >= 2}, {w[:5] for w in b if len(w) >= 2}
    return len(a & b) / max(1, min(len(a), len(b)))


def _grounded(fact: str, source: set[str]) -> bool:
    """At least half of a fact's content words must come from what that person wrote.

    The extractor model sometimes credits him with her opinions or invents a promise; a fact
    built from his own words passes, a paraphrase of her side doesn't."""
    content = [w for w in _words(fact) if len(w) >= 3 and w not in _FRAMING]
    if not content:
        return False
    stems = {w[:5] for w in source}
    return sum(w[:5] in stems for w in content) * 2 >= len(content)


class Memory:
    def __init__(self, db: DB, llm: LLM, cfg: Config) -> None:
        self.db, self.llm, self.cfg = db, llm, cfg
        self._retrieve_lock = asyncio.Lock()
        self._extract_lock = asyncio.Lock()
        self._summary_lock = asyncio.Lock()

    async def _index_missing(self) -> None:
        rows = self.db.query("SELECT id,text FROM memories WHERE active=1 AND embedding IS NULL")
        if rows:
            vectors = await self.llm.embed(["search_document: " + r["text"] for r in rows])
            for row, vector in zip(rows, vectors, strict=False):
                # Extraction or an edit may have replaced this fact during embedding.
                current = self.db.one(
                    "SELECT text FROM memories WHERE id=? AND active=1 AND embedding IS NULL", (row["id"],)
                )
                if current and current["text"] == row["text"]:
                    self.db.update_memory(row["id"], embedding=vector)

    async def retrieve(self, query_texts: list[str], k: int) -> list[str]:
        """Retrieve semantic matches plus up to four foundational memories."""
        async with self._retrieve_lock:
            await self._index_missing()
            rows, matrix = self.db.memory_matrix()
            picked = []
            if matrix is not None and rows and k > 0:
                query = (await self.llm.embed(["search_query: " + "\n".join(query_texts)]))[0]
                similarity = matrix @ _unit(query)
                scores = similarity + np.array([0.03 * r["importance"] for r in rows])
                # Only memories that are about what he said: weak matches on "hey" became made-up topics.
                picked = [
                    rows[int(i)]
                    for i in np.argsort(-scores, kind="stable")[:k]
                    if similarity[int(i)] >= MIN_RELEVANCE
                ]
            anchors = [r for r in self.db.list_memories() if r["pinned"] or r["importance"] == 5][:4]
            unique: dict[str, dict] = {}
            for row in picked + anchors:
                unique.setdefault(row["text"].strip().casefold(), row)
            self.db.bump_memory_hits(r["id"] for r in unique.values())
            return [f"({r['category']}) {r['text']}" for r in unique.values()]

    async def _store_fact(self, category: str, text: str, importance: int) -> None:
        vector = np.asarray((await self.llm.embed(["search_document: " + text]))[0], dtype=np.float32)
        rows, matrix = self.db.memory_matrix()
        if rows and matrix is not None:
            scores = matrix @ _unit(vector)
            best = int(np.argmax(scores))
            if scores[best] >= 0.84:
                row = rows[best]
                if row.get("source", "chat") != "chat":
                    return
                self.db.update_memory(
                    row["id"],
                    text=text,
                    category=category,
                    importance=max(importance, row["importance"]),
                    embedding=vector,
                )
                return
        self.db.add_memory(category, text, importance, vector)

    async def extract(self, exchange: list[dict]) -> None:
        """Extract, validate, and deduplicate durable facts and explicit promises."""
        if self.db.kv_get("active_rp_session"):
            return
        exchange = [m for m in exchange if m.get("session") is None and m.get("role") in ("user", "her")]
        if not exchange:
            return
        user, her = self.cfg.user_name, self.cfg.name

        def said(m: dict) -> str:
            upload = (m.get("meta") or {}).get("upload") if isinstance(m.get("meta"), dict) else None
            if isinstance(upload, dict) and upload.get("caption"):  # a picture he shared
                return (
                    m.get("text", "")
                    + f" [shared a {upload.get('kind', 'file').lower()}: {upload['caption']}]"
                ).strip()
            return m.get("text", "")

        lines = [
            f"{user} (he): {said(m)[:600]}"
            if m.get("role") == "user"
            else f"{her} (she): {m.get('text', '')[:600]}"
            for m in exchange
            if said(m)
        ][-20:]
        if not lines:
            return
        system = (
            f"The chat is between {user} (the user, male, 'he') and {her} (his girlfriend, female, 'she'). "
            "Facts about the user always start with 'he'. her_promises = things " + her + " promised to do; "
            "user_promises = things " + user + " promised to do. " + _EXTRACT_SYSTEM
        )
        known = [m["text"] for m in sorted(self.db.list_memories(), key=lambda m: -m["importance"])[:80]]
        if known:
            system += "\nAlready remembered:\n" + "\n".join("- " + t for t in known)
        async with self.llm.gpu_lock:
            result = await self.llm.structured(
                "\n".join(lines), EXTRACTION_SCHEMA, system=system, use_chat_model=True
            )
        if not isinstance(result, dict):
            return
        his_words = _words(" ".join(said(m) for m in exchange if m.get("role") == "user"))
        her_words = _words(" ".join(m.get("text", "") for m in exchange if m.get("role") != "user"))
        async with self._extract_lock:
            await self._index_missing()
            facts = result.get("facts", [])
            stored = 0
            for fact in (facts if isinstance(facts, list) else [])[:30]:
                if stored >= 3:
                    break
                if not isinstance(fact, dict):
                    continue
                value = fact.get("text", "")
                text = value.strip()[:2000] if isinstance(value, str) else ""
                category = fact.get("category")
                if (
                    not text
                    or category not in CATEGORIES
                    or category == "her"
                    or re.match(r"^\s*(she|shiori)\b", text, re.I)
                    or _UNSAFE.search(text)
                    or _TRANSIENT.search(text)
                    or _MOMENTARY.search(text)
                ):
                    continue
                try:
                    importance = max(1, min(5, int(fact.get("importance", 2))))
                except (TypeError, ValueError):
                    importance = 2
                if importance < 3 or not _grounded(text, his_words):
                    continue  # unimportant, or not something he actually said
                await self._store_fact(category, text, importance)
                stored += 1
            for who in ("her", "user"):
                existing = {p["text"].strip().casefold() for p in self.db.open_promises(who)}
                existing_words = [_words(t) - _FRAMING for t in existing]
                promises = result.get(who + "_promises", [])
                for promise in (promises if isinstance(promises, list) else [])[:20]:
                    if not isinstance(promise, dict):
                        continue
                    value = promise.get("text", "")
                    text = value.strip()[:2000] if isinstance(value, str) else ""
                    if (
                        not text
                        or _UNSAFE.search(text)
                        or _TRANSIENT.search(text)
                        or text.casefold() in existing
                        or not _grounded(text, his_words if who == "user" else her_words)
                        or any(_overlap(_words(text) - _FRAMING, w) >= 0.5 for w in existing_words)
                    ):
                        continue  # empty, unsafe, not said by that person, or the same promise again
                    try:
                        minutes = max(-1, min(10080, int(promise.get("due_minutes", -1))))
                    except (TypeError, ValueError):
                        minutes = -1
                    self.db.add_promise(who, text, time.time() + minutes * 60 if minutes >= 0 else None)
                    existing.add(text.casefold())
                    existing_words.append(_words(text) - _FRAMING)

    async def maybe_summarize(self, window: int) -> None:
        """Roll older messages into a summary of at most 180 words."""
        if self.db.kv_get("active_rp_session"):
            return
        async with self._summary_lock:
            recent = self.db.recent_messages(max(1, window))
            if not recent:
                return
            boundary = recent[0]["id"]
            previous = self.db.latest_summary()
            upto = previous["upto_msg_id"] if previous else 0
            pending = self.db.conversation("id>? AND id<?", (upto, boundary))
            if len(pending) <= 30:
                return
            for row in pending:
                if row["kind"] == "rp_end":
                    row["text"] = "Role-play scene ended: " + json.dumps(row["meta"])
                row["text"] = row["text"][:300]
            # One summary per trigger (even chunks of at most 60 for a backlog): splitting 31 pending
            # messages into two chunks wrote two near-identical summaries back to back.
            chunks = max(1, math.ceil(len(pending) / 60))
            size = math.ceil(len(pending) / chunks)
            for start in range(0, len(pending), size):
                rows = pending[start : start + size]
                prompt = "Previous summary:\n" + (previous["text"] if previous else "(none)")
                prompt += "\nNew older messages:\n" + "\n".join(
                    f"{self.cfg.user_name if r['role'] == 'user' else self.cfg.name}: {r['text']}"
                    for r in rows
                )
                async with self.llm.gpu_lock:
                    text = await self.llm.chat(
                        [{"role": "system", "content": SUMMARY_SYSTEM}, {"role": "user", "content": prompt}],
                        max_tokens=300,
                    )
                if not text.strip():
                    return
                upto = rows[-1]["id"]
                text = re.sub(r"^\s*(?:updated\s+)?summary\s*:?\s*", "", text.replace("**", ""), flags=re.I)
                summary = " ".join(text.split()[:180])
                if not summary.endswith((".", "!", "?")) and re.search(r"[.!?]", summary):
                    summary = summary[: max(summary.rfind(c) for c in ".!?") + 1]  # end on a full sentence
                self.db.add_summary(upto, summary)
                previous = {"text": summary}

    def import_seed_facts(self, path: Path | str) -> None:
        """Import safe profile bullets once; embeddings are built on first retrieval."""
        path = Path(path)
        key = "seed_facts_imported:" + str(path.resolve())
        if not path.is_file():
            return
        imported = self.db.kv_get(key)
        existing = {m["text"].strip().casefold(): m for m in self.db.list_memories(active_only=False)}
        for line in path.read_text(encoding="utf-8").splitlines():
            if re.search(r"photo|topless|intimate|nude|selfie", line, re.I):
                continue
            match = re.match(r"^\s*-\s*\[([a-z]+),\s*importance\s+(\d+)\]\s*(.+)$", line)
            if not match:
                continue
            category, importance, text = match.groups()
            # The seed file came from the previous companion; her own promises and
            # relationship moments belong to that companion, not to this one.
            if category in ("her", "relationship") or re.match(r"^\s*she\b", text, re.I):
                continue
            if category in CATEGORIES and not _UNSAFE.search(text):
                old = existing.get(text.casefold())
                if old:
                    # Upgrade seed provenance from databases imported before source existed.
                    self.db.execute("UPDATE memories SET source=? WHERE id=?", (key, old["id"]))
                elif not imported:
                    ident = self.db.add_memory(
                        category, text, max(1, min(5, int(importance))), None, source=key
                    )
                    existing[text.casefold()] = {"id": ident}
        self.db.kv_set(key, True)
