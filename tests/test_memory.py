import asyncio
import copy

import numpy as np
import pytest

from shiori.config import DEFAULTS, Config
from shiori.db import DB
from shiori.memory import Memory


class FakeLLM:
    def __init__(self):
        self.gpu_lock = asyncio.Lock()
        self.extracted = {}
        self.embedded = []
        self.chats = []

    async def embed(self, texts):
        self.embedded.extend(texts)
        return np.asarray(
            [[1, 0, 0] if "coffee" in t else [0, 1, 0] if "work" in t else [0, 0, 1] for t in texts],
            dtype=np.float32,
        )

    async def structured(self, prompt, schema, **kw):
        assert self.gpu_lock.locked()
        assert kw["use_chat_model"] is True
        assert "minors" in kw["system"]
        return self.extracted

    async def chat(self, messages, **kw):
        assert self.gpu_lock.locked()
        self.chats.append(messages)
        return " ".join(["summary"] * 210)


@pytest.fixture
def memory(tmp_path):
    db = DB(tmp_path / "db")
    llm = FakeLLM()
    mem = Memory(db, llm, Config(copy.deepcopy(DEFAULTS)))
    yield mem
    db.close()


@pytest.mark.asyncio
async def test_dedupe_updates_newer_text_and_max_importance(memory):
    old = memory.db.add_memory("preference", "he likes coffee", 5, np.array([1, 0, 0]))
    memory.llm.extracted = {
        "facts": [{"text": "he prefers coffee black", "category": "preference", "importance": 3}],
        "her_promises": [{"text": "ask about his work", "due_minutes": 5}],
        "user_promises": [{"text": "he will call", "due_minutes": -1}],
    }
    await memory.extract(
        [
            {"role": "user", "text": "coffee black please, i'll call later"},
            {"role": "her", "text": "i'll ask about your work"},
        ]
    )
    rows = memory.db.list_memories()
    assert len(rows) == 1
    assert rows[0]["id"] == old and rows[0]["importance"] == 5
    assert rows[0]["text"] == "he prefers coffee black"
    promises = memory.db.open_promises()
    assert promises[0]["due_ts"] is not None and promises[1]["due_ts"] is None
    await memory.extract([{"role": "her", "text": "promise"}])
    assert len(memory.db.open_promises()) == 2
    assert "search_document: he prefers coffee black" in memory.llm.embedded


@pytest.mark.asyncio
async def test_retrieval_semantic_score_anchors_dedup_hits(memory):
    first = memory.db.add_memory("preference", "he likes coffee", 2, np.array([1, 0, 0]))
    anchor = memory.db.add_memory("work", "he does work", 5, np.array([0, 1, 0]))
    pinned = memory.db.add_memory("identity", "he lives here", 1, None, pinned=True)
    memory.db.add_memory("life", "he left", 5, np.array([0, 0, 1]))
    inactive = memory.db.add_memory("life", "inactive", 5, np.array([1, 0, 0]))
    memory.db.update_memory(inactive, active=False)
    result = await memory.retrieve(["coffee"], 1)
    assert result[0] == "(preference) he likes coffee"
    assert "(work) he does work" in result and "(identity) he lives here" in result
    assert len(result) == 4
    assert all("inactive" not in text for text in result)
    assert "search_query: coffee" in memory.llm.embedded
    assert {m["id"]: m["hits"] for m in memory.db.list_memories()}[first] == 1
    assert memory.db.one("SELECT hits FROM memories WHERE id=?", (inactive,))["hits"] == 0
    assert anchor != pinned


@pytest.mark.asyncio
async def test_import_seed_is_once_and_lazy_embeddings(memory, tmp_path):
    path = tmp_path / "learned_facts.md"
    path.write_text(
        "- [preference, importance 3] he likes coffee\n"
        "- [her, importance 5] nude selfie\n- invalid\n"
        "- [identity, importance 4] a child\n"
    )
    memory.import_seed_facts(path)
    memory.import_seed_facts(path)
    assert len(memory.db.list_memories()) == 1
    assert await memory.retrieve(["coffee"], 3) == ["(preference) he likes coffee"]


@pytest.mark.asyncio
async def test_validation_and_empty_extract(memory):
    memory.llm.extracted = {
        "facts": [
            None,
            {"text": "he likes coffee", "category": "other", "importance": 4},
            {"text": "sexual fact about someone", "category": "people", "importance": 5},
            {"text": "he does work", "category": "work", "importance": 999},
        ]
    }
    await memory.extract([{"role": "user", "text": "i do work, sexual someone, coffee"}])
    assert memory.db.list_memories()[0]["importance"] == 5
    assert len(memory.db.list_memories()) == 1
    await memory.extract([])


@pytest.mark.asyncio
async def test_summary_threshold_boundary_and_no_double_counting(memory):
    for i in range(35):
        memory.db.add_message("user" if i % 2 == 0 else "her", str(i))
    await memory.maybe_summarize(5)
    assert memory.db.latest_summary() is None  # exactly 30 old messages
    memory.db.add_message("user", "newest")
    await memory.maybe_summarize(5)
    summary = memory.db.latest_summary()
    assert summary["upto_msg_id"] == 31
    assert len(summary["text"].split()) == 180
    await memory.maybe_summarize(5)
    assert len(memory.llm.chats) == 1  # 31 old messages = one summary
    for _ in range(31):
        memory.db.add_message("user", "new")
    await memory.maybe_summarize(5)
    assert "summary summary" in memory.llm.chats[1][1]["content"]


@pytest.mark.asyncio
async def test_summary_backlog_is_bounded_and_never_skips_messages(memory):
    for i in range(136):
        memory.db.add_message("user", f"message-{i:03d}: " + "x" * 2000)
    await memory.maybe_summarize(5)
    summaries = memory.db.query("SELECT * FROM summaries ORDER BY id")
    assert [s["upto_msg_id"] for s in summaries] == [44, 88, 131]
    assert len(memory.llm.chats) == 3
    supplied = []
    for chat in memory.llm.chats:
        content = chat[1]["content"].split("New older messages:\n", 1)[1]
        lines = content.splitlines()
        assert len(lines) <= 60
        assert all(len(line.removeprefix("Anon: ")) <= 300 for line in lines)
        supplied.extend(line.split(": ")[1] for line in lines)
    assert supplied == [f"message-{i:03d}" for i in range(131)]
    await memory.maybe_summarize(5)
    assert len(memory.llm.chats) == 3


@pytest.mark.asyncio
async def test_empty_summary_does_not_advance_cursor(memory):
    for i in range(136):
        memory.db.add_message("user", str(i))
    original_chat = memory.llm.chat
    calls = 0

    async def chat(*args, **kwargs):
        nonlocal calls
        calls += 1
        if calls == 2:
            return ""
        return await original_chat(*args, **kwargs)

    memory.llm.chat = chat
    await memory.maybe_summarize(5)
    assert memory.db.latest_summary()["upto_msg_id"] == 44
    await memory.maybe_summarize(5)
    assert memory.db.latest_summary()["upto_msg_id"] == 131
    resumed_prompt = memory.llm.chats[1][1]["content"].split("New older messages:\n", 1)[1]
    assert resumed_prompt.startswith("Anon: 44\n")


@pytest.mark.asyncio
@pytest.mark.parametrize("operation", ["extract", "summarize"])
@pytest.mark.parametrize("stage", ["waiting_for_gpu", "generating"])
async def test_retrieve_does_not_wait_for_background_llm(memory, operation, stage):
    memory.db.add_memory("preference", "he likes coffee", 5, np.array([1, 0, 0]))
    entered = asyncio.Event()
    release = asyncio.Event()

    async def blocked(*args, **kwargs):
        entered.set()
        await release.wait()
        return {} if operation == "extract" else "summary"

    if stage == "waiting_for_gpu":
        await memory.llm.gpu_lock.acquire()
    if operation == "extract":
        memory.llm.structured = blocked
        task = asyncio.create_task(memory.extract([{"role": "user", "text": "coffee"}]))
    else:
        for _ in range(40):
            memory.db.add_message("user", "hi")
        memory.llm.chat = blocked
        task = asyncio.create_task(memory.maybe_summarize(5))
    try:
        if stage == "generating":
            await asyncio.wait_for(entered.wait(), 1)
        else:
            await asyncio.sleep(0)
        result = await asyncio.wait_for(memory.retrieve(["coffee"], 1), 0.2)
        assert result == ["(preference) he likes coffee"]
        assert not task.done()
    finally:
        if stage == "waiting_for_gpu":
            memory.llm.gpu_lock.release()
        release.set()
        await task


@pytest.mark.asyncio
async def test_lazy_index_does_not_overwrite_a_concurrently_updated_fact(memory):
    ident = memory.db.add_memory("preference", "he likes coffee", 3, None)
    started = asyncio.Event()
    release = asyncio.Event()
    original_embed = memory.llm.embed

    async def embed(texts):
        if texts == ["search_document: he likes coffee"]:
            started.set()
            await release.wait()
        return await original_embed(texts)

    memory.llm.embed = embed
    task = asyncio.create_task(memory.retrieve(["work"], 1))
    try:
        await asyncio.wait_for(started.wait(), 1)
        memory.db.update_memory(ident, text="he does work", embedding=np.array([0, 1, 0], dtype=np.float32))
    finally:
        release.set()
    assert await task == ["(preference) he does work"]
    rows, matrix = memory.db.memory_matrix()
    assert rows[0]["text"] == "he does work"
    np.testing.assert_array_equal(matrix[0], [0, 1, 0])


@pytest.mark.parametrize(
    "text,category",
    [
        ("he asked for a picture of her tits", "her"),
        ("he promised not to laugh", "her"),
        ("he likes coffee", "her"),
        ("she sent a photo", "relationship"),
        ("he asked for a pic", "preference"),
        ("he likes boobs", "preference"),
        ("she was naked", "her"),
        ("she posed nude", "her"),
        ("she promised she would not laugh at him", "relationship"),
    ],
)
async def test_transient_and_misattributed_facts_are_rejected(memory, text, category):
    memory.llm.extracted = {"facts": [{"text": text, "category": category, "importance": 4}]}
    await memory.extract([{"role": "user", "text": "conversation"}])
    assert memory.db.list_memories() == []


async def test_photo_promises_are_rejected_for_both_speakers(memory):
    memory.llm.extracted = {
        "her_promises": [
            {"text": "send him a picture", "due_minutes": 3},
            {"text": "ask about his work", "due_minutes": -1},
        ],
        "user_promises": [
            {"text": "he will send a photo", "due_minutes": 3},
            {"text": "he promised not to laugh", "due_minutes": -1},
        ],
    }
    await memory.extract(
        [
            {"role": "user", "text": "send a photo? i promise not to laugh"},
            {"role": "her", "text": "i'll send a picture and ask about your work"},
        ]
    )
    assert [(p["who"], p["text"]) for p in memory.db.open_promises()] == [("her", "ask about his work")]


async def test_facts_and_promises_must_come_from_the_right_speaker(memory):
    memory.llm.extracted = {
        "facts": [
            {
                "text": "he prefers Rust over C++ for memory safety and concurrency",
                "category": "work",
                "importance": 4,
            },
            {"text": "he is worried about his discrete maths result", "category": "work", "importance": 4},
        ],
        "her_promises": [{"text": "remind him about his exam schedule", "due_minutes": -1}],
    }
    await memory.extract(
        [
            {
                "role": "user",
                "text": "rust vs c++ for my autograd library? also worried about my discrete maths result",
            },
            {"role": "her", "text": "rust has memory safety and better concurrency, babe"},
        ]
    )
    assert [m["text"] for m in memory.db.list_memories()] == ["he is worried about his discrete maths result"]
    assert memory.db.open_promises() == []


async def test_seed_import_per_path_provenance_and_wipe(memory, tmp_path):
    first, second = tmp_path / "learned_facts.md", tmp_path / "starter_memories.md"
    first.write_text("- [preference, importance 3] he likes coffee\n")
    second.write_text("- [work, importance 4] he does work\n")
    # A database imported by the old implementation has only the once marker.
    ident = memory.db.add_memory("preference", "he likes coffee", 3, None)
    memory.db.kv_set("seed_facts_imported:" + str(first.resolve()), True)
    for path in (first, second, first, second):
        memory.import_seed_facts(path)
    assert len(memory.db.list_memories()) == 2
    assert all(m["source"].startswith("seed_facts_imported:") for m in memory.db.list_memories())
    await memory.retrieve(["coffee"], 1)
    memory.llm.extracted = {
        "facts": [{"text": "he prefers coffee black", "category": "preference", "importance": 5}]
    }
    await memory.extract([{"role": "user", "text": "coffee"}])
    assert memory.db.one("SELECT text FROM memories WHERE id=?", (ident,))["text"] == "he likes coffee"
    memory.db.add_memory("life", "chat fact", 3, None, pinned=True)
    memory.db.wipe_chat()
    assert {m["text"] for m in memory.db.list_memories()} == {"he likes coffee", "he does work"}
    memory.import_seed_facts(second)
    assert len(memory.db.list_memories()) == 2


def test_existing_database_gets_source_column(tmp_path):
    import sqlite3

    from shiori.db import SCHEMA

    path = tmp_path / "old.db"
    with sqlite3.connect(path) as conn:
        conn.executescript(SCHEMA.replace(",\n    source TEXT NOT NULL DEFAULT 'chat'", ""))
    db = DB(path)
    try:
        ident = db.add_memory("life", "old fact", 2, None)
        assert db.one("SELECT source FROM memories WHERE id=?", (ident,))["source"] == "chat"
    finally:
        db.close()


@pytest.mark.asyncio
async def test_extract_is_stingy_and_sees_what_she_already_knows(memory):
    memory.db.add_memory("people", "he has three dogs", 4, None, source="seed")
    memory.llm.extracted = {
        "facts": [
            {"text": f"he likes thing {i}", "category": "preference", "importance": 4} for i in range(5)
        ]
        + [{"text": "he is tired", "category": "health", "importance": 2}],
        "her_promises": [],
        "user_promises": [],
    }
    seen = {}
    real = memory.llm.structured

    async def spy(prompt, schema, *, system="", **kw):
        seen["system"] = system
        return await real(prompt, schema, system=system, **kw)

    memory.llm.structured = spy
    await memory.extract([{"role": "user", "text": "stuff"}])
    texts = {m["text"] for m in memory.db.list_memories()}
    assert "he is tired" not in texts and len(texts - {"he has three dogs"}) <= 3
    assert "Already remembered:" in seen["system"] and "he has three dogs" in seen["system"]


async def test_retrieval_skips_unrelated_memories(memory):
    memory.db.add_memory("preference", "he likes coffee", 3, np.array([1, 0, 0]))
    memory.db.add_memory("work", "he does work", 3, np.array([0, 1, 0]))
    assert await memory.retrieve(["hey"], 8) == []
    assert await memory.retrieve(["coffee"], 8) == ["(preference) he likes coffee"]


async def test_the_same_promise_is_not_saved_twice(memory):
    memory.llm.extracted = {
        "user_promises": [
            {"text": "sleep before 3 AM tonight", "due_minutes": -1},
            {"text": "I will go to sleep before 3 AM", "due_minutes": -1},
        ]
    }
    await memory.extract([{"role": "user", "text": "i promise i'll actually sleep before 3 am tonight"}])
    assert [p["text"] for p in memory.db.open_promises()] == ["sleep before 3 AM tonight"]
