import asyncio
import copy
import itertools
import json
import sqlite3
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock

import numpy as np
import pytest
from PIL import Image

from shiori import config, persona, roleplay, safety
from shiori.chat import ChatEngine
from shiori.config import DEFAULTS, Config
from shiori.daemon import Connection, Daemon
from shiori.db import DB, SCHEMA
from shiori.identity import roleplay_identity, shiori_identity
from shiori.memory import Memory
from shiori.mood import BASELINE, EMOTIONS, MoodEngine
from shiori.protocol import msg_to_wire
from shiori.roleplay import EXPRESSIONS, FIELDS, Roleplays, generate_text

TEXT = {
    "persona": "You are Mika, 27, a confident adult bartender with a dry wit.",
    "scene": "You are in an amber-lit bar at closing time. He is your adult partner.",
    "user_pov": "You're at the counter, waiting for Mika to close the bar.",
    "look": "black hair, red eyes, ponytail, black dress, lipstick, earrings",
    "setting": "bar, indoors, night, warm lighting, wooden counter",
    "opening": '*I lean on the counter.* "You stayed until closing. What can I get you?"',
}
INPUTS = {
    "description": "An adult bartender, 27.",
    "scenario": "Closing time with her adult partner.",
    "likes": ["jazz"],
    "dislikes": ["rudeness"],
    "romance": ["teasing"],
    "limits": ["pain"],
}


@pytest.fixture
def setup(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "DATA_DIR", tmp_path / "data")
    monkeypatch.setattr(config, "CONFIG_DIR", tmp_path / "config")
    monkeypatch.setattr(
        persona,
        "_load",
        lambda name: {
            "character.md": "You are {name}, his girlfriend in the PC. SHIORI_PERSONA",
            "situation.md": "SHIORI_SITUATION",
            "user_profile.md": "PRIVATE_PROFILE",
        }.get(name, ""),
    )
    cfg = Config(copy.deepcopy(DEFAULTS))
    cfg["companion"]["home_dir"] = str(tmp_path / "home")
    cfg["image"]["comfy_dir"] = str(tmp_path / "comfy")
    cfg["chat"].update(debounce_seconds=0, max_bubble_delay=0)
    db = DB(tmp_path / "db")
    llm = SimpleNamespace(
        gpu_lock=asyncio.Lock(),
        chat=AsyncMock(return_value="They acted out a quiet bar scene. She offered him a drink."),
        structured=AsyncMock(return_value={}),
        embed=AsyncMock(return_value=np.array([[1.0, 0.0]])),
    )
    memory = SimpleNamespace(
        retrieve=AsyncMock(return_value=["PRIVATE_MEMORY"]), extract=AsyncMock(), maybe_summarize=AsyncMock()
    )
    mood = MoodEngine(db, cfg)
    events = []
    broadcast = AsyncMock(side_effect=lambda event: events.append(event))
    activity = SimpleNamespace(
        summary=lambda **kw: "PRIVATE_ACTIVITY", current=dict, fresh=lambda ts: ["PRIVATE_FRESH"]
    )
    world = SimpleNamespace(describe=lambda: "PRIVATE_WORLD", current=dict, status=lambda: "online")
    sensors = SimpleNamespace(describe_for_her=lambda s: "PRIVATE_SENSOR", to_wire=lambda s: {})
    images = SimpleNamespace(
        clear_outputs=lambda: None,
        make_photo=AsyncMock(),
        _job_lock=(_lock := asyncio.Lock()),
        _job=lambda: _lock,
        shutdown=AsyncMock(),
    )
    chat = ChatEngine(
        cfg, db, llm, memory, mood, world, activity, sensors, images, broadcast, lambda: object()
    )
    yield SimpleNamespace(
        cfg=cfg,
        db=db,
        llm=llm,
        memory=memory,
        mood=mood,
        chat=chat,
        images=images,
        events=events,
        broadcast=broadcast,
        world=world,
        activity=activity,
        sensors=sensors,
    )
    db.close()


def ready(store, title="Closing time", **kwargs):
    row = store.create(title, "Mika", INPUTS, kwargs.get("use_her_face", True))
    store.update(row["id"], TEXT)
    return store.ready(row["id"])


async def finish(chat):
    await asyncio.wait_for(chat._reply_task, 2)
    await asyncio.gather(*list(chat._background))


async def test_transitions_identity_snapshot_restore_and_summary(setup):
    x = setup
    normal = x.db.add_message("user", "NORMAL_ONLY", ts=100)
    x.mood.state.emotions["worry"] = 0.3
    original = x.mood.snapshot()
    row = ready(x.chat.roleplays)
    await x.chat.start_roleplay(row["id"])
    sid = x.chat.session_id
    assert x.chat.identity.to_wire() == {
        "name": "Mika",
        "mode": "roleplay",
        "roleplay_id": row["id"],
        "session_id": sid,
        "title": row["title"],
    }
    assert x.mood.baseline["desire"] == 0.5 and x.mood.state.emotions["desire"] >= 0.65
    assert x.mood.baseline["affection"] == 0.45
    session = x.chat.roleplays.active()
    assert session["mood_snapshot"] == original
    assert [r["kind"] for r in x.chat.recent_messages()] == ["rp_start", "chat"]
    marker = next(e["msg"] for e in x.events if e["ev"] == "message")
    assert marker["meta"]["user_pov"] == TEXT["user_pov"] and marker["session"] == sid
    x.chat.roleplays.update(row["id"], {"persona": "You are someone else.", "character": "Else"})
    assert x.chat.identity.name == "Mika" and x.chat.identity.persona == TEXT["persona"]
    ctx = x.chat._context(["PRIVATE_MEMORY"])
    ctx.feeling = "playful"
    ctx.serious = True
    system = persona.system_prompt(x.cfg, ctx)
    assert TEXT["persona"] in system and TEXT["scene"] in system
    assert "# Never, even in the scene\n- pain" in system and persona.ADULT_ONLY in system
    for private in ("PRIVATE_", "SHIORI_", "Time:", "first talked", "NORMAL_ONLY"):
        assert private not in system
    assert "Mika" in persona.director_note(x.cfg, ctx)
    assert "full sentences" not in persona.director_note(x.cfg, ctx)
    x.chat.add_message("user", "SCENE_ONLY")
    await x.chat.end_roleplay()
    assert x.chat.session_id is None and x.chat.identity.mode == "shiori"
    assert x.mood.snapshot() == original and x.mood.baseline == BASELINE
    summary_call = x.llm.chat.call_args.args[0]
    assert "not as real events" in summary_call[0]["content"]
    assert "SCENE_ONLY" in summary_call[1]["content"] and "NORMAL_ONLY" not in summary_call[1]["content"]
    assert x.db.get_message(normal["id"])["text"] == "NORMAL_ONLY"
    assert all(r["session"] is None for r in x.db.recent_messages())
    assert x.db.one("SELECT summary FROM rp_sessions WHERE id=?", (sid,))["summary"]
    mem = x.db.list_memories()[0]
    assert (mem["category"], mem["importance"], mem["source"]) == ("relationship", 2, "roleplay")
    assert "We role-played 'Closing time'" in mem["text"]
    x.db.add_message("user", "Back with you")
    turns = persona._history_to_messages(x.cfg, x.db.recent_messages())
    assert "You two just finished a role-play scene, 'Closing time' (you played Mika)" in turns[-1]["content"]
    assert "SHIORI_PERSONA" in persona.system_prompt(x.cfg, x.chat._context([]))
    with pytest.raises(ValueError, match="no role-play is running"):
        await x.chat.end_roleplay()
    await x.chat.close()


async def test_start_another_session_ends_previous_and_restart_resumes(setup):
    x = setup
    first, second = ready(x.chat.roleplays), ready(x.chat.roleplays, "Another night")
    original = x.mood.snapshot()
    await x.chat.start_roleplay(first["id"])
    sid = x.chat.session_id
    await x.chat.start_roleplay(second["id"])
    assert x.chat.session_id != sid
    assert x.db.one("SELECT ended FROM rp_sessions WHERE id=?", (sid,))["ended"]
    x.mood.on_user_message()
    saved = x.mood.snapshot()
    resumed_mood = MoodEngine(x.db, x.cfg)
    resumed = ChatEngine(
        x.cfg,
        x.db,
        x.llm,
        x.memory,
        resumed_mood,
        x.world,
        x.activity,
        x.sensors,
        x.images,
        x.broadcast,
        lambda: None,
    )
    assert resumed.session_id == x.chat.session_id and resumed.identity.title == second["title"]
    assert resumed_mood.baseline["desire"] == 0.5
    assert resumed_mood.state.emotions == saved["state"]["emotions"]
    await resumed.end_roleplay()
    assert resumed_mood.snapshot() == original
    await resumed.close()
    await x.chat.close()


async def test_roleplay_replies_appraisal_regen_edit_and_no_background_learning(setup):
    x = setup
    normal = x.db.add_message("user", "UNSEEN_NORMAL")
    normal_reply = x.db.add_message("her", "NORMAL_REPLY")
    row = ready(x.chat.roleplays)
    await x.chat.start_roleplay(row["id"])
    x.llm.chat.return_value = '*I slide a glass over.* "What would you like?"\n\n*I wait, smiling.*'
    await x.chat.on_user_message("I ask for a drink.")
    await finish(x.chat)
    prompt = x.llm.structured.call_args_list[0].args[0]
    assert "feelings of Mika" in prompt and "rudeness" in prompt and "teasing" in prompt
    assert TEXT["persona"] in prompt and TEXT["user_pov"] in prompt
    assert "UNSEEN_NORMAL" not in prompt and "girlfriend" not in prompt
    chat_calls = [c for c in x.llm.chat.call_args_list if c.kwargs.get("max_tokens") == 1200]
    assert "NORMAL_REPLY" not in str(chat_calls)
    assert TEXT["opening"] in str(chat_calls)
    assert '*I slide a glass over.* "What would you like?"' in [r["text"] for r in x.chat.recent_messages()]
    x.memory.retrieve.assert_not_awaited()
    x.memory.extract.assert_not_awaited()
    x.memory.maybe_summarize.assert_not_awaited()
    assert x.db.get_message(normal["id"])["seen"] == 0
    await x.chat.regen()
    await finish(x.chat)
    await x.chat.edit_last("I ask for water.")
    await finish(x.chat)
    assert x.chat.last_message("user")["text"] == "I ask for water."
    assert x.db.get_message(normal_reply["id"])["text"] == "NORMAL_REPLY"
    assert not await x.chat.proactive(SimpleNamespace(reason="anything"))
    await x.chat.close()


async def test_photo_cooldown_is_scoped(setup, tmp_path):
    x = setup

    def photo(session, ts):
        iid = x.db.add_image(str(tmp_path / f"{ts}.png"), "", "", 0, {}, 1, session=session)
        x.db.execute("UPDATE images SET sent=1,ts=? WHERE id=?", (ts, iid))

    import time

    photo(None, time.time())
    assert x.chat._context([]).last_photo_minutes == 0
    await x.chat.start_roleplay(ready(x.chat.roleplays)["id"])
    assert x.chat._context([]).last_photo_minutes is None
    photo(x.chat.session_id, time.time() - 120)
    assert x.chat._context([]).last_photo_minutes == 2
    await x.chat.close()


async def test_wipe_mid_scene_restores_mood_keeps_personas_and_deletes_sessions(setup):
    x = setup
    original = x.mood.snapshot()
    row = ready(x.chat.roleplays)
    await x.chat.start_roleplay(row["id"])
    sid = x.chat.session_id
    service = Daemon(
        x.cfg,
        x.db,
        x.llm,
        x.sensors,
        x.activity,
        x.mood,
        x.world,
        SimpleNamespace(on_user_message=lambda: None),
        x.images,
        x.memory,
        x.chat,
    )
    await service.wipe_chat()
    assert x.chat.session_id is None and x.db.kv_get("active_rp_session") is None
    assert x.mood.snapshot() == original
    assert x.db.query("SELECT * FROM messages") == [] and x.db.list_memories() == []
    assert x.db.one("SELECT * FROM rp_sessions WHERE id=?", (sid,)) is None
    assert x.chat.roleplays.get(row["id"])["id"] == row["id"]
    x.llm.chat.assert_not_awaited()
    await x.chat.close()


async def test_memory_extraction_summary_and_reflection_never_read_scene_messages(setup):
    x = setup
    memory = Memory(x.db, x.llm, x.cfg)
    for i in range(40):
        x.db.add_message("user", f"ordinary fact {i}")
        x.db.add_message("her", "SECRET_SCENE", session=123)
    await memory.maybe_summarize(2)
    assert x.llm.chat.await_count == 1
    assert "SECRET_SCENE" not in str(x.llm.chat.call_args)
    await memory.extract(x.db.conversation(session=123))
    x.llm.structured.assert_not_awaited()
    normal = x.db.add_message("user", "He codes in Python.")
    mixed = [normal, x.db.add_message("user", "SCENE_SECRET", session=123)]
    await memory.extract(mixed)
    assert "SCENE_SECRET" not in str(x.llm.structured.call_args)
    x.mood.reflect = AsyncMock()
    x.db.add_message("her", "NORMAL_EARLIER")
    reply = x.db.add_message("her", "current ordinary reply")
    await x.chat._remember([reply])
    assert "SECRET_SCENE" not in str(x.mood.reflect.call_args)
    await x.chat._maybe_extract([normal])
    assert all(m["session"] is None for m in x.memory.extract.call_args.args[0])
    await x.chat.close()


def test_scoped_helpers_and_legacy_migration(tmp_path):
    path = tmp_path / "old.db"
    old = (
        SCHEMA.replace("    session INTEGER,\n", "")
        .replace("    roleplay_id INTEGER,\n", "")
        .replace("    source TEXT NOT NULL DEFAULT 'chat',\n", "")
    )
    conn = sqlite3.connect(path)
    conn.executescript(old)
    conn.close()
    db = DB(path)
    a = db.add_message("user", "normal", ts=10)
    b = db.add_message("user", "scene", ts=1, session=7)
    assert [r["id"] for r in db.recent_messages()] == [a["id"]]
    assert [r["id"] for r in db.messages_since(0, session=7)] == [b["id"]]
    assert db.last_message("user")["id"] == a["id"]
    assert db.last_message("user", session=7)["id"] == b["id"]
    assert db.first_message_ts() == 10 and db.first_message_ts(session=7) == 1
    db.mark_seen("user", session=7)
    assert db.unseen_count("user") == 1 and db.unseen_count("user", session=7) == 0
    assert db.recent_messages(before_id=b["id"], session=7) == []
    iid = db.add_image("image.png", "", "", 0, {}, 1, roleplay_id=1, source="studio")
    assert db.get_image(iid)["source"] == "studio"
    db.close()


PERSONA = (
    "You are Mika, 27, a confident adult bartender with a sleek black ponytail, red eyes and a fitted black "
    "dress. " * 12
).strip()
SCENE = (
    "You are in an amber-lit bar at closing time, chairs up on the tables and rain on the windows. " * 20
).strip()
OPENING = (
    "*I lean on the counter and slide a glass toward you, rain still drumming on the windows.* You stayed until "
    "closing again, which tells me something. *I untie my apron slowly and fold it over the bar.* So, are you "
    "going to tell me what you actually want tonight, or do I have to guess?"
)
REST = {k: TEXT[k] for k in ("user_pov", "look", "setting")}


def writer(x, persona=PERSONA, scene=SCENE, opening=OPENING, rest=REST):
    x.llm.chat = AsyncMock(side_effect=[persona, scene, opening, persona, scene, opening])
    x.llm.structured = AsyncMock(return_value=rest)


@pytest.mark.parametrize("field", FIELDS)
@pytest.mark.parametrize("bad", ["", "a child in a school uniform"])
async def test_writer_rejects_invalid_fields(setup, field, bad):
    x = setup
    prose = {"persona": PERSONA, "scene": SCENE, "opening": OPENING}
    if field in prose:
        prose[field] = bad
        x.llm.chat = AsyncMock(
            side_effect=lambda messages, **kw: (
                next(
                    prose[f]
                    for f in ("opening", "scene", "persona")
                    if {"opening": "first message", "scene": "scene briefing", "persona": "character sheet"}[
                        f
                    ]
                    in messages[1]["content"]
                    and len(messages) == 2
                )
                if len(messages) == 2
                else bad
            )
        )
        x.llm.structured = AsyncMock(return_value=REST)
    else:
        writer(x, rest=REST | {field: bad})
    with pytest.raises(ValueError, match=field):
        await generate_text(INPUTS, "Bar", "", True, llm=x.llm)


async def test_writer_steps_face_rules_and_safety(setup):
    x = setup
    writer(x, rest=REST | {"look": "Tags: black_hair, red_eyes, black_dress"})
    out = await generate_text(INPUTS, "Bar", "", True, llm=x.llm)
    assert out["look"] == "black hair, red eyes, black dress"
    assert out["persona"] == PERSONA and out["scene"] == SCENE and out["opening"] == OPENING
    prompts = [c.args[0][1]["content"] for c in x.llm.chat.call_args_list[:3]]
    assert (
        "character sheet" in prompts[0] and roleplay.face_rule() in prompts[0] and "Invent one" in prompts[0]
    )
    assert PERSONA in prompts[1] and "first message" in prompts[2]
    assert x.llm.structured.call_args.kwargs["use_chat_model"]
    writer(x)
    await generate_text(INPUTS, "Bar", "Mika", False, llm=x.llm)
    # Old callers may still pass use_her_face=False; the persona is Shiori's face regardless.
    assert roleplay.face_rule() in x.llm.chat.call_args_list[0].args[0][1]["content"]
    with pytest.raises(ValueError, match="description"):
        await generate_text(INPUTS | {"description": "a 16 years old girl"}, "Bar", "", True, llm=x.llm)


async def test_writer_asks_once_for_a_fix(setup):
    x = setup
    story = 'You are Mika, 27. "Hi," she says. "Come here," she says. ' * 30
    x.llm.chat = AsyncMock(side_effect=["too short", PERSONA, story, SCENE, "*Mika smiles.* Hi.", OPENING])
    x.llm.structured = AsyncMock(return_value=REST)
    out = await generate_text(INPUTS, "Bar", "Mika", True, llm=x.llm)
    assert out["persona"] == PERSONA and out["scene"] == SCENE and out["opening"] == OPENING
    assert x.llm.chat.await_count == 6


def test_prose_check_allows_adult_words_and_blocks_ages():
    from shiori import safety

    assert not safety.prose_blocked(
        "Dating for 2 years, she calls him baby; his master's student, a minor setback."
    )
    assert safety.prose_blocked_term("she is 16 years old") == "16 years old"
    assert safety.prose_blocked("high school sweethearts")
    assert not safety.description_blocked("dating for 2 years") and safety.description_blocked("16yo")


def test_drafts_validation_deletion_reset_and_defaults(setup):
    store = setup.chat.roleplays
    draft = store.create("New scene")
    with pytest.raises(ValueError, match="persona"):
        store.ready(draft["id"])
    with pytest.raises(ValueError, match="blocked"):
        store.update(draft["id"], {"persona": "a child"})
    with pytest.raises(ValueError):
        store.update(draft["id"], {"slug": "../../unsafe"})
    row = ready(store)
    store.update(row["id"], {"builtin": True})
    store.ready(row["id"])
    directory = store.root / row["slug"]
    directory.mkdir(parents=True)
    Image.new("RGB", (10, 10)).save(directory / "avatar.png")
    store.freeze_defaults()
    store.create("Temporary")
    rows = store.reset()
    assert len(rows) == 1 and rows[0]["builtin"] and rows[0]["title"] == row["title"]
    assert Path(rows[0]["portraits"]["avatar"]).is_file()
    # Re-freezing replaces the existing nonempty directory atomically.
    store.freeze_defaults()
    store.delete(rows[0]["id"])
    assert not directory.exists()
    (store.defaults / "defaults.json").unlink()
    # With nothing frozen, reset falls back to the scenes bundled in persona/roleplays.json.
    bundled = json.loads((config.PERSONA_DIR / "roleplays.json").read_text())
    assert [r["title"] for r in store.reset()] == [r["title"] for r in bundled]


async def test_active_refuses_delete_reset_and_draft_start(setup):
    store = setup.chat.roleplays
    draft = store.create("draft")
    with pytest.raises(ValueError, match="not ready"):
        await setup.chat.start_roleplay(draft["id"])
    row = ready(store)
    await setup.chat.start_roleplay(row["id"])
    with pytest.raises(ValueError, match="active"):
        store.delete(row["id"])
    with pytest.raises(ValueError, match="active"):
        store.reset()
    await setup.chat.close()


async def test_portraits_complete_set_thumbnail_and_atomic_failure(setup):
    store = setup.chat.roleplays
    row = ready(store)
    jobs_seen = []

    async def render(jobs, progress):
        jobs_seen.extend(jobs)
        for index, job in enumerate(jobs, 1):
            Image.new("RGB", (400, 600), "red").save(job["destination"])
            await progress(index, len(jobs), 100, str(job["destination"]))

    images = SimpleNamespace(render_batch=render)
    result = await store.portraits(row["id"], images, AsyncMock())
    assert set(result["portraits"]) == {*EXPRESSIONS, "avatar_small"}
    with Image.open(result["portraits"]["avatar_small"]) as image:
        assert max(image.size) == 256
    assert all(j["denoise"] == 0.62 for j in jobs_seen[1:])
    assert all(j["spec"].seed == result["portrait_seed"] for j in jobs_seen)
    before = Path(result["portraits"]["avatar"]).read_bytes()

    async def fail(jobs, progress):
        Image.new("RGB", (20, 20), "blue").save(jobs[0]["destination"])
        raise RuntimeError("GPU failed")

    with pytest.raises(RuntimeError):
        await store.portraits(row["id"], SimpleNamespace(render_batch=fail), AsyncMock())
    assert Path(result["portraits"]["avatar"]).read_bytes() == before
    await store.portraits(row["id"], images, AsyncMock())
    assert not list(store.root.glob(".*"))


def test_mood_portrait_labels_match_every_label(setup):
    engine = setup.mood
    labels = set()
    for emotion in EMOTIONS:
        for level in (0.2, 0.55, 0.9):
            engine.state.emotions = BASELINE.copy()
            engine.state.emotions[emotion] = level
            labels.add(engine.label())
    engine.state.needs["energy"] = 0.1
    labels.add(engine.label())
    assert labels == set(EXPRESSIONS) - {"avatar"}
    engine.set_baseline({"desire": 0.5, "playfulness": 0.5, "affection": 0.45})
    engine.state.emotions["desire"] = 0.8
    engine.on_user_message()
    assert engine.state.emotions["desire"] == pytest.approx(0.71)
    engine.tick(engine.state.updated + 36000, None, True)
    assert 0.5 <= engine.state.emotions["desire"] < 0.51


def test_roleplay_parser_preserves_paragraphs_quotes_actions_and_ooc():
    text = (
        "Mika: *I lean against the counter, rolling the cold glass between my palms.* "
        '"You made it," I say. "Long night?"\n\n'
        "*I tilt my head and smile.* You can stay a while.\n\n"
        "((Sure, we can slow down.))\n<pic spice=1>adult bartender leaning on counter</pic>"
    )
    reply = persona.parse_reply("<think>ignore this</think>" + text, "Mika", strip_narration=False)
    assert len(reply.bubbles) == 3
    assert reply.bubbles[0].startswith("*I lean") and '"Long night?"' in reply.bubbles[0]
    assert reply.bubbles[1].startswith("*I tilt") and "((Sure, we can slow down.))" in reply.bubbles[2]
    assert (
        reply.pic.spice == 1 and "<pic" not in str(reply.bubbles) and "ignore this" not in str(reply.bubbles)
    )


async def test_roleplay_crisis_block_and_no_memories_while_active(setup):
    x = setup
    row = ready(x.chat.roleplays)
    await x.chat.start_roleplay(row["id"])
    ctx = x.chat._context([], risk=2)
    prompt = persona.system_prompt(x.cfg, ctx)
    normal = persona.system_prompt(x.cfg, persona.ChatContext(datetime.now(), crisis_risk=2))
    assert prompt.split("# Safety\n")[1] == normal.split("# Safety\n")[1]
    memory = Memory(x.db, x.llm, x.cfg)
    await memory.extract([{"role": "user", "text": "I work in Python."}])
    await memory.maybe_summarize(2)
    x.llm.structured.assert_not_awaited()
    await x.chat.close()


def test_invalid_defaults_do_not_delete_existing_set(setup):
    store = setup.chat.roleplays
    row = ready(store)
    store.defaults.mkdir(parents=True)
    (store.defaults / "defaults.json").write_text(json.dumps([{"slug": "../unsafe"}]))
    with pytest.raises(ValueError):
        store.reset()
    assert store.get(row["id"])["status"] == "ready"


async def test_empty_roleplay_preferences_do_not_get_shiori_fallbacks(setup):
    x = setup
    row = ready(x.chat.roleplays)
    x.chat.roleplays.update(row["id"], {"inputs": {}})
    x.chat.roleplays.ready(row["id"])
    await x.chat.start_roleplay(row["id"])
    identity = x.chat.identity
    await x.mood.appraise(x.llm, "hello", [], name=identity.name, identity=identity)
    prompt = x.llm.structured.call_args.args[0]
    assert "She dislikes: none specified" in prompt and "She's into: none specified" in prompt
    assert "being ignored" not in prompt
    await x.chat.close()


async def test_transition_waits_for_cancelled_background_memory_writer(setup):
    x = setup
    started, cancelled = asyncio.Event(), asyncio.Event()

    async def writer():
        try:
            started.set()
            await asyncio.Event().wait()
        finally:
            cancelled.set()

    x.chat._background_task(writer())
    await started.wait()
    await x.chat.start_roleplay(ready(x.chat.roleplays)["id"])
    assert cancelled.is_set() and not x.chat._background
    await x.chat.close()


async def test_prompt_tuning_cli_prints_json_without_saving(setup, monkeypatch, capsys):
    from shiori import cli, llm

    x = setup
    x.llm.structured.return_value = TEXT
    x.llm.close = AsyncMock()
    monkeypatch.setattr(config, "load_config", lambda: x.cfg)
    monkeypatch.setattr(llm, "LLM", lambda cfg: x.llm)
    args = SimpleNamespace(
        title="Bar",
        character="Mika",
        description="Adult bartender, 27",
        scenario="Closing time",
        romance="teasing; banter",
        likes="jazz",
        dislikes="",
        limits="pain",
        own_face=False,
    )
    await cli._generate_roleplay(args)
    assert json.loads(capsys.readouterr().out) == TEXT
    assert x.chat.roleplays.list() == [] and x.db.recent_messages() == []
    x.llm.close.assert_awaited_once()


async def test_freeze_defaults_cli_routes_through_daemon(setup, monkeypatch, capsys):
    from shiori import cli

    connected = SimpleNamespace(request=AsyncMock(return_value={"ev": "ok"}), close=AsyncMock())
    monkeypatch.setattr(cli, "ensure_daemon", AsyncMock())
    monkeypatch.setattr(cli, "Client", lambda: SimpleNamespace(connect=AsyncMock(return_value=connected)))
    await cli._socket_command(SimpleNamespace(command="roleplay-freeze-defaults"))
    connected.request.assert_awaited_once_with("roleplay_freeze_defaults")
    assert "defaults saved" in capsys.readouterr().out
    connected.close.assert_awaited_once()


async def test_separate_writer_model_swaps_once_under_one_lock(setup):
    x = setup
    writer(x)
    order = []
    x.llm.chat_model, x.llm.writer_model = "chat", "writer"
    x.llm.unload_gpu_models = AsyncMock(side_effect=lambda: order.append("unload"))
    x.llm.reload_if_split = AsyncMock(return_value=False)
    x.llm.warm = AsyncMock(side_effect=lambda: order.append("warm"))
    chat = x.llm.chat

    async def tracked(messages, **kw):
        assert x.llm.gpu_lock.locked() and kw["model"] == "writer"
        order.append("write")
        return await chat(messages, **kw)

    x.llm.chat = tracked
    await generate_text(INPUTS, "Bar", "Mika", True, llm=x.llm)
    assert order == ["unload", "write", "write", "write", "unload", "warm"]
    assert x.llm.structured.call_args.kwargs["model"] == "writer" and not x.llm.gpu_lock.locked()


def test_recall_question_adds_grounding_note(setup):
    x = setup
    x.db.add_message("user", "what do you remember about me?")
    assert any("asking what you remember" in note for note in x.chat._context([]).notes)
    x.db.add_message("user", "i remember when i was a kid")
    assert not any("asking what you remember" in note for note in x.chat._context([]).notes)


async def test_scene_messages_start_with_a_user_turn_for_strict_templates(setup):
    x = setup
    row = ready(x.chat.roleplays)
    await x.chat.start_roleplay(row["id"])
    x.db.add_message("user", "hello there", session=x.chat.session_id)
    msgs = persona.build_chat_messages(x.cfg, x.chat._context([]), x.chat.recent_messages())
    roles = [m["role"] for m in msgs]
    assert roles[:3] == ["system", "user", "assistant"]
    assert all(a != b for a, b in itertools.pairwise(roles))  # strict alternation after the system turn
    assert TEXT["opening"] in msgs[2]["content"]


async def test_out_of_character_aside_is_answered_first(setup):
    x = setup
    row = ready(x.chat.roleplays)
    await x.chat.start_roleplay(row["id"])
    x.db.add_message("user", "mm ((is this okay for you?)) fine", session=x.chat.session_id)
    ctx = x.chat._context([])
    assert ctx.ooc == "is this okay for you?"
    note = persona.director_note(x.cfg, ctx)
    assert "out of character" in note and "((is this okay for you?))" in note
    x.db.add_message("user", "no aside here", session=x.chat.session_id)
    assert x.chat._context([]).ooc == ""


def test_roleplay_photo_prompt_has_no_copyable_placeholder(setup):
    x = setup
    assert "what he sees" not in persona.roleplay_prompt(
        x.cfg,
        persona.ChatContext(now=None, photos_enabled=True, mood_text=""),
        SimpleNamespace(persona="P", scene="S", sections=[], name="Mika"),
    )


async def test_aside_gets_its_own_out_of_character_bubble(setup):
    x = setup
    row = ready(x.chat.roleplays)
    await x.chat.start_roleplay(row["id"])
    x.llm.chat = AsyncMock(return_value="Yes, I'm *enjoying* this (really). Are you okay?")
    ctx = x.chat._context([])
    ctx.ooc = "is this okay for you?"
    assert await x.chat._ooc_aside(ctx) == "((Yes, I'm enjoying this really. Are you okay?))"
    system = x.llm.chat.call_args.args[0][0]["content"]
    assert "out of character" in system and "Closing time" in system
    ctx.ooc_answered = True
    note = persona.director_note(x.cfg, ctx)
    assert "already answered" in note and "Your last reply began" in note


async def test_shiori_remembers_a_scene_that_just_ended(setup):
    x = setup
    row = ready(x.chat.roleplays)
    await x.chat.start_roleplay(row["id"])
    await x.chat.end_roleplay()
    notes = " ".join(x.chat._context([]).notes)
    assert "finished a role-play scene, 'Closing time', where you played Mika" in notes


def test_bundled_default_scenes_are_valid_and_seeded_once(tmp_path):
    from shiori.db import DB
    from shiori.roleplay import Roleplays

    db = DB(tmp_path / "db")
    try:
        manager = Roleplays(db, tmp_path / "data")
        manager.seed_defaults()
        rows = manager.list()
        assert len(rows) >= 4 and all(r["status"] == "ready" and r["builtin"] for r in rows)
        assert all(r["persona"].startswith("You are ") and r["opening"] for r in rows)
        manager.delete(rows[0]["id"])
        manager.seed_defaults()  # deleting a scene never brings the set back on its own
        assert len(manager.list()) == len(rows) - 1
        assert len(manager.reset()) == len(rows)  # an explicit reset does
    finally:
        db.close()
