import asyncio
import copy
from unittest.mock import AsyncMock

from shiori.config import DEFAULTS, Config
from shiori.db import DB
from shiori.mood import SCHEMA, MoodEngine


def test_decay_connection_and_persistence(monkeypatch):
    monkeypatch.setattr("shiori.mood.time.time", lambda: 1000)
    db = DB(":memory:")
    engine = MoodEngine(db, Config(copy.deepcopy(DEFAULTS)))
    engine.state.emotions["irritation"] = 0.9
    engine.tick(15400, None, False)
    assert 0.05 <= engine.state.emotions["irritation"] < 0.1
    assert abs(engine.state.needs["connection"] - 0.4) < 0.001
    assert engine.state.emotions["loneliness"] >= 0.48
    assert MoodEngine(db, engine.cfg).state == engine.state
    engine.tick(15415, None, False)
    assert len(db.mood_history(0)) == 1
    db.close()


def test_appraisal_mapping_and_validation():
    db = DB(":memory:")
    engine = MoodEngine(db, Config(copy.deepcopy(DEFAULTS)))
    llm = type(
        "Fake",
        (),
        {
            "structured": AsyncMock(
                return_value={
                    "reaction": "affectionate",
                    "intensity": "strong",
                    "also": "proud",
                    "why": "he said he loves me.",
                    "flirt": "heavy",
                    "apology": "false",
                    "his_feeling": "invalid",
                    "asked_for_photo": True,
                }
            )
        },
    )()
    result = asyncio.run(engine.appraise(llm, "love you", [], dislikes=["other girls"], romance=["teasing"]))
    assert (
        result["his_feeling"] == "neutral"
        and result["apology"] is False
        and result["asked_for_photo"] is True
    )
    assert engine.state.emotions["affection"] > 0.9 and engine.state.emotions["desire"] > 0.2
    assert engine.state.emotions["pride"] > 0.2
    assert engine.feeling(result) == "really affectionate and proud"
    prompt = llm.structured.await_args.args[0]
    assert "other girls" in prompt and "teasing" in prompt and "love you" in prompt
    assert llm.structured.await_args.kwargs["use_chat_model"] is True
    assert all(v["type"] in ("string", "boolean") for v in SCHEMA["properties"].values())
    engine.apply_event("cpu_hot", {})
    assert engine.label() in (
        "affectionate",
        "flirty",
        "playful",
        "desire",
        "happy",
        "sad",
        "lonely",
        "sleepy",
        "annoyed",
        "worried",
        "deadpan",
        "embarrassment",
        "pride",
        "jealousy",
        "boredom",
    )
    db.close()


def test_one_hurtful_message_is_felt_immediately():
    db = DB(":memory:")
    engine = MoodEngine(db, Config(copy.deepcopy(DEFAULTS)))
    llm = type(
        "Fake",
        (),
        {
            "structured": AsyncMock(
                return_value={
                    "reaction": "jealous",
                    "intensity": "strong",
                    "also": "hurt",
                    "why": "he compared me to Rei",
                    "flirt": "none",
                    "his_feeling": "neutral",
                }
            )
        },
    )()
    asyncio.run(engine.appraise(llm, "rei was at least coherent", []))
    assert engine.label() == "jealous"
    assert "jealous (strong)" in engine.describe()
    db.close()


def test_appraisal_failure_and_resilience():
    db = DB(":memory:")
    engine = MoodEngine(db, Config(copy.deepcopy(DEFAULTS)))
    fake = type("Fake", (), {"structured": AsyncMock(side_effect=RuntimeError("offline"))})()
    result = asyncio.run(engine.appraise(fake, "hello", []))
    assert result["reaction"] == "none" and engine.feeling(result) == ""
    engine.state.emotions["irritation"] = 0.3
    fake.structured.side_effect = None
    fake.structured.return_value = {
        "reaction": "worried",
        "intensity": "clear",
        "his_feeling": "sad",
        "apology": True,
    }
    asyncio.run(engine.appraise(fake, "sorry", []))
    assert engine.state.emotions["irritation"] < 0.15
    assert engine.state.emotions["worry"] > 0.3
    db.close()


def test_presence_recovers_connection_and_eases_loneliness(monkeypatch):
    monkeypatch.setattr("shiori.mood.time.time", lambda: 1000)
    db = DB(":memory:")
    engine = MoodEngine(db, Config(copy.deepcopy(DEFAULTS)))
    engine.state.needs["connection"] = 0.1
    engine.state.emotions["loneliness"] = 0.72
    engine.tick(6400, None, True)
    assert abs(engine.state.needs["connection"] - 0.35) < 0.001
    assert engine.state.emotions["loneliness"] < 0.72
    assert engine.state.emotions["boredom"] > 0.05
    engine.tick(11800, None, True)
    assert abs(engine.state.needs["connection"] - 0.475) < 0.001
    before = engine.state.needs["connection"]
    engine.on_user_message()
    assert engine.state.needs["connection"] >= before + 0.149
    engine.tick(100000, None, True)
    assert abs(engine.state.needs["connection"] - 0.6) < 0.001
    db.close()


def test_night_owl_energy_curve_and_nonstacking_cpu_heat():
    from datetime import datetime

    from shiori.sensors import SystemSnapshot

    energies = {}
    for hour in (0, 3, 8, 10, 12, 21):
        now = datetime(2026, 1, 2, hour).timestamp()
        db = DB(":memory:")
        engine = MoodEngine(db, Config(copy.deepcopy(DEFAULTS)))
        engine.state.updated = now - 86400
        engine.tick(now, SystemSnapshot(now, cpu_temp=95), True)
        energies[hour] = engine.state.needs["energy"]
        before = engine.state.needs["energy"]
        for _ in range(20):
            engine.apply_event("cpu_hot", {})
        assert engine.state.needs["energy"] == before
        assert engine.label() != "sleepy"
        db.close()
    assert min(energies.values()) >= 0.35
    assert min(energies[h] for h in (21, 0, 3)) > max(energies[h] for h in (8, 10, 12))


def test_saturated_saved_state_is_repaired_and_labels_use_baselines():
    from shiori.mood import BASELINE

    db = DB(":memory:")
    db.kv_set(
        "mood_state",
        {"emotions": dict.fromkeys(BASELINE, 0.95), "needs": {"energy": 0.7, "connection": 0.95}},
    )
    engine = MoodEngine(db, Config(copy.deepcopy(DEFAULTS)))
    e = engine.state.emotions
    assert not (e["joy"] > 0.65 and e["sadness"] > 0.65)
    assert not (e["affection"] > 0.7 and e["irritation"] > 0.6)
    assert e["loneliness"] <= 0.05 + 1e-8
    assert sum(max(0, e[k] - BASELINE[k]) for k in BASELINE) <= 1.600001
    engine.state.emotions = BASELINE.copy()
    engine.state.emotions["worry"] = 0.4  # Raw affection is higher, but worry changed most.
    engine._causes["worry"] = "his stressful day"
    engine._refresh()
    assert engine.label() == "worried"
    assert engine.describe() == "worried (a little)"
    engine.state.needs["energy"] = 0.21
    assert engine.label() == "worried"
    engine.state.needs["energy"] = 0.19
    assert engine.label() == "sleepy"
    db.close()


def test_hurt_is_not_cancelled_by_leftover_good_mood():
    db = DB(":memory:")
    engine = MoodEngine(db, Config(copy.deepcopy(DEFAULTS)))
    engine.state.emotions.update(joy=0.9, playfulness=0.8)
    llm = type(
        "Fake",
        (),
        {
            "structured": AsyncMock(
                return_value={
                    "why": "he said he hates me",
                    "reaction": "hurt",
                    "intensity": "strong",
                    "also": "none",
                    "flirt": "none",
                    "his_feeling": "angry",
                }
            )
        },
    )()
    asyncio.run(engine.appraise(llm, "i fucking hate you", []))
    assert "hurt (strong)" in engine.describe()
    db.close()


def test_reflect_makes_mood_follow_what_she_actually_wrote():
    db = DB(":memory:")
    engine = MoodEngine(db, Config(copy.deepcopy(DEFAULTS)))
    engine.state.emotions.update(desire=0.8, joy=0.7)
    llm = type(
        "Fake",
        (),
        {
            "structured": AsyncMock(return_value={"emotion": "jealous", "intensity": "strong"}),
            "gpu_lock": asyncio.Lock(),
        },
    )()
    assert asyncio.run(engine.reflect(llm, "who the fuck is she")) == "jealous"
    assert engine.label() == "jealous"
    assert engine.state.emotions["desire"] < engine.state.emotions["jealousy"]
    db.close()


def test_reset_returns_to_baseline_and_forgets_reasons(tmp_path):
    from shiori.db import DB
    from shiori.mood import BASELINE, MoodEngine

    db = DB(tmp_path / "db")
    mood = MoodEngine(db, Config(copy.deepcopy(DEFAULTS)))
    mood._delta("irritation", 0.5, "he's being demanding")
    mood.reset()
    assert mood.state.emotions == BASELINE and mood._causes == {}
    again = MoodEngine(db, Config(copy.deepcopy(DEFAULTS)))
    assert again.state.emotions["irritation"] == BASELINE["irritation"] and again._causes == {}
    db.close()


def test_reflect_reads_her_earlier_texts_for_tone():
    db = DB(":memory:")
    engine = MoodEngine(db, Config(copy.deepcopy(DEFAULTS)))
    structured = AsyncMock(return_value={"emotion": "playful", "intensity": "clear"})
    llm = type("Fake", (), {"structured": structured, "gpu_lock": asyncio.Lock()})()
    asyncio.run(engine.reflect(llm, "mm", ["you did WHAT", "come here, brat"]))
    prompt = structured.call_args.args[0]
    assert "you did WHAT" in prompt and "come here, brat" in prompt
    assert prompt.index("come here, brat") < prompt.index("Her newest text:\nmm")
    db.close()


def test_old_reactions_fade_with_each_new_message():
    from shiori.mood import BASELINE

    engine = MoodEngine(DB(":memory:"), Config(copy.deepcopy(DEFAULTS)))
    engine.state.emotions["desire"] = BASELINE["desire"] + 0.5
    for _ in range(4):
        engine.on_user_message()
    assert engine.state.emotions["desire"] - BASELINE["desire"] < 0.15
