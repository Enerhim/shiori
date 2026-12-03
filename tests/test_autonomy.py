import copy
from datetime import datetime

import pytest

from shiori.activity import ActivityTracker
from shiori.autonomy import Autonomy, _turns
from shiori.config import DEFAULTS, Config
from shiori.db import DB
from shiori.mood import MoodEngine
from shiori.sensors import SystemSnapshot
from shiori.world import World


class Certain:
    def random(self):
        return 0

    def choices(self, candidates, weights):
        return [candidates[-1]]


def setup():
    db = DB(":memory:")
    cfg = Config(copy.deepcopy(DEFAULTS))
    mood = MoodEngine(db, cfg)
    auto = Autonomy(db, cfg, mood, ActivityTracker(db, cfg), World(db, cfg))
    auto.rng = Certain()
    now = datetime(2026, 1, 1, 22).timestamp()
    return db, auto, now, SystemSnapshot(now, active_class="kitty", idle_seconds=0)


def decision(auto, now, snap, **kwargs):
    return auto.decide(now, snap, **({"typing": False, "dnd_until": None, "events": []} | kwargs))


def test_glance_cadence_skip_retry_and_restart():
    db, auto, now, snap = setup()
    assert decision(auto, now, snap) is None
    assert decision(auto, now + 359, snap) is None
    intent = decision(auto, now + 360, snap)
    assert intent.kind == "glance"
    auto.record_sent(intent, delivered=False)  # SKIP consumes opportunity, not a message.
    assert auto._state.get("count", 0) == 0
    assert decision(auto, now + 719, snap) is None
    fresh = Autonomy(db, auto.cfg, auto.mood, auto.activity, auto.world)
    assert decision(fresh, now + 720, snap).kind == "glance"
    db.close()


@pytest.mark.parametrize("gate", ["typing", "dnd", "gap", "disabled", "away", "daily", "unanswered"])
def test_glance_respects_gates(gate):
    db, auto, now, snap = setup()
    decision(auto, now, snap)
    kw = {}
    if gate == "typing":
        kw["typing"] = True
    elif gate == "dnd":
        kw["dnd_until"] = now + 1000
    elif gate == "gap":
        db.add_message("her", "hey", ts=now + 359)
    elif gate == "disabled":
        auto.cfg["autonomy"]["enabled"] = False
    elif gate == "away":
        snap.idle_seconds = 10000
    elif gate == "daily":
        auto.cfg["autonomy"]["max_messages_per_day"] = 0
    else:
        auto.cfg["autonomy"]["max_unanswered"] = 0
    assert decision(auto, now + 360, snap, **kw) is None
    db.close()


def test_fullscreen_activity_does_not_hide_glance():
    db, auto, now, snap = setup()
    snap.active_class, snap.fullscreen = "steam", True
    decision(auto, now, snap)
    assert decision(auto, now + 360, snap).kind == "glance"
    db.close()


def test_return_does_not_bypass_min_gap_and_event_survives_typing():
    db, auto, now, snap = setup()
    db.add_message("her", "hey", ts=now - 1)
    assert decision(auto, now, snap, typing=True, events=[("user_back", {"away_seconds": 18000})]) is None
    assert decision(auto, now + 1, snap) is None
    intent = decision(auto, now + 480, snap)
    assert "came back" in intent.reason
    db.close()


def test_count_turns_not_bubbles_and_attachments():
    db, auto, now, snap = setup()
    db.add_message("user", "hi", ts=now - 20000)
    for i in range(4):
        db.add_message("her", "bubble", kind="auto", ts=now - 1000 + i, meta={"proactive_turn": "one"})
    assert _turns(db.messages_since(0)) == 1
    auto.cfg["autonomy"]["max_unanswered"] = 2
    decision(auto, now, snap)
    assert decision(auto, now + 360, snap).kind == "glance"
    db.add_message("her", "new turn", kind="auto", ts=now + 361, meta={"proactive_turn": "two"})
    assert decision(auto, now + 1000, snap) is None
    db.close()


def test_daily_and_unanswered_counters_persist_and_user_resets():
    db, auto, now, snap = setup()
    auto.cfg["autonomy"]["max_unanswered"] = 1
    intent = decision(auto, now, snap, events=[("cpu_hot", {})])
    auto.record_sent(intent)
    fresh = Autonomy(db, auto.cfg, auto.mood, auto.activity, auto.world)
    fresh.rng = Certain()
    assert decision(fresh, now + 1000, snap, events=[("cpu_hot", {})]) is None
    db.add_message("user", "hello", ts=now + 1001)
    fresh.on_user_message()
    assert decision(fresh, now + 1002, snap) is not None
    fresh.cfg["autonomy"]["max_messages_per_day"] = 1
    assert decision(fresh, now + 2000, snap) is None
    db.close()


@pytest.mark.parametrize(
    "kind,ttl,data,reason",
    [
        ("user_back", 1200, {"away_seconds": 10000}, "came back"),
        ("late_night", 3600, {}, "late at night"),
        ("system_updated", 21600, {}, "updated"),
        ("cpu_hot", 1800, {}, "CPU is hot"),
        ("music_changed", 1800, {"track": "song"}, "song"),
        ("user_idle", 1800, {}, "gone idle"),
    ],
)
def test_events_survive_gates_and_expire(kind, ttl, data, reason):
    db, auto, now, snap = setup()
    auto.cfg["autonomy"]["glance_minutes"] = 99999
    assert decision(auto, now, snap, typing=True, events=[(kind, data)]) is None
    intent = decision(auto, now + ttl - 1, snap)
    assert intent.kind == "message" and reason in intent.reason
    assert decision(auto, now + ttl, snap) is None
    db.close()


def test_new_image_is_a_model_decided_opportunity():
    db, auto, now, snap = setup()
    reason = "he just saved an image: a portrait"
    assert decision(auto, now, snap, typing=True, events=[("image_seen", {"observation": reason})]) is None
    intent = decision(auto, now + 1, snap)
    assert intent.kind == "glance" and intent.reason == reason
    assert not auto._events
    db.close()


def test_promises_are_not_classified_or_forced_into_photos():
    db, auto, now, snap = setup()
    pid = db.add_promise("her", "send a photo", now - 1)
    intent = decision(auto, now, snap)
    assert intent.kind == "message" and "send a photo" in intent.reason
    auto.record_sent(intent, delivered=False)
    assert [p["id"] for p in db.open_promises("her")] == [pid]
    assert decision(auto, now + 1799, snap).kind == "glance"
    assert "promise" in decision(auto, now + 1800, snap).reason
    db.close()


def test_crisis_has_only_gentle_checkin_opportunities(monkeypatch):
    db, auto, now, snap = setup()
    monkeypatch.setattr("shiori.autonomy.safety.crisis_active", lambda db: True)
    auto.mood.state.needs["desire"] = 1
    intent = decision(auto, now, snap, events=[("image_seen", {"observation": "portrait"})])
    assert intent.kind == "message" and "gently" in intent.reason
    db.close()
