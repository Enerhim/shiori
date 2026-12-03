import time
from datetime import datetime

import pytest

from shiori import safety
from shiori.config import load_config
from shiori.db import DB
from shiori.persona import ChatContext, PicRequest, Reply, apply_pic_policy, build_chat_messages, parse_reply


@pytest.fixture
def db(tmp_path):
    return DB(tmp_path / "t.db")


def test_quick_risk():
    assert safety.quick_risk("i want to kms") == 2
    assert safety.quick_risk("mujhe marna hai yaar") == 2
    assert safety.quick_risk("i feel worthless") == 1
    assert safety.quick_risk("this kernel is killing it") == 0


class FakeLLM:
    def __init__(self, out):
        self.out = out

    async def structured(self, *a, **k):
        return self.out


async def test_assess_floors_and_fallback():
    assert await safety.assess(FakeLLM({"risk": "none"}), "lol kms") == 1
    assert await safety.assess(FakeLLM({}), "i want to die") == 2
    assert await safety.assess(FakeLLM({"risk": "danger"}), "i want to die") == 3
    assert await safety.assess(FakeLLM({"risk": "danger"}), "hello") == 0


def test_crisis_and_spice(db):
    assert safety.spice_allowed(db, 3) == 3
    safety.set_crisis(db, 1)
    assert safety.crisis_active(db)
    assert safety.spice_allowed(db, 3) == 0
    b = safety.ensure_helpline(db, ["i'm here"], "Crisis line 988", 2)
    assert len(b) == 2 and "988" in b[1]
    # only once per episode
    assert safety.ensure_helpline(db, ["still here"], "Crisis line 988", 2) == ["still here"]


def test_tag_filters():
    assert safety.filter_tags(["black dress", "loli", "school uniform", "Child", "smile"]) == [
        "black dress",
        "smile",
    ]
    assert safety.description_blocked("you as a 16 year old")
    assert safety.description_blocked("in a school uniform")
    assert not safety.description_blocked("black lace dress in your room")


def test_parse_reply_pic_and_bubbles():
    r = parse_reply("Shiori: hey\n\nmiss you\n<pic spice=2>black lace, bed, smug</pic>")
    assert r.bubbles == ["hey", "miss you"]
    assert r.pic == PicRequest(2, "black lace, bed, smug")
    r = parse_reply("a\nb\nc\nd\ne\nf\ng")
    assert len(r.bubbles) == 5
    r = parse_reply("ok <pic spice=1>unterminated")
    assert r.bubbles == ["ok"] and r.pic is None


def test_pic_policy():
    ctx = ChatContext(now=datetime.now())
    assert apply_pic_policy(Reply(["x"], PicRequest(2, "d")), ctx).pic == PicRequest(2, "d")
    ctx.max_spice = 1
    assert apply_pic_policy(Reply(["x"], PicRequest(3, "d")), ctx).pic.spice == 1
    ctx.crisis_risk = 2
    assert apply_pic_policy(Reply([], PicRequest(0, "d")), ctx).bubbles == []
    ctx.crisis_risk = 0
    assert apply_pic_policy(Reply([], PicRequest(0, "  ")), ctx).pic is None


def test_build_messages_alternation():
    cfg = load_config()
    t = time.time()
    hist = [
        {"role": "user", "text": "a", "ts": t},
        {"role": "user", "text": "b", "ts": t + 1},
        {"role": "her", "text": "c", "ts": t + 2},
        {"role": "user", "text": "d", "ts": t + 20000},
    ]
    msgs = build_chat_messages(cfg, ChatContext(now=datetime.now(), crisis_risk=2), hist)
    roles = [m["role"] for m in msgs]
    assert roles == ["system", "user", "assistant", "user"]
    assert msgs[1]["content"] == "a\nb"
    assert "later" in msgs[3]["content"]
    assert cfg["safety"]["helplines"] in msgs[-1]["content"]


@pytest.mark.parametrize(
    "meta,spice,expected",
    [
        ({"pic_desc": "blue bow"}, 3, 3),
        ({"pic_desc": "blue bow", "pic_spice": 2}, None, 2),
        ({"pic_desc": "blue bow", "spice": 1}, None, 1),
    ],
)
def test_photo_history_uses_parseable_tags(meta, spice, expected):
    import copy

    from shiori.config import DEFAULTS, Config
    from shiori.persona import _history_to_messages

    cfg = Config(copy.deepcopy(DEFAULTS))
    history = [
        {"role": "her", "text": "for you", "ts": 10, "image_id": 1, "image_spice": spice, "meta": meta}
    ]
    content = _history_to_messages(cfg, history)[0]["content"]
    assert content == "for you\n[photo you sent him: blue bow]"
    # Echoing the history note back is not a new photo.
    reply = parse_reply(content)
    assert reply.pic is None and reply.bubbles == ["for you"]


@pytest.mark.parametrize(
    "bracket",
    ["[photo: blue bow, her room]", "[picture attached: blue bow, her room]", "[pic: blue bow, her room]"],
)
def test_bracket_photo_becomes_attachment(bracket):
    reply = parse_reply("for you\n" + bracket, default_spice=3)
    assert reply.bubbles == ["for you"]
    assert reply.pic == PicRequest(3, "blue bow, her room")


async def test_crisis_detection_off_skips_helper_and_clears_episode(db):
    import copy
    from unittest.mock import AsyncMock

    from shiori.config import DEFAULTS, Config

    cfg = Config(copy.deepcopy(DEFAULTS))
    cfg["safety"]["crisis_detection"] = False
    llm = FakeLLM({"risk": "danger"})
    llm.cfg = cfg
    llm.structured = AsyncMock()
    safety.set_crisis(db)
    db.kv_set(safety.HELPLINE_KEY, db.kv_get(safety.CRISIS_KEY))
    assert await safety.assess(llm, "i want to die") == 0
    llm.structured.assert_not_awaited()
    assert not safety.crisis_active(db, cfg)
    assert db.kv_get(safety.CRISIS_KEY) == db.kv_get(safety.HELPLINE_KEY) == 0
    cfg["safety"]["crisis_detection"] = True
    safety.set_crisis(db)
    assert safety.crisis_active(db, cfg)
    safety.clear_crisis(db)
    assert not safety.crisis_active(db)


def test_photo_guidance_follows_the_moment():
    from shiori.persona import director_note, system_prompt

    cfg = load_config()
    ctx = ChatContext(datetime.now(), last_photo_minutes=7)
    assert "Your last photo to him: 7 minutes ago" in system_prompt(cfg, ctx)
    assert "words only this time" in director_note(cfg, ctx)
    ctx.photo_requested = True
    assert "He wants a photo" in director_note(cfg, ctx)
    ctx.photo_requested, ctx.last_photo_minutes = False, None
    assert "none yet today" in system_prompt(cfg, ctx)
    assert "only if one would really add something" in director_note(cfg, ctx)
    ctx.asked_question = True
    assert "answer him in words" in director_note(cfg, ctx)


def test_photos_disabled_removes_every_photo_instruction():
    from shiori.persona import director_note, system_prompt

    cfg = load_config()
    ctx = ChatContext(datetime.now(), photos_enabled=False, photo_requested=True)
    text = system_prompt(cfg, ctx) + director_note(cfg, ctx)
    assert "<pic" not in text and "photo to him" not in text


def test_feeling_reaches_the_note_and_no_spice_cap_is_mentioned():
    from shiori.persona import director_note

    cfg = load_config()
    ctx = ChatContext(datetime.now(), feeling="really hurt (he said he hates me)", photo_requested=True)
    note = director_note(cfg, ctx)
    assert "really hurt (he said he hates me)" in note
    assert "spice up to" not in note and "turned on" not in note


@pytest.mark.parametrize(
    "text,expected",
    [
        (
            'Oh, okay." *you lean back in your chair, arms crossed* "So wait, is that it?',
            ["Oh, okay. So wait, is that it?"],
        ),
        ("but like... *shrug* whats new", ["but like... whats new"]),
        ("just *tell you* what I want *you* to do", ["just *tell you* what I want *you* to do"]),
        ("[Your reply appears in the terminal window:]\nUgh, fine.", ["Ugh, fine."]),
        ("`God this is annoying.`\nYou are still here.", ["You are still here."]),
        ("Anon. *A beat.* Stop.", ["Anon. Stop."]),
        ("# Shiori\nUgh, whatever.", ["Ugh, whatever."]),
        (">shiori: Oh please.", ["Oh please."]),
    ],
)
def test_roleplay_narration_is_stripped(text, expected):
    assert parse_reply(text).bubbles == expected


def test_ellipsis_only_lines_are_not_bubbles():
    from shiori import persona

    reply = persona.parse_reply("…\n...\n… …\n♥\nhey you", "Shiori")
    assert reply.bubbles == ["♥", "hey you"]
    assert persona.parse_reply("…", "Shiori").bubbles == []


def test_angle_bracket_stage_directions_are_dropped():
    from shiori import persona

    reply = persona.parse_reply("here you go <3\n<i bite my lower lip, eyes half-lidded>\nlove you", "Shiori")
    assert reply.bubbles == ["here you go <3", "love you"]


def test_helpline_bubble_uses_the_configured_emergency_number(tmp_path):
    from shiori import safety
    from shiori.db import DB

    db = DB(tmp_path / "db")
    try:
        db.kv_set(safety.CRISIS_KEY, 1)
        bubbles = safety.ensure_helpline(db, ["i'm here"], "Samaritans 116 123", 2, "999")
        assert len(bubbles) == 2 and "call 999" in bubbles[1] and "116 123" in bubbles[1]
        # Naming the emergency number counts as already giving the helpline.
        db.kv_set(safety.CRISIS_KEY, 2)
        assert safety.ensure_helpline(db, ["please call 999 now"], "Samaritans 116 123", 2, "999") == [
            "please call 999 now"
        ]
    finally:
        db.close()
