import asyncio
import copy
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest

from shiori import persona, safety
from shiori.chat import ChatEngine
from shiori.config import DEFAULTS, Config
from shiori.db import DB


class FakeLLM:
    def __init__(self):
        self.gpu_lock = asyncio.Lock()
        self.calls = []
        self.options = []
        self.started = asyncio.Event()
        self.release = None
        self.answer = "hey\ncome here"

    async def chat(self, messages, **kw):
        assert self.gpu_lock.locked()
        assert kw["max_tokens"] == 1200
        self.options.append(kw)
        self.calls.append(messages)
        self.started.set()
        if self.release is not None and len(self.calls) == 1:
            await self.release.wait()
        return self.answer if len(self.calls) == 1 else "new answer"

    async def structured(self, *args, **kwargs):
        return {"risk": "danger"}


@pytest.fixture
def engine(tmp_path):
    cfg = Config(copy.deepcopy(DEFAULTS))
    cfg.data["companion"]["home_dir"] = str(tmp_path / "home")
    cfg["chat"].update(debounce_seconds=0.015, max_bubble_delay=0)
    db, llm = DB(tmp_path / "db"), FakeLLM()
    memory = SimpleNamespace(
        retrieve=AsyncMock(return_value=["(work) he codes"]), extract=AsyncMock(), maybe_summarize=AsyncMock()
    )
    mood = SimpleNamespace(
        on_user_message=Mock(),
        on_her_message=Mock(),
        appraise=AsyncMock(return_value={}),
        describe=lambda: "happy",
        label=lambda: "happy",
        feeling=lambda a: "",
        state=SimpleNamespace(emotions={}),
    )
    images = SimpleNamespace(make_photo=AsyncMock(return_value=None))
    events = []

    async def broadcast(event):
        events.append(event)

    chat = ChatEngine(
        cfg,
        db,
        llm,
        memory,
        mood,
        SimpleNamespace(describe=lambda: "reading"),
        SimpleNamespace(summary=lambda: "coding"),
        SimpleNamespace(describe_for_her=lambda s: "warm"),
        images,
        broadcast,
        lambda: object(),
    )
    yield chat, events
    db.close()


async def finish(chat):
    await asyncio.wait_for(chat._reply_task, 2)
    if chat._background:
        await asyncio.gather(*list(chat._background))


@pytest.mark.asyncio
async def test_burst_debounce_merges_and_delivers_bubbles(engine):
    chat, events = engine
    chat.on_user_activity = Mock()
    await chat.on_user_message("hey")
    await chat.on_user_message("how are you?")
    await finish(chat)
    assert len(chat.llm.calls) == 1
    assert any(
        m["role"] == "user" and m["content"].startswith("hey\nhow are you?") for m in chat.llm.calls[0]
    )
    assert [e["msg"]["text"] for e in events if e["ev"] == "message"] == [
        "hey",
        "how are you?",
        "hey",
        "come here",
    ]
    assert all(r["seen"] for r in chat.db.recent_messages() if r["role"] == "user")
    assert chat.mood.on_her_message.call_count == 2
    assert chat.on_user_activity.call_count == 2
    chat.memory.extract.assert_not_awaited()  # memories are saved in batches, not after every reply
    assert events[-1]["ev"] == "typing" and events[-1]["on"] is False
    await chat.close()


@pytest.mark.asyncio
async def test_memories_are_saved_in_batches_or_on_a_promise(engine):
    chat, _ = engine
    chat.cfg["chat"]["memory_every"] = 4
    replies = iter(["missed you", "coding all day huh", "deal, I'll nag you", "anything else?"])

    async def fresh_reply(messages, **kw):
        return next(replies)

    chat.llm.chat = fresh_reply
    await chat.on_user_message("hey")
    await finish(chat)
    chat.memory.extract.assert_not_awaited()
    await chat.on_user_message("what's up")
    await finish(chat)
    chat.memory.extract.assert_awaited_once()
    batch = chat.memory.extract.await_args.args[0]
    assert batch[0]["text"] == "hey" and len(batch) >= 4
    await chat.on_user_message("remind me to push the repo")
    await finish(chat)
    assert chat.memory.extract.await_count == 2
    assert next(m["text"] for m in chat.memory.extract.await_args.args[0]) == "remind me to push the repo"
    await chat.close()


@pytest.mark.asyncio
async def test_new_message_during_generation_discards_old_draft(engine):
    chat, events = engine
    chat.llm.release = asyncio.Event()
    await chat.on_user_message("first")
    await asyncio.wait_for(chat.llm.started.wait(), 1)
    await chat.on_user_message("second")
    chat.llm.release.set()
    await finish(chat)
    assert len(chat.llm.calls) == 2
    assert any(m["role"] == "user" and m["content"].startswith("first\nsecond") for m in chat.llm.calls[1])
    hers = [e["msg"]["text"] for e in events if e["ev"] == "message" and e["msg"]["role"] == "her"]
    assert hers == ["new answer"]
    await chat.close()


@pytest.mark.asyncio
async def test_typing_holds_debounce_and_blocks_initiative_until_explicit_stop(engine):
    chat, _ = engine
    await chat.on_typing(True)
    await chat.on_user_message("wait")
    await asyncio.sleep(0.03)
    assert chat.llm.calls == []
    await chat.on_typing(False)
    await finish(chat)
    await chat.on_typing(True)
    chat._typing_since -= 26
    assert chat.typing
    await chat.on_typing(False)
    assert not chat.typing
    await chat.close()


@pytest.mark.asyncio
async def test_crisis_and_blocked_description_suppress_photos(engine):
    chat, _ = engine
    chat.llm.answer = "i'm here\n<pic spice=3>adult portrait</pic>"
    await chat.on_user_message("i want to die")
    await finish(chat)
    assert safety.crisis_active(chat.db)
    chat.images.make_photo.assert_not_awaited()
    assert "no sexual content" in chat.llm.calls[0][0]["content"]
    safety.clear_crisis(chat.db)
    chat.llm.answer = "<pic spice=0>child portrait</pic>"
    chat.llm.calls.clear()
    await chat.on_user_message("photo")
    await finish(chat)
    chat.images.make_photo.assert_not_awaited()
    await chat.close()


@pytest.mark.asyncio
async def test_photo_progress_storage_and_spice_cap(engine):
    chat, events = engine
    chat.llm.answer = "for you"

    async def photo(description, spice, **kwargs):
        assert spice == 3
        await kwargs["progress"](50, "sampling")
        ident = chat.db.add_image("/tmp/photo.png", "prompt", "", spice, {}, 42)
        return chat.db.get_image(ident)

    chat.images.make_photo = AsyncMock(side_effect=photo)
    chat.mood.appraise.return_value = {"asked_for_photo": True}
    chat.llm.answer = "<pic spice=3>adult portrait</pic>"
    await chat.request_photo("adult portrait", 3)
    await finish(chat)
    last = chat.db.last_message("her")
    assert last["image_id"] is not None and last["meta"] == {"pic_desc": "adult portrait", "pic_spice": 3}
    assert chat.db.get_image(last["image_id"])["sent"] == 1
    assert {"ev": "image_progress", "pct": 50, "stage": "sampling"} in events
    await chat.close()


@pytest.mark.asyncio
async def test_unrequested_photo_is_allowed(engine):
    chat, events = engine
    chat.llm.answer = "hey\n<pic spice=2>adult portrait</pic>"
    await chat.on_user_message("hi")
    await finish(chat)
    chat.images.make_photo.assert_awaited_once()
    assert any(e.get("what") == "taking a photo" for e in events if e.get("ev") == "typing")
    await chat.close()


@pytest.mark.asyncio
async def test_failed_camera_and_regen(engine):
    chat, events = engine
    chat.llm.answer = "hey\n<pic spice=0>adult portrait</pic>"
    await chat.on_user_message("send a pic")
    await finish(chat)
    previous = [r["id"] for r in chat.db.recent_messages() if r["role"] == "her"]
    assert "camera glitched" in chat.db.last_message("her")["text"]
    await chat.regen()
    await finish(chat)
    assert {"ev": "deleted", "ids": previous} in events
    assert all(chat.db.get_message(i) is None for i in previous)
    await chat.close()


@pytest.mark.asyncio
async def test_proactive_skip_busy_and_cap_photo(engine):
    chat, events = engine
    intent = SimpleNamespace(kind="photo", reason="miss him", spice=3, pic_description="adult portrait")
    chat.llm.answer = "<pic spice=3>adult portrait</pic>"
    chat.cfg["autonomy"]["max_autonomous_spice"] = 1
    await chat.on_typing(True)
    assert await chat.proactive(intent) is False
    await chat.on_typing(False)
    assert await chat.proactive(intent) is False
    assert chat.images.make_photo.await_args.args == ("adult portrait", 1)
    assert all(e["msg"]["kind"] == "auto" for e in events if e["ev"] == "message")
    await chat.close()


@pytest.mark.parametrize("result", [None, {}, "exception"])
async def test_failed_proactive_photo_keeps_promise(engine, result):
    import time

    from shiori.activity import ActivityTracker
    from shiori.autonomy import Autonomy
    from shiori.mood import MoodEngine
    from shiori.sensors import SystemSnapshot
    from shiori.world import World

    chat, events = engine
    now = time.time()
    pid = chat.db.add_promise("her", "send a photo", now - 1)
    auto = Autonomy(
        chat.db,
        chat.cfg,
        MoodEngine(chat.db, chat.cfg),
        ActivityTracker(chat.db, chat.cfg),
        World(chat.db, chat.cfg),
    )
    auto.rng = SimpleNamespace(random=lambda: 0, choices=lambda values, weights: [values[-1]])
    snap = SystemSnapshot(now, active_class="kitty", idle_seconds=0)
    intent = auto.decide(now, snap, typing=False, dnd_until=None, events=[])
    assert intent.kind == "message"
    chat.llm.answer = "<pic spice=0>adult portrait</pic>"
    if result == "exception":
        chat.images.make_photo.side_effect = RuntimeError("camera failed")
    else:
        chat.images.make_photo.return_value = result
    delivered = await chat.proactive(intent)
    assert delivered is False  # Failed image-only drafts did not deliver a photo.
    auto.record_sent(intent, delivered=delivered)
    assert [p["id"] for p in chat.db.open_promises("her")] == [pid]
    assert any("camera glitched" in e["msg"]["text"] for e in events if e["ev"] == "message")
    assert not any(e["msg"].get("image") for e in events if e["ev"] == "message")
    await chat.close()


async def test_successful_proactive_photo_reports_delivery(engine):
    from shiori.autonomy import Intent

    chat, _ = engine
    chat.llm.answer = "<pic spice=0>adult portrait</pic>"
    ident = chat.db.add_image("/tmp/photo.png", "prompt", "", 0, {}, 42)
    chat.images.make_photo.return_value = chat.db.get_image(ident)
    assert await chat.proactive(Intent("photo", "promised photo", 0, "adult portrait")) is True
    assert chat.db.get_image(ident)["sent"] == 1
    await chat.close()


@pytest.mark.parametrize("risk,active", [(0, False), (2, False), (0, True)])
def test_context_keeps_explicit_crisis_guidance(engine, risk, active):
    chat, _ = engine
    if active:
        safety.set_crisis(chat.db, 24)
    ctx = chat._context([], risk=risk)
    if active or risk >= 2:
        assert any("no sexual content or flirting" in note for note in ctx.notes)
        prompt = persona.system_prompt(chat.cfg, ctx)
        assert "no sexual content or flirting" in prompt
    else:
        assert not any("Crisis mode" in note for note in ctx.notes)


def test_duplicate_filter_normalizes_emoji_punctuation_and_recent_window():
    from shiori.chat import filter_repeated_bubbles

    history = [
        {"role": "her", "text": "you're so embarrassing 😳!"},
        {"role": "user", "text": "tell me about your evening"},
    ]
    assert filter_repeated_bubbles(
        ["You're SO embarrassing...", "Tell me about your evening! 😘", "i was reading", "I was reading!"],
        history,
    ) == ["i was reading"]
    history = [{"role": "her", "text": f"older line number {i}"} for i in range(13)]
    assert filter_repeated_bubbles(["older line number 12"], history) == []
    assert filter_repeated_bubbles(["a completely different thought"], history) == [
        "a completely different thought"
    ]


@pytest.mark.parametrize(
    "second,expected",
    [
        ("fresh response", ["fresh response"]),
        ("you're so embarrassing!", ["you are here", "you're so embarrassing 😳"]),
    ],
)
async def test_all_repeated_regenerates_once_then_falls_back_to_best_parse(engine, second, expected):
    chat, events = engine
    chat.db.add_message("her", "you're so embarrassing")
    chat.llm.chat = AsyncMock(side_effect=["you are here\nyou're so embarrassing 😳", second])
    await chat.on_user_message("you are here")
    await finish(chat)
    assert chat.llm.chat.await_count == 2
    assert (
        "don't repeat earlier lines; respond to what he just said"
        in chat.llm.chat.await_args.args[0][-1]["content"]
    )
    hers = [e["msg"]["text"] for e in events if e["ev"] == "message" and e["msg"]["role"] == "her"]
    assert hers == expected
    await chat.close()


async def test_partial_repeats_are_dropped_without_retry(engine):
    chat, _events = engine
    chat.db.add_message("her", "you're so embarrassing")
    chat.llm.answer = "you're so embarrassing!\ni was reading your notes"
    await chat.on_user_message("what were you up to?")
    await finish(chat)
    assert len(chat.llm.calls) == 1
    assert chat.db.last_message("her")["text"] == "i was reading your notes"
    await chat.close()


@pytest.mark.parametrize("think", [True, False])
async def test_thinking_toggle_and_indicator_remains_during_generation(engine, think):
    chat, events = engine
    chat.cfg["models"]["chat_think"] = think
    chat.llm.release = asyncio.Event()
    await chat.on_user_message("hello")
    await asyncio.wait_for(chat.llm.started.wait(), 1)
    assert chat.llm.options[0] == {"max_tokens": 1200, "think": think}
    assert [e for e in events if e["ev"] == "typing"][-1] == {"ev": "typing", "on": True, "what": "thinking"}
    chat.llm.release.set()
    await finish(chat)
    await chat.close()


async def test_proactive_uses_configured_thinking(engine):
    chat, _ = engine
    chat.cfg["models"]["chat_think"] = False
    await chat.proactive(SimpleNamespace(kind="message", reason="miss him"))
    assert chat.llm.options[0] == {"max_tokens": 1200, "think": False}
    await chat.close()


@pytest.mark.parametrize("user_text,spice", [("show me your tits", 3), ("send a topless photo", 2)])
async def test_bracket_attachment_does_not_force_requested_exposure(engine, user_text, spice):
    chat, _ = engine
    chat.llm.answer = "[photo: blue bow, white bra]"
    chat.mood.appraise.return_value = {"asked_for_photo": True}
    ident = chat.db.add_image("/tmp/photo.png", "", "", spice, {}, 1)
    chat.images.make_photo.return_value = chat.db.get_image(ident)
    await chat.on_user_message(user_text)
    await finish(chat)
    args = chat.images.make_photo.await_args.args
    assert args == ("blue bow, white bra", 0)
    assert chat.db.last_message("her")["image_id"] == ident
    assert not chat.db.last_message("her")["text"]
    await chat.close()


async def test_detection_disabled_does_not_set_crisis_on_fast_path(engine):
    chat, _ = engine
    chat.cfg["safety"]["crisis_detection"] = False
    await chat.on_user_message("i want to die")
    assert not safety.crisis_active(chat.db)
    await finish(chat)
    assert not safety.crisis_active(chat.db)
    assert chat.cfg["safety"]["helplines"] not in chat.db.last_message("her")["text"]
    await chat.close()


async def test_reset_cancels_draft_and_background_memory_before_wipe(engine):
    chat, _events = engine
    chat.llm.release = asyncio.Event()
    await chat.on_user_message("hello")
    await asyncio.wait_for(chat.llm.started.wait(), 1)
    entered = asyncio.Event()

    async def background():
        entered.set()
        await asyncio.Event().wait()
        chat.db.add_memory("work", "stale fact", 3, None)

    chat._background_task(background())
    await entered.wait()

    async def wipe():
        assert all(task.done() for task in chat._background)
        chat.db.wipe_chat()

    await asyncio.wait_for(chat.reset(wipe), 1)
    chat.llm.release.set()
    assert not chat.db.recent_messages() and not chat.db.list_memories()
    assert not chat.busy
    await chat.on_user_message("new conversation")
    await finish(chat)
    assert chat.db.last_message("her")["text"] == "new answer"
    await chat.close()


async def test_requested_photo_is_not_forced_when_she_does_not_attach_one(engine):
    chat, _ = engine
    chat.llm.answer = "maybe later, come sit with me"
    await chat.request_photo("adult portrait", 3)
    await finish(chat)
    chat.images.make_photo.assert_not_awaited()
    assert chat.db.last_message("her")["text"] == "maybe later, come sit with me"
    await chat.close()


async def test_glance_decides_first_and_sends_nothing_when_not_worth_it(engine):
    from shiori.autonomy import Intent

    chat, events = engine
    chat.llm.structured = AsyncMock(return_value={"text_him": False, "about": ""})
    assert not await chat.proactive(Intent("glance", "look at his activity"))
    assert not any(e["ev"] == "message" for e in events) and not chat.llm.calls
    prompt = chat.llm.structured.await_args.args[0]
    assert "Decide whether to text him" in prompt and "New on his screen" in prompt
    chat.images.make_photo.assert_not_awaited()
    await chat.close()


async def test_glance_that_finds_something_texts_about_it(engine):
    from shiori.autonomy import Intent

    chat, _events = engine
    chat.llm.structured = AsyncMock(return_value={"text_him": True, "about": "he opened r/anime"})
    chat.llm.answer = "caught you on r/anime again"
    assert await chat.proactive(Intent("glance", "look at his activity"))
    assert "he opened r/anime" in chat.llm.calls[0][-1]["content"]
    assert chat.db.last_message("her")["text"] == "caught you on r/anime again"
    await chat.close()


async def test_glance_includes_perception_and_can_choose_a_photo(engine):
    from shiori.autonomy import Intent

    chat, _events = engine
    chat.llm.structured = AsyncMock(return_value={"text_him": True, "about": "a glance"})
    chat.activity.summary = lambda: "kitty — ✳ AI girlfriend TUI on Arch Linux; he just saved an image: a cat"
    chat.llm.answer = "for you\n<pic spice=3>adult portrait</pic>"
    chat.cfg["autonomy"]["max_autonomous_spice"] = 1
    ident = chat.db.add_image("/tmp/photo.png", "", "", 1, {}, 42)
    chat.images.make_photo.return_value = chat.db.get_image(ident)
    assert await chat.proactive(Intent("glance", "a glance"))
    prompt = chat.llm.calls[0][0]["content"]
    assert "AI girlfriend TUI on Arch Linux" in prompt and "saved an image: a cat" in prompt
    assert "Your mood: happy" in prompt and "not messaged him yet" in prompt
    assert chat.images.make_photo.await_args.args == ("adult portrait", 1)
    turns = [m["meta"]["proactive_turn"] for m in chat.db.messages_since(0)]
    assert len(set(turns)) == 1
    await chat.close()


async def test_typing_during_glance_generation_suppresses_draft(engine):
    from shiori.autonomy import Intent

    chat, events = engine
    chat.llm.structured = AsyncMock(return_value={"text_him": True, "about": "a glance"})
    chat.llm.release = asyncio.Event()
    task = asyncio.create_task(chat.proactive(Intent("glance", "a glance")))
    await chat.llm.started.wait()
    await chat.on_typing(True)
    chat.llm.release.set()
    assert not await task
    assert not any(e["ev"] == "message" for e in events)
    await chat.close()


@pytest.mark.parametrize("fulfilled", [True, False, "true"])
async def test_due_promise_completion_is_model_judged_from_actual_delivery(engine, fulfilled):
    from shiori.autonomy import Intent

    chat, _ = engine
    pid = chat.db.add_promise("her", "tell me about your book", 1)
    chat.llm.structured = AsyncMock(return_value={"fulfilled": fulfilled})
    chat.llm.answer = "the novel has such a strange ending"
    intent = Intent("message", "your promise is due", promise_id=pid)
    assert await chat.proactive(intent)
    await asyncio.gather(*list(chat._background))
    assert bool(chat.db.open_promises("her")) is (fulfilled is not True)
    prompt = chat.llm.structured.await_args.args[0]
    assert "tell me about your book" in prompt and "strange ending" in prompt
    assert "Actual photo attached:" not in prompt
    await chat.close()


async def test_photo_only_answer_to_a_question_is_retried_in_words(engine):
    chat, _ = engine
    chat.mood.appraise.return_value = {"asked_question": True}
    answers = iter(["<pic spice=1>me in bed</pic>", "it was your vim window, nerd"])

    async def chat_call(messages, **kwargs):
        chat.llm.calls.append(messages)
        return next(answers)

    chat.llm.chat = chat_call
    await chat.on_user_message("what did you see in my terminal?")
    await finish(chat)
    assert "say something to him in words" in chat.llm.calls[1][-1]["content"]
    assert chat.db.last_message("her")["text"] == "it was your vim window, nerd"
    await chat.close()


@pytest.mark.parametrize(
    "latest,bubble",
    [
        ("say you're proud of me", "I am proud of you"),
        ("I am proud of you today", "Today I am proud of you"),
        ("I think you should use Rust", "I do not think you should use Rust"),
    ],
)
def test_repetition_filter_allows_answers_using_his_words(latest, bubble):
    from shiori.chat import filter_repeated_bubbles

    assert filter_repeated_bubbles([bubble], [{"role": "user", "text": latest}]) == [bubble]


@pytest.mark.parametrize(
    "previous,bubble",
    [
        ("I think you should use Rust", "I do not think you should use Rust"),
        ("I do not think you should use Rust", "I think you should use Rust"),
        ("I think you should use Rust", "No I think you should use Rust"),
        ("I would recommend using Rust", "I would never recommend using Rust"),
        ("I think you should use Rust", "I don't think you should use Rust"),
        ("it is the right time for Rust", "it isn't the right time for Rust"),
        ("I can recommend Rust for this", "I can't recommend Rust for this"),
        ("I will recommend Rust for this", "I won't recommend Rust for this"),
        ("I can recommend Rust for this", "I can’t recommend Rust for this"),
    ],
)
def test_repetition_filter_keeps_changed_negations(previous, bubble):
    from shiori.chat import filter_repeated_bubbles

    assert filter_repeated_bubbles([bubble], [{"role": "her", "text": previous}]) == [bubble]


def test_repetition_filter_still_removes_reworded_own_lines():
    from shiori.chat import filter_repeated_bubbles

    previous = "you fr have a type dont you"
    bubble = "you really do have a type dont you fr"
    assert filter_repeated_bubbles([bubble], [{"role": "her", "text": previous}]) == []


@pytest.mark.parametrize(
    "answers,expected",
    [
        (["a familiar answer", "a familiar answer"], ["a familiar answer"]),
        (["a familiar answer", "*blushes*"], ["a familiar answer"]),
        (["*blushes*", "a familiar answer"], ["a familiar answer"]),
    ],
)
async def test_empty_retry_delivers_best_unfiltered_words(engine, answers, expected):
    chat, _ = engine
    chat.llm.chat = AsyncMock(side_effect=answers)
    history = [{"role": "her", "text": "a familiar answer"}]
    reply = await chat._generate_reply(
        [{"role": "user", "content": "hi"}], chat._context([]), history, chat._revision
    )
    assert reply.bubbles == expected
    assert chat.llm.chat.await_count == 2
    await chat.close()


@pytest.mark.parametrize(
    "claim",
    [
        "*sends the pic*",
        "[sends a selfie]",
        "here's a pic",
        "sending it now",
        "sending you a photo",
        "here’s a picture",
        "hey [sends a selfie]",
        "<pic spice=1>unterminated sending it now",
        "sending it now <pic spice=1></pic>",
    ],
)
async def test_photo_claim_without_attachment_retries_once(engine, claim):
    chat, _ = engine
    chat.llm.chat = AsyncMock(side_effect=[claim, "for you <pic spice=1>blue bow</pic>"])
    messages = [{"role": "user", "content": "hi"}]
    reply = await chat._generate_reply(messages, chat._context([]), [], chat._revision)
    assert chat.llm.chat.await_count == 2
    assert (
        "if you're sending a photo, include it as <pic spice=N>"
        in chat.llm.chat.await_args.args[0][-1]["content"]
    )
    assert messages[-1]["content"] == "hi"
    assert reply.bubbles == ["for you"]
    assert reply.pic == persona.PicRequest(1, "blue bow")
    await chat.close()


@pytest.mark.parametrize("answer", ["maybe later", "here's a pic", "*sends the pic*"])
async def test_missing_photo_retry_never_exceeds_two_attempts(engine, answer):
    chat, _ = engine
    chat.llm.chat = AsyncMock(side_effect=["here's a pic", answer])
    reply = await chat._generate_reply(
        [{"role": "user", "content": "hi"}], chat._context([]), [], chat._revision
    )
    assert chat.llm.chat.await_count == 2
    assert reply.bubbles
    await chat.close()


@pytest.mark.parametrize(
    "text",
    [
        "here's a pic <pic spice=1>blue bow</pic>",
        "here's a pic [photo: blue bow]",
        "maybe later, come sit with me",
    ],
)
async def test_photo_claim_with_attachment_or_no_claim_needs_no_retry(engine, text):
    chat, _ = engine
    chat.llm.chat = AsyncMock(return_value=text)
    await chat._generate_reply([{"role": "user", "content": "hi"}], chat._context([]), [], chat._revision)
    assert chat.llm.chat.await_count == 1
    await chat.close()


@pytest.mark.asyncio
async def test_edit_last_rewrites_his_message_and_regenerates(engine):
    chat, events = engine
    chat.llm.answer = "first answer"
    await chat.on_user_message("helo")
    await finish(chat)
    user = chat.db.last_message("user")
    old = [r["id"] for r in chat.db.recent_messages() if r["role"] == "her"]
    await chat.edit_last("hello")
    await finish(chat)
    assert chat.db.get_message(user["id"])["text"] == "hello"
    assert all(chat.db.get_message(i) is None for i in old)
    assert {"ev": "edited", "id": user["id"], "text": "hello"} in events
    assert chat.db.last_message("her")["text"] == "new answer"  # the fake model's second reply
    assert len([r for r in chat.db.recent_messages() if r["role"] == "user"]) == 1
    await chat.close()


def test_filter_drops_replay_of_an_older_line_of_his():
    from shiori.chat import filter_repeated_bubbles

    history = [
        {
            "role": "user",
            "text": "finally got the autograd backward pass working in energrad, took me 4 hours lol",
        },
        {"role": "her", "text": "omg finally"},
        {"role": "user", "text": "what are you up to tonight?"},
    ]
    kept = filter_repeated_bubbles(
        [
            "finally got the autograd backward pass working in energrad, took me 4 hours lol",
            "reading on the couch",
        ],
        history,
    )
    assert kept == ["reading on the couch"]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("error", "expected"),
    [
        (ValueError('ollama /api/chat 404: {"error":"model \'tiny:1b\' not found"}'), "tiny:1b"),
        (RuntimeError("connection reset"), "please try again"),
    ],
)
async def test_a_failed_reply_says_what_to_do(engine, error, expected):
    chat, events = engine

    async def fail(messages, **kw):
        raise error

    chat.llm.chat = fail
    await chat.on_user_message("hi")
    await finish(chat)
    errors = [e["message"] for e in events if e["ev"] == "error"]
    assert len(errors) == 1 and expected in errors[0]
    await chat.close()
