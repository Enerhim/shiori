import pytest

from shiori.persona import PicRequest, parse_reply


@pytest.mark.parametrize(
    "text",
    [
        "`loss.backward()` is calling the gradient represented by `loss`.",
        "Compare x[0] and x[1].",
        "Use [a, b] and [0] as examples.",
        "I am *proud of your work* today.",
        "This is *very important to me*.",
        "*proud of your work*",
        "I *love you so much* today.",
        "Try `items[0]` then `items[1]`.",
        "[I love you]",
        "`x[0]`",
    ],
)
def test_reply_preserves_code_brackets_and_emphasis(text):
    assert parse_reply(text).bubbles == [text]


@pytest.mark.parametrize(
    "stage",
    [
        "[I pause, then add softer]",
        "[sends a selfie]",
        "[sending a pic]",
        "[pauses]",
        "[smiles warmly]",
        "[laughs]",
        "[blushes]",
        "[sighs]",
        "[whispers softly]",
        "[thinks about it]",
        "[inner monologue: oh dear]",
        "[OOC: a note]",
        "[note: softer]",
        "*blushes and tucks hair behind ear*",
        "*bites lip*",
        "*she leans back*",
    ],
)
def test_reply_removes_stage_directions(stage):
    assert parse_reply(stage).bubbles == []
    assert parse_reply(stage + " hey").bubbles == ["hey"]
    assert parse_reply("hey " + stage).bubbles == ["hey"]


@pytest.mark.parametrize(
    "tag",
    [
        "<pic spice=2>blue bow</pic>",
        "[photo: blue bow]",
        "[picture attached: blue bow]",
        "[pic: blue bow]",
    ],
)
def test_reply_cleanup_preserves_photo_attachments(tag):
    reply = parse_reply("x[0] and `loss` " + tag, default_spice=2)
    assert reply.bubbles == ["x[0] and `loss`"]
    assert reply.pic == PicRequest(2, "blue bow")


def test_past_photo_note_is_not_a_new_attachment():
    reply = parse_reply("still here [photo you sent him: blue bow]")
    assert reply.bubbles == ["still here"]
    assert reply.pic is None


def test_parse_reply_keeps_code_quotes_and_mid_sentence_emphasis():
    assert parse_reply('Use `print("hi")` and *smiles* ok').bubbles == ['Use `print("hi")` and *smiles* ok']
    assert parse_reply("I *look* great today.").bubbles == ["I *look* great today."]
    assert parse_reply("I will *take* it slow.").bubbles == ["I will *take* it slow."]


def test_parse_reply_strips_stray_pic_tags_and_roleplay_quotes():
    assert parse_reply("hi </pic>").bubbles == ["hi"]
    assert parse_reply('Oh." *you lean back* "So wait').bubbles == ["Oh. So wait"]


def test_bracket_photo_regex_is_fast_on_long_whitespace():
    import time

    t0 = time.time()
    parse_reply("[pic" + " " * 5000 + "x")
    assert time.time() - t0 < 0.5


def test_third_person_narration_keeps_only_the_quote():
    assert parse_reply('She pulls back, looking at his code. "What are you building?"').bubbles == [
        "What are you building?"
    ]
    assert parse_reply('She told me: "no"').bubbles == ['She told me: "no"']


def test_serious_messages_are_detected():
    from shiori.persona import sounds_serious

    assert sounds_serious(
        "I have been feeling kind of empty lately. Like nothing I build actually means anything."
    )
    assert not sounds_serious("i feel so empty lol")
    assert not sounds_serious("Send me a pic")


def test_speech_in_asterisks_is_unwrapped():
    assert parse_reply("*fine. you want me to be meaner to you?*").bubbles == [
        "fine. you want me to be meaner to you?"
    ]


def test_bracketed_aside_lines_are_dropped():
    assert parse_reply("hm?\n[i'm typing this from a hotel room lol]").bubbles == ["hm?"]
    assert parse_reply("x[0] is fine").bubbles == ["x[0] is fine"]


def test_markdown_links_keep_only_their_words():
    assert parse_reply("[I see your neovim open](https://imgur.com/7bHnZQn) lol").bubbles == [
        "I see your neovim open lol"
    ]


def test_unasked_photo_soon_after_the_last_is_dropped():
    from datetime import datetime

    from shiori.persona import ChatContext, apply_pic_policy

    ctx = ChatContext(now=datetime.now(), last_photo_minutes=5)
    assert apply_pic_policy(parse_reply("hi\n<pic spice=1>me in a hoodie</pic>"), ctx).pic is None
    ctx.photo_requested = True
    assert apply_pic_policy(parse_reply("hi\n<pic spice=1>me in a hoodie</pic>"), ctx).pic is not None


def test_open_bracket_pic_tag_and_angle_echo_are_parsed():
    r = parse_reply("ok fine [pic spice=1]a selfie: hair up, oversized shirt")
    assert r.bubbles == ["ok fine"] and r.pic.spice == 1 and r.pic.description.startswith("a selfie: hair up")
    assert parse_reply("hi\n<photo you sent him: A selfie: twintails loose").bubbles == ["hi"]
    assert parse_reply("> it IS kinda an insult").bubbles == ["it IS kinda an insult"]


def test_no_unasked_photo_while_he_is_serious():
    from datetime import datetime

    from shiori.persona import ChatContext, apply_pic_policy

    ctx = ChatContext(now=datetime.now(), serious=True)
    assert apply_pic_policy(parse_reply("here\n<pic spice=0>me</pic>"), ctx).pic is None


def test_first_chat_time_is_in_the_prompt():
    import copy
    from datetime import datetime

    from shiori.config import DEFAULTS, Config
    from shiori.persona import ChatContext, system_prompt

    ctx = ChatContext(now=datetime.now(), first_chat="today at 22:40")
    assert "You two first talked today at 22:40" in system_prompt(Config(copy.deepcopy(DEFAULTS)), ctx)
