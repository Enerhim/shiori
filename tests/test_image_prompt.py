import asyncio
import random

import pytest

from shiori.config import DEFAULTS, Config
from shiori.image_prompt import ImageSpec, compose_prompt, plan_image, split_tags


class Writer:
    """Fake chat model that returns fixed tag text."""

    def __init__(self, text="", fail=False):
        self.gpu_lock = asyncio.Lock()
        self.text, self.fail, self.calls = text, fail, []

    async def chat(self, messages, **kw):
        assert self.gpu_lock.locked()
        self.calls.append(messages)
        if self.fail:
            raise RuntimeError("ollama down")
        return self.text


def cfg(trigger=""):
    c = Config({k: dict(v) if isinstance(v, dict) else v for k, v in DEFAULTS.items()})
    c.data["image"]["lora_trigger"] = trigger
    return c


def test_split_tags_cleans_prose_and_junk():
    text = (
        '1. Full_Body, from behind, "looking back",\nnude, she is lying on the bed with her legs up in the air, '
        "<pic>, ass, ass"
    )
    assert split_tags(text) == ["full body", "from behind", "looking back", "nude", "ass"]


@pytest.mark.asyncio
async def test_plan_uses_writer_tags_freely_with_context():
    llm = Writer("full body, from behind, looking back, nude, ass, bedroom, wide image")
    spec = await plan_image(
        llm,
        "showing off my butt",
        3,
        mood_label="flirty",
        context="him: show me your butt",
        rng=random.Random(1),
    )
    assert spec.tags == ["full body", "from behind", "looking back", "nude", "ass", "bedroom"]
    assert spec.orientation == "landscape"
    prompt = llm.calls[0][1]["content"]
    assert "showing off my butt" in prompt and "show me your butt" in prompt and "spice 3" in prompt


@pytest.mark.asyncio
async def test_plan_falls_back_to_description_when_writer_fails():
    spec = await plan_image(Writer(fail=True), "selfie, hoodie, smile", 0, rng=random.Random(1))
    assert spec.tags == ["selfie", "hoodie", "smile"] and spec.orientation == "portrait"


def test_compose_keeps_identity_rating_quality_and_guards():
    spec = ImageSpec(
        spice=3, tags=["full body", "nude", "spread legs", "pussy", "blonde hair", "blue eyes", "2girls"]
    )
    pos, neg = compose_prompt(spec, cfg("shiolora"))
    tags = pos.split(", ")
    assert tags[0] == "shiolora" and "twintails" in tags and "red eyes" in tags
    assert "explicit" in tags and "nsfw" in tags and "masterpiece" in tags and "adult" in tags
    assert {"full body", "nude", "spread legs", "pussy"} <= set(tags)
    assert not {"blonde hair", "blue eyes", "2girls"} & set(tags)
    assert "bad hands" in neg and "loli" in neg


@pytest.mark.parametrize(
    "spice, kept, dropped",
    [
        (0, {"hoodie"}, {"nude", "nipples", "pussy"}),
        (1, {"hoodie"}, {"nude", "pussy"}),
        (2, {"hoodie", "nude", "nipples"}, {"pussy"}),
        (3, {"hoodie", "nude", "nipples", "pussy"}, set()),
    ],
)
def test_compose_enforces_spice_cap(spice, kept, dropped):
    pos, _ = compose_prompt(ImageSpec(spice=spice, tags=["hoodie", "nude", "nipples", "pussy"]), cfg())
    tags = set(pos.split(", "))
    assert kept <= tags and not dropped & tags


def test_compose_strips_blocked_age_tags():
    pos, _ = compose_prompt(ImageSpec(spice=3, tags=["loli", "teenage", "school uniform", "nude"]), cfg())
    assert "loli" not in pos and "teen" not in pos and "nude" in pos


def test_compose_drops_identity_and_meta_junk():
    pos, _ = compose_prompt(
        ImageSpec(spice=0, tags=["hair down", "spice3", "mood", "young adult", "hoodie"]), cfg()
    )
    tags = set(pos.split(", "))
    assert "hoodie" in tags and not {"hair down", "spice3", "mood", "young adult"} & tags


@pytest.mark.asyncio
async def test_plan_keeps_the_spice_she_chose():
    import asyncio

    from shiori.image_prompt import plan_image

    class LLM:
        gpu_lock = asyncio.Lock()

        async def chat(self, messages, **kw):
            return "completely nude, lying on bed, pussy"

    assert (await plan_image(LLM(), "photo", 2)).spice == 2


async def test_writer_retries_without_thinking_when_thinking_ate_the_tags():
    import asyncio
    from types import SimpleNamespace
    from unittest.mock import AsyncMock

    from shiori.image_prompt import plan_image

    chat = AsyncMock(
        side_effect=[
            "<thinking>She is on the couch, reading, so maybe a cozy shot of",
            "portrait, couch, reading, holding book, indoors, warm lighting, smile",
        ]
    )
    llm = SimpleNamespace(gpu_lock=asyncio.Lock(), chat=chat)
    spec = await plan_image(llm, "curled up on the couch with a book", 0, think=True)
    assert "holding book" in spec.tags and chat.await_count == 2
    assert chat.await_args_list[1].kwargs == {"temperature": 0.4, "max_tokens": 220}


async def test_writer_stops_at_once_when_its_model_is_not_downloaded(caplog):
    import asyncio
    import logging
    from types import SimpleNamespace
    from unittest.mock import AsyncMock

    from shiori.image_prompt import plan_image

    chat = AsyncMock(side_effect=ValueError('ollama /api/chat 404: {"error":"model \'w:1b\' not found"}'))
    llm = SimpleNamespace(gpu_lock=asyncio.Lock(), chat=chat)
    with caplog.at_level(logging.ERROR):
        spec = await plan_image(llm, "on the couch", 0, think=True)
    assert chat.await_count == 1  # no retry without thinking: it cannot help
    assert spec is not None
    record = next(r for r in caplog.records if "tag writing failed" in r.getMessage())
    assert "w:1b" in record.getMessage() and record.exc_info is None
