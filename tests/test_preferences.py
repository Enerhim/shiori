import copy
import os
from datetime import datetime

import pytest

from shiori import config, persona, preferences, safety
from shiori.config import DEFAULTS, Config
from shiori.image_prompt import ImageSpec, compose_prompt


@pytest.fixture
def prefs(tmp_path, monkeypatch):
    defaults = tmp_path / "persona"
    defaults.mkdir()
    monkeypatch.setattr(config, "PERSONA_DIR", defaults)
    monkeypatch.setattr(config, "CONFIG_DIR", tmp_path / "config")
    (defaults / "preferences.toml").write_text(
        '[likes]\nitems=["coffee"]\n[limits]\nitems=["gore"]\n[image]\nblocked_tags=["blood"]\n'
    )
    return defaults


def test_merge_save_clear_reset_and_live_reload(prefs):
    assert preferences.load()["likes"] == ["coffee"]
    preferences.save(preferences.load() | {"likes": [], "romance": ["teasing"]})
    assert preferences.load()["likes"] == []
    assert preferences.load()["romance"] == ["teasing"]
    override = config.CONFIG_DIR / "preferences.toml"
    override.write_text('[dislikes]\nitems=["noise"]\n')
    assert preferences.load()["likes"] == ["coffee"]
    assert preferences.load()["dislikes"] == ["noise"]
    assert preferences.reset()["dislikes"] == []
    assert not override.exists()
    path = prefs / "preferences.toml"
    path.write_text('[likes]\nitems=["tea"]\n')
    assert preferences.load()["likes"] == ["tea"]


@pytest.mark.parametrize("value", [None, "bad", [""], ["x"] * 61, [5], ["x" * 201], ["   "]])
def test_validate_rejects_bad_lists(prefs, value):
    data = preferences.load()
    data["likes"] = value
    with pytest.raises(ValueError):
        preferences.save(data)
    assert not (config.CONFIG_DIR / "preferences.toml").exists()


def test_system_prompt_order_substitution_and_fixed_floor(prefs):
    for name, content in [
        ("character.md", "CHAR {name}"),
        ("situation.md", "SIT {user} {home}"),
        ("user_profile.md", "PROFILE {user}"),
    ]:
        (prefs / name).write_text(content)
    cfg = Config(copy.deepcopy(DEFAULTS))
    data = preferences.load()
    data.update(dislikes=["noise"], romance=["teasing"], limits=[])
    preferences.save(data)
    ctx = persona.ChatContext(datetime.now(), memories=["MEMORY"], summary="SUMMARY", promises=["PROMISE"])
    text = persona.system_prompt(cfg, ctx)
    pieces = [
        "CHAR Shiori",
        "SIT Anon",
        "# What you know about Anon",
        "# Things you like",
        "# Things you dislike",
        "# How you like to flirt",
        "MEMORY",
        "SUMMARY",
        "PROMISE",
        "# Right now",
        persona.ADULT_ONLY,
    ]
    assert [text.index(p) for p in pieces] == sorted(text.index(p) for p in pieces)
    assert "{name}" not in text and "{home}" not in text
    assert persona.ADULT_ONLY in text
    assert "real people he knows" not in text


def test_custom_image_tags_are_additional_to_fixed_floor(prefs):
    data = preferences.load()
    data["image"] = {
        "extra_tags": ["watercolor", "blue hair", "blood", "child"],
        "blocked_tags": ["blood", "red dress"],
    }
    preferences.save(data)
    pos, neg = compose_prompt(ImageSpec(3, ["red dress", "smile", "blood"]), Config(copy.deepcopy(DEFAULTS)))
    assert "watercolor" in pos and "blue hair" in pos and "smile" in pos
    assert not {"red dress", "blood", "child"} & set(pos.split(", "))
    assert {"blood", "red dress", "loli", "underage"} <= set(neg.split(", "))
    data["image"]["blocked_tags"] = []
    preferences.save(data)
    assert safety.filter_tags(["loli", "smile"]) == ["smile"]
