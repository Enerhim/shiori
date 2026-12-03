"""`shiori setup` and `shiori models` without a daemon, Ollama or network."""

from __future__ import annotations

import argparse

import pytest

from shiori import cli, config, models, wizard


class FakeOllama:
    def __init__(self, url, installed=None):
        self.url = url
        self.pulled: list[str] = []
        self._installed = installed if installed is not None else {"nomic-embed-text:latest": 0.3}
        FakeOllama.last = self

    async def installed(self):
        return dict(self._installed)

    async def pull(self, name, progress=None):
        self.pulled.append(name)
        if progress:
            await progress(1.0, "success")

    async def close(self):
        pass


@pytest.fixture
def offline(monkeypatch, tmp_path):
    monkeypatch.setattr(models, "Ollama", FakeOllama)
    monkeypatch.setattr(models, "detect_hardware", lambda path=None: models.Hardware("GPU", 8.0, 16.0, 100.0))
    downloads = []

    async def fake_download(url, target, progress=None, **kwargs):
        downloads.append(target)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(b"")
        return target

    monkeypatch.setattr(models, "download_file", fake_download)
    return downloads


def answers(*values):
    queue = list(values)
    asked = []

    def ask(question):
        asked.append(question)
        return queue.pop(0)

    ask.asked = asked  # type: ignore[attr-defined]
    return ask


async def test_setup_uses_the_recommendation_and_pulls_only_missing_models(offline, capsys):
    ask = answers("", "n")  # accept the recommended preset, skip photos
    await wizard.setup(ask=ask)
    saved = config._load_user_file()
    low = models.PRESETS["low"]
    assert saved["models"]["chat"] == low.models["chat"] and saved["image"]["enabled"] is False
    assert FakeOllama.last.pulled == [low.models["chat"], "qwen3.5:2b"]  # embed was installed as :latest
    assert offline == []
    out = capsys.readouterr().out
    assert "recommended" in out and "Done." in out


async def test_setup_repeats_invalid_answers(offline):
    ask = answers("ultra", "high", "y", "maybe", "uncensored")
    await wizard.setup(ask=ask)
    assert len(ask.asked) == 5
    assert config._load_user_file()["image"]["checkpoint"] == "waiNSFWIllustrious_v140.safetensors"


async def test_setup_downloads_image_models_into_comfyui(offline, tmp_path, monkeypatch):
    comfy = tmp_path / "ComfyUI"
    (comfy / "custom_nodes").mkdir(parents=True)
    (comfy / "main.py").write_text("")
    monkeypatch.setitem(config.DEFAULTS["image"], "comfy_dir", str(comfy))
    await wizard.setup(preset_key="high", content="censored", images=True)
    names = {p.name for p in offline}
    assert {"animagine-xl-4.0-opt.safetensors", "noob_openpose.safetensors", "4x-AnimeSharp.pth"} <= names
    assert (comfy / "models/checkpoints/animagine-xl-4.0-opt.safetensors").is_file()
    assert (comfy / "custom_nodes/shiori_detailer").is_symlink()


async def test_setup_without_comfyui_explains_what_to_do(offline, tmp_path, monkeypatch, capsys):
    monkeypatch.setitem(config.DEFAULTS["image"], "comfy_dir", str(tmp_path / "nowhere"))
    await wizard.setup(assume_yes=True)
    assert "ComfyUI was not found" in capsys.readouterr().out
    assert offline == []


async def test_setup_reports_ollama_down(offline, monkeypatch):
    class Down(FakeOllama):
        async def installed(self):
            raise ConnectionError("refused")

    monkeypatch.setattr(models, "Ollama", Down)
    with pytest.raises(RuntimeError, match="ollama serve"):
        await wizard.setup(preset_key="low", images=False)


async def test_setup_rejects_unknown_presets(offline):
    with pytest.raises(ValueError, match="unknown preset"):
        await wizard.setup(preset_key="ultra", images=False)


async def test_models_command_offline_set_and_list(offline, monkeypatch, capsys):
    async def closed():
        return False

    monkeypatch.setattr(cli, "_connectable", closed)
    await cli._models_command(argparse.Namespace(action="set", role="chat", name="gemma3:4b"))
    assert config._load_user_file()["models"]["chat"] == "gemma3:4b"
    out = capsys.readouterr().out
    assert "chat    gemma3:4b   [not downloaded]" in out
    await cli._models_command(argparse.Namespace(action="set", role="lora", name="style.safetensors"))
    assert config._load_user_file()["image"]["lora"] == "style.safetensors"
    with pytest.raises(ValueError):
        await cli._models_command(argparse.Namespace(action="set", role="captain", name="x"))


async def test_models_command_pull_and_catalog(offline, capsys):
    await cli._models_command(argparse.Namespace(action="pull", names=["gemma3:4b", "qwen3.5:0.8b"]))
    assert FakeOllama.last.pulled == ["gemma3:4b", "qwen3.5:0.8b"]
    await cli._models_command(argparse.Namespace(action="catalog"))
    out = capsys.readouterr().out
    assert "Rocinante-X 12B" in out and "animagine-xl-4.0-opt.safetensors" in out


def test_progress_bar_is_clamped():
    assert wizard._bar(0) == "[" + "-" * 28 + "]"
    assert wizard._bar(2) == "[" + "#" * 28 + "]"
    assert wizard._bar(0.5, 4) == "[##--]"


async def test_setup_warns_before_downloads_that_cannot_fit(offline, monkeypatch, capsys):
    monkeypatch.setattr(models, "detect_hardware", lambda path=None: models.Hardware("GPU", 8.0, 16.0, 5.0))
    with pytest.raises(RuntimeError, match="not enough free disk"):
        await wizard.setup(preset_key="low", images=False, ask=answers("n"))
    assert FakeOllama.last.pulled == []
    assert "only 5 GB is free" in capsys.readouterr().out
    await wizard.setup(preset_key="low", images=False, ask=answers("y"))  # he can insist
    assert FakeOllama.last.pulled


async def test_setup_skips_the_disk_question_when_there_is_room(offline):
    ask = answers()
    await wizard.setup(preset_key="low", images=False, ask=ask)
    assert ask.asked == []


async def test_pull_progress_uses_the_short_catalog_name(offline, monkeypatch):
    labels = []
    monkeypatch.setattr(wizard, "_printer", lambda label: labels.append(label))
    await wizard.setup(preset_key="high", images=False)
    assert "Rocinante-X 12B" in labels
    assert all(not label.startswith("hf.co/") for label in labels)


def test_models_output_says_when_ollama_is_down(capsys):
    state = {
        "installed": {},
        "ollama_error": "Ollama is not reachable: refused",
        "roles": dict.fromkeys(models.ROLES, ""),
        "image": {},
        "installed_files": [],
    }
    state["roles"]["chat"] = "tiny:1b"
    wizard.print_models(state)
    out = capsys.readouterr().out
    assert "Ollama is not reachable" in out
    assert "not downloaded" not in out  # unknown, not missing


@pytest.mark.parametrize("error", [KeyboardInterrupt, EOFError])
def test_stopping_setup_explains_how_to_resume(monkeypatch, capsys, error):
    async def stopped(**kwargs):
        raise error

    monkeypatch.setattr(wizard, "setup", stopped)
    monkeypatch.setattr(cli.sys, "argv", ["shiori", "setup"])
    with pytest.raises(SystemExit) as exit_info:
        cli.main()
    assert exit_info.value.code == 130
    assert "Run the same command again" in capsys.readouterr().err
