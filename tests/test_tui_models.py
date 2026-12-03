"""The model picker screen, driven against a fake daemon."""

from __future__ import annotations

import asyncio
import copy
from contextlib import asynccontextmanager
from dataclasses import asdict

import pytest
from textual.widgets import Button, OptionList, ProgressBar, Static

from shiori import config, models
from shiori.tui.app import ShioriApp
from shiori.tui.models import CUSTOM, ModelsScreen, PickerModal
from shiori.tui.screens import EditModal


def models_event(**over) -> dict:
    event = {
        "ev": "models",
        "hardware": {"gpu": "Test GPU", "vram_gb": 12.0, "ram_gb": 32.0, "disk_free_gb": 200.0},
        "recommended": "high",
        "presets": [
            asdict(p)
            | {"needs": dict(zip(("names", "files"), models.preset_files(p, "censored"), strict=True))}
            for p in models.PRESETS.values()
        ],
        "roles": {role: config.DEFAULTS["models"][role] for role in models.ROLES},
        "role_help": models.ROLE_HELP,
        "text_models": [asdict(m) for m in models.TEXT_MODELS],
        "image_models": [asdict(m) for m in models.IMAGE_MODELS],
        "installed": {"qwen3.5:2b": 2.7, "nomic-embed-text:latest": 0.3, "my-own:7b": 4.0},
        "installed_files": ["4x-AnimeSharp.pth"],
        "local_files": {
            "checkpoint": [],
            "lora": ["style.safetensors"],
            "controlnet": [],
            "upscale_model": [],
        },
        "image": {
            "checkpoint": "animagine-xl-4.0-opt.safetensors",
            "lora": "",
            "controlnet": "noob_openpose.safetensors",
            "upscale_model": "4x-AnimeSharp.pth",
        },
        "comfy_dir": "/tmp/ComfyUI",
        "ollama_error": "",
        "busy": False,
    }
    return event | over


class FakeClient:
    connected = True

    def __init__(self):
        self.ops: list[dict] = []
        self.queue: asyncio.Queue = asyncio.Queue()
        self.state = models_event()

    async def events(self):
        identity = {"name": "Shiori", "mode": "shiori", "session_id": None}
        yield {
            "ev": "welcome",
            "identity": identity,
            "history": [],
            "state": {"identity": identity, "status": "online", "mood": {"label": "happy"}},
        }
        while True:
            yield await self.queue.get()

    async def send(self, op, **fields):
        self.ops.append({"op": op, **fields})

    async def close(self):
        pass

    async def request(self, op, **fields):
        self.ops.append({"op": op, **copy.deepcopy(fields)})
        if op == "models_assign":
            self.state["roles"][fields["role"]] = fields["name"]
        elif op == "models_image":
            self.state["image"][fields["key"]] = fields["name"]
        elif op == "models_preset":
            preset = models.PRESETS[fields["preset"]]
            self.state["roles"].update({k: v for k, v in preset.models.items() if k in models.ROLES})
            self.state["image"]["checkpoint"] = preset.checkpoints[fields["content"]]
        elif op not in ("models_list", "models_get"):
            return {"ev": "ok"}
        return copy.deepcopy(self.state)


@asynccontextmanager
async def models_app(tmp_path):
    cfg = config.Config(copy.deepcopy(config.DEFAULTS))
    cfg.data["companion"]["home_dir"] = str(tmp_path / "home")
    app = ShioriApp(cfg=cfg, preferences_path=tmp_path / "prefs.json", thumb_dir=tmp_path / "thumbs")
    app.client = client = FakeClient()
    async with app.run_test(size=(110, 40)) as pilot:
        await pilot.pause(0.1)
        await app.submit_text("/models")
        await settle(pilot, lambda: isinstance(app.screen, ModelsScreen) and bool(app.screen.data))
        yield app, pilot, client


async def settle(pilot, condition):
    for _ in range(200):
        if condition():
            return
        await pilot.pause(0.02)
    pytest.fail("UI did not settle")


def ops(client, name):
    return [op for op in client.ops if op["op"] == name]


async def test_screen_shows_hardware_roles_and_missing_downloads(tmp_path):
    async with models_app(tmp_path) as (app, _pilot, _client):
        screen = app.screen
        assert "Test GPU (12 GB)" in str(screen.query_one("#models-hardware", Static).render())
        assert "Recommended: High end" in str(screen.query_one("#models-hardware", Static).render())
        chat = str(screen.query_one("#role-chat", Button).label)
        assert "Rocinante" in chat and "not downloaded" in chat
        assert "not downloaded" not in str(screen.query_one("#role-embed", Button).label)  # ":latest" counts
        assert "not downloaded" not in str(screen.query_one("#image-upscale_model", Button).label)
        assert len(screen.query(".preset-card")) == 2


async def test_picking_a_missing_model_assigns_and_downloads_it(tmp_path):
    async with models_app(tmp_path) as (app, pilot, client):
        app.screen.query_one("#role-chat", Button).press()
        await settle(pilot, lambda: isinstance(app.screen, PickerModal))
        options = app.screen.query_one(OptionList)
        ids = [options.get_option_at_index(i).id for i in range(options.option_count)]
        assert "my-own:7b" in ids and ids[-1] == CUSTOM  # installed extras and the custom entry are offered
        options.highlighted = ids.index("gemma3:4b")
        options.action_select()
        await settle(pilot, lambda: ops(client, "models_get"))
        assert ops(client, "models_assign")[-1] == {
            "op": "models_assign",
            "role": "chat",
            "name": "gemma3:4b",
        }
        assert ops(client, "models_get")[-1] == {"op": "models_get", "names": ["gemma3:4b"], "files": []}


async def test_custom_model_name(tmp_path):
    async with models_app(tmp_path) as (app, pilot, client):
        app.screen.query_one("#role-helper", Button).press()
        await settle(pilot, lambda: isinstance(app.screen, PickerModal))
        app.screen.dismiss(CUSTOM)
        await settle(pilot, lambda: isinstance(app.screen, EditModal))
        app.screen.dismiss("  llama3.2:3b ")
        await settle(pilot, lambda: ops(client, "models_assign"))
        assert ops(client, "models_assign")[-1]["name"] == "llama3.2:3b"


async def test_preset_applies_and_downloads_only_what_is_missing(tmp_path):
    async with models_app(tmp_path) as (app, pilot, client):
        app.screen.query_one("#preset-low-uncensored", Button).press()
        await settle(pilot, lambda: ops(client, "models_get"))
        assert ops(client, "models_preset")[-1] == {
            "op": "models_preset",
            "preset": "low",
            "content": "uncensored",
        }
        get = ops(client, "models_get")[-1]
        assert "qwen3.5:2b" not in get["names"] and "nomic-embed-text" not in get["names"]
        assert models.PRESETS["low"].models["chat"] in get["names"]
        assert (
            "waiNSFWIllustrious_v140.safetensors" in get["files"] and "4x-AnimeSharp.pth" not in get["files"]
        )


async def test_progress_error_and_finish_events(tmp_path):
    async with models_app(tmp_path) as (app, pilot, client):
        screen = app.screen
        await client.queue.put(
            {"ev": "models_progress", "item": "hf.co/x/y:Q4", "pct": 42, "status": "downloading"}
        )
        await settle(pilot, lambda: screen.query_one("#models-progress", ProgressBar).progress == 42)
        assert screen.query_one("#models-download").display
        assert "y:Q4: downloading" in str(screen.query_one("#models-download-label", Static).render())
        await client.queue.put({"ev": "models_error", "item": "x", "message": "disk full"})
        await settle(pilot, lambda: not screen.query_one("#models-download").display)
        client.state["installed"]["gemma3:4b"] = 3.3
        await client.queue.put(client.state | {"roles": client.state["roles"] | {"chat": "gemma3:4b"}})
        await settle(pilot, lambda: str(screen.query_one("#role-chat", Button).label) == "gemma3:4b")


async def test_ollama_down_warning_and_ctrl_o(tmp_path):
    async with models_app(tmp_path) as (app, pilot, client):
        client.state["ollama_error"] = "Ollama is not reachable: refused"
        await app.screen.action_refresh()
        warning = app.screen.query_one("#models-warning", Static)
        assert warning.display and "not reachable" in str(warning.render())
        await pilot.press("escape")
        await settle(pilot, lambda: not isinstance(app.screen, ModelsScreen))
        await pilot.press("ctrl+o")
        await settle(pilot, lambda: isinstance(app.screen, ModelsScreen))
