"""Model catalog, presets, hardware detection, downloads and the daemon's model service."""

from __future__ import annotations

import asyncio
import copy
import json
import subprocess
from types import SimpleNamespace
from unittest.mock import AsyncMock

import httpx
import pytest

from shiori import config, model_service, models
from shiori.config import DEFAULTS, Config


def make_cfg(tmp_path) -> Config:
    cfg = Config(copy.deepcopy(DEFAULTS))
    cfg.data["image"]["comfy_dir"] = str(tmp_path / "comfy")
    return cfg


# ---- catalog ----------------------------------------------------------------------


def test_every_role_has_a_catalog_model():
    for role in ("chat", "helper", "vision", "embed", "writer"):
        assert any(role in m.roles for m in models.TEXT_MODELS), role


def test_presets_only_use_catalog_entries():
    for preset in models.PRESETS.values():
        names, files = models.preset_files(preset, "censored")
        assert all(models.text_model(n) for n in names), names
        assert all(models.image_model(f) for f in files), files
        for content in ("censored", "uncensored"):
            checkpoint = models.image_model(preset.checkpoints[content])
            assert checkpoint is not None and checkpoint.kind == "checkpoint"
            assert checkpoint.censored is (content == "censored")


def test_catalog_names_are_unique_and_downloadable():
    names = [m.name for m in models.TEXT_MODELS]
    files = [m.filename for m in models.IMAGE_MODELS]
    assert len(names) == len(set(names)) and len(files) == len(set(files))
    assert all(m.url.startswith("https://huggingface.co/") for m in models.IMAGE_MODELS)


def test_default_config_matches_the_high_end_preset():
    high = models.PRESETS["high"].models
    for role in ("chat", "helper", "vision", "embed"):
        assert DEFAULTS["models"][role] == high[role]
    assert models.image_model(DEFAULTS["image"]["controlnet"]) is not None
    assert models.image_model(DEFAULTS["image"]["upscale_model"]) is not None


@pytest.mark.parametrize(("vram", "expected"), [(0, "low"), (8, "low"), (11.9, "high"), (24, "high")])
def test_recommend_preset_by_vram(vram, expected):
    assert models.recommend_preset(models.Hardware(vram_gb=vram)).key == expected


def test_apply_preset_writes_models_and_checkpoint(tmp_path):
    cfg = make_cfg(tmp_path)
    models.apply_preset(cfg, models.PRESETS["low"], "uncensored")
    saved = config._load_user_file()
    assert saved["models"]["chat"] == models.PRESETS["low"].models["chat"]
    assert saved["image"]["checkpoint"] == "waiNSFWIllustrious_v140.safetensors"
    assert saved["image"]["hires"] is False
    assert cfg["models"]["chat_ctx"] == 8192
    with pytest.raises(ValueError):
        models.apply_preset(cfg, models.PRESETS["low"], "spicy")


# ---- hardware -----------------------------------------------------------------------


def test_nvidia_detection_picks_the_biggest_gpu(monkeypatch):
    monkeypatch.setattr(models.shutil, "which", lambda name: "/usr/bin/nvidia-smi")
    out = "NVIDIA GeForce RTX 3060, 12288\nNVIDIA GeForce GT 1030, 2048\n"
    monkeypatch.setattr(subprocess, "run", lambda *a, **k: SimpleNamespace(stdout=out))
    assert models._nvidia() == ("NVIDIA GeForce RTX 3060", 12.0)


def test_nvidia_detection_survives_a_broken_tool(monkeypatch):
    monkeypatch.setattr(models.shutil, "which", lambda name: "/usr/bin/nvidia-smi")

    def broken(*args, **kwargs):
        raise subprocess.CalledProcessError(9, "nvidia-smi")

    monkeypatch.setattr(subprocess, "run", broken)
    assert models._nvidia() == ("", 0.0)


def test_detect_hardware_without_gpu(monkeypatch, tmp_path):
    monkeypatch.setattr(models, "_nvidia", lambda: ("", 0.0))
    monkeypatch.setattr(models, "_amd", lambda: ("", 0.0))
    hardware = models.detect_hardware(tmp_path)
    assert hardware.vram_gb == 0 and hardware.ram_gb > 0 and hardware.disk_free_gb > 0


# ---- Ollama ---------------------------------------------------------------------------


async def test_ollama_lists_and_pulls_with_progress():
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/api/tags":
            return httpx.Response(200, json={"models": [{"name": "qwen3.5:2b", "size": 2_700_000_000}]})
        assert json.loads(request.content) == {"model": "gemma3:4b", "stream": True}
        lines = [
            {"status": "pulling manifest"},
            {"status": "downloading", "total": 200, "completed": 100},
            {"status": "success"},
        ]
        return httpx.Response(200, text="\n".join(json.dumps(line) for line in lines))

    ollama = models.Ollama(
        "http://127.0.0.1:11434", httpx.AsyncClient(transport=httpx.MockTransport(handler))
    )
    seen = []
    try:
        assert await ollama.installed() == {"qwen3.5:2b": 2.7}
        await ollama.pull("gemma3:4b", AsyncMock(side_effect=lambda f, s: seen.append((f, s))))
    finally:
        await ollama.close()
    assert seen == [(0.0, "pulling manifest"), (0.5, "downloading"), (0.0, "success")]


async def test_ollama_pull_error_is_raised():
    def handler(request):
        return httpx.Response(200, text=json.dumps({"error": "file does not exist"}))

    ollama = models.Ollama(
        "http://127.0.0.1:11434", httpx.AsyncClient(transport=httpx.MockTransport(handler))
    )
    with pytest.raises(RuntimeError, match="file does not exist"):
        await ollama.pull("nope:1b")
    await ollama.close()


# ---- downloads ------------------------------------------------------------------------


def _client(handler) -> httpx.AsyncClient:
    return httpx.AsyncClient(transport=httpx.MockTransport(handler))


async def test_download_writes_atomically_and_reports_progress(tmp_path):
    target = tmp_path / "models/checkpoints/a.safetensors"
    progress = AsyncMock()
    async with _client(lambda r: httpx.Response(200, content=b"x" * 10)) as client:
        await models.download_file("https://example.test/a", target, progress, client=client)
    assert target.read_bytes() == b"x" * 10
    assert not target.with_name("a.safetensors.part").exists()
    assert progress.await_args.args[0] == 1.0


async def test_download_resumes_a_partial_file(tmp_path):
    target = tmp_path / "b.pt"
    target.with_name("b.pt.part").write_bytes(b"12345")

    def handler(request):
        assert request.headers["Range"] == "bytes=5-"
        return httpx.Response(206, content=b"67890")

    async with _client(handler) as client:
        await models.download_file("https://example.test/b", target, client=client)
    assert target.read_bytes() == b"1234567890"


async def test_download_restarts_when_range_is_ignored(tmp_path):
    target = tmp_path / "c.pt"
    target.with_name("c.pt.part").write_bytes(b"stale")
    async with _client(lambda r: httpx.Response(200, content=b"fresh")) as client:
        await models.download_file("https://example.test/c", target, client=client)
    assert target.read_bytes() == b"fresh"


async def test_download_explains_gated_models(tmp_path, monkeypatch):
    monkeypatch.setenv("HF_TOKEN", "secret")

    def handler(request):
        assert request.headers["Authorization"] == "Bearer secret"
        return httpx.Response(401)

    async with _client(handler) as client:
        with pytest.raises(RuntimeError, match="HF_TOKEN"):
            await models.download_file("https://example.test/d", tmp_path / "d.pt", client=client)


def test_local_and_installed_files(tmp_path):
    comfy = tmp_path / "comfy"
    (comfy / "models/loras/sub").mkdir(parents=True)
    (comfy / "models/loras/sub/style.safetensors").write_bytes(b"")
    (comfy / "models/loras/readme.txt").write_text("")
    (comfy / "models/upscale_models").mkdir(parents=True)
    (comfy / "models/upscale_models/4x-AnimeSharp.pth").write_bytes(b"")
    assert models.local_files(comfy, "loras") == ["sub/style.safetensors"]
    assert models.local_files(comfy, "missing") == []
    assert models.installed_image_files(comfy) == {"4x-AnimeSharp.pth"}


# ---- model service ----------------------------------------------------------------------


@pytest.fixture
def service(tmp_path, monkeypatch):
    events = []

    async def broadcast(event):
        events.append(event)

    monkeypatch.setattr(
        models, "detect_hardware", lambda path=None: models.Hardware("GPU", 12.0, 32.0, 100.0)
    )
    instance = model_service.ModelService(make_cfg(tmp_path), broadcast)
    instance.events = events  # type: ignore[attr-defined]
    return instance


class FakeOllama:
    pulled: list[str] = []

    def __init__(self, url):
        self.url = url

    async def installed(self):
        return {"qwen3.5:2b": 2.7}

    async def pull(self, name, progress=None):
        FakeOllama.pulled.append(name)
        if progress:
            await progress(1.0, "success")

    async def close(self):
        pass


async def test_state_reports_hardware_roles_and_ollama(service, monkeypatch):
    monkeypatch.setattr(models, "Ollama", FakeOllama)
    state = await service.state()
    assert state["ev"] == "models" and state["recommended"] == "high"
    assert state["roles"]["chat"] == DEFAULTS["models"]["chat"]
    assert state["installed"] == {"qwen3.5:2b": 2.7} and state["ollama_error"] == ""
    assert {p["key"] for p in state["presets"]} == {"low", "high"}


async def test_state_survives_ollama_being_down(service, monkeypatch):
    class Down(FakeOllama):
        async def installed(self):
            raise httpx.ConnectError("refused")

    monkeypatch.setattr(models, "Ollama", Down)
    state = await service.state()
    assert state["installed"] == {} and "not reachable" in state["ollama_error"]


def test_assign_validates_roles_and_paths(service):
    service.assign("chat", " gemma3:4b ")
    assert service.cfg["models"]["chat"] == "gemma3:4b"
    service.assign("writer", "")  # empty writer means "use the chat model"
    with pytest.raises(ValueError):
        service.assign("chat", "")
    with pytest.raises(ValueError):
        service.assign("boss", "x")
    service.assign_image("lora", "sub/style.safetensors")
    assert service.cfg["image"]["lora"] == "sub/style.safetensors"
    for bad in ("../../etc/passwd", "/etc/passwd"):
        with pytest.raises(ValueError):
            service.assign_image("checkpoint", bad)
    with pytest.raises(ValueError):
        service.assign_image("vae", "x")


async def test_download_job_pulls_downloads_and_reports(service, monkeypatch):
    FakeOllama.pulled = []
    monkeypatch.setattr(models, "Ollama", FakeOllama)
    fetched = []

    async def fake_download(url, target, progress=None, **kwargs):
        fetched.append((url, target))
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(b"")
        await progress(1.0, "done")
        return target

    monkeypatch.setattr(models, "download_file", fake_download)
    service.start(["gemma3:4b"], ["4x-AnimeSharp.pth"])
    with pytest.raises(ValueError, match="already running"):
        service.start(["x"], [])
    await service._job
    assert FakeOllama.pulled == ["gemma3:4b"]
    assert fetched[0][1] == service.comfy_dir / "models/upscale_models/4x-AnimeSharp.pth"
    kinds = [e["ev"] for e in service.events]
    assert kinds.count("models_progress") == 2 and kinds[-1] == "models"
    assert "4x-AnimeSharp.pth" in service.events[-1]["installed_files"]


async def test_download_job_rejects_unknown_files_and_reports_failures(service, monkeypatch):
    with pytest.raises(ValueError, match="not in the catalog"):
        service.start([], ["evil.safetensors"])
    with pytest.raises(ValueError, match="nothing"):
        service.start([], [])

    class Failing(FakeOllama):
        async def pull(self, name, progress=None):
            raise RuntimeError("no space left")

    monkeypatch.setattr(models, "Ollama", Failing)
    service.start(["gemma3:4b"], [])
    await service._job
    assert service.events[-1] == {"ev": "models_error", "item": "gemma3:4b", "message": "no space left"}


async def test_cancel_stops_a_running_download(service, monkeypatch):
    started = asyncio.Event()

    class Slow(FakeOllama):
        async def pull(self, name, progress=None):
            started.set()
            await asyncio.sleep(60)

    monkeypatch.setattr(models, "Ollama", Slow)
    service.start(["gemma3:4b"], [])
    await started.wait()
    await service.cancel()
    assert not service.busy
    assert service.events[-1]["message"] == "cancelled"


def test_apply_preset_rejects_unknown(service):
    with pytest.raises(ValueError):
        service.apply_preset("ultra", "censored")
    assert service.apply_preset("high", "censored").key == "high"
    assert service.cfg["image"]["checkpoint"] == "animagine-xl-4.0-opt.safetensors"


def test_checkpoint_specific_quality_tags():
    from shiori.image_prompt import quality_tags
    from shiori.persona import APPEARANCE

    cfg = Config(copy.deepcopy(DEFAULTS))
    cfg.data["image"]["checkpoint"] = "animagine-xl-4.0-opt.safetensors"
    assert quality_tags(cfg) == ["masterpiece", "high score", "great score", "absurdres"]
    cfg.data["image"]["checkpoint"] = "my-own-model.safetensors"
    assert quality_tags(cfg) == [t.strip() for t in APPEARANCE["core"]["quality"].split(",")]


async def test_missing_reports_configured_models_that_are_not_installed(monkeypatch):
    from shiori.config import DEFAULTS, Config
    from shiori.model_service import ModelService

    class Fake:
        def __init__(self, url):
            pass

        async def installed(self):
            return {"nomic-embed-text:latest": 0.3, "qwen3.5:2b": 2.7}

        async def close(self):
            pass

    monkeypatch.setattr(models, "Ollama", Fake)
    cfg = Config(copy.deepcopy(DEFAULTS))
    service = ModelService(cfg, None)
    result = await service.missing()
    chat = cfg["models"]["chat"]
    label = next(m.label for m in models.TEXT_MODELS if m.name == chat)
    assert result == {"ollama_down": False, "names": [chat], "labels": [label]}

    class Down(Fake):
        async def installed(self):
            raise OSError("refused")

    monkeypatch.setattr(models, "Ollama", Down)
    assert await service.missing() == {"ollama_down": True, "names": [], "labels": []}


def test_missing_model_is_found_through_the_exception_chain():
    from shiori.llm import LLMError, missing_model

    try:
        try:
            raise ValueError('ollama /api/chat 404: {"error":"model \'tiny:1b\' not found"}')
        except ValueError as inner:
            raise LLMError("chat failed") from inner
    except LLMError as exc:
        assert missing_model(exc) == "tiny:1b"
    assert missing_model(RuntimeError("timeout")) is None
