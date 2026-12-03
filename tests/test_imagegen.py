import asyncio
import copy
import importlib.util
import io
import itertools
import json
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock

import httpx
import pytest
from PIL import Image, PngImagePlugin

from shiori import imagegen
from shiori.config import DEFAULTS, Config
from shiori.image_prompt import ImageSpec
from shiori.imagegen import ImageService, build_workflow


@pytest.fixture
def cfg(tmp_path):
    data = copy.deepcopy(DEFAULTS)
    data["companion"]["home_dir"] = str(tmp_path)
    data["image"]["comfy_dir"] = str(tmp_path / "comfy")
    return Config(data)


@pytest.fixture
def spec():
    return ImageSpec(0, ["upper body", "smile", "bedroom"], seed=42)


# Output types are independent of graph construction, so crossed output indices fail.
OUTPUTS = {
    "CheckpointLoaderSimple": ("MODEL", "CLIP", "VAE"),
    "LoraLoader": ("MODEL", "CLIP"),
    "CLIPTextEncode": ("CONDITIONING",),
    "ControlNetLoader": ("CONTROL_NET",),
    "LoadImage": ("IMAGE", "MASK"),
    "ControlNetApplyAdvanced": ("CONDITIONING", "CONDITIONING"),
    "EmptyLatentImage": ("LATENT",),
    "KSampler": ("LATENT",),
    "VAEDecode": ("IMAGE",),
    "ShioriDetailer": ("IMAGE",),
    "SaveImage": (),
    "CLIPSetLastLayer": ("CLIP",),
    "RescaleCFG": ("MODEL",),
    "PerturbedAttentionGuidance": ("MODEL",),
    "UpscaleModelLoader": ("UPSCALE_MODEL",),
    "ImageUpscaleWithModel": ("IMAGE",),
    "ImageScale": ("IMAGE",),
    "VAEEncode": ("LATENT",),
}
INPUTS = {
    "model": "MODEL",
    "clip": "CLIP",
    "vae": "VAE",
    "positive": "CONDITIONING",
    "negative": "CONDITIONING",
    "control_net": "CONTROL_NET",
    "image": "IMAGE",
    "images": "IMAGE",
    "samples": "LATENT",
    "latent_image": "LATENT",
    "upscale_model": "UPSCALE_MODEL",
    "pixels": "IMAGE",
}


@pytest.mark.parametrize("lora", ["", "character.safetensors"])
@pytest.mark.parametrize("pose", [None, "shiori/arms_up.png"])
@pytest.mark.parametrize("available", [False, True])
@pytest.mark.parametrize("face,hands", [(False, False), (True, False), (False, True), (True, True)])
def test_graph(cfg, spec, lora, pose, available, face, hands):
    cfg["image"].update(lora=lora, face_detailer=face, hand_detailer=hands)
    graph = build_workflow(
        spec,
        "positive",
        "negative",
        cfg,
        pose,
        42,
        detailer_available=available,
        controlnet_available=available,
    )
    for node_id, node in graph.items():
        for key, value in node["inputs"].items():
            if isinstance(value, list):
                ref, index = value
                assert ref in graph and int(ref) < int(node_id)
                assert OUTPUTS[graph[ref]["class_type"]][index] == INPUTS[key]
    kinds = [node["class_type"] for node in graph.values()]
    assert kinds.count("LoraLoader") == bool(lora)
    assert kinds.count("ControlNetApplyAdvanced") == bool(pose and available)
    assert kinds.count("ShioriDetailer") == available * (face + hands)
    assert list(graph.values())[-1]["inputs"]["filename_prefix"] == "shiori/shiori"
    latent = next(n for n in graph.values() if n["class_type"] == "EmptyLatentImage")
    assert (latent["inputs"]["width"], latent["inputs"]["height"]) == (832, 1216)


def test_landscape(cfg, spec):
    spec.orientation = "landscape"
    cfg["image"].update(width=840, height=1200)
    assert imagegen.dimensions(spec, cfg) == (1200, 840)


class FakeDB:
    def __init__(self):
        self.rows = {}
        self.crisis = 0

    def kv_get(self, key, default=0):
        return self.crisis

    def add_image(self, path, prompt, negative, spice, spec, seed, caption=""):
        key = len(self.rows) + 1
        self.rows[key] = {
            "id": key,
            "path": path,
            "prompt": prompt,
            "negative": negative,
            "spice": spice,
            "spec": spec,
            "seed": seed,
            "caption": caption,
        }
        return key

    def get_image(self, key):
        return self.rows.get(key)


class FakeLLM:
    def __init__(self):
        self.gpu_lock = asyncio.Lock()
        self.unloads = 0

    async def structured(self, *args, **kwargs):
        return {
            "shot": "portrait",
            "outfit": "black_lace_dress",
            "location": "bedroom",
            "pose": "arms_up",
            "lighting": "monitor",
        }

    async def unload_gpu_models(self):
        assert self.gpu_lock.locked()
        self.unloads += 1

    async def reload_if_split(self):
        assert self.gpu_lock.locked()
        return False

    async def warm(self):
        assert self.gpu_lock.locked()
        self.warms = getattr(self, "warms", 0) + 1


def png():
    buf = io.BytesIO()
    meta = PngImagePlugin.PngInfo()
    meta.add_text("prompt", "original workflow metadata")
    Image.new("RGB", (832, 1216), "pink").save(buf, format="PNG", pnginfo=meta)
    return buf.getvalue()


class Socket:
    def __init__(self, fail=False):
        self.received = 0
        self.closed = False
        self.fail = fail

    async def recv(self):
        self.received += 1
        if self.fail:
            return json.dumps(
                {"type": "execution_error", "data": {"prompt_id": "job", "exception_message": "OOM"}}
            )
        return json.dumps({"type": "progress", "data": {"value": 1, "max": 2}})

    async def close(self):
        self.closed = True


async def service_with_transport(cfg, monkeypatch, fail=False, capabilities=True):
    db, llm = FakeDB(), FakeLLM()
    service = ImageService(cfg, db, llm)
    await service._client.aclose()
    calls = []
    socket = Socket(fail)

    async def connect(*args, **kwargs):
        assert kwargs["proxy"] is None
        return socket

    monkeypatch.setattr(imagegen.websockets, "connect", connect)

    def handle(request):
        calls.append(request)
        path = request.url.path
        if path == "/system_stats":
            return httpx.Response(200, json={})
        if path.startswith("/object_info/"):
            if path.endswith("ShioriDetailer"):
                return httpx.Response(200, json={})
            return httpx.Response(
                200,
                json={
                    "ControlNetLoader": {
                        "input": {
                            "required": {
                                "control_net_name": [["noob_openpose.safetensors"] if capabilities else []]
                            }
                        }
                    }
                },
            )
        if path == "/upload/image":
            assert b'name="image"' in request.content
            assert b'name="overwrite"' in request.content
            return httpx.Response(200, json={"name": "arms_up.png", "subfolder": "shiori"})
        if path == "/prompt":
            assert llm.gpu_lock.locked()
            assert llm.unloads == 1
            assert service.busy
            payload = json.loads(request.content)
            assert "ShioriDetailer" not in str(payload["prompt"])
            return httpx.Response(200, json={"prompt_id": "job"})
        if path == "/history/job":
            history = (
                {}
                if not socket.received or fail
                else {
                    "job": {
                        "outputs": {
                            "8": {
                                "images": [
                                    {"filename": "shiori.png", "subfolder": "shiori", "type": "output"}
                                ]
                            }
                        }
                    }
                }
            )
            return httpx.Response(200, json=history)
        if path == "/view":
            return httpx.Response(200, content=png())
        if path == "/free":
            assert llm.gpu_lock.locked()
            assert json.loads(request.content) == {"unload_models": True, "free_memory": True}
            return httpx.Response(200)
        if path == "/interrupt":
            assert json.loads(request.content) == {"prompt_id": "job"}
            return httpx.Response(200)
        if path == "/queue":
            return httpx.Response(200, json={"queue_running": []})
        raise AssertionError(f"unexpected request {request.method} {request.url}")

    service._client = httpx.AsyncClient(transport=httpx.MockTransport(handle))
    return service, db, calls, socket


async def test_photo_full_flow(cfg, monkeypatch):
    service, _db, calls, socket = await service_with_transport(cfg, monkeypatch)
    progress = []

    async def report(pct, stage):
        progress.append((pct, stage))

    row = await service.make_photo("a portrait", 2, progress=report)
    assert row is not None and row["spice"] == 2
    assert row["path"].startswith(str(cfg.home_dir / "gallery"))
    assert Path(row["path"]).read_bytes() == png()
    with Image.open(row["path"]) as image:
        assert image.info["prompt"] == "original workflow metadata"
    assert row["spec"]["seed"] == row["seed"]
    assert socket.closed and not service.busy
    assert (47, "generating") in progress and progress[-1] == (100, "done")
    assert "/free" in [r.url.path for r in calls]
    assert service._process is None  # External ComfyUI was never owned.
    await service.shutdown()


async def test_execution_failure_cancels_and_frees(cfg, monkeypatch):
    service, db, calls, socket = await service_with_transport(cfg, monkeypatch, fail=True)
    assert await service.make_photo("photo", 0) is None
    assert db.rows == {} and not service.busy and not service.llm.gpu_lock.locked()
    assert [r.url.path for r in calls][-4:] == ["/queue", "/interrupt", "/queue", "/free"]
    assert socket.closed
    await service.shutdown()


async def test_crisis_clamp_and_disabled_and_blocked(cfg, monkeypatch):
    service, db, calls, _ = await service_with_transport(cfg, monkeypatch)
    cfg["image"]["enabled"] = False
    assert await service.make_photo("portrait", 0) is None
    cfg["image"]["enabled"] = True
    assert await service.make_photo("child portrait", 0) is None
    assert calls == []
    db.crisis = float("inf")
    row = await service.make_photo("portrait", 3)
    assert row["spice"] == 0 and row["spec"]["spice"] == 0
    await service.shutdown()


async def test_avatar_and_existing(cfg, monkeypatch):
    service, db, _, _ = await service_with_transport(cfg, monkeypatch)
    avatar = await service.ensure_avatar()
    assert avatar == cfg.home_dir / "avatar.png"
    with Image.open(cfg.home_dir / "avatar_small.png") as image:
        assert max(image.size) == 256
    count = len(db.rows)
    assert await service.ensure_avatar() == avatar
    assert len(db.rows) == count
    await service.shutdown()


async def test_capability_query_cached(cfg, monkeypatch):
    service, _, calls, _ = await service_with_transport(cfg, monkeypatch, capabilities=False)
    assert await service._check_capabilities() == (False, False)
    assert await service._check_capabilities() == (False, False)
    assert len(calls) == 2
    await service.shutdown()


async def test_failure_and_progress_callback_isolation(cfg, monkeypatch):
    service, _db, _, _ = await service_with_transport(cfg, monkeypatch)

    async def broken(*args):
        raise RuntimeError("bad UI callback")

    assert await service.make_photo("photo", 0, progress=broken) is not None
    await service.shutdown()


async def test_owned_process_termination(cfg):
    service = ImageService(cfg, FakeDB(), FakeLLM())
    process = SimpleNamespace(returncode=None, terminate=lambda: None, wait=AsyncMock(return_value=0))
    service._process = process
    await service.shutdown()
    process.wait.assert_awaited_once()
    assert service._process is None


@pytest.mark.parametrize(
    "url",
    [
        "http://example.com:8188",
        "http://localhost:8188",
        "https://127.0.0.1:8188",
        "http://127.0.0.1:8188/path",
        "http://name@127.0.0.1:8188",
    ],
)
def test_local_only(cfg, url):
    cfg["image"]["comfy_url"] = url
    with pytest.raises(ValueError):
        ImageService(cfg, FakeDB(), FakeLLM())


def test_custom_node_registration_and_missing_ultralytics(monkeypatch):
    path = Path("comfy_node/shiori_detailer/__init__.py")
    spec = importlib.util.spec_from_file_location("shiori_detailer_test", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    assert module.NODE_CLASS_MAPPINGS["ShioriDetailer"] is module.ShioriDetailer
    monkeypatch.setitem(sys.modules, "ultralytics", None)
    image = object()
    assert module.ShioriDetailer().detail(image, None, None, None, None, "face_yolov8m.pt", 1) == (image,)


async def test_startup_uses_comfy_venv_and_log(cfg, monkeypatch, tmp_path):
    service = ImageService(cfg, FakeDB(), FakeLLM())
    python = Path(cfg["image"]["comfy_dir"]) / ".venv/bin/python"
    python.parent.mkdir(parents=True)
    python.touch()
    monkeypatch.setattr(imagegen.config, "DATA_DIR", tmp_path / "data")
    monkeypatch.setattr(service, "_alive", AsyncMock(side_effect=[False, True]))
    process = SimpleNamespace(returncode=None, terminate=lambda: None, wait=AsyncMock(return_value=0))
    spawn = AsyncMock(return_value=process)
    monkeypatch.setattr(imagegen.asyncio, "create_subprocess_exec", spawn)
    await service._ensure_comfy()
    args, kwargs = spawn.call_args
    assert args[0] == str(Path(cfg["image"]["comfy_dir"]) / ".venv/bin/python")
    assert args[1:] == (
        "main.py",
        "--listen",
        "127.0.0.1",
        "--port",
        "8188",
        "--disable-auto-launch",
        "--preview-method",
        "none",
    )
    assert kwargs["cwd"] == Path(cfg["image"]["comfy_dir"])
    assert (tmp_path / "data/comfyui.log").is_file()
    await service.shutdown()


async def test_idle_stops_owned_process(cfg, monkeypatch):
    service = ImageService(cfg, FakeDB(), FakeLLM())
    cfg["image"]["idle_shutdown_minutes"] = 0
    service._stop_process = AsyncMock()
    monkeypatch.setattr(imagegen.asyncio, "sleep", AsyncMock())
    await service._idle_loop()
    service._stop_process.assert_awaited_once()
    await service.shutdown()


async def test_startup_failure_returns_none_and_releases_lock(cfg, monkeypatch):
    service, db, calls, _ = await service_with_transport(cfg, monkeypatch)
    service._ensure_comfy = AsyncMock(side_effect=RuntimeError("cannot start"))
    assert await service.make_photo("portrait", 0) is None
    assert not service.busy and not service.llm.gpu_lock.locked()
    assert calls[-1].url.path == "/free" and not db.rows
    await service.shutdown()


async def test_history_errors_and_missing_output(cfg, monkeypatch):
    service, _, _, _ = await service_with_transport(cfg, monkeypatch)
    await service._client.aclose()
    for status in ({"status_str": "error", "messages": ["OOM"]}, {"completed": True}):
        service._client = httpx.AsyncClient(
            transport=httpx.MockTransport(
                lambda request, status=status: httpx.Response(200, json={"job": {"status": status}})
            )
        )
        with pytest.raises(RuntimeError):
            await service._history_output("job")
        await service._client.aclose()
    await service.shutdown()


async def test_task_cancellation_cancels_prompt_and_frees(cfg, monkeypatch):
    service, db, calls, socket = await service_with_transport(cfg, monkeypatch)
    entered = asyncio.Event()

    async def wait_forever():
        entered.set()
        await asyncio.Event().wait()

    socket.recv = wait_forever
    task = asyncio.create_task(service.make_photo("portrait", 0))
    await entered.wait()
    assert service.busy
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert not service.busy and not service.llm.gpu_lock.locked() and not db.rows
    assert [r.url.path for r in calls][-4:] == ["/queue", "/interrupt", "/queue", "/free"]
    await service.shutdown()


async def test_cancel_during_photo_save_waits_and_removes_output(cfg, monkeypatch):
    from threading import Event

    service, db, _, _ = await service_with_transport(cfg, monkeypatch)
    started, release = Event(), Event()
    original = Path.write_bytes

    def blocked_save(path, data):
        if path.suffix == ".png" and "gallery" in path.parts:
            started.set()
            assert release.wait(2)
        return original(path, data)

    monkeypatch.setattr(Path, "write_bytes", blocked_save)
    task = asyncio.create_task(service.make_photo("portrait", 0))
    try:
        assert await asyncio.to_thread(started.wait, 2)
        task.cancel()
        await asyncio.sleep(0)
        assert not task.done()
        release.set()
        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(task, 2)
        assert not list((cfg.home_dir / "gallery").rglob("*.png"))
        assert not db.rows and not service.busy
    finally:
        release.set()
        await service.shutdown()


async def test_timeout_cancels_queued_prompt(cfg, monkeypatch):
    service, _, calls, socket = await service_with_transport(cfg, monkeypatch)

    async def history_timeout(*args):
        raise TimeoutError("job deadline")

    service._history_output = history_timeout
    assert await service.make_photo("portrait", 0) is None
    assert [r.url.path for r in calls][-4:] == ["/queue", "/interrupt", "/queue", "/free"]
    assert socket.closed
    await service.shutdown()


async def test_db_failure_removes_untracked_file(cfg, monkeypatch):
    service, db, _, _ = await service_with_transport(cfg, monkeypatch)

    def broken(*args, **kwargs):
        raise RuntimeError("db unavailable")

    db.add_image = broken
    assert await service.make_photo("portrait", 0) is None
    assert list((cfg.home_dir / "gallery").rglob("*.png")) == []
    await service.shutdown()


async def test_crisis_during_render_discards_result(cfg, monkeypatch):
    service, db, _, _ = await service_with_transport(cfg, monkeypatch)

    async def render_then_crisis(*args):
        db.crisis = float("inf")
        return png()

    service._queue_and_fetch = render_then_crisis
    assert await service.make_photo("portrait", 3) is None
    assert not db.rows
    await service.shutdown()


@pytest.mark.parametrize("failure_stage", ["encode", "sample", "decode", "paste"])
@pytest.mark.parametrize("failure_box", [1, 2])
def test_detailer_crop_sampling_and_feather(monkeypatch, tmp_path, capsys, failure_stage, failure_box):
    """Exercise the real node algorithm using lightweight numpy tensor fakes."""
    import numpy as np

    class Tensor(np.ndarray):
        def clone(self):
            return self.copy().view(Tensor)

        def movedim(self, a, b):
            return np.moveaxis(self, a, b).view(Tensor)

        def detach(self):
            return self

        def cpu(self):
            return self

        def numpy(self):
            return np.asarray(self)

        def to(self, **kwargs):
            return self.astype(kwargs.get("dtype", self.dtype)).view(Tensor)

        @property
        def device(self):
            return "cpu"

    def tensor(value):
        return np.asarray(value).view(Tensor)

    path = Path("comfy_node/shiori_detailer/__init__.py")
    spec = importlib.util.spec_from_file_location("detailer_crop_test", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    root = tmp_path / "models/ultralytics/bbox"
    root.mkdir(parents=True)
    (root / "face.pt").touch()
    detections = tensor([[4, 4, 10, 10], [14, 14, 30, 30]])
    predictions = []

    class Detector:
        def __init__(self, path):
            assert Path(path).is_file()

        def predict(self, **kwargs):
            predictions.append(kwargs)
            return [SimpleNamespace(boxes=SimpleNamespace(xyxy=detections))]

    settings = {}
    monkeypatch.setitem(sys.modules, "ultralytics", SimpleNamespace(YOLO=Detector, settings=settings))
    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(from_numpy=tensor))
    monkeypatch.setitem(sys.modules, "folder_paths", SimpleNamespace(models_dir=str(tmp_path / "models")))

    def upscale(image, width, height, *args):
        yi = np.linspace(0, image.shape[2] - 1, height).astype(int)
        xi = np.linspace(0, image.shape[3] - 1, width).astype(int)
        return image[:, :, yi, :][:, :, :, xi].view(Tensor)

    utils = SimpleNamespace(common_upscale=upscale)
    monkeypatch.setitem(sys.modules, "comfy", SimpleNamespace(utils=utils))
    monkeypatch.setitem(sys.modules, "comfy.utils", utils)
    calls = []

    def sample(model, seed, steps, cfg, sampler, scheduler, positive, negative, latent, **kwargs):
        calls.append((seed, latent["samples"].shape, kwargs["denoise"]))
        return ({"samples": tensor(np.ones_like(latent["samples"]))},)

    monkeypatch.setitem(sys.modules, "nodes", SimpleNamespace(common_ksampler=sample))
    encoded = []

    class VAE:
        def encode(self, image):
            encoded.append(image.shape)
            return image

        def decode(self, image):
            return image

    image = tensor(np.zeros((1, 40, 40, 3), dtype=np.float32))
    (result,) = module.ShioriDetailer().detail(
        image, object(), VAE(), [], [], "face.pt", 42, guide_size=64, padding=1.0, feather=4, max_detections=1
    )
    assert len(calls) == 1 and calls[0] == (42, (1, 64, 64, 3), 0.4)
    assert result.shape == image.shape
    assert np.all(result[0, 22, 22] > 0.8)  # largest box sampled first
    assert np.all(result[0, 7, 7] == 0)  # smaller box omitted by max_detections
    assert np.all(result[0, 0, 0] == 0) and np.all(image == 0)
    assert np.all(result[0, 14, 14] < result[0, 22, 22])  # feathered border
    assert settings["sync"] is False and predictions[0]["device"] == "cpu"
    # Cache the existing detector and preserve the input on no detections.
    detections = tensor(np.empty((0, 4)))
    (unchanged,) = module.ShioriDetailer().detail(image, None, VAE(), [], [], "face.pt", 43)
    assert unchanged is image and len(module._MODELS) == 1

    # A failed first crop returns the input; a failed second crop preserves the first.
    detections = tensor([[4, 4, 10, 10], [14, 14, 30, 30]])
    vae = VAE()
    target, attribute = {
        "encode": (vae, "encode"),
        "decode": (vae, "decode"),
        "sample": (sys.modules["nodes"], "common_ksampler"),
        "paste": (Tensor, "__setitem__"),
    }[failure_stage]
    original = getattr(target, attribute)
    attempted = 0

    def fail_crop(*args, **kwargs):
        nonlocal attempted
        attempted += 1
        if attempted == failure_box:
            raise RuntimeError(failure_stage + " failed")
        return original(*args, **kwargs)

    monkeypatch.setattr(target, attribute, fail_crop)
    (recovered,) = module.ShioriDetailer().detail(
        image, object(), vae, [], [], "face.pt", 42, guide_size=64, padding=1.0, feather=4, max_detections=2
    )
    assert attempted == failure_box
    assert "warning" in capsys.readouterr().out
    assert np.all(image == 0)
    if failure_box == 1:
        assert recovered is image
    else:
        assert np.all(recovered[0, 22, 22] > 0.8)
        assert np.all(recovered[0, 7, 7] == 0)


@pytest.mark.parametrize("steps,expected", [(10, 12), (28, 20), (40, 28), (19, 13)])
def test_detailer_steps_follow_config(cfg, spec, steps, expected):
    cfg["image"].update(steps=steps, face_detailer=True, hand_detailer=True)
    graph = build_workflow(spec, "", "", cfg, None, 42)
    detailers = [n for n in graph.values() if n["class_type"] == "ShioriDetailer"]
    assert len(detailers) == 2
    assert all(n["inputs"]["steps"] == expected for n in detailers)


def test_combo_options_reads_old_and_new_comfy_formats():
    from shiori.imagegen import combo_options

    assert combo_options([["a.safetensors", "b"]]) == ["a.safetensors", "b"]
    assert combo_options(["COMBO", {"multiselect": False, "options": ["x.safetensors"]}]) == ["x.safetensors"]
    assert combo_options([]) == []


@pytest.mark.parametrize("available", [True, False])
def test_hires_fix_runs_before_detailers(cfg, spec, available):
    cfg["image"].update(
        hires=True,
        upscale_model="4x-AnimeSharp.safetensors",
        hires_scale=1.5,
        width=832,
        height=1216,
        face_detailer=True,
    )
    graph = build_workflow(spec, "", "", cfg, None, 42, upscale_available=available)
    kinds = [n["class_type"] for n in graph.values()]
    assert ("UpscaleModelLoader" in kinds) is available
    assert kinds.count("KSampler") == (2 if available else 1)
    if available:
        scale = next(n for n in graph.values() if n["class_type"] == "ImageScale")["inputs"]
        assert (scale["width"], scale["height"]) == (1248, 1824)
        detailer = next(n for n in graph.values() if n["class_type"] == "ShioriDetailer")
        source = graph[detailer["inputs"]["image"][0]]
        assert source["class_type"] == "VAEDecode"
        assert graph[source["inputs"]["samples"][0]]["inputs"]["denoise"] < 1


@pytest.mark.parametrize("spice", [1, 3])
def test_quality_options_and_body_pass(cfg, spec, spice):
    spec.spice = spice
    cfg["image"].update(
        pag_scale=2.5,
        extra_loras="detail.safetensors:0.7, b.safetensors",
        body_detailer=True,
        body_detector="body.onnx",
        face_detailer=True,
        hand_detailer=True,
    )
    graph = build_workflow(spec, "", "", cfg, None, 42)
    loras = [n["inputs"] for n in graph.values() if n["class_type"] == "LoraLoader"]
    assert [(lora["lora_name"], lora["strength_model"]) for lora in loras][-2:] == [
        ("detail.safetensors", 0.7),
        ("b.safetensors", 1.0),
    ]
    pag = [k for k, n in graph.items() if n["class_type"] == "PerturbedAttentionGuidance"]
    assert len(pag) == 1 and graph[pag[0]]["inputs"]["scale"] == 2.5
    # PAG only guides the first pass; detailers (and hires) use the plain model.
    base = [n for n in graph.values() if n["class_type"] == "KSampler" and n["inputs"]["denoise"] == 1.0]
    assert base[0]["inputs"]["model"] == [pag[0], 0]
    assert all(
        n["inputs"]["model"][0] != pag[0] for n in graph.values() if n["class_type"] == "ShioriDetailer"
    )
    detectors = [n["inputs"]["bbox_model"] for n in graph.values() if n["class_type"] == "ShioriDetailer"]
    assert detectors == (["body.onnx", "body.onnx"] if spice >= 2 else []) + [
        "hand_yolov8s.pt",
        "face_yolov8m.pt",
    ]
    classes = [n["inputs"]["classes"] for n in graph.values() if n["class_type"] == "ShioriDetailer"]
    assert classes[:2] == (["vagina,anus", "nipple"] if spice >= 2 else ["", ""])


def test_detail_passes_use_focused_prompts(cfg, spec):
    from shiori.image_prompt import compose_detail_prompts

    spec.spice = 3
    spec.tags = ["ball gag", "drooling", "nude"]
    cfg["image"].update(body_detailer=True, body_detector="body.onnx", face_detailer=True, hand_detailer=True)
    prompts = compose_detail_prompts(spec, cfg)
    assert "ball gag" not in prompts["genital"][0] and "mouth" in prompts["genital"][1]
    assert "pussy" not in prompts["nipple"][0] and "pussy" in prompts["nipple"][1]
    graph = build_workflow(spec, "FULL", "NEG", cfg, None, 42, detail_prompts=prompts)
    texts = {k: n["inputs"]["text"] for k, n in graph.items() if n["class_type"] == "CLIPTextEncode"}
    by_classes = {
        (n["inputs"]["bbox_model"], n["inputs"]["classes"]): texts[n["inputs"]["positive"][0]]
        for n in graph.values()
        if n["class_type"] == "ShioriDetailer"
    }
    assert by_classes[("face_yolov8m.pt", "")] == "FULL"
    assert by_classes[("body.onnx", "vagina,anus")] == prompts["genital"][0]
    assert by_classes[("body.onnx", "nipple")] == prompts["nipple"][0]
    assert by_classes[("hand_yolov8s.pt", "")] == prompts["hand"][0]


@pytest.mark.parametrize("broken", ["image", "enabled", "spice"])
async def test_configuration_and_input_failures_never_escape(cfg, broken):
    service = ImageService(cfg, FakeDB(), FakeLLM())
    if broken == "image":
        del cfg.data["image"]
    elif broken == "enabled":
        del cfg["image"]["enabled"]
    assert await service.make_photo("photo", object() if broken == "spice" else 0) is None
    assert not service.busy
    await service.shutdown()


@pytest.mark.parametrize("failure_call", [1, 2])
async def test_capability_exception_retried_next_job(cfg, failure_call):
    service = ImageService(cfg, FakeDB(), FakeLLM())
    count = 0

    async def request(method, path):
        nonlocal count
        count += 1
        if count == failure_call:
            raise RuntimeError("temporary failure")
        if path.endswith("ShioriDetailer"):
            return httpx.Response(200, json={"ShioriDetailer": {"input": {}}})
        return httpx.Response(
            200,
            json={
                "ControlNetLoader": {
                    "input": {"required": {"control_net_name": [[cfg["image"]["controlnet"]]]}}
                }
            },
        )

    service._request = request
    assert await service._check_capabilities() == (False, False)
    assert service._capabilities is None
    assert await service._check_capabilities() == (True, True)
    assert await service._check_capabilities() == (True, True)
    assert count == failure_call + 2
    await service.shutdown()


async def test_prompt_validation_body_logged(cfg, caplog):
    service = ImageService(cfg, FakeDB(), FakeLLM())
    await service._client.aclose()
    body = {"error": "invalid_prompt", "node_errors": {"7": {"errors": ["invalid sampler"]}}}
    service._client = httpx.AsyncClient(
        transport=httpx.MockTransport(lambda request: httpx.Response(400, json=body))
    )
    with pytest.raises(httpx.HTTPStatusError):
        await service._request("POST", "/prompt", json={})
    assert "node_errors" in caplog.text and "invalid sampler" in caplog.text
    await service.shutdown()


async def test_progress_deduplicates_and_detailers_advance(cfg, monkeypatch):
    service, _, _, socket = await service_with_transport(cfg, monkeypatch)
    workflow = {
        "1": {"class_type": "KSampler"},
        "2": {"class_type": "ShioriDetailer"},
        "3": {"class_type": "ShioriDetailer"},
    }
    messages = []
    for node in workflow:
        messages.append({"type": "executing", "data": {"node": node}})
        for value in (0, 0, 1, 1, 2, 2):
            # ComfyUI progress may omit the current node.
            messages.append({"type": "progress", "data": {"value": value, "max": 2}})

    async def recv():
        return json.dumps(
            messages.pop(0) if messages else {"type": "executing", "data": {"node": None, "prompt_id": "job"}}
        )

    socket.recv = recv

    async def history(prompt_id):
        if not messages:
            return {"filename": "shiori.png"}
        return None

    service._history_output = history
    reports = []

    async def report(pct, stage):
        reports.append((pct, stage))

    await service._client.aclose()

    def handle(request):
        if request.url.path == "/prompt":
            return httpx.Response(200, json={"prompt_id": "job"})
        assert request.url.path == "/view"
        return httpx.Response(200, content=png())

    service._client = httpx.AsyncClient(transport=httpx.MockTransport(handle))
    assert await service._queue_and_fetch(workflow, report) == png()
    assert all(a != b for a, b in itertools.pairwise(reports))
    detail = [pct for pct, stage in reports if stage == "detailing"]
    assert detail[0] == 85 and detail[-1] == 95
    assert len(set(detail)) >= 4
    assert [pct for pct, _ in reports] == sorted(pct for pct, _ in reports)
    await service.shutdown()


@pytest.mark.parametrize("stage", ["settings", "load", "predict"])
def test_detailer_detector_failures_return_input(monkeypatch, tmp_path, capsys, stage):
    import os

    path = Path("comfy_node/shiori_detailer/__init__.py")
    module_spec = importlib.util.spec_from_file_location("detailer_failure_test", path)
    module = importlib.util.module_from_spec(module_spec)
    module_spec.loader.exec_module(module)
    root = tmp_path / "models/ultralytics/bbox"
    root.mkdir(parents=True)
    (root / "face.pt").touch()

    def fail(*args, **kwargs):
        raise RuntimeError(stage + " broke")

    class Detector:
        def __init__(self, *args):
            if stage == "load":
                fail()

        predict = fail

    settings = SimpleNamespace(update=fail if stage == "settings" else lambda *args: None)
    real_import = __import__

    def checked_import(name, *args, **kwargs):
        if name == "ultralytics":
            assert os.environ["YOLO_AUTOINSTALL"] == "false"
            assert os.environ["YOLO_OFFLINE"] == "true"
            assert os.environ["YOLO_CONFIG_DIR"].endswith("shiori/ultralytics")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr("builtins.__import__", checked_import)
    monkeypatch.setitem(sys.modules, "ultralytics", SimpleNamespace(YOLO=Detector, settings=settings))
    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace())
    monkeypatch.setitem(sys.modules, "folder_paths", SimpleNamespace(models_dir=str(tmp_path / "models")))
    utils = SimpleNamespace()
    monkeypatch.setitem(sys.modules, "comfy", SimpleNamespace(utils=utils))
    monkeypatch.setitem(sys.modules, "comfy.utils", utils)
    monkeypatch.setitem(sys.modules, "nodes", SimpleNamespace())
    import numpy as np

    class FakeImage:
        shape = (1, 2, 2, 3)

        def clone(self):
            return self

        def __getitem__(self, key):
            return SimpleNamespace(
                detach=lambda: SimpleNamespace(cpu=lambda: SimpleNamespace(numpy=lambda: np.zeros((2, 2, 3))))
            )

    image = FakeImage()
    assert module.ShioriDetailer().detail(image, None, None, [], [], "face.pt", 1) == (image,)
    assert "warning" in capsys.readouterr().out


def test_character_lora_strength_and_clip_chain(cfg, spec):
    cfg["image"].update(lora="character.safetensors", lora_strength=1.0)
    graph = build_workflow(spec, "positive", "negative", cfg, None, 42)
    key, lora = next((key, node) for key, node in graph.items() if node["class_type"] == "LoraLoader")
    assert lora["inputs"]["lora_name"] == "character.safetensors"
    assert lora["inputs"]["strength_model"] == lora["inputs"]["strength_clip"] == 1.0
    clip = next(node for node in graph.values() if node["class_type"] == "CLIPSetLastLayer")
    model = next(node for node in graph.values() if node["class_type"] == "RescaleCFG")
    assert clip["inputs"]["clip"] == [key, 1]
    assert model["inputs"]["model"] == [key, 0]


async def test_mood_portraits_are_drawn_once_from_the_avatar(cfg, monkeypatch):
    from shiori.roleplay import EXPRESSIONS

    service, db, calls, _ = await service_with_transport(cfg, monkeypatch)
    cfg["image"]["enabled"] = True
    assert await service.ensure_mood_portraits() == 0  # nothing to start from without an avatar
    (cfg.home_dir / "avatar.png").write_bytes(png())
    count = len(db.rows)
    drawn = await service.ensure_mood_portraits()
    moods = cfg.home_dir / "moods"
    assert drawn == len(EXPRESSIONS) - 1
    assert {p.stem for p in moods.glob("*.png")} == set(EXPRESSIONS) - {"avatar"}
    assert len(db.rows) == count  # portraits never land in her gallery
    uploads = [c for c in calls if c.url.path == "/upload/image"]
    assert len(uploads) == drawn  # every portrait starts from the avatar
    assert await service.ensure_mood_portraits() == 0
    await service.shutdown()


async def test_mood_portraits_respect_the_spice_cap(cfg, monkeypatch):
    service, db, _, _ = await service_with_transport(cfg, monkeypatch)
    cfg["image"]["enabled"] = True
    (cfg.home_dir / "avatar.png").write_bytes(png())
    db.crisis = float("inf")  # crisis mode: nothing above spice 0
    await service.ensure_mood_portraits()
    names = {p.stem for p in (cfg.home_dir / "moods").glob("*.png")}
    assert "happy" in names and not {"flirty", "heated"} & names
    await service.shutdown()


async def test_missing_comfyui_is_one_clear_log_line(cfg, monkeypatch, caplog):
    import logging

    service, db, _calls, _ = await service_with_transport(cfg, monkeypatch)
    service._alive = AsyncMock(return_value=False)
    spawn = AsyncMock()
    monkeypatch.setattr(imagegen.asyncio, "create_subprocess_exec", spawn)
    with pytest.raises(imagegen.ComfyUnavailable, match="README"):
        await service._ensure_comfy()
    spawn.assert_not_awaited()
    with caplog.at_level(logging.ERROR, logger="shiori.imagegen"):
        assert await service.make_photo("portrait", 0) is None
    record = next(r for r in caplog.records if "photo generation failed" in r.getMessage())
    assert ".venv/bin/python is missing" in record.getMessage() and record.exc_info is None
    assert not db.rows
    await service.shutdown()


async def test_freeing_memory_of_a_comfyui_that_is_not_running_is_quiet(cfg, monkeypatch, caplog):
    import logging

    service, *_ = await service_with_transport(cfg, monkeypatch)

    def refuse(request):
        raise httpx.ConnectError("refused", request=request)

    await service._client.aclose()
    service._client = httpx.AsyncClient(transport=httpx.MockTransport(refuse))
    with caplog.at_level(logging.WARNING, logger="shiori.imagegen"):
        await service._release_gpu()
    assert not [r for r in caplog.records if "memory release" in r.getMessage()]
    await service.shutdown()
