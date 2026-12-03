"""Model catalog, hardware detection and downloads.

Everything the model picker (``/models`` in the TUI, ``shiori models`` on the command
line) needs lives here:

* ``TEXT_MODELS`` and ``IMAGE_MODELS``: the curated catalog. Adding a model is one entry.
* ``PRESETS``: one-click sets of models for low-end and high-end machines.
* ``detect_hardware`` / ``recommend_preset``: pick a preset from the GPU and RAM.
* ``Ollama``: list and pull language models through Ollama's HTTP API.
* ``download_file``: fetch image models (Hugging Face) into ComfyUI's model folders.

Any Ollama model name works, not only catalog entries: ``shiori models set chat
<name>`` or the "custom" field in the picker accepts whatever ``ollama pull`` accepts.
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import shutil
from collections.abc import AsyncIterator, Awaitable, Callable
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import httpx
import psutil

log = logging.getLogger("shiori.models")

# Roles a language model can fill. The writer may stay empty (falls back to chat).
ROLES = ("chat", "helper", "vision", "embed", "writer")
ROLE_HELP = {
    "chat": "talks to you; the biggest model you can fit on the GPU",
    "helper": "background chores (mood, memory, photo tags); small, runs on CPU",
    "vision": "looks at images you share and at your screen; small, needs vision support",
    "embed": "turns memories into vectors for recall",
    "writer": "writes role-play characters; empty uses the chat model",
}


@dataclass(frozen=True)
class TextModel:
    """One language model Shiori knows how to use."""

    name: str  # exact Ollama name, as passed to `ollama pull`
    label: str
    roles: tuple[str, ...]
    size_gb: float  # download size
    vram_gb: float  # rough VRAM with the default context; 0 for CPU models
    note: str = ""


@dataclass(frozen=True)
class ImageModel:
    """One file that goes into a ComfyUI model folder."""

    filename: str
    label: str
    folder: str  # relative to ComfyUI/models
    url: str  # direct download, empty when the file needs a manual download
    size_gb: float
    kind: str = "checkpoint"  # checkpoint, controlnet, upscaler, detector, lora
    censored: bool | None = None  # only meaningful for checkpoints
    note: str = ""
    # Checkpoint-specific quality tags; empty keeps persona/appearance.toml's.
    quality: str = ""


HF = "https://huggingface.co"

TEXT_MODELS: tuple[TextModel, ...] = (
    TextModel(
        "hf.co/bartowski/TheDrummer_Rocinante-X-12B-v1-GGUF:Q4_K_M",
        "Rocinante-X 12B",
        ("chat",),
        7.5,
        10,
        "Mistral Nemo role-play tune. Stays in character, fast on 12 GB.",
    ),
    TextModel(
        "hf.co/mradermacher/MN-12B-Mag-Mell-R1-GGUF:Q4_K_M",
        "Mag-Mell 12B",
        ("chat",),
        7.5,
        10,
        "Another Nemo tune; more creative, a little less steady.",
    ),
    TextModel(
        "hf.co/bartowski/TheDrummer_Cydonia-24B-v4.3-GGUF:Q4_K_M",
        "Cydonia 24B",
        ("chat",),
        14.3,
        18,
        "Best writing of the set. Needs 16 GB or more to be quick.",
    ),
    TextModel(
        "hf.co/bartowski/L3-8B-Stheno-v3.2-GGUF:Q4_K_M",
        "Stheno 8B",
        ("chat",),
        4.9,
        6.5,
        "Llama 3 role-play tune that fits 8 GB cards.",
    ),
    TextModel("gemma3:4b", "Gemma 3 4B", ("chat", "vision"), 3.3, 4.5, "Runs on almost anything."),
    TextModel(
        "hf.co/HauhauCS/Gemma4-12B-QAT-Uncensored-HauhauCS-Balanced:Q4_K_M",
        "Gemma 4 12B Uncensored",
        ("writer",),
        7.4,
        10,
        "Follows the writing format well; loaded only while writing characters.",
    ),
    TextModel("qwen3.5:2b", "Qwen 3.5 2B", ("helper", "vision"), 2.7, 0, "Small, sees images, fine on CPU."),
    TextModel("qwen3.5:0.8b", "Qwen 3.5 0.8B", ("helper", "vision"), 1.0, 0, "For machines with little RAM."),
    TextModel("nomic-embed-text", "Nomic Embed", ("embed",), 0.3, 0, "Standard embedding model."),
)

IMAGE_MODELS: tuple[ImageModel, ...] = (
    ImageModel(
        "waiNSFWIllustrious_v140.safetensors",
        "WAI-Illustrious v14 (uncensored)",
        "checkpoints",
        f"{HF}/Ine007/waiNSFWIllustrious_v140/resolve/main/waiNSFWIllustrious_v140.safetensors",
        6.9,
        censored=False,
        note="Illustrious anime model, no content filtering. Best results with the pose ControlNet.",
    ),
    ImageModel(
        "animagine-xl-4.0-opt.safetensors",
        "Animagine XL 4.0 Opt (censored)",
        "checkpoints",
        f"{HF}/cagliostrolab/animagine-xl-4.0/resolve/main/animagine-xl-4.0-opt.safetensors",
        6.9,
        censored=True,
        note="SFW-leaning anime model. Shiori's spice cap still applies on top.",
        quality="masterpiece, high score, great score, absurdres",
    ),
    ImageModel(
        "NoobAI-XL-v1.1.safetensors",
        "NoobAI-XL v1.1",
        "checkpoints",
        f"{HF}/Laxhar/noobai-XL-1.1/resolve/main/NoobAI-XL-v1.1.safetensors",
        7.1,
        censored=False,
        note="Base model of the pose ControlNet; flatter style than WAI.",
    ),
    ImageModel(
        "noob_openpose.safetensors",
        "NoobAI OpenPose ControlNet",
        "controlnet",
        f"{HF}/Laxhar/noob_openpose/resolve/main/openpose_pre.safetensors",
        2.5,
        kind="controlnet",
        note="Steers poses from the skeletons in assets/poses.",
    ),
    ImageModel(
        "4x-AnimeSharp.pth",
        "4x-AnimeSharp upscaler",
        "upscale_models",
        f"{HF}/Kim2091/AnimeSharp/resolve/main/4x-AnimeSharp.pth",
        0.07,
        kind="upscaler",
        note="Used by the hires pass.",
    ),
    ImageModel(
        "face_yolov8m.pt",
        "Face detector (YOLOv8m)",
        "ultralytics/bbox",
        f"{HF}/Bingsu/adetailer/resolve/main/face_yolov8m.pt",
        0.05,
        kind="detector",
        note="Finds faces for the face detailer.",
    ),
    ImageModel(
        "hand_yolov8s.pt",
        "Hand detector (YOLOv8s)",
        "ultralytics/bbox",
        f"{HF}/Bingsu/adetailer/resolve/main/hand_yolov8s.pt",
        0.02,
        kind="detector",
        note="Finds hands for the hand detailer.",
    ),
)


@dataclass(frozen=True)
class Preset:
    """A one-click model set. ``models`` and ``image`` map config keys to values."""

    key: str
    label: str
    summary: str
    min_vram_gb: float
    models: dict[str, Any]
    image: dict[str, Any]
    # Checkpoint per content choice.
    checkpoints: dict[str, str] = field(default_factory=dict)


_IMAGE_SUPPORT = ("noob_openpose.safetensors", "4x-AnimeSharp.pth", "face_yolov8m.pt", "hand_yolov8s.pt")
_CHECKPOINTS = {
    "censored": "animagine-xl-4.0-opt.safetensors",
    "uncensored": "waiNSFWIllustrious_v140.safetensors",
}

PRESETS: dict[str, Preset] = {
    "low": Preset(
        "low",
        "Low end",
        "6-8 GB VRAM or a laptop GPU. Stheno 8B for chat, faster photos without the hires pass.",
        6,
        models={
            "chat": "hf.co/bartowski/L3-8B-Stheno-v3.2-GGUF:Q4_K_M",
            "helper": "qwen3.5:2b",
            "vision": "qwen3.5:2b",
            "embed": "nomic-embed-text",
            "writer": "",
            "chat_ctx": 8192,
        },
        image={"hires": False, "steps": 24, "pag_scale": 0.0, "hand_detailer": False},
        checkpoints=_CHECKPOINTS,
    ),
    "high": Preset(
        "high",
        "High end",
        "12 GB VRAM or more. Rocinante-X 12B for chat, a separate writer, full photo pipeline.",
        11,
        models={
            "chat": "hf.co/bartowski/TheDrummer_Rocinante-X-12B-v1-GGUF:Q4_K_M",
            "helper": "qwen3.5:2b",
            "vision": "qwen3.5:2b",
            "embed": "nomic-embed-text",
            "writer": "hf.co/HauhauCS/Gemma4-12B-QAT-Uncensored-HauhauCS-Balanced:Q4_K_M",
            "chat_ctx": 16384,
        },
        image={"hires": True, "steps": 28, "pag_scale": 2.5, "hand_detailer": True},
        checkpoints=_CHECKPOINTS,
    ),
}


def text_model(name: str) -> TextModel | None:
    return next((m for m in TEXT_MODELS if m.name == name), None)


def image_model(filename: str) -> ImageModel | None:
    return next((m for m in IMAGE_MODELS if m.filename == filename), None)


def preset_files(preset: Preset, content: str) -> tuple[list[str], list[str]]:
    """The Ollama names and ComfyUI files a preset needs, for one content choice."""
    names = [v for k, v in preset.models.items() if k in ROLES and v]
    return list(dict.fromkeys(names)), [preset.checkpoints[content], *_IMAGE_SUPPORT]


def apply_preset(cfg: Any, preset: Preset, content: str) -> None:
    """Write a preset's models and image settings into the user's config."""
    if content not in preset.checkpoints:
        raise ValueError("content must be 'censored' or 'uncensored'")
    for key, value in preset.models.items():
        cfg.set("models", key, value)
    for key, value in preset.image.items():
        cfg.set("image", key, value)
    cfg.set("image", "checkpoint", preset.checkpoints[content])


# ---- hardware -----------------------------------------------------------------


@dataclass
class Hardware:
    gpu: str = ""
    vram_gb: float = 0.0
    ram_gb: float = 0.0
    disk_free_gb: float = 0.0

    def to_wire(self) -> dict:
        return asdict(self)


def _nvidia() -> tuple[str, float]:
    if not shutil.which("nvidia-smi"):
        return "", 0.0
    import subprocess

    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader,nounits"],
            capture_output=True,
            text=True,
            timeout=5,
            check=True,
        ).stdout
    except (OSError, subprocess.SubprocessError):
        return "", 0.0
    best = ("", 0.0)
    for line in out.strip().splitlines():
        name, _, mib = line.rpartition(",")
        try:
            vram = float(mib) / 1024
        except ValueError:
            continue
        if vram > best[1]:
            best = (name.strip(), vram)
    return best


def _amd() -> tuple[str, float]:
    """AMD cards expose total VRAM in sysfs, no tools needed."""
    best = ("", 0.0)
    for path in Path("/sys/class/drm").glob("card*/device/mem_info_vram_total"):
        try:
            vram = int(path.read_text()) / 1024**3
        except (OSError, ValueError):
            continue
        if vram > best[1]:
            best = ("AMD GPU", vram)
    return best


def detect_hardware(disk_path: Path | None = None) -> Hardware:
    gpu, vram = max(_nvidia(), _amd(), key=lambda item: item[1])
    target = disk_path if disk_path and disk_path.exists() else Path.home()
    return Hardware(
        gpu=gpu,
        vram_gb=round(vram, 1),
        ram_gb=round(psutil.virtual_memory().total / 1024**3, 1),
        disk_free_gb=round(shutil.disk_usage(target).free / 1024**3, 1),
    )


def recommend_preset(hardware: Hardware) -> Preset:
    return PRESETS["high"] if hardware.vram_gb >= PRESETS["high"].min_vram_gb else PRESETS["low"]


# ---- Ollama -------------------------------------------------------------------

Progress = Callable[[float, str], Awaitable[None]]


class Ollama:
    """The few Ollama endpoints the picker needs."""

    def __init__(self, url: str, client: httpx.AsyncClient | None = None) -> None:
        self.url = url.rstrip("/")
        self.client = client or httpx.AsyncClient(timeout=httpx.Timeout(30.0, connect=5.0), trust_env=False)

    async def installed(self) -> dict[str, float]:
        """Installed model names mapped to their size in GB."""
        response = await self.client.get(self.url + "/api/tags")
        response.raise_for_status()
        return {m["name"]: round(m.get("size", 0) / 1e9, 1) for m in response.json().get("models", [])}

    async def pull(self, name: str, progress: Progress | None = None) -> None:
        """Pull one model, reporting 0..1 progress; raises RuntimeError on failure."""
        async for event in self._stream("/api/pull", {"model": name, "stream": True}):
            if error := event.get("error"):
                raise RuntimeError(f"ollama pull {name}: {error}")
            if progress is not None:
                total, done = event.get("total") or 0, event.get("completed") or 0
                await progress(done / total if total else 0.0, event.get("status", ""))

    async def _stream(self, path: str, payload: dict) -> AsyncIterator[dict]:
        timeout = httpx.Timeout(None, connect=5.0)
        async with self.client.stream("POST", self.url + path, json=payload, timeout=timeout) as response:
            if response.status_code >= 400:
                body = (await response.aread()).decode(errors="replace")
                raise RuntimeError(f"ollama {path} {response.status_code}: {body[:300]}")
            async for line in response.aiter_lines():
                if line.strip():
                    yield json.loads(line)

    async def close(self) -> None:
        await self.client.aclose()


# ---- ComfyUI files --------------------------------------------------------------


def comfy_file(comfy_dir: Path, model: ImageModel) -> Path:
    return comfy_dir / "models" / model.folder / model.filename


def installed_image_files(comfy_dir: Path) -> set[str]:
    """Catalog filenames already present in ComfyUI's model folders."""
    return {m.filename for m in IMAGE_MODELS if comfy_file(comfy_dir, m).is_file()}


def local_files(comfy_dir: Path, folder: str) -> list[str]:
    """Every model file in one ComfyUI folder, catalog or not (for LoRAs and custom checkpoints)."""
    root = comfy_dir / "models" / folder
    suffixes = {".safetensors", ".ckpt", ".pt", ".pth", ".onnx"}
    if not root.is_dir():
        return []
    return sorted(str(p.relative_to(root)) for p in root.rglob("*") if p.suffix in suffixes and p.is_file())


async def download_file(
    url: str,
    target: Path,
    progress: Progress | None = None,
    *,
    client: httpx.AsyncClient | None = None,
) -> Path:
    """Stream a download to ``target`` atomically, resuming a partial ``.part`` file."""
    target.parent.mkdir(parents=True, exist_ok=True)
    partial = target.with_name(target.name + ".part")
    headers = {"User-Agent": "shiori"}
    if token := os.environ.get("HF_TOKEN"):
        headers["Authorization"] = f"Bearer {token}"
    offset = partial.stat().st_size if partial.exists() else 0
    if offset:
        headers["Range"] = f"bytes={offset}-"
    own = client is None
    client = client or httpx.AsyncClient(follow_redirects=True, trust_env=True)
    try:
        timeout = httpx.Timeout(60.0, connect=10.0)
        async with client.stream("GET", url, headers=headers, timeout=timeout) as response:
            if response.status_code in (401, 403):
                raise RuntimeError(
                    f"{url} needs a Hugging Face login: accept the model's terms on its page, "
                    "then set HF_TOKEN and retry"
                )
            response.raise_for_status()
            if response.status_code != 206:  # the server ignored Range: start over
                offset = 0
            total = offset + int(response.headers.get("content-length", 0))
            done = offset
            with partial.open("ab" if offset else "wb") as stream:
                async for chunk in response.aiter_bytes(1 << 20):
                    await asyncio.to_thread(stream.write, chunk)
                    done += len(chunk)
                    if progress is not None:
                        await progress(done / total if total else 0.0, f"{done / 1e9:.2f} GB")
        partial.replace(target)
        return target
    finally:
        if own:
            await client.aclose()
