"""Daemon side of the model picker: catalog state, assignments and background downloads.

Socket operations (all reply with a ``models`` event, see ``ModelService.state``):

  models_list                     what is installed, assigned and recommended
  models_assign  role, name       use an Ollama model for chat/helper/vision/embed/writer
  models_image   key, name        use a ComfyUI file for checkpoint/lora/controlnet/upscale_model
  models_preset  preset, content  apply "low"/"high" with "censored"/"uncensored" photos
  models_get     names, files     pull Ollama models and download ComfyUI files
  models_cancel                   stop the running download

Downloads run one at a time in the background and broadcast
``{"ev": "models_progress", "item": ..., "pct": 0..100, "status": ...}``, then a fresh
``models`` event when they finish (or ``models_error`` if one fails).
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
from collections.abc import Awaitable, Callable
from dataclasses import asdict
from pathlib import Path
from typing import Any

from . import models

log = logging.getLogger("shiori.model_service")

# Image config keys the picker may change, mapped to their ComfyUI model folder.
IMAGE_KEYS = {
    "checkpoint": "checkpoints",
    "lora": "loras",
    "controlnet": "controlnet",
    "upscale_model": "upscale_models",
}


class ModelService:
    def __init__(self, cfg: Any, broadcast: Callable[[dict], Awaitable[None]]) -> None:
        self.cfg = cfg
        self.broadcast = broadcast
        self._job: asyncio.Task | None = None
        self._hardware: models.Hardware | None = None

    @property
    def comfy_dir(self) -> Path:
        return Path(self.cfg["image"]["comfy_dir"]).expanduser()

    @property
    def busy(self) -> bool:
        return self._job is not None and not self._job.done()

    async def missing(self) -> dict:
        """Which configured Ollama models are not downloaded, or why that is unknown.

        Sent with the welcome so a fresh install says what to do instead of staying silent.
        """
        ollama = models.Ollama(self.cfg["models"]["ollama_url"])
        try:
            installed = await asyncio.wait_for(ollama.installed(), 3)
        except Exception:
            return {"ollama_down": True, "names": [], "labels": []}
        finally:
            await ollama.close()
        wanted = {self.cfg["models"].get(role, "") for role in models.ROLES} - {""}
        names = sorted(n for n in wanted if n not in installed and f"{n}:latest" not in installed)
        labels = {m.name: m.label for m in models.TEXT_MODELS}
        return {"ollama_down": False, "names": names, "labels": [labels.get(n, n) for n in names]}

    async def state(self) -> dict:
        """Everything the picker shows, in one event."""
        if self._hardware is None:
            self._hardware = await asyncio.to_thread(models.detect_hardware, self.comfy_dir)
        ollama = models.Ollama(self.cfg["models"]["ollama_url"])
        try:
            installed, ollama_error = await ollama.installed(), ""
        except Exception as exc:  # Ollama down is a normal state for the picker to show
            installed, ollama_error = {}, f"Ollama is not reachable: {exc}"
        finally:
            await ollama.close()
        files = await asyncio.to_thread(models.installed_image_files, self.comfy_dir)
        local = {
            key: await asyncio.to_thread(models.local_files, self.comfy_dir, folder)
            for key, folder in IMAGE_KEYS.items()
        }
        return {
            "ev": "models",
            "hardware": self._hardware.to_wire(),
            "recommended": models.recommend_preset(self._hardware).key,
            "presets": [
                asdict(p)
                | {"needs": dict(zip(("names", "files"), models.preset_files(p, "censored"), strict=True))}
                for p in models.PRESETS.values()
            ],
            "roles": {role: self.cfg["models"].get(role, "") for role in models.ROLES},
            "role_help": models.ROLE_HELP,
            "text_models": [asdict(m) for m in models.TEXT_MODELS],
            "image_models": [asdict(m) for m in models.IMAGE_MODELS],
            "installed": installed,
            "installed_files": sorted(files),
            "local_files": local,
            "image": {key: self.cfg["image"].get(key, "") for key in IMAGE_KEYS},
            "comfy_dir": str(self.comfy_dir),
            "ollama_error": ollama_error,
            "busy": self.busy,
        }

    def assign(self, role: str, name: str) -> None:
        if role not in models.ROLES:
            raise ValueError(f"unknown model role: {role}")
        name = name.strip()
        if not name and role != "writer":
            raise ValueError("model name must not be empty")
        self.cfg.set("models", role, name)

    def assign_image(self, key: str, name: str) -> None:
        if key not in IMAGE_KEYS:
            raise ValueError(f"unknown image model key: {key}")
        name = name.strip()
        if name.startswith("/") or ".." in Path(name).parts:
            raise ValueError("model file must stay inside its ComfyUI folder")
        if not name and key != "lora":
            raise ValueError("model file must not be empty")
        self.cfg.set("image", key, name)

    def apply_preset(self, key: str, content: str) -> models.Preset:
        preset = models.PRESETS.get(key)
        if preset is None:
            raise ValueError(f"unknown preset: {key}")
        models.apply_preset(self.cfg, preset, content)
        return preset

    def start(self, names: list[str], files: list[str]) -> None:
        """Pull Ollama models and download catalog files in the background."""
        if self.busy:
            raise ValueError("a download is already running")
        unknown = [f for f in files if models.image_model(f) is None]
        if unknown:
            raise ValueError(f"not in the catalog: {', '.join(unknown)}")
        if not names and not files:
            raise ValueError("nothing to download")
        self._job = asyncio.create_task(self._run(names, files), name="shiori-model-download")

    async def cancel(self) -> None:
        if self._job is not None:
            self._job.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await self._job

    async def _run(self, names: list[str], files: list[str]) -> None:
        item = ""
        ollama = models.Ollama(self.cfg["models"]["ollama_url"])

        def reporter(label: str) -> Callable[[float, str], Awaitable[None]]:
            last = -1

            async def progress(fraction: float, status: str) -> None:
                nonlocal last
                pct = int(fraction * 100)
                if pct != last:  # one event per percent keeps the socket quiet
                    last = pct
                    await self.broadcast(
                        {"ev": "models_progress", "item": label, "pct": pct, "status": status}
                    )

            return progress

        try:
            for item in names:
                await ollama.pull(item, reporter(item))
            for item in files:
                model = models.image_model(item)
                assert model is not None  # checked in start()
                if not model.url:
                    raise RuntimeError(f"{model.label} needs a manual download")
                target = models.comfy_file(self.comfy_dir, model)
                if not target.is_file():
                    await models.download_file(model.url, target, reporter(item))
            await self.broadcast(await self.state())
        except asyncio.CancelledError:
            await self.broadcast({"ev": "models_error", "item": item, "message": "cancelled"})
            raise
        except Exception as exc:
            log.exception("model download failed")
            await self.broadcast({"ev": "models_error", "item": item, "message": str(exc)})
        finally:
            await ollama.close()
