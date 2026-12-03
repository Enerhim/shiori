"""Local ComfyUI workflow construction, GPU arbitration, and gallery storage."""

from __future__ import annotations

import asyncio
import contextlib
import io
import json
import logging
import shutil
import time
import uuid
from collections.abc import Awaitable, Callable
from dataclasses import asdict
from datetime import datetime
from pathlib import Path
from typing import Any
from urllib.parse import urlencode, urlsplit

import httpx
import websockets
from PIL import Image

from . import config, safety
from .image_prompt import ImageSpec, compose_detail_prompts, compose_prompt, plan_image, split_tags
from .llm import missing_model

log = logging.getLogger("shiori.imagegen")
Progress = Callable[[int, str], Awaitable[None]]
BatchProgress = Callable[[int, int, int, str | None], Awaitable[None]]


def combo_options(spec: list) -> list[str]:
    """Choices of a ComfyUI combo input: old style [[...]] or new style ["COMBO", {"options": [...]}]."""
    if spec and spec[0] == "COMBO":
        return list(spec[1].get("options", [])) if len(spec) > 1 else []
    return list(spec[0]) if spec and isinstance(spec[0], list) else []


def dimensions(spec: ImageSpec, cfg: Any) -> tuple[int, int]:
    """Use configured dimensions, ordered by orientation and aligned to eight."""
    short, long = sorted(max(64, int(cfg["image"][k]) // 8 * 8) for k in ("width", "height"))
    if spec.orientation == "square":
        return short, short
    return (long, short) if spec.orientation == "landscape" else (short, long)


def build_workflow(
    spec: ImageSpec,
    positive: str,
    negative: str,
    cfg: Any,
    pose_filename: str | None,
    seed: int,
    *,
    detailer_available: bool = True,
    controlnet_available: bool = True,
    upscale_available: bool = False,
    detail_prompts: dict[str, tuple[str, str]] | None = None,
    base_filename: str | None = None,
    denoise: float = 1.0,
    lora: bool = True,
) -> dict:
    """Build a classic ComfyUI API graph with capability-gated optional branches."""
    c = cfg["image"]
    graph: dict[str, dict] = {}

    def node(kind: str, **inputs: Any) -> str:
        key = str(len(graph) + 1)
        graph[key] = {"class_type": kind, "inputs": inputs}
        return key

    checkpoint = node("CheckpointLoaderSimple", ckpt_name=c["checkpoint"])
    model, clip, vae = [checkpoint, 0], [checkpoint, 1], [checkpoint, 2]
    if lora and c.get("lora"):
        lora_node = node(
            "LoraLoader",
            model=model,
            clip=clip,
            lora_name=c["lora"],
            strength_model=c["lora_strength"],
            strength_clip=c["lora_strength"],
        )
        model, clip = [lora_node, 0], [lora_node, 1]
    # Quality LoRAs, "file.safetensors:0.8, other.safetensors:0.5".
    for item in str(c.get("extra_loras", "") or "").split(","):
        name, _, weight = item.strip().partition(":")
        if name:
            extra = node(
                "LoraLoader",
                model=model,
                clip=clip,
                lora_name=name,
                strength_model=float(weight or 1),
                strength_clip=float(weight or 1),
            )
            model, clip = [extra, 0], [extra, 1]
    if int(c.get("clip_skip", 1)) > 1:
        clip = [node("CLIPSetLastLayer", clip=clip, stop_at_clip_layer=-int(c["clip_skip"])), 0]
    if float(c.get("rescale_cfg", 0)) > 0:
        model = [node("RescaleCFG", model=model, multiplier=float(c["rescale_cfg"])), 0]
    base_model = model
    if float(c.get("pag_scale", 0)) > 0:
        # Perturbed-attention guidance: sharper structure and fewer melted details. Only the first pass
        # needs it (it decides composition); hires and detailer passes skip its extra model call.
        base_model = [node("PerturbedAttentionGuidance", model=model, scale=float(c["pag_scale"])), 0]
    pos, neg = (
        [node("CLIPTextEncode", text=positive, clip=clip), 0],
        [node("CLIPTextEncode", text=negative, clip=clip), 0],
    )
    if pose_filename and c.get("controlnet") and controlnet_available:
        control = node("ControlNetLoader", control_net_name=c["controlnet"])
        pose = node("LoadImage", image=pose_filename)
        apply = node(
            "ControlNetApplyAdvanced",
            positive=pos,
            negative=neg,
            control_net=[control, 0],
            image=[pose, 0],
            strength=c["controlnet_strength"],
            start_percent=0.0,
            end_percent=c["controlnet_end"],
            vae=vae,
        )
        pos, neg = [apply, 0], [apply, 1]
    width, height = dimensions(spec, cfg)
    if base_filename:
        base = node("LoadImage", image=base_filename)
        latent = node("VAEEncode", pixels=[base, 0], vae=vae)
    else:
        latent = node("EmptyLatentImage", width=width, height=height, batch_size=1)
    sample = node(
        "KSampler",
        model=base_model,
        positive=pos,
        negative=neg,
        latent_image=[latent, 0],
        seed=seed,
        steps=c["steps"],
        cfg=c["cfg"],
        sampler_name=c["sampler"],
        scheduler=c["scheduler"],
        denoise=max(0.0, min(1.0, denoise)),
    )
    image = [node("VAEDecode", samples=[sample, 0], vae=vae), 0]
    if c.get("hires") and upscale_available:
        # Hires fix, the usual Illustrious/NoobAI recipe: upscale with an anime ESRGAN model, scale to
        # hires_scale of the base size, then re-sample lightly so detail is redrawn rather than stretched.
        upscaler = node("UpscaleModelLoader", model_name=c["upscale_model"])
        big = node("ImageUpscaleWithModel", upscale_model=[upscaler, 0], image=image)
        scale = float(c.get("hires_scale", 1.5))
        sized = node(
            "ImageScale",
            image=[big, 0],
            upscale_method="lanczos",
            width=int(width * scale) // 8 * 8,
            height=int(height * scale) // 8 * 8,
            crop="disabled",
        )
        encoded = node("VAEEncode", pixels=[sized, 0], vae=vae)
        refined = node(
            "KSampler",
            model=model,
            positive=pos,
            negative=neg,
            latent_image=[encoded, 0],
            seed=seed + 1,
            steps=int(c.get("hires_steps", 14)),
            cfg=float(c.get("hires_cfg") or c["cfg"]),
            sampler_name=c.get("hires_sampler") or c["sampler"],
            scheduler=c.get("hires_scheduler") or c["scheduler"],
            denoise=float(c.get("hires_denoise", 0.4)),
        )
        image = [node("VAEDecode", samples=[refined, 0], vae=vae), 0]
    body = int(spec.spice) >= 2 and c.get("body_detailer")
    passes = (
        # kind, enabled, detector, classes, denoise, max detections, min crop, detect size, padding
        (
            "genital",
            body,
            c.get("body_detector", ""),
            "vagina,anus",
            float(c.get("body_denoise", 0.3)),
            2,
            int(c.get("body_min_crop", 384)),
            1280,
            2.2,
        ),
        (
            "nipple",
            body,
            c.get("body_detector", ""),
            "nipple",
            float(c.get("body_denoise", 0.3)),
            2,
            int(c.get("body_min_crop", 384)),
            1280,
            2.2,
        ),
        (
            "hand",
            c.get("hand_detailer"),
            "hand_yolov8s.pt",
            "",
            float(c.get("hand_denoise", 0.35)),
            2,
            0,
            640,
            1.6,
        ),
        ("face", c.get("face_detailer"), "face_yolov8m.pt", "", c["detailer_denoise"], 4, 0, 640, 1.6),
    )
    detail_conditioning: dict[str, tuple[list, list]] = {}
    for kind, enabled, bbox, classes, denoise, max_det, min_crop, detect, padding in passes:
        if enabled and bbox and detailer_available:
            dpos, dneg = pos, neg
            if detail_prompts and kind in detail_prompts:
                if kind not in detail_conditioning:
                    text_pos, text_neg = detail_prompts[kind]
                    detail_conditioning[kind] = (
                        [node("CLIPTextEncode", text=text_pos, clip=clip), 0],
                        [node("CLIPTextEncode", text=text_neg, clip=clip), 0],
                    )
                dpos, dneg = detail_conditioning[kind]
            image = [
                node(
                    "ShioriDetailer",
                    image=image,
                    model=model,
                    vae=vae,
                    positive=dpos,
                    negative=dneg,
                    bbox_model=bbox,
                    seed=seed,
                    steps=max(12, round(c["steps"] * 0.7)),
                    cfg=c["cfg"],
                    sampler_name=c.get("detailer_sampler") or c["sampler"],
                    scheduler=c.get("detailer_scheduler") or c["scheduler"],
                    denoise=denoise,
                    confidence=float(c.get("body_confidence", 0.45))
                    if kind in ("nipple", "genital")
                    else 0.35,
                    padding=padding,
                    guide_size=int(c.get("detailer_guide", 1024)),
                    feather=24,
                    max_detections=max_det,
                    classes=classes,
                    min_crop=min_crop,
                    detect_size=detect,
                ),
                0,
            ]
    node("SaveImage", images=image, filename_prefix="shiori/shiori")
    return graph


class ComfyUnavailable(RuntimeError):
    """ComfyUI is not installed where the config says; a setup problem, not a crash."""


def _setup_problem(exc: BaseException) -> str | None:
    """A one-line reason for failures the user fixes with setup, else None."""
    if isinstance(exc, ComfyUnavailable):
        return str(exc)
    if name := missing_model(exc):
        return f"model {name} is not downloaded; run `shiori setup` or open /models"
    return None


class ImageService:
    """Own image jobs and only the ComfyUI subprocess this service starts."""

    def __init__(self, cfg: Any, db: Any, llm: Any):
        self.cfg, self.db, self.llm = cfg, db, llm
        self.url = str(cfg["image"]["comfy_url"]).rstrip("/")
        parsed = urlsplit(self.url)
        if (
            parsed.scheme != "http"
            or parsed.hostname != "127.0.0.1"
            or parsed.username
            or parsed.password
            or parsed.path
            or parsed.query
            or parsed.fragment
        ):
            raise ValueError("ComfyUI URL must be http://127.0.0.1:<port>")
        self._port = parsed.port or 80
        self._client = httpx.AsyncClient(
            timeout=httpx.Timeout(15, connect=3), trust_env=False, follow_redirects=False
        )
        self._process: asyncio.subprocess.Process | None = None
        self._idle_task: asyncio.Task | None = None
        self._job_lock = asyncio.Lock()
        self._job_waiting = 0
        self._job_owner: asyncio.Task | None = None
        self._reload_tasks: set[asyncio.Task] = set()
        self._pending = 0
        self._closed = False
        self._last_job = time.monotonic()
        # Set by the chat engine: is a chat turn waiting for the GPU, and how to let it run.
        self.chat_pending: Callable[[], bool] = lambda: False
        self.yield_to_chat: Callable[[], Awaitable[None]] | None = None
        self._capabilities: tuple[bool, bool] | None = None
        self._upscale: bool | None = None

    @property
    def busy(self) -> bool:
        return self._pending > 0

    async def _request(self, method: str, path: str, **kwargs: Any) -> httpx.Response:
        response = await self._client.request(method, self.url + path, **kwargs)
        if path == "/prompt" and response.status_code == 400:
            log.error("ComfyUI rejected prompt (node_errors): %s", response.text)
        response.raise_for_status()
        if response.is_redirect:
            raise RuntimeError("ComfyUI redirects are not allowed")
        return response

    async def _alive(self) -> bool:
        try:
            await self._request("GET", "/system_stats")
            return True
        except Exception:
            return False

    async def _ensure_comfy(self) -> None:
        if await self._alive():
            return
        if self._process is None or self._process.returncode is not None:
            directory = Path(self.cfg["image"]["comfy_dir"]).expanduser()
            python = directory / ".venv/bin/python"
            if not await asyncio.to_thread(python.is_file):
                raise ComfyUnavailable(
                    f"ComfyUI is not installed: {python} is missing (see Photos in the README, "
                    "or turn photos off in /settings)"
                )
            await asyncio.to_thread(config.DATA_DIR.mkdir, parents=True, exist_ok=True)
            logfile = await asyncio.to_thread((config.DATA_DIR / "comfyui.log").open, "ab")
            try:
                self._process = await asyncio.create_subprocess_exec(
                    str(python),
                    "main.py",
                    "--listen",
                    "127.0.0.1",
                    "--port",
                    str(self._port),
                    "--disable-auto-launch",
                    "--preview-method",
                    "none",
                    cwd=directory,
                    stdout=logfile,
                    stderr=asyncio.subprocess.STDOUT,
                )
            finally:
                logfile.close()
            self._capabilities = None
            self._upscale = None
            if self._idle_task is None or self._idle_task.done():
                self._idle_task = asyncio.create_task(self._idle_loop(), name="shiori-comfy-idle")
        async with asyncio.timeout(180):
            while not await self._alive():
                if self._process.returncode is not None:
                    raise RuntimeError(f"ComfyUI exited with {self._process.returncode}; see comfyui.log")
                await asyncio.sleep(1)

    async def _stop_process(self) -> None:
        process = self._process
        if process is None:
            return
        if process.returncode is None:
            with contextlib.suppress(ProcessLookupError):
                process.terminate()
            try:
                await asyncio.wait_for(process.wait(), 15)
            except TimeoutError:
                with contextlib.suppress(ProcessLookupError):
                    process.kill()
                await process.wait()
        self._process = None
        self._capabilities = None
        self._upscale = None

    @contextlib.asynccontextmanager
    async def _job(self):
        """The image job lock, counting waiters so a long batch can let them in between renders."""
        self._job_waiting += 1
        try:
            await self._job_lock.acquire()
            self._job_owner = asyncio.current_task()
        finally:
            self._job_waiting -= 1
        try:
            yield
        finally:
            if self._job_owner is asyncio.current_task():
                self._job_owner = None
                self._job_lock.release()

    def _delete_comfy_file(self, folder: str, filename: str) -> None:
        try:
            base = Path(self.cfg["image"]["comfy_dir"]).expanduser().resolve()
            root = base / folder
            if root.resolve() != root:
                return
            path = root / filename
            resolved = path.resolve()
            if resolved != path or not resolved.is_relative_to(root) or resolved == root:
                return
            path.unlink(missing_ok=True)
        except (OSError, RuntimeError):
            log.warning("could not remove ComfyUI file %s/%s", folder, filename, exc_info=True)

    def clear_outputs(self) -> None:
        root = Path(self.cfg["image"]["comfy_dir"]).expanduser().resolve() / "output/shiori"
        if root.resolve() != root or not root.is_dir():
            return
        for path in root.rglob("*"):
            if path.is_file():
                self._delete_comfy_file("output/shiori", str(path.relative_to(root)))

    async def _idle_loop(self) -> None:
        while not self._closed:
            try:
                await asyncio.sleep(10)
                limit = max(0, float(self.cfg["image"]["idle_shutdown_minutes"])) * 60
                if not self.busy and time.monotonic() - self._last_job >= limit:
                    async with self._job():
                        if not self.busy:
                            await self._stop_process()
                            return
            except asyncio.CancelledError:
                return
            except Exception:
                log.exception("ComfyUI idle shutdown failed")

    def forget_capabilities(self) -> None:
        """Re-check installed ComfyUI models before the next render (after the model picker)."""
        self._capabilities = None
        self._upscale = None

    async def _check_capabilities(self) -> tuple[bool, bool]:
        if self._capabilities is None:
            detailers = False
            control = False
            try:
                info = (await self._request("GET", "/object_info/ShioriDetailer")).json()
                detailers = bool(info.get("ShioriDetailer"))
            except Exception:
                log.warning("cannot query ShioriDetailer registration", exc_info=True)
                return False, False
            try:
                info = (await self._request("GET", "/object_info/ControlNetLoader")).json()
                choices = combo_options(info["ControlNetLoader"]["input"]["required"]["control_net_name"])
                control = self.cfg["image"].get("controlnet") in choices
            except Exception:
                log.warning("cannot query ControlNet choices", exc_info=True)
                return False, False
            if not detailers:
                log.warning("ShioriDetailer is not registered; skipping face/hand detailers")
            if not control:
                log.warning("configured ControlNet unavailable; skipping pose conditioning")
            self._capabilities = detailers, control
        return self._capabilities

    async def _upscale_available(self) -> bool:
        """True when the configured hires upscale model is installed in ComfyUI."""
        if self._upscale is None:
            try:
                info = (await self._request("GET", "/object_info/UpscaleModelLoader")).json()
                choices = combo_options(info["UpscaleModelLoader"]["input"]["required"]["model_name"])
                self._upscale = self.cfg["image"].get("upscale_model") in choices
            except Exception:
                log.warning("cannot query upscale models", exc_info=True)
                return False
            if not self._upscale:
                log.warning(
                    "upscale model %s not installed; skipping hires fix",
                    self.cfg["image"].get("upscale_model"),
                )
        return self._upscale

    async def _report(self, progress: Progress | None, pct: int, stage: str) -> None:
        if progress:
            try:
                await progress(max(0, min(100, int(pct))), stage)
            except Exception:
                log.exception("image progress callback failed")

    async def _history_output(self, prompt_id: str) -> dict | None:
        history = (await self._request("GET", f"/history/{prompt_id}")).json().get(prompt_id)
        if not history:
            return None
        status = history.get("status", {})
        if status.get("status_str") == "error":
            raise RuntimeError(f"ComfyUI execution failed: {status.get('messages', [])}")
        for output in history.get("outputs", {}).values():
            for image in output.get("images", []):
                if image.get("type", "output") == "output":
                    return image
        if status.get("completed"):
            raise RuntimeError("ComfyUI finished without an output image")
        return None

    async def _cancel_prompt(self, prompt_id: str) -> None:
        """Remove our pending prompt or interrupt only our running prompt."""
        try:
            await self._request("POST", "/queue", json={"delete": [prompt_id]})
            await self._request("POST", "/interrupt", json={"prompt_id": prompt_id})
            async with asyncio.timeout(20):
                while True:
                    queue = (await self._request("GET", "/queue")).json()
                    if not any(item[1] == prompt_id for item in queue.get("queue_running", [])):
                        break
                    await asyncio.sleep(0.25)
        except Exception:
            log.exception("could not confirm image prompt cancellation")

    async def _queue_and_fetch(self, workflow: dict, progress: Progress | None) -> bytes:
        client_id = uuid.uuid4().hex
        ws_url = "ws" + self.url[4:] + "/ws?" + urlencode({"clientId": client_id})
        prompt_id = None
        complete = False
        ws = None
        try:
            async with asyncio.timeout(300):
                try:
                    ws = await websockets.connect(
                        ws_url, open_timeout=5, max_size=4 * 1024 * 1024, proxy=None
                    )
                except Exception:
                    log.warning("ComfyUI websocket unavailable; polling history", exc_info=True)
                result = (
                    await self._request("POST", "/prompt", json={"prompt": workflow, "client_id": client_id})
                ).json()
                prompt_id = result["prompt_id"]
                await self._report(progress, 10, "queued")
                last_pct = 10
                last_report = (10, "queued")
                active_node = ""
                detailers = [
                    key for key, value in workflow.items() if value["class_type"] == "ShioriDetailer"
                ]
                stages = {
                    "KSampler": "sampling",
                    "ShioriDetailer": "detailing",
                    "VAEDecode": "decoding",
                    "SaveImage": "saving",
                }
                last_poll = float("-inf")
                final_event = False
                while True:
                    output = None
                    if final_event or time.monotonic() - last_poll >= 1:
                        last_poll = time.monotonic()
                        output = await self._history_output(prompt_id)
                        final_event = False
                    if output:
                        complete = True
                        response = await self._request(
                            "GET",
                            "/view",
                            params={
                                "filename": output["filename"],
                                "subfolder": output.get("subfolder", ""),
                                "type": "output",
                            },
                        )
                        subfolder = Path(output.get("subfolder", ""))
                        if subfolder.parts and subfolder.parts[0] == "shiori":
                            filename = str(Path(*subfolder.parts[1:]) / output["filename"])
                            await asyncio.to_thread(self._delete_comfy_file, "output/shiori", filename)
                        return response.content
                    if ws is None:
                        await asyncio.sleep(1)
                        continue
                    try:
                        raw = await asyncio.wait_for(ws.recv(), 1)
                    except TimeoutError:
                        continue
                    except websockets.ConnectionClosed:
                        ws = None
                        continue
                    if not isinstance(raw, str):
                        continue
                    message = json.loads(raw)
                    data = message.get("data", {})
                    if data.get("prompt_id") not in (None, prompt_id):
                        continue
                    kind = message.get("type")
                    final_event = kind == "executing" and data.get("node") is None
                    if kind in ("execution_error", "execution_interrupted"):
                        raise RuntimeError(f"ComfyUI {kind}: {data}")
                    if data.get("node") is not None:
                        active_node = str(data["node"])
                    node = active_node
                    stage = stages.get(workflow.get(node, {}).get("class_type"), "generating")
                    if kind == "progress" and data.get("max", 0) > 0:
                        fraction = max(0, min(1, data.get("value", 0) / data["max"]))
                        if node in detailers:
                            index = detailers.index(node)
                            pct = 85 + int(10 * (index + fraction) / len(detailers))
                        else:
                            pct = 10 + int(75 * fraction)
                        last_pct = max(last_pct, pct)
                    elif kind == "executing":
                        if node in detailers:
                            last_pct = max(last_pct, 85 + int(10 * detailers.index(node) / len(detailers)))
                        if data.get("node") is None:
                            stage = "saving"
                    else:
                        continue
                    report = (last_pct, stage)
                    if report != last_report:
                        await self._report(progress, *report)
                        last_report = report
        finally:
            if ws is not None:
                with contextlib.suppress(Exception):
                    await ws.close()
            if prompt_id and not complete:
                await self._cancel_prompt(prompt_id)

    async def make_photo(
        self,
        description: str,
        spice: int,
        *,
        mood_label: str = "",
        context: str = "",
        progress: Progress | None = None,
        identity: Any = None,
    ) -> dict | None:
        """Generate a local PNG; operational failures are logged and return None."""
        try:
            if self._closed or not self.cfg["image"]["enabled"]:
                return None
            if identity is not None:
                if safety.request_blocked(description):
                    return None
                async with self._job():
                    spec = await plan_image(
                        self.llm,
                        description,
                        min(spice, safety.spice_allowed(self.db)),
                        mood_label=mood_label,
                        context=context,
                        identity=identity,
                        think=self.cfg["image"].get("writer_think", False),
                    )

                    async def report(index, total, pct, path):
                        await self._report(progress, pct, "done" if path else "generating")

                    rows = await self._render_batch_locked(
                        [
                            {
                                "spec": spec,
                                "identity": identity,
                                "lora": identity.use_her_face,
                                "source": "roleplay",
                                "roleplay_id": identity.roleplay_id,
                                "session": identity.session_id,
                            }
                        ],
                        report,
                    )
                    return rows[0] if rows else None
            self._pending += 1
            try:
                return await self._make_photo(
                    description, spice, mood_label=mood_label, context=context, progress=progress
                )
            finally:
                self._pending -= 1
                self._last_job = time.monotonic()
        except Exception as exc:
            if reason := _setup_problem(exc):
                log.error("photo generation failed: %s", reason)
            else:
                log.exception("photo generation failed")
            return None

    async def _make_photo(
        self, description: str, spice: int, *, mood_label: str, context: str, progress: Progress | None
    ) -> dict | None:
        async with self._job():
            if self._closed or safety.request_blocked(description):
                return None
            spice = max(0, min(3, int(spice), safety.spice_allowed(self.db)))
            await self._report(progress, 0, "planning")
            spec = await plan_image(
                self.llm,
                description,
                spice,
                mood_label=mood_label,
                context=context,
                think=self.cfg["image"].get("writer_think", False),
            )
            # Crisis state can change while planning or waiting for the GPU.
            await self.llm.gpu_lock.acquire()
            transferred = False
            try:
                # compose_prompt drops tags above a lowered spice, so no re-plan is needed.
                spec.spice = min(spec.spice, safety.spice_allowed(self.db))
                positive, negative = compose_prompt(spec, self.cfg)
                seed = spec.seed if spec.seed is not None else uuid.uuid4().int % (2**63)
                spec.seed = seed
                await self.llm.unload_gpu_models()
                data: bytes | None = None
                try:
                    await self._report(progress, 3, "starting ComfyUI")
                    await self._ensure_comfy()
                    detailer, controlnet = await self._check_capabilities()
                    # No pose conditioning: the prompt alone decides the composition.
                    workflow = build_workflow(
                        spec,
                        positive,
                        negative,
                        self.cfg,
                        None,
                        seed,
                        detailer_available=detailer,
                        controlnet_available=controlnet,
                        upscale_available=await self._upscale_available(),
                        detail_prompts=compose_detail_prompts(spec, self.cfg),
                    )
                    data = await self._queue_and_fetch(workflow, progress)
                finally:
                    if data is not None:
                        await self._defer_release()
                        transferred = True
                    else:
                        await self._release_gpu()
            finally:
                if not transferred:
                    self.llm.gpu_lock.release()
            # Do not publish an image whose spice became disallowed during rendering.
            if spec.spice > safety.spice_allowed(self.db):
                return None
            now = datetime.now()
            path = (
                self.cfg.home_dir
                / "gallery"
                / now.strftime("%Y-%m")
                / f"{now:%Y%m%d_%H%M%S_%f}_{uuid.uuid4().hex}.png"
            )

            assert data is not None  # a failed fetch raised out of the block above
            png = data

            def save() -> None:
                with Image.open(io.BytesIO(png)) as image:
                    if image.format != "PNG":
                        raise ValueError("ComfyUI output is not a PNG")
                    image.verify()
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(png)  # Preserve ComfyUI PNG metadata byte-for-byte.

            save_task = asyncio.create_task(asyncio.to_thread(save))
            try:
                await asyncio.shield(save_task)
            except asyncio.CancelledError:
                # A wipe waits for cancellation: finish the worker before removing its
                # output, so it cannot recreate a photo after the gallery is cleared.
                try:
                    await save_task
                finally:
                    await asyncio.to_thread(path.unlink, missing_ok=True)
                raise
            if spec.spice > safety.spice_allowed(self.db):
                await asyncio.to_thread(path.unlink, missing_ok=True)
                return None
            try:
                image_id = self.db.add_image(
                    str(path), positive, negative, spec.spice, asdict(spec), seed, caption=description
                )
                row = self.db.get_image(image_id)
            except Exception:
                await asyncio.to_thread(path.unlink, missing_ok=True)
                raise
            await self._report(progress, 100, "done")
            return row

    async def _defer_release(self) -> None:
        # Transfer the held lock so queued chat cannot overtake the reload.
        async def reload() -> None:
            try:
                await self._release_gpu()
            finally:
                self.llm.gpu_lock.release()

        task = asyncio.create_task(reload(), name="shiori-image-reload")
        self._reload_tasks.add(task)
        task.add_done_callback(self._reload_tasks.discard)

    async def _release_gpu(self) -> None:
        try:
            await self._request("POST", "/free", json={"unload_models": True, "free_memory": True})
        except httpx.ConnectError:
            pass  # ComfyUI is not running, so it holds no GPU memory
        except Exception:
            log.warning("ComfyUI memory release failed", exc_info=True)
        try:
            if not await self.llm.reload_if_split():
                await self.llm.warm()
        except Exception:
            log.warning("chat model reload after batch failed", exc_info=True)

    async def render_batch(self, jobs: list[dict], progress: BatchProgress | None = None) -> list[dict]:
        """Serialize fully specified renders; swap once unless a chat turn needs the GPU."""
        if self._closed or not self.cfg["image"]["enabled"]:
            raise ValueError("image generation is disabled")
        async with self._job():
            return await self._render_batch_locked(jobs, progress)

    async def _render_batch_locked(
        self, jobs: list[dict], progress: BatchProgress | None = None
    ) -> list[dict]:
        if self._closed or not self.cfg["image"]["enabled"]:
            raise ValueError("image generation is disabled")
        self._pending += 1
        acquired = False
        uploads = []
        completed = False
        rows = []

        async def report(index: int, pct: int, path: Path | None = None) -> None:
            if progress:
                await progress(index, len(jobs), max(0, min(100, int(pct))), str(path) if path else None)

        try:
            await self.llm.gpu_lock.acquire()
            acquired = True
            await self.llm.unload_gpu_models()
            await self._ensure_comfy()
            detailer, control = await self._check_capabilities()
            upscale = await self._upscale_available()
            for index, job in enumerate(jobs, 1):
                spec = job.get("spec")
                if spec is None:
                    spec = ImageSpec(
                        spice=job.get("spice", 0),
                        tags=split_tags(
                            ", ".join(job["tags"])
                            if isinstance(job.get("tags"), list)
                            else job.get("tags", "")
                        ),
                        orientation=job.get("orientation", "portrait"),
                        seed=job.get("seed"),
                        description=job.get("description", ""),
                    )
                if safety.request_blocked(spec.description):
                    raise ValueError("blocked image description")
                spec.spice = max(0, min(3, int(spec.spice), safety.spice_allowed(self.db)))
                identity = job.get("identity")
                positive, negative = compose_prompt(
                    spec, self.cfg, identity=identity, subject_none=job.get("subject_none", False)
                )
                if "positive" in job:
                    # Raw prompts still go through the tag policy and mandatory age guards.
                    raw = ImageSpec(
                        spec.spice, split_tags(job["positive"]), spec.orientation, spec.seed, spec.description
                    )
                    positive, guarded_negative = compose_prompt(
                        raw, self.cfg, identity=identity, subject_none=job.get("subject_none", False)
                    )
                    negative = ", ".join(
                        dict.fromkeys(split_tags(guarded_negative) + split_tags(job.get("negative", "")))
                    )
                seed = spec.seed if spec.seed is not None else uuid.uuid4().int % (2**63 - 8)
                spec.seed = seed
                base_filename = None
                if job.get("base_image"):
                    data = await asyncio.to_thread(Path(job["base_image"]).read_bytes)
                    response = await self._request(
                        "POST",
                        "/upload/image",
                        files={"image": ("base.png", data, "image/png")},
                        data={"type": "input", "overwrite": "false"},
                    )
                    upload = response.json()
                    base_filename = "/".join(p for p in (upload.get("subfolder", ""), upload["name"]) if p)
                    uploads.append(base_filename)
                workflow = build_workflow(
                    spec,
                    positive,
                    negative,
                    self.cfg,
                    None,
                    seed,
                    detailer_available=detailer,
                    controlnet_available=control,
                    upscale_available=upscale and job.get("upscale", True),
                    detail_prompts=compose_detail_prompts(spec, self.cfg),
                    base_filename=base_filename,
                    denoise=float(job.get("denoise", 1)),
                    lora=bool(
                        job.get(
                            "lora", identity.use_her_face if identity else not job.get("subject_none", False)
                        )
                    ),
                )

                async def update(pct: int, stage: str, index: int = index) -> None:
                    await report(index, pct)

                await report(index, 0)
                data = await self._queue_and_fetch(workflow, update)
                if spec.spice > safety.spice_allowed(self.db):
                    raise ValueError("image became disallowed during rendering")
                path = (
                    Path(job["destination"])
                    if job.get("destination")
                    else (
                        self.cfg.home_dir
                        / "gallery"
                        / datetime.now().strftime("%Y-%m")
                        / f"{uuid.uuid4().hex}.png"
                    )
                )

                def save(data: bytes = data, path: Path = path) -> None:
                    with Image.open(io.BytesIO(data)) as image:
                        if image.format != "PNG":
                            raise ValueError("ComfyUI output is not a PNG")
                        image.verify()
                    path.parent.mkdir(parents=True, exist_ok=True)
                    path.write_bytes(data)

                saving = asyncio.create_task(asyncio.to_thread(save))
                try:
                    await asyncio.shield(saving)
                except asyncio.CancelledError:
                    try:
                        await saving
                    finally:
                        await asyncio.to_thread(path.unlink, missing_ok=True)
                    raise
                except Exception:
                    await asyncio.to_thread(path.unlink, missing_ok=True)
                    raise
                if spec.spice > safety.spice_allowed(self.db):
                    await asyncio.to_thread(path.unlink, missing_ok=True)
                    raise ValueError("image became disallowed during saving")
                try:
                    if job.get("destination"):
                        row = {"path": str(path)}
                    else:
                        metadata = asdict(spec) | job.get("metadata", {})
                        iid = self.db.add_image(
                            str(path),
                            positive,
                            negative,
                            spec.spice,
                            metadata,
                            seed,
                            caption=spec.description,
                            source=job.get("source", "chat"),
                            roleplay_id=job.get("roleplay_id"),
                            session=job.get("session"),
                        )
                        row = self.db.get_image(iid)
                except BaseException:
                    await asyncio.to_thread(path.unlink, missing_ok=True)
                    raise
                rows.append(row)
                await report(index, 100, path)
                if index < len(jobs) and self._job_waiting:
                    # Another image job (a chat photo, a studio render) is queued: let it run now
                    # instead of after the whole batch. asyncio.Lock is FIFO, so it goes first.
                    # ComfyUI stays loaded for it; the queued job reloads the chat model when done.
                    self.llm.gpu_lock.release()
                    acquired = False
                    self._job_owner = None
                    self._job_lock.release()
                    await asyncio.sleep(0)
                    await self._job_lock.acquire()
                    self._job_owner = asyncio.current_task()
                    await self.llm.gpu_lock.acquire()
                    acquired = True
                    await self.llm.unload_gpu_models()
                    await self._ensure_comfy()
                elif index < len(jobs) and self.chat_pending():
                    # A real chat turn can span appraisal and generation (two lock acquisitions).
                    # Keep the image job lock, free VRAM, and let that turn finish before resuming.
                    await self._release_gpu()
                    self.llm.gpu_lock.release()
                    acquired = False
                    if self.yield_to_chat:
                        await self.yield_to_chat()
                    await self.llm.gpu_lock.acquire()
                    acquired = True
                    await self.llm.unload_gpu_models()
            completed = True
            return rows
        finally:
            try:
                for filename in uploads:
                    await asyncio.to_thread(self._delete_comfy_file, "input", filename)
            finally:
                try:
                    if acquired:
                        if completed:
                            await self._defer_release()
                        else:
                            try:
                                await self._release_gpu()
                            finally:
                                self.llm.gpu_lock.release()
                finally:
                    self._pending -= 1
                    self._last_job = time.monotonic()

    async def ensure_mood_portraits(self) -> int:
        """Draw the missing sidebar portraits, one per mood (moods/<label>.png), from her avatar.

        Each one starts from the avatar (img2img), so her face and outfit stay the same and only
        the expression changes. Returns how many were drawn.
        """
        from .identity import shiori_identity
        from .roleplay import EXPRESSIONS

        avatar = self.cfg.home_dir / "avatar.png"
        moods = self.cfg.home_dir / "moods"
        cap = safety.spice_allowed(self.db)
        jobs = []
        seed = uuid.uuid4().int % (2**63 - 8)
        for label, expression in EXPRESSIONS.items():
            spice = 1 if label in ("flirty", "heated") else 0
            target = moods / f"{label}.png"
            if label == "avatar" or spice > cap or await asyncio.to_thread(target.is_file):
                continue
            spec = ImageSpec(
                spice,
                split_tags(expression + ", upper body, looking at viewer, soft lighting, portrait"),
                seed=seed,
                description=label,
            )
            jobs.append(
                {
                    "spec": spec,
                    "identity": shiori_identity(self.cfg),
                    "lora": True,
                    "upscale": False,  # shown small in the sidebar
                    "destination": target,
                    "base_image": avatar,
                    "denoise": 0.62,
                }
            )
        if not jobs or not await asyncio.to_thread(avatar.is_file):
            return 0
        await asyncio.to_thread(moods.mkdir, parents=True, exist_ok=True)
        return len(await self.render_batch(jobs))

    async def ensure_avatar(self) -> Path | None:
        """Create her SFW portrait and a 256-pixel thumbnail if absent."""
        path = self.cfg.home_dir / "avatar.png"
        try:
            if await asyncio.to_thread(path.is_file):
                return path
            row = await self.make_photo(
                "upper body portrait, looking at viewer, light smile, her room, soft light", 0
            )
            if not row:
                return None

            def copy() -> None:
                shutil.copyfile(row["path"], path)
                with Image.open(path) as source:
                    small = source.convert("RGB")
                    small.thumbnail((256, 256), Image.Resampling.LANCZOS)
                    small.save(path.with_name("avatar_small.png"))

            await asyncio.to_thread(copy)
            return path
        except Exception:
            log.exception("avatar creation failed")
            return None

    async def shutdown(self) -> None:
        """Wait for jobs, stop only an owned process, and close the HTTP client."""
        self._closed = True
        if self._idle_task:
            self._idle_task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await self._idle_task
        async with self._job():
            await asyncio.gather(*self._reload_tasks)
            await self._stop_process()
            await self._client.aclose()
