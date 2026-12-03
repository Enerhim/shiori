"""Classic ComfyUI node: detect, sample a crop, and feather it back in place."""

from __future__ import annotations

import math
import os
from pathlib import Path
from typing import Any

_MODELS: dict[str, Any] = {}


class ShioriDetailer:
    @classmethod
    def INPUT_TYPES(cls) -> dict:
        import comfy.samplers

        return {
            "required": {
                "image": ("IMAGE",),
                "model": ("MODEL",),
                "vae": ("VAE",),
                "positive": ("CONDITIONING",),
                "negative": ("CONDITIONING",),
                "bbox_model": ("STRING", {"default": "face_yolov8m.pt"}),
                "seed": ("INT", {"default": 0, "min": 0, "max": 0xFFFFFFFFFFFFFFFF}),
                "steps": ("INT", {"default": 20, "min": 1, "max": 100}),
                "cfg": ("FLOAT", {"default": 5.5, "min": 0, "max": 30}),
                "sampler_name": (comfy.samplers.KSampler.SAMPLERS,),
                "scheduler": (comfy.samplers.KSampler.SCHEDULERS,),
                "denoise": ("FLOAT", {"default": 0.4, "min": 0, "max": 1}),
                "confidence": ("FLOAT", {"default": 0.35, "min": 0, "max": 1}),
                "padding": ("FLOAT", {"default": 1.6, "min": 1, "max": 4}),
                "guide_size": ("INT", {"default": 1024, "min": 64, "max": 2048, "step": 8}),
                "feather": ("INT", {"default": 24, "min": 0, "max": 256}),
                "max_detections": ("INT", {"default": 4, "min": 1, "max": 20}),
            },
            "optional": {
                # Comma-separated class names to keep (multi-class detectors); empty keeps every box.
                "classes": ("STRING", {"default": ""}),
                # Small regions (nipples) get at least this much surrounding context before resampling.
                "min_crop": ("INT", {"default": 0, "min": 0, "max": 2048}),
                "detect_size": ("INT", {"default": 640, "min": 320, "max": 2048, "step": 32}),
            },
        }

    RETURN_TYPES = ("IMAGE",)
    FUNCTION = "detail"
    CATEGORY = "Shiori"

    def detail(
        self,
        image: Any,
        model: Any,
        vae: Any,
        positive: Any,
        negative: Any,
        bbox_model: str,
        seed: int,
        steps: int = 20,
        cfg: float = 5.5,
        sampler_name: str = "euler_ancestral",
        scheduler: str = "normal",
        denoise: float = 0.4,
        confidence: float = 0.35,
        padding: float = 1.6,
        guide_size: int = 1024,
        feather: int = 24,
        max_detections: int = 4,
        classes: str = "",
        min_crop: int = 0,
        detect_size: int = 640,
    ) -> tuple:
        output = image
        detected = False
        try:
            # Keep detector settings inside Shiori's data tree and disable telemetry,
            # dependency installation, and online weight lookup in this local node.
            os.environ["YOLO_CONFIG_DIR"] = str(
                Path(os.environ.get("XDG_DATA_HOME", Path.home() / ".local/share")) / "shiori" / "ultralytics"
            )
            os.environ["YOLO_AUTOINSTALL"] = "false"
            os.environ["YOLO_OFFLINE"] = "true"
            from ultralytics import YOLO, settings

            settings.update({"sync": False})
            import comfy.utils
            import folder_paths
            import nodes
            import numpy as np
            import torch
            from PIL import Image, ImageDraw, ImageFilter

            root = (Path(folder_paths.models_dir) / "ultralytics" / "bbox").resolve()
            path = (root / bbox_model).resolve()
            if not path.is_relative_to(root) or not path.is_file():
                print(f"ShioriDetailer: local detector missing or invalid: {bbox_model}")
                return (image,)
            key = str(path)
            if key not in _MODELS:
                # Existing .pt only: never ask ultralytics to fetch weights.
                # ONNX exports carry no code; their task must be named explicitly.
                _MODELS[key] = YOLO(key, task="segment") if key.endswith(".onnx") else YOLO(key)
            detector = _MODELS[key]
            output = image.clone()
            for batch in range(image.shape[0]):
                pixels = (image[batch, :, :, :3].detach().cpu().numpy().clip(0, 1) * 255).astype(np.uint8)
                # Ultralytics treats numpy sources as BGR; ComfyUI IMAGE is RGB.
                results = detector.predict(
                    source=pixels[:, :, ::-1].copy(),
                    conf=confidence,
                    verbose=False,
                    device="cpu",
                    imgsz=detect_size,
                )
                wanted = {c.strip().lower() for c in classes.split(",") if c.strip()}
                boxes = []
                for result in results:
                    if result.boxes is None:
                        continue
                    xyxy = result.boxes.xyxy.detach().cpu().tolist()
                    cls = getattr(result.boxes, "cls", None)
                    labels = cls.detach().cpu().tolist() if cls is not None else [None] * len(xyxy)
                    names = getattr(result, "names", {}) or {}
                    boxes += [
                        box
                        for box, label in zip(xyxy, labels, strict=True)
                        if not wanted
                        or str(names.get(int(label), "") if label is not None else "").lower() in wanted
                    ]
                boxes.sort(key=lambda b: (b[2] - b[0]) * (b[3] - b[1]), reverse=True)
                height, width = pixels.shape[:2]
                for index, (x0, y0, x1, y1) in enumerate(boxes[:max_detections]):
                    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
                    bw, bh = max((x1 - x0) * padding, min_crop), max((y1 - y0) * padding, min_crop)
                    left, top = max(0, math.floor(cx - bw / 2)), max(0, math.floor(cy - bh / 2))
                    right, bottom = min(width, math.ceil(cx + bw / 2)), min(height, math.ceil(cy + bh / 2))
                    w, h = right - left, bottom - top
                    if w < 2 or h < 2:
                        continue
                    crop = output[batch : batch + 1, top:bottom, left:right, :3].movedim(-1, 1)
                    scale = guide_size / max(w, h)
                    up_w, up_h = max(8, round(w * scale / 8) * 8), max(8, round(h * scale / 8) * 8)
                    up = comfy.utils.common_upscale(crop, up_w, up_h, "bicubic", "disabled").movedim(1, -1)
                    latent = vae.encode(up)
                    sampled = nodes.common_ksampler(
                        model,
                        (seed + batch * max_detections + index) % (2**64),
                        steps,
                        cfg,
                        sampler_name,
                        scheduler,
                        positive,
                        negative,
                        {"samples": latent},
                        denoise=denoise,
                    )[0]
                    decoded = vae.decode(sampled["samples"])
                    patch = comfy.utils.common_upscale(
                        decoded.movedim(-1, 1), w, h, "bicubic", "disabled"
                    ).movedim(1, -1)
                    mask = Image.new("L", (w, h), 0)
                    inset = min(feather, max(0, min(w, h) // 4))
                    ImageDraw.Draw(mask).rounded_rectangle(
                        (inset, inset, w - 1 - inset, h - 1 - inset), radius=max(1, min(w, h) // 5), fill=255
                    )
                    if feather:
                        mask = mask.filter(ImageFilter.GaussianBlur(feather / 2))
                    alpha = torch.from_numpy(np.asarray(mask, dtype=np.float32).copy() / 255)[
                        None, :, :, None
                    ]
                    target = output[batch : batch + 1, top:bottom, left:right, :3]
                    patch = patch.to(device=target.device, dtype=target.dtype)
                    alpha = alpha.to(device=target.device, dtype=target.dtype)
                    output[batch : batch + 1, top:bottom, left:right, :3] = (
                        target * (1 - alpha) + patch * alpha
                    )
                    detected = True
            if not detected:
                print("ShioriDetailer: no detections; returning image unchanged")
                return (image,)
            return (output,)
        except Exception as exc:
            print(f"ShioriDetailer: warning: detail failed: {exc}; returning image processed so far")
            return (output if detected else image,)


NODE_CLASS_MAPPINGS = {"ShioriDetailer": ShioriDetailer}
NODE_DISPLAY_NAME_MAPPINGS = {"ShioriDetailer": "Shiori Face / Hand Detailer"}
