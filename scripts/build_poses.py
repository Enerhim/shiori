"""Build OpenPose control images from NoobAI's own renders.

For each pose in image_prompt.POSES: render a few full-body candidates on a plain
background, detect COCO-17 keypoints with YOLO pose (in ComfyUI's venv), convert to
OpenPose COCO-18, pick the most confident candidate and write
assets/poses/<pose>_<w>x<h>.png for both orientations. Poses without a good
detection keep their existing image.

usage: .venv/bin/python scripts/build_poses.py [--candidates 3] [pose ...]
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import httpx
from PIL import Image, ImageDraw

from shiori.config import ASSETS_DIR, load_config
from shiori.image_prompt import POSES
from shiori.poses import COLORS, LIMBS, SIZES

LYING = {"lying_on_side", "lying_on_back"}
# OpenPose-18 index -> COCO-17 index (neck is computed from the shoulders).
O18_FROM_COCO = {
    0: 0,
    2: 6,
    3: 8,
    4: 10,
    5: 5,
    6: 7,
    7: 9,
    8: 12,
    9: 14,
    10: 16,
    11: 11,
    12: 13,
    13: 15,
    14: 2,
    15: 1,
    16: 4,
    17: 3,
}
CORE = [5, 6, 11, 12]  # shoulders and hips must be visible


def to_openpose(kp: list[list[float]], min_conf: float = 0.35) -> list[tuple[float, float] | None]:
    pts: list[tuple[float, float] | None] = [None] * 18
    for o, c in O18_FROM_COCO.items():
        x, y, conf = kp[c]
        if conf >= min_conf:
            pts[o] = (x, y)
    ls, rs = kp[5], kp[6]
    if ls[2] >= min_conf and rs[2] >= min_conf:
        pts[1] = ((ls[0] + rs[0]) / 2, (ls[1] + rs[1]) / 2)
    return pts


def fit(pts, src_w, src_h, dst_w, dst_h, margin=0.06):
    """Map normalized points from a src canvas to a dst canvas, keeping body aspect, centred."""
    px = [(x * src_w, y * src_h) for p in pts if p for x, y in [p]]
    xs, ys = [p[0] for p in px], [p[1] for p in px]
    bw, bh = max(xs) - min(xs) or 1, max(ys) - min(ys) or 1
    scale = min(dst_w * (1 - 2 * margin) / bw, dst_h * (1 - 2 * margin) / bh)
    ox = (dst_w - bw * scale) / 2 - min(xs) * scale
    oy = (dst_h - bh * scale) / 2 - min(ys) * scale
    return [None if p is None else (p[0] * src_w * scale + ox, p[1] * src_h * scale + oy) for p in pts]


def draw(points, w, h) -> Image.Image:
    im = Image.new("RGB", (w, h), "black")
    d = ImageDraw.Draw(im)
    lw = max(4, round(min(w, h) / 160))
    for i, (a, b) in enumerate(LIMBS):
        if points[a] and points[b]:
            d.line((points[a], points[b]), fill=COLORS[i % len(COLORS)], width=lw)
    for i, p in enumerate(points):
        if p:
            x, y = p
            d.ellipse((x - lw, y - lw, x + lw, y + lw), fill=COLORS[i % len(COLORS)])
    return im


def workflow(prompt: str, w: int, h: int, seed: int) -> dict:
    neg = (
        "worst quality, low quality, lowres, bad anatomy, bad hands, multiple girls, cropped, "
        "out of frame, nsfw, loli, child"
    )
    return {
        "1": {"class_type": "CheckpointLoaderSimple", "inputs": {"ckpt_name": cfg["image"]["checkpoint"]}},
        "2": {"class_type": "CLIPTextEncode", "inputs": {"clip": ["1", 1], "text": prompt}},
        "3": {"class_type": "CLIPTextEncode", "inputs": {"clip": ["1", 1], "text": neg}},
        "4": {"class_type": "EmptyLatentImage", "inputs": {"width": w, "height": h, "batch_size": 1}},
        "5": {
            "class_type": "KSampler",
            "inputs": {
                "model": ["1", 0],
                "positive": ["2", 0],
                "negative": ["3", 0],
                "latent_image": ["4", 0],
                "seed": seed,
                "steps": 24,
                "cfg": 5.5,
                "sampler_name": "euler_ancestral",
                "scheduler": "normal",
                "denoise": 1.0,
            },
        },
        "6": {"class_type": "VAEDecode", "inputs": {"samples": ["5", 0], "vae": ["1", 2]}},
        "7": {"class_type": "SaveImage", "inputs": {"images": ["6", 0], "filename_prefix": "anima_poses/p"}},
    }


def render_one(client: httpx.Client, prompt: str, w: int, h: int, seed: int, out: Path) -> Path:
    pid = client.post("/prompt", json={"prompt": workflow(prompt, w, h, seed)}).json()["prompt_id"]
    for _ in range(600):
        hist = client.get(f"/history/{pid}").json()
        if pid in hist:
            img = hist[pid]["outputs"]["7"]["images"][0]
            data = client.get(
                "/view", params={"filename": img["filename"], "subfolder": img["subfolder"], "type": "output"}
            ).content
            out.write_bytes(data)
            return out
        time.sleep(0.5)
    raise TimeoutError(prompt)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--candidates", type=int, default=3)
    ap.add_argument("poses", nargs="*")
    args = ap.parse_args()
    names = args.poses or [k for k, v in POSES.items() if v.get("pose_file")]
    comfy = Path(cfg["image"]["comfy_dir"]).expanduser()
    client = httpx.Client(base_url=cfg["image"]["comfy_url"], timeout=60)
    client.get("/system_stats").raise_for_status()  # ComfyUI must be running
    tmp = Path(tempfile.mkdtemp(prefix="anima_poses_"))
    renders: dict[str, list[tuple[Path, int, int]]] = {}
    for name in names:
        tags = POSES[name]["tags"]
        w, h = (1216, 832) if name in LYING else (832, 1216)
        prompt = (
            f"masterpiece, best quality, newest, 1girl, solo, adult, full body, {tags}, black dress, "
            "long black hair, simple background, white background, whole body visible, feet visible"
        )
        for i in range(args.candidates):
            path = render_one(client, prompt, w, h, 1000 + i * 7919, tmp / f"{name}_{i}.png")
            renders.setdefault(name, []).append((path, w, h))
            print("rendered", path.name, flush=True)
    client.post("/free", json={"unload_models": True, "free_memory": True})
    kp_file = tmp / "kp.json"
    images = [str(p) for v in renders.values() for p, _, _ in v]
    subprocess.run(
        [
            str(comfy / ".venv/bin/python"),
            str(Path(__file__).with_name("detect_pose.py")),
            str(kp_file),
            *images,
        ],
        check=True,
        cwd=tmp,
    )
    kps = json.loads(kp_file.read_text())
    out_dir = ASSETS_DIR / "poses"
    for name, cands in renders.items():
        best = None
        for path, w, h in cands:
            kp = kps.get(str(path))
            if not kp or min(kp[i][2] for i in CORE) < 0.5:
                continue
            score = sum(k[2] for k in kp) / 17
            if best is None or score > best[0]:
                best = (score, kp, w, h, path)
        if best is None:
            print(f"{name}: no confident detection, keeping existing skeleton")
            continue
        score, kp, w, h, path = best
        pts = to_openpose(kp)
        for dw, dh in SIZES:
            draw(fit(pts, w, h, dw, dh), dw, dh).save(out_dir / f"{name}_{dw}x{dh}.png")
        print(f"{name}: ok (conf {score:.2f}, from {path.name})")
    print("candidates kept in", tmp)


cfg = load_config()
if __name__ == "__main__":
    sys.exit(main())
