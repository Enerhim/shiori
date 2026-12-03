"""Configuration and filesystem layout.

The config file (~/.config/shiori/config.toml) only holds what the user changed;
every missing key falls back to DEFAULTS. The TUI writes it through ``Config.set``.

Persona files (who she is, your profile, her preferences, her look) ship in
``persona/`` next to the package. Any file with the same name in
``~/.config/shiori/persona/`` replaces the bundled one, so a private persona never
has to live inside the repository.
"""

from __future__ import annotations

import copy
import os
import tomllib
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import tomli_w

HOME = Path.home()
XDG_CONFIG = Path(os.environ.get("XDG_CONFIG_HOME", HOME / ".config"))
XDG_DATA = Path(os.environ.get("XDG_DATA_HOME", HOME / ".local/share"))
XDG_CACHE = Path(os.environ.get("XDG_CACHE_HOME", HOME / ".cache"))
XDG_RUNTIME = Path(os.environ.get("XDG_RUNTIME_DIR", f"/run/user/{os.getuid()}"))

CONFIG_DIR = XDG_CONFIG / "shiori"
CONFIG_FILE = CONFIG_DIR / "config.toml"
DATA_DIR = XDG_DATA / "shiori"
CACHE_DIR = XDG_CACHE / "shiori"
DB_FILE = DATA_DIR / "shiori.db"
LOG_FILE = DATA_DIR / "daemon.log"
SOCKET_PATH = XDG_RUNTIME / "shiori.sock"

PROJECT_DIR = Path(__file__).resolve().parents[2]
PERSONA_DIR = PROJECT_DIR / "persona"
ASSETS_DIR = PROJECT_DIR / "assets"


def persona_path(name: str) -> Path:
    """The persona file to use: the user's override if present, else the bundled default."""
    override = CONFIG_DIR / "persona" / name
    return override if override.is_file() else PERSONA_DIR / name


DEFAULTS: dict[str, Any] = {
    "companion": {
        "name": "Shiori",
        # Her home on this PC: gallery, notes, mood portraits. Visible on purpose.
        "home_dir": str(HOME / "Shiori"),
    },
    "user": {
        "name": "Anon",
        "nickname": "Anon",
    },
    "models": {
        "ollama_url": "http://127.0.0.1:11434",
        # Pick these in the TUI with /models; shiori/models.py holds the curated list.
        "chat": "hf.co/bartowski/TheDrummer_Rocinante-X-12B-v1-GGUF:Q4_K_M",
        # The helper does small background chores (mood, memory, image tags) on the CPU.
        "helper": "qwen3.5:2b",
        # The vision model captions images you share and pictures on your screen.
        "vision": "qwen3.5:2b",
        "embed": "nomic-embed-text",
        # Writes role-play characters; empty means the chat model. Loaded only while writing.
        "writer": "",
        "chat_ctx": 16384,
        "chat_keep_alive": "30m",
        # Keep the helper off the GPU so it stays usable while images render.
        "helper_on_cpu": True,
        # Role-play sampling: min_p prunes, top_k/top_p stay off. Strong presence
        # penalties make small models drift into other languages, so keep them mild.
        "temperature": 0.85,
        "min_p": 0.05,
        "top_p": 1.0,
        "top_k": 0,
        "repeat_penalty": 1.06,
        "repeat_last_n": 256,
        "presence_penalty": 0.0,
        "chat_think": False,
    },
    "chat": {
        "history_messages": 40,
        # Wait this long after your last keystroke before replying, so bursts become one reply.
        "debounce_seconds": 2.2,
        # Simulated typing speed for bubble delivery (characters per second), capped per bubble.
        "typing_cps": 38,
        "max_bubble_delay": 4.0,
        "memory_top_k": 8,
        # Save memories in batches of this many messages (sooner when a promise is likely).
        "memory_every": 12,
    },
    "autonomy": {
        "enabled": True,
        "tick_seconds": 60,
        # How often she considers whether what is on your screen is worth a text.
        "glance_minutes": 6,
        # Minimum silence after her last message before she texts first.
        "min_gap_minutes": 8,
        "max_messages_per_day": 60,
        # Stop double-texting after this many unanswered messages.
        "max_unanswered": 8,
        # Spice cap (0 to 3) for photos she sends unprompted.
        "max_autonomous_spice": 1,
    },
    "sensors": {
        "poll_seconds": 15,
        "idle_minutes": 6,
        "watch_shell_history": True,
        # Read-only image discovery; only new files or image viewer titles are captioned.
        "watch_images": True,
        "image_watch_dirs": [str(HOME / p) for p in ("Pictures", "Pictures/Screenshots", "Downloads")],
        "image_max_mb": 20,
        "shell_history_file": str(HOME / ".zsh_history"),
        # Window titles containing any of these (case-insensitive) are never recorded.
        "privacy_ignore": [
            "keepassxc",
            "bitwarden",
            "private browsing",
            "incognito",
            "netbanking",
            "password",
        ],
        "cpu_hot_c": 90,
        "battery_low_pct": 15,
        "disk_low_pct": 92,
    },
    "image": {
        "enabled": True,
        "comfy_dir": str(HOME / "ComfyUI"),
        "comfy_url": "http://127.0.0.1:8188",
        "checkpoint": "animagine-xl-4.0-opt.safetensors",
        "controlnet": "noob_openpose.safetensors",
        "controlnet_strength": 0.55,
        "controlnet_end": 0.6,
        # Optional character LoRA. Put the file in ComfyUI/models/loras.
        "lora": "",
        "lora_strength": 0.85,
        "lora_trigger": "",
        # Comma-separated extra LoRAs: "file.safetensors:0.8, other.safetensors:0.5".
        "extra_loras": "",
        # Let the chat model reason before it writes image tags (slower, better framing).
        "writer_think": False,
        "steps": 28,
        "cfg": 5.0,
        "clip_skip": 2,
        "rescale_cfg": 0.55,
        "sampler": "euler_ancestral",
        "scheduler": "normal",
        "width": 832,
        "height": 1216,
        # Perturbed-attention guidance on the base pass; 0 disables it.
        "pag_scale": 2.5,
        # Hires fix: ESRGAN upscale, then a light second sampling pass.
        "hires": True,
        "upscale_model": "4x-AnimeSharp.pth",
        "hires_scale": 1.75,
        "hires_denoise": 0.45,
        "hires_steps": 18,
        "hires_sampler": "dpmpp_2m",  # empty: same as sampler
        "hires_scheduler": "karras",
        "hires_cfg": 0.0,  # 0: same as cfg
        # YOLO detailer passes (our own ComfyUI node in comfy_node/).
        "face_detailer": True,
        "hand_detailer": True,
        "detailer_denoise": 0.4,
        "hand_denoise": 0.35,
        "detailer_sampler": "",
        "detailer_scheduler": "",
        "detailer_guide": 1024,
        # Optional extra pass with a body-part segmentation model (ONNX) on spicier photos.
        "body_detailer": False,
        "body_detector": "",
        "body_denoise": 0.3,
        "body_min_crop": 384,
        "body_confidence": 0.45,
        # Stop ComfyUI after this many idle minutes to give the VRAM back.
        "idle_shutdown_minutes": 12,
        # Desktop notifications only preview photos up to this spice level.
        "notify_preview_max_spice": 0,
    },
    "tui": {
        # Blur photos with spice 2 or higher until revealed.
        "blur_spicy": True,
        "accent": "pink",
        "accent_hex": "#ee91b4",
        "background": "solid",
        "solid": "charcoal",
        "solid_hex": "#171717",
        "gradient": "dusk",
        "gradient_top": "#3a1f3d",
        "gradient_bottom": "#0e0d14",
        "her_bubble_hex": "",
        "my_bubble_hex": "",
    },
    "safety": {
        "crisis_detection": True,
        # Shown when she worries about you. Put your local crisis line here.
        "helplines": "a local crisis line (findahelpline.com lists one for every country)",
        "emergency_number": "112",
    },
}


def _deep_merge(base: dict, over: dict) -> dict:
    out = copy.deepcopy(base)
    for key, value in over.items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = _deep_merge(out[key], value)
        else:
            out[key] = value
    return out


@dataclass
class Config:
    data: dict[str, Any]

    def __getitem__(self, section: str) -> dict[str, Any]:
        return self.data[section]

    def get(self, section: str, key: str, default: Any = None) -> Any:
        return self.data.get(section, {}).get(key, default)

    @property
    def name(self) -> str:
        return self.data["companion"]["name"]

    @property
    def user_name(self) -> str:
        return self.data["user"]["name"]

    @property
    def home_dir(self) -> Path:
        return Path(self.data["companion"]["home_dir"]).expanduser()

    def set(self, section: str, key: str, value: Any) -> None:
        """Change one value and persist only the user's overrides."""
        self.data.setdefault(section, {})[key] = value
        overrides = _load_user_file()
        overrides.setdefault(section, {})[key] = value
        CONFIG_DIR.mkdir(parents=True, exist_ok=True)
        CONFIG_FILE.write_text(tomli_w.dumps(overrides))


def _load_user_file() -> dict:
    if CONFIG_FILE.exists():
        with CONFIG_FILE.open("rb") as f:
            return tomllib.load(f)
    return {}


def load_config() -> Config:
    cfg = Config(_deep_merge(DEFAULTS, _load_user_file()))
    ensure_dirs(cfg)
    return cfg


def ensure_dirs(cfg: Config) -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    CONFIG_DIR.mkdir(parents=True, exist_ok=True)
    for sub in ("gallery", "notes", "world"):
        (cfg.home_dir / sub).mkdir(parents=True, exist_ok=True)
