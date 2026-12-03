"""`shiori setup` and `shiori models`: the command-line side of the model picker.

``setup`` is the first thing a new user runs. It looks at the GPU, suggests a preset,
writes it to the config and downloads every model it needs (Ollama models through
Ollama, image models into ComfyUI). Nothing here needs the daemon to be running.
"""

from __future__ import annotations

import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any

from . import config, models

Ask = Callable[[str], str]


def _bar(fraction: float, width: int = 28) -> str:
    filled = int(max(0.0, min(1.0, fraction)) * width)
    return "[" + "#" * filled + "-" * (width - filled) + "]"


def _printer(label: str):
    """A progress callback that redraws one terminal line."""

    async def progress(fraction: float, status: str) -> None:
        line = f"\r  {label[:38]:<38} {_bar(fraction)} {fraction * 100:5.1f}%  {status[:20]:<20}"
        sys.stdout.write(line)
        sys.stdout.flush()

    return progress


def _choose(ask: Ask, question: str, options: list[str], default: str) -> str:
    """Ask until the answer is one of ``options``; empty input picks the default."""
    hint = "/".join(o.upper() if o == default else o for o in options)
    while True:
        answer = ask(f"{question} [{hint}] ").strip().lower() or default
        if answer in options:
            return answer
        print(f"  Please answer one of: {', '.join(options)}")


def _label(name: str) -> str:
    """The catalog's short name for a model, else its name (progress lines are narrow)."""
    return next((m.label for m in models.TEXT_MODELS if m.name == name), name)


def _check_disk(hardware: models.Hardware, gigabytes: float, ask: Ask, assume_yes: bool) -> None:
    """Warn before starting downloads that cannot fit."""
    if hardware.disk_free_gb <= 0 or gigabytes + 2 < hardware.disk_free_gb:
        return
    print(f"These downloads need about {gigabytes:.0f} GB but only {hardware.disk_free_gb:.0f} GB is free.")
    if assume_yes or _choose(ask, "Continue anyway?", ["y", "n"], "n") != "y":
        raise RuntimeError("not enough free disk space; free some up or pick the low end preset")


def describe_hardware(hardware: models.Hardware) -> str:
    gpu = f"{hardware.gpu}, {hardware.vram_gb:.0f} GB VRAM" if hardware.gpu else "no supported GPU found"
    return f"{gpu}; {hardware.ram_gb:.0f} GB RAM; {hardware.disk_free_gb:.0f} GB free disk"


async def setup(
    *,
    preset_key: str | None = None,
    content: str | None = None,
    images: bool | None = None,
    assume_yes: bool = False,
    ask: Ask = input,
) -> None:
    """Interactive first-run setup. Flags skip the matching questions."""
    cfg = config.load_config()
    comfy_dir = Path(cfg["image"]["comfy_dir"]).expanduser()
    hardware = models.detect_hardware(comfy_dir)
    recommended = models.recommend_preset(hardware)
    print(f"Hardware: {describe_hardware(hardware)}")
    for preset in models.PRESETS.values():
        mark = "  <- recommended" if preset is recommended else ""
        print(f"  {preset.key:<5} {preset.label}: {preset.summary}{mark}")

    if preset_key is None:
        preset_key = (
            recommended.key if assume_yes else _choose(ask, "Preset?", list(models.PRESETS), recommended.key)
        )
    preset = models.PRESETS.get(preset_key)
    if preset is None:
        raise ValueError(f"unknown preset {preset_key!r}; use one of {', '.join(models.PRESETS)}")
    if images is None:
        images = assume_yes or _choose(ask, "Set up photos too (needs ComfyUI)?", ["y", "n"], "y") == "y"
    if images and content is None:
        content = (
            "censored" if assume_yes else _choose(ask, "Photo model?", ["censored", "uncensored"], "censored")
        )
    content = content or "censored"

    models.apply_preset(cfg, preset, content)
    cfg.set("image", "enabled", bool(images))
    names, files = models.preset_files(preset, content)
    print(f"Saved the {preset.label} preset to {config.CONFIG_FILE}")

    ollama = models.Ollama(cfg["models"]["ollama_url"])
    try:
        try:
            installed = await ollama.installed()
        except Exception as exc:
            raise RuntimeError(
                f"cannot reach Ollama at {cfg['models']['ollama_url']} ({exc}). Start it with `ollama serve` and rerun."
            ) from None
        missing = [n for n in names if n not in installed and f"{n}:latest" not in installed]
        needed = sum(m.size_gb for m in models.TEXT_MODELS if m.name in missing)
        if images:
            needed += sum(
                m.size_gb
                for f in files
                if (m := models.image_model(f)) is not None and not models.comfy_file(comfy_dir, m).is_file()
            )
        _check_disk(hardware, needed, ask, assume_yes)
        for name in missing:
            print(f"Pulling {name}")
            await ollama.pull(name, _printer(_label(name)))
            print()
        if not missing:
            print("All language models are already installed.")
    finally:
        await ollama.close()

    if images:
        await setup_images(comfy_dir, files)
    print("Done. Run `shiori` to start chatting, or `shiori install` to run her as a user service.")


async def setup_images(comfy_dir: Path, files: list[str]) -> None:
    if not (comfy_dir / "main.py").is_file():
        print(
            f"ComfyUI was not found in {comfy_dir}. Install it there (see the README), "
            "or set image.comfy_dir in the config, then run `shiori setup` again."
        )
        return
    for filename in files:
        model = models.image_model(filename)
        if model is None:
            continue
        target = models.comfy_file(comfy_dir, model)
        if target.is_file():
            continue
        print(f"Downloading {model.label} ({model.size_gb:.1f} GB)")
        await models.download_file(model.url, target, _printer(model.filename))
        print()
    link_detailer_node(comfy_dir)


def link_detailer_node(comfy_dir: Path) -> None:
    """Symlink Shiori's YOLO detailer node into ComfyUI's custom_nodes (idempotent)."""
    import os

    source = config.PROJECT_DIR / "comfy_node/shiori_detailer"
    target = comfy_dir / "custom_nodes/shiori_detailer"
    if source.is_dir() and target.parent.is_dir() and not os.path.lexists(target):
        target.symlink_to(source, target_is_directory=True)
        print(f"Linked the detailer node into {target.parent}")


def print_models(state: dict[str, Any]) -> None:
    """Human-readable `shiori models` output from a picker state."""
    installed = state["installed"]
    if state.get("ollama_error"):
        print(f"{state['ollama_error']}. Download status of the language models is unknown.")
    print("Language models")
    for role in models.ROLES:
        name = state["roles"].get(role) or "(same as chat)"
        unknown = bool(state.get("ollama_error"))
        ok = unknown or not state["roles"].get(role) or name in installed or f"{name}:latest" in installed
        print(f"  {role:<7} {name}{'' if ok else '   [not downloaded]'}")
    print("Image models")
    for key, value in state["image"].items():
        print(f"  {key:<14} {value or '(none)'}")
    print("Catalog: shiori models catalog")


def print_catalog() -> None:
    print("Language models (any Ollama model name also works)")
    for m in models.TEXT_MODELS:
        print(f"  {m.label:<26} {','.join(m.roles):<14} {m.size_gb:>5.1f} GB  {m.name}")
    print("Image models")
    for m in models.IMAGE_MODELS:
        print(f"  {m.label:<34} {m.kind:<11} {m.size_gb:>5.2f} GB  {m.filename}")
