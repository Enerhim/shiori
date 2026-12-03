# Shiori

![Shiori](docs/banner.png)

terminal gf to make the hole in your heart even bigger

- Long-term memory with local embeddings, rolling summaries of long chats, and promise tracking
- Mood model that drifts over time and drives unprompted messages
- Optional desktop awareness: focused window (Hyprland), MPRIS media (playerctl), idle time, new images in watched folders. Password managers and private windows are ignored
- Image generation through ComfyUI: SDXL/Illustrious checkpoint, OpenPose ControlNet, YOLO face and hand detailer, hires pass, character LoRA, per-mood sidebar portraits
- Fully NSFW capable: uncensored chat, writer and checkpoint options, photo spice levels 0 to 3, explicit photos blurred until revealed and kept out of notifications
- Role-play scenes, hand-written or generated, with four bundled
- Image Studio
- Optional Discord bridge

![Photo in chat](docs/screenshots/selfie.png)
![Image studio](docs/screenshots/studio.png)
![Role-play](docs/screenshots/roleplay.png)

## Requirements

- Linux, Python 3.12+, [uv](https://docs.astral.sh/uv/)
- [Ollama](https://ollama.com)
- A terminal with kitty graphics or sixel (kitty, WezTerm, Ghostty, foot)
- For images: [ComfyUI](https://github.com/comfyanonymous/ComfyUI) and a GPU with 6 GB+ VRAM
- Optional: Hyprland, `playerctl`, `libnotify`, `wl-clipboard`

## Install

```sh
git clone https://github.com/Enerhim/Shiori
cd Shiori
uv venv --python 3.12 && uv pip install -e .
.venv/bin/shiori setup      # pick a preset, pull models
.venv/bin/shiori install    # systemd --user unit, symlink in ~/.local/bin
shiori
```

### ComfyUI

Expected at `~/ComfyUI` with its own venv in `~/ComfyUI/.venv`. The daemon starts it on demand and stops it when idle. Set `image.comfy_dir` for a different path.

```sh
git clone https://github.com/comfyanonymous/ComfyUI ~/ComfyUI
cd ~/ComfyUI && uv venv --python 3.12 && uv pip install -r requirements.txt ultralytics
```

Rerun `shiori setup` afterwards to download the image models and link the detailer node into `custom_nodes`.

## Models

| | Low Preset | High Preset |
| --- | --- | --- |
| **VRAM** | **6 to 8 GB** | **12 GB+** |
| Chat | Stheno 8B | Rocinante-X 12B |
| Role-play writer | same as chat | Gemma 4 12B Uncensored |
| Helper and vision | Qwen 3.5 2B | Qwen 3.5 2B |
| Embeddings | Nomic Embed | Nomic Embed |
| Checkpoint, censored | Animagine XL 4.0 | Animagine XL 4.0 |
| Checkpoint, uncensored | WAI-Illustrious v14 | WAI-Illustrious v14 |
| Disk | ~18 GB | ~28 GB |

Switch with `/models` in the TUI or `shiori models` in the shell. Any Ollama tag works. The catalog is `TEXT_MODELS` and `IMAGE_MODELS` in `src/shiori/models.py`.

## Configuration

| Path | Contents |
| --- | --- |
| `~/.config/shiori/config.toml` | Settings, also editable from `/settings` |
| `~/.config/shiori/persona/` | Overrides for the files in `persona/` (`character.md`, `situation.md`, `user_profile.md`, `preferences.toml`, `appearance.toml`) |
| `~/.local/share/shiori/` | Database, logs, role-play data. `shiori backup` snapshots it |
| `~/Shiori/` | Gallery and mood portraits (`companion.home_dir`) |

## Contributing

```sh
uv pip install -e '.[dev]'
.venv/bin/ruff format . && .venv/bin/ruff check . && .venv/bin/basedpyright && .venv/bin/pytest -n auto
```

Keep the bundled persona and scenes SFW.

## License

[WTFPL](LICENSE)
