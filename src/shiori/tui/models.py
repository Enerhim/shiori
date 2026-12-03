"""The model picker: one screen to choose, download and switch every model Shiori uses.

Open it with /models or Ctrl+O. The top section applies a whole preset (low end or
high end, with censored or uncensored photos) and downloads whatever is missing. The
rows below change one model at a time; picking a model that is not installed yet
downloads it first. Everything goes through the daemon (see shiori/model_service.py).
"""

from __future__ import annotations

from collections.abc import Awaitable, Callable
from functools import partial
from typing import Any

from rich.text import Text
from textual.binding import Binding
from textual.containers import Horizontal, Vertical, VerticalScroll
from textual.screen import ModalScreen
from textual.widgets import Button, Label, OptionList, ProgressBar, Static
from textual.widgets.option_list import Option

from .screens import BaseScreen, EditModal, ScreenHeader
from .typed import ShioriNode

ROLE_LABELS = {
    "chat": "Chat",
    "helper": "Helper",
    "vision": "Vision",
    "embed": "Memory embeddings",
    "writer": "Role-play writer",
}
IMAGE_LABELS = {
    "checkpoint": ("Image model", "checkpoint"),
    "lora": ("Character LoRA", "lora"),
    "controlnet": ("Pose ControlNet", "controlnet"),
    "upscale_model": ("Upscaler", "upscaler"),
}
CUSTOM = "\0custom"
NONE = "\0none"


def _size(gb: float) -> str:
    return f"{gb:.1f} GB" if gb >= 1 else f"{gb * 1000:.0f} MB"


class PickerModal(ShioriNode, ModalScreen[str | None]):
    """A list of choices for one slot; returns the chosen value, or None when cancelled."""

    BINDINGS = [Binding("escape", "cancel", "Cancel")]

    def __init__(self, title: str, options: list[Option]) -> None:
        super().__init__()
        self.title_text, self.options = title, options

    def compose(self):
        with Vertical(id="modal-box", classes="picker-box"):
            yield Label(self.title_text, classes="modal-title")
            yield OptionList(*self.options, id="picker-options")
            yield Static("Enter choose   Esc cancel", classes="picker-hint")

    def on_option_list_option_selected(self, event: OptionList.OptionSelected) -> None:
        self.dismiss(event.option.id)

    def action_cancel(self) -> None:
        self.dismiss(None)


class ModelsScreen(BaseScreen):
    BINDINGS = [
        Binding("escape", "close", "Back", priority=True),
        Binding("r", "refresh", "Refresh"),
    ]

    def __init__(self) -> None:
        super().__init__()
        self.data: dict[str, Any] = {}

    def compose(self):
        yield ScreenHeader("Models", "Enter choose   R refresh   Esc back")
        with VerticalScroll(id="models-content"):
            yield Static("", id="models-hardware", markup=False)
            yield Static("", id="models-warning", markup=False)
            yield Static("Quick setup", classes="section-title")
            with Vertical(id="models-presets"):
                pass
            with Horizontal(id="models-download"):
                yield Static("", id="models-download-label", markup=False)
                yield ProgressBar(total=100, show_eta=False, id="models-progress")
                yield Button("Cancel", id="models-cancel")
            yield Static("Language models (Ollama)", classes="section-title")
            for role, label in ROLE_LABELS.items():
                with Horizontal(classes="setting"):
                    yield Label(label)
                    yield Button("…", id=f"role-{role}", classes="model-link")
            yield Static("Image models (ComfyUI)", classes="section-title")
            for key, (label, _) in IMAGE_LABELS.items():
                with Horizontal(classes="setting"):
                    yield Label(label)
                    yield Button("…", id=f"image-{key}", classes="model-link")
            yield Static("", id="models-help", classes="models-help", markup=False)

    async def on_mount(self) -> None:
        self.query_one("#models-download").display = False
        await self.action_refresh()

    async def action_refresh(self) -> None:
        reply = await self.app.request("models_list")
        if reply.get("ev") == "models":
            await self.show(reply)

    async def show(self, data: dict) -> None:
        self.data = data
        hw = data["hardware"]
        gpu = f"{hw['gpu']} ({hw['vram_gb']:.0f} GB)" if hw["gpu"] else "no GPU found"
        recommended = next(p["label"] for p in data["presets"] if p["key"] == data["recommended"])
        self.query_one("#models-hardware", Static).update(
            f"{gpu}   RAM {hw['ram_gb']:.0f} GB   Free disk {hw['disk_free_gb']:.0f} GB   "
            f"Recommended: {recommended}"
        )
        warning = self.query_one("#models-warning", Static)
        warning.update(data.get("ollama_error") or "")
        warning.display = bool(data.get("ollama_error"))
        await self.show_presets(data)
        for role in ROLE_LABELS:
            self._label(
                f"#role-{role}",
                data["roles"].get(role) or "Same as chat",
                self._installed(data["roles"].get(role, "")),
            )
        for key, (_, kind) in IMAGE_LABELS.items():
            value = data["image"].get(key) or "None"
            present = value in data["installed_files"] or value in data["local_files"].get(key, [])
            self._label(
                f"#image-{key}", value, present or value == "None", kind == "lora" and value == "None"
            )
        self.query_one("#models-help", Static).update(
            "Models download into Ollama and " + data["comfy_dir"] + "/models. "
            "Any Ollama model works: choose Custom and type its name."
        )
        self.query_one("#models-download").display = (
            bool(data.get("busy")) or self.query_one("#models-download").display
        )

    async def show_presets(self, data: dict) -> None:
        box = self.query_one("#models-presets", Vertical)
        await box.remove_children()
        for preset in data["presets"]:
            mark = "  (recommended)" if preset["key"] == data["recommended"] else ""
            row = Vertical(classes="preset-card")
            await box.mount(row)
            await row.mount(Static(Text(preset["label"] + mark, style="bold"), classes="preset-title"))
            await row.mount(Static(preset["summary"], classes="preset-summary", markup=False))
            actions = Horizontal(classes="preset-actions")
            await row.mount(actions)
            await actions.mount(
                Button("Censored photos", id=f"preset-{preset['key']}-censored"),
                Button("Uncensored photos", id=f"preset-{preset['key']}-uncensored"),
            )

    def _installed(self, name: str) -> bool:
        if not name:
            return True
        installed = self.data.get("installed", {})
        # Ollama lists library models with an explicit tag ("nomic-embed-text:latest").
        return name in installed or f"{name}:latest" in installed

    def _label(self, selector: str, value: str, installed: bool, optional: bool = False) -> None:
        text = Text(value, overflow="ellipsis", no_wrap=True)
        if not installed and not optional:
            text.append("  not downloaded", style="italic")
        self.query_one(selector, Button).label = text

    # ---- choosing ------------------------------------------------------------------

    def role_options(self, role: str) -> list[Option]:
        options: list[Option] = []
        catalog = {m["name"] for m in self.data["text_models"]}
        for model in self.data["text_models"]:
            if role not in model["roles"]:
                continue
            state = "installed" if self._installed(model["name"]) else f"download {_size(model['size_gb'])}"
            vram = f", ~{model['vram_gb']:.0f} GB VRAM" if model["vram_gb"] else ", CPU"
            options.append(Option(f"{model['label']}  ({state}{vram})\n  {model['note']}", id=model["name"]))
        others = [
            n for n in self.data["installed"] if n not in catalog and n.removesuffix(":latest") not in catalog
        ]
        options += [Option(f"{name}  (installed)", id=name) for name in sorted(others)]
        if role == "writer":
            options.insert(0, Option("Same as the chat model", id=NONE))
        options.append(Option("Custom Ollama model…", id=CUSTOM))
        return options

    def image_options(self, key: str) -> list[Option]:
        kind = IMAGE_LABELS[key][1]
        options: list[Option] = []
        catalog = set()
        for model in self.data["image_models"]:
            if model["kind"] != kind:
                continue
            catalog.add(model["filename"])
            state = (
                "installed"
                if model["filename"] in self.data["installed_files"]
                else f"download {_size(model['size_gb'])}"
            )
            options.append(Option(f"{model['label']}  ({state})\n  {model['note']}", id=model["filename"]))
        options += [
            Option(f"{name}  (installed)", id=name)
            for name in self.data["local_files"].get(key, [])
            if name not in catalog
        ]
        if key == "lora":
            options.insert(0, Option("No LoRA", id=NONE))
        if not options:
            options.append(Option("Nothing installed yet; put files in ComfyUI/models", disabled=True))
        return options

    async def on_button_pressed(self, event: Button.Pressed) -> None:
        event.stop()
        button_id = event.button.id or ""
        if not self.data:
            return
        if button_id == "models-cancel":
            await self.app.request("models_cancel")
        elif button_id.startswith("preset-"):
            _, preset, content = button_id.split("-")
            await self.apply_preset(preset, content)
        elif button_id.startswith("role-"):
            role = button_id[5:]
            self.app.push_screen(
                PickerModal(f"{ROLE_LABELS[role]}: {self.data['role_help'][role]}", self.role_options(role)),
                partial(self._picked, self.choose_role, role),
            )
        elif button_id.startswith("image-"):
            key = button_id[6:]
            self.app.push_screen(
                PickerModal(IMAGE_LABELS[key][0], self.image_options(key)),
                partial(self._picked, self.choose_image, key),
            )

    async def apply_preset(self, preset: str, content: str) -> None:
        reply = await self.app.request("models_preset", preset=preset, content=content)
        if reply.get("ev") != "models":
            return
        await self.show(reply)
        card = next(p for p in reply["presets"] if p["key"] == preset)
        names = [n for n in card["needs"]["names"] if not self._installed(n)]
        checkpoint = reply["image"]["checkpoint"]
        files = [f for f in [checkpoint, *card["needs"]["files"][1:]] if f not in reply["installed_files"]]
        if names or files:
            await self.download(names, files)
        else:
            self.notify(f"{card['label']} is ready")

    def _picked(
        self, choose: Callable[[str, str | None], Awaitable[None]], slot: str, choice: str | None
    ) -> None:
        """Modal callback: apply the choice for one slot in the background."""
        self.run_worker(choose(slot, choice.strip() if choice else None))

    async def choose_role(self, role: str, choice: str | None) -> None:
        if not choice:
            return
        if choice == CUSTOM:
            self.app.push_screen(
                EditModal("Ollama model name (as in `ollama pull`)"),
                partial(self._picked, self.choose_role, role),
            )
            return
        name = "" if choice == NONE else choice
        reply = await self.app.request("models_assign", role=role, name=name)
        if reply.get("ev") == "models":
            await self.show(reply)
            if name and not self._installed(name):
                await self.download([name], [])

    async def choose_image(self, key: str, choice: str | None) -> None:
        if choice is None:
            return
        name = "" if choice == NONE else choice
        reply = await self.app.request("models_image", key=key, name=name)
        if reply.get("ev") == "models":
            await self.show(reply)
            catalog = {m["filename"] for m in reply["image_models"]}
            if name in catalog and name not in reply["installed_files"]:
                await self.download([], [name])

    async def download(self, names: list[str], files: list[str]) -> None:
        reply = await self.app.request("models_get", names=names, files=files)
        if reply.get("ev") == "models":
            self.query_one("#models-download").display = True
            self.query_one("#models-download-label", Static).update("Starting download…")

    # ---- daemon events ---------------------------------------------------------------

    async def handle_daemon_event(self, obj: dict) -> None:
        kind = obj.get("ev")
        if kind == "models_progress":
            self.query_one("#models-download").display = True
            item = obj["item"].rsplit("/", 1)[-1]
            self.query_one("#models-download-label", Static).update(f"{item}: {obj.get('status', '')}")
            self.query_one("#models-progress", ProgressBar).update(progress=obj["pct"])
        elif kind == "models_error":
            self.query_one("#models-download").display = False
            if obj.get("message") != "cancelled":
                self.notify(f"Download failed: {obj['message']}", severity="error", markup=False)
        elif kind == "models" and "rid" not in obj:
            self.query_one("#models-download").display = False
            self.notify("Downloads finished")
            await self.show(obj)
