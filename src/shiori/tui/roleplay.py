"""Daemon-backed role-play drafts and their portrait sets."""

from __future__ import annotations

import asyncio
import copy
import re
from datetime import datetime
from functools import partial

from textual.binding import Binding
from textual.containers import Grid, Horizontal, Vertical, VerticalScroll
from textual.widgets import Button, Input, Label, ListItem, ListView, ProgressBar, Static, TextArea

from .screens import BaseScreen, EditModal, ImageViewer, RowItem, ScreenHeader
from .typed import ShioriNode
from .widgets import Photo

PORTRAITS = (
    "avatar",
    "sleepy",
    "affectionate",
    "happy",
    "playful",
    "flirty",
    "heated",
    "hurt",
    "angry",
    "annoyed",
    "worried",
    "lonely",
    "jealous",
    "embarrassed",
    "proud",
    "bored",
)
INPUT_TEXT = ("description", "scenario")
INPUT_LISTS = ("romance", "likes", "dislikes", "limits")
GENERATED = ("persona", "scene", "user_pov", "opening", "look", "setting")


class PortraitTile(ShioriNode, Vertical, can_focus=True):
    BINDINGS = [("enter", "view", "View portrait")]

    def __init__(self, label):
        super().__init__(classes="portrait-tile")
        self.label, self.path = label, None
        self.revision = None

    def compose(self):
        yield Static("Not generated", classes="portrait-empty", markup=False)
        yield Static(self.label, classes="portrait-caption", markup=False)

    async def set_path(self, path, revision=None):
        if path == self.path and revision == self.revision:
            return
        self.revision = revision
        if path and path == self.path and self.query(Photo):
            photo = self.query_one(Photo)
            photo._source_version += 1
            photo.loaded = False
            photo._image_loading = False
            photo.load_visible()
            return
        self.path = path
        await self.query(Photo).remove()
        self.query_one(".portrait-empty").display = not bool(path)
        if path:
            photo = Photo({"path": path, "spice": 0}, blur=False, classes="portrait-photo")
            photo.can_focus = False
            await self.mount(photo, before=0)

    def action_view(self):
        if self.path:
            self.app.push_screen(ImageViewer({"path": self.path, "spice": 0}))

    def on_click(self, event):
        event.stop()
        self.focus()
        self.action_view()


class RoleplayScreen(BaseScreen):
    BINDINGS = [
        Binding("escape", "close", "Back", priority=True),
        ("n", "new", "New"),
        ("delete", "delete", "Delete"),
        ("r", "reset", "Defaults"),
        ("s", "start", "Start"),
        Binding("enter", "start", "Start", priority=True),
    ]

    def __init__(self):
        super().__init__()
        self.rows = {}
        self.selected_id = None
        self.baseline = None
        self._saving = None
        self._conflict = False
        self._pending = None
        self._resetting = False
        self.progress = {}
        self.sessions = []
        self._events = asyncio.Lock()  # replies and broadcasts both await widget mounts

    def compose(self):
        yield ScreenHeader("Role-play", "N new   Delete remove   R defaults   Enter / S start   Esc back")
        with Horizontal(id="rp-panes"):
            with Vertical(id="rp-library"):
                yield ListView(id="rp-list")
                yield Static("No personas yet. Press N to create one.", id="rp-empty", markup=False)
                with Vertical(classes="rp-library-actions"):
                    yield Button("New persona", id="rp-new")
                    yield Button("Delete persona", id="rp-delete")
                    yield Button("Restore defaults", id="rp-reset")
            with Vertical(id="rp-detail"):
                yield Static("Select or create a persona", id="rp-selection", markup=False)
                yield Static("Past scenes", classes="section-title")
                yield ListView(id="rp-sessions")
                yield Button("Continue selected scene", id="rp-continue")
                with Horizontal(classes="job-progress"):
                    yield Static("Ready", id="rp-stage", markup=False)
                    yield ProgressBar(total=100, show_eta=False, id="rp-progress")
                yield Static("", id="rp-error", classes="job-error", markup=False)
                with VerticalScroll(id="rp-editor"):
                    for field in ("title", "character"):
                        yield Label(field.title(), classes="field-label")
                        yield Input(id=f"rp-{field}")
                    yield Static(
                        "Shiori plays this character with her own face, hair colour and figure. "
                        "Look tags can change her hairstyle, glasses, makeup and clothes.",
                        classes="rp-face-note",
                        markup=False,
                    )
                    for field in (*INPUT_TEXT, *INPUT_LISTS):
                        yield Label(
                            field.title() + (" (one item per line)" if field in INPUT_LISTS else ""),
                            classes="field-label",
                        )
                        yield TextArea(id=f"rp-{field}", show_line_numbers=False, highlight_cursor_line=False)
                    yield Static("Generate from your notes", classes="section-title")
                    with Grid(classes="rp-actions"):
                        yield Button("Generate", id="rp-generate-text")
                        yield Button("Generate portraits", id="rp-generate-portraits")
                        yield Button("Generate all", id="rp-generate-both")
                    yield Static("Generated fields / editable", classes="section-title")
                    for field in GENERATED:
                        yield Label(
                            {
                                "user_pov": "Your role in the scene",
                                "look": "Look (comma-separated tags)",
                                "setting": "Setting (comma-separated tags)",
                            }.get(field, field.title()),
                            classes="field-label",
                        )
                        if field in ("look", "setting"):
                            yield Input(id=f"rp-{field}")
                        else:
                            yield TextArea(
                                id=f"rp-{field}", show_line_numbers=False, highlight_cursor_line=False
                            )
                    yield Static("Portraits", classes="section-title")
                    with Grid(id="rp-portraits"):
                        for label in PORTRAITS:
                            yield PortraitTile(label)
                with Grid(classes="rp-actions", id="rp-save-actions"):
                    yield Button("Save", id="rp-save")
                    yield Button("Mark ready", id="rp-ready")
                    yield Button("Start", id="rp-start")
                    yield Button("Reload", id="rp-reload")

    def on_mount(self):
        self.query_one("#rp-editor").disabled = True
        self.query_one("#rp-list").focus()
        # Handled in a worker: a reply handled inside on_mount would be dropped (not mounted yet).
        self.run_worker(self.load_list(), group="rp-list")

    async def load_list(self):
        await self.handle_daemon_event(await self.app.request("rp_list"))

    def fields(self):
        def value(field: str) -> str:
            widget = self.query_one(f"#rp-{field}")
            if isinstance(widget, Input):
                return widget.value
            assert isinstance(widget, TextArea)
            return widget.text

        return {
            "title": value("title"),
            "character": value("character"),
            "inputs": {
                key: (
                    [line.strip() for line in value(key).splitlines() if line.strip()]
                    if key in INPUT_LISTS
                    else value(key)
                )
                for key in (*INPUT_TEXT, *INPUT_LISTS)
            },
            **{key: value(key) for key in GENERATED},
        }

    @property
    def dirty(self):
        return self.baseline is not None and self.fields() != self.baseline

    @staticmethod
    def row_fields(row):
        inputs = row.get("inputs") or {}
        return {
            "title": row.get("title", ""),
            "character": row.get("character", ""),
            "inputs": {
                key: inputs.get(key, [] if key in INPUT_LISTS else "") for key in (*INPUT_TEXT, *INPUT_LISTS)
            },
            **{key: row.get(key, "") for key in GENERATED},
        }

    def row_label(self, row):
        active = getattr(self.app, "identity", {}).get("roleplay_id") == row["id"]
        markers = (" [default]" if row.get("builtin") else "") + (" [active]" if active else "")
        return f"{row['title']}{markers}\n{row.get('character') or 'Unnamed'} · {row.get('status', 'draft')}"

    async def refresh_list(self):
        view = self.query_one("#rp-list", ListView)
        ids = list(self.rows)
        if [getattr(item, "row_id", None) for item in view.children] != ids:
            await view.clear()
            for row in self.rows.values():
                await view.append(RowItem(Label(self.row_label(row), markup=False), row_id=row["id"]))
            if self.selected_id in ids:
                view.index = ids.index(self.selected_id)
            elif ids:
                view.index = 0
        else:
            for item, row in zip(view.children, self.rows.values(), strict=False):
                item.query_one(Label).update(self.row_label(row))
        self.query_one("#rp-empty").display = not ids

    async def load_row(self, row):
        self.selected_id = row["id"]
        self.query_one("#rp-editor").disabled = False
        fields = self.row_fields(row)
        self.baseline = copy.deepcopy(fields)
        for key in ("title", "character", *GENERATED, *INPUT_TEXT, *INPUT_LISTS):
            value = fields["inputs"][key] if key in (*INPUT_TEXT, *INPUT_LISTS) else fields[key]
            if isinstance(value, list):
                value = "\n".join(value)
            widget = self.query_one(f"#rp-{key}")
            if isinstance(widget, Input):
                if widget.value != value:
                    widget.value = value
            elif isinstance(widget, TextArea) and widget.text != value:
                widget.load_text(value)
        self.query_one("#rp-selection", Static).update(f"{row['title']} · {row.get('status', 'draft')}")
        for tile in self.query(PortraitTile):
            await tile.set_path((row.get("portraits") or {}).get(tile.label), row.get("updated"))
        self.show_progress(self.progress.get(row["id"], {}))
        self.run_worker(partial(self.load_sessions, row["id"]), group="rp-sessions", exclusive=True)

    async def load_sessions(self, rid):
        reply = await self.app.request("rp_sessions", id=rid)
        await self.handle_daemon_event(reply)

    async def action_continue(self):
        async with self._events:
            view = self.query_one("#rp-sessions", ListView)
            if view.index is None or view.index >= len(self.sessions):
                return
            if self.dirty:
                self.query_one("#rp-error", Static).update(
                    "Save or discard your persona edits before continuing a past scene."
                )
                return
            session_id = self.sessions[view.index]["id"]
        # Outside the lock: a daemon event arriving meanwhile needs it, and the reply waits behind that event.
        reply = await self.app.request("rp_continue", session_id=session_id)
        if not self.show_error(reply):
            self.dismiss()

    async def select_row(self, rid):
        if rid == self.selected_id or rid not in self.rows:
            return
        if self.dirty:

            def selected(answer):
                if answer:
                    self.run_worker(self.load_row(self.rows[rid]))
                else:
                    ids = list(self.rows)
                    self.query_one("#rp-list", ListView).index = ids.index(self.selected_id)

            self.app.push_screen(EditModal("Discard unsaved changes?", confirm=True), selected)
        else:
            await self.load_row(self.rows[rid])

    async def on_list_view_highlighted(self, event: ListView.Highlighted):
        if event.list_view.id == "rp-list" and isinstance(event.item, RowItem):
            await self.select_row(event.item.row_id)

    async def on_list_view_selected(self, event: ListView.Selected):
        if event.list_view.id == "rp-list" and isinstance(event.item, RowItem):
            await self.select_row(event.item.row_id)

    def show_error(self, reply):
        if reply.get("ev") == "error":
            self.query_one("#rp-error", Static).update(str(reply.get("message", "Request failed")))
            return True
        return False

    def show_progress(self, event):
        stage = event.get("stage", "")
        total, index = event.get("total", 1), event.get("index", 0)
        text = f"portrait {index}/{total}" if stage == "portraits" else ("writing" if stage else "Ready")
        self.query_one("#rp-stage", Static).update(text)
        # pct is progress within the current portrait, rather than the entire set.
        pct = float(event.get("pct", 0))
        if stage == "portraits":
            pct = 100 * (max(0, index - 1) + pct / 100) / max(1, total)
        bar = self.query_one("#rp-progress", ProgressBar)
        bar.update(progress=max(0, min(100, pct)))
        bar.display = bool(stage)  # an idle persona has no job: no empty 0% bar

    async def handle_daemon_event(self, event):
        async with self._events:
            await self._handle_daemon_event(event)

    async def _handle_daemon_event(self, event):
        if not self.is_mounted:
            return
        kind = event.get("ev")
        if kind == "rp_sessions":
            if event.get("roleplay_id") != self.selected_id:
                return
            self.sessions = event.get("sessions", [])
            view = self.query_one("#rp-sessions", ListView)
            await view.clear()
            for session in self.sessions:
                label = (
                    f"{datetime.fromtimestamp(session['started']):%Y-%m-%d %H:%M} · "
                    f"{session.get('length', 0)} messages\n{' '.join(re.sub(r'[*_`#]+', '', session.get('summary') or '').split()) or 'No summary'}"
                )
                await view.append(ListItem(Label(label, markup=False)))
            if not self.sessions:
                await view.append(ListItem(Label("No past scenes"), disabled=True))
            self.query_one("#rp-continue", Button).disabled = not self.sessions
        elif kind == "rp_list":
            if self._resetting:
                self.selected_id = None
                self.baseline = None
            previous = self.rows.get(self.selected_id)
            rows = event.get("roleplays", [])
            self.rows = {row["id"]: row for row in rows}
            if self.selected_id not in self.rows:
                self.selected_id = None
                self.baseline = None
            await self.refresh_list()
            if self.selected_id is None and rows:
                await self.load_row(rows[0])
            elif self.selected_id in self.rows:
                await self.apply_update(self.rows[self.selected_id], previous)
            if not rows:
                self.query_one("#rp-editor").disabled = True
                self.query_one("#rp-selection", Static).update("Select or create a persona")
        elif kind in {"rp_updated", "rp_created", "rp_get"}:
            row = event["row"]
            previous = self.rows.get(row["id"])
            self.rows[row["id"]] = row
            if kind == "rp_updated":
                self.progress.pop(
                    row["id"], None
                )  # a finished stage; a running portrait batch sends progress again
            await self.refresh_list()
            if self.selected_id is None:
                await self.load_row(row)
            elif self.selected_id == row["id"]:
                await self.apply_update(row, previous)
        elif kind == "rp_deleted":
            self.rows.pop(event["id"], None)
            if self.selected_id == event["id"]:
                self.selected_id = None
                self.baseline = None
                self.query_one("#rp-editor").disabled = True
                self.query_one("#rp-selection", Static).update("Select or create a persona")
            await self.refresh_list()
            if self.selected_id is None and self.rows:
                await self.load_row(next(iter(self.rows.values())))
        elif kind == "rp_progress":
            self.progress[event["id"]] = event
            if self.selected_id == event["id"]:
                self.show_progress(event)
        elif kind == "rp_error":
            self.progress.pop(event.get("id"), None)
            if self.selected_id == event.get("id"):
                self.show_progress({})
                self.query_one("#rp-error", Static).update(str(event.get("message", "Generation failed")))
        elif kind == "state":
            await self.refresh_list()

    async def apply_update(self, row, previous):
        if previous == row:
            return
        incoming = self.row_fields(row)
        if self._saving is not None and incoming == self._saving:
            # Acknowledging a save must also preserve edits typed while waiting.
            if self.fields() == self._saving:
                await self.load_row(row)
            else:
                self.baseline = copy.deepcopy(incoming)
        elif self.dirty and incoming != self.baseline:
            self._pending = row
            if not self._conflict:
                self._conflict = True

                def replace(answer):
                    self._conflict = False
                    if answer and self._pending and self._pending["id"] == self.selected_id:
                        self.run_worker(self.load_row(self._pending))
                    elif not answer:
                        self.query_one("#rp-error", Static).update(
                            "Update available. Save your edits or Reload to use it."
                        )

                self.app.push_screen(
                    EditModal("A generated or remote update arrived. Replace unsaved changes?", confirm=True),
                    replace,
                )
        elif not self.dirty:
            await self.load_row(row)
        else:
            for tile in self.query(PortraitTile):
                await tile.set_path((row.get("portraits") or {}).get(tile.label), row.get("updated"))

    async def action_save(self):
        if self.selected_id is None:
            return False
        self._saving = copy.deepcopy(self.fields())
        reply = await self.app.request("rp_update", id=self.selected_id, fields=self._saving)
        try:
            if self.show_error(reply):
                return False
            # A matching broadcast may have already applied this row.
            if reply.get("row"):
                row = reply["row"]
                self.rows[row["id"]] = row
                if self.fields() == self._saving:
                    await self.load_row(row)
                else:
                    self.baseline = copy.deepcopy(self.row_fields(row))
                await self.refresh_list()
            self.query_one("#rp-error", Static).update("Saved")
            return True
        finally:
            self._saving = None

    def action_new(self):
        def create(title):
            if title and title.strip():
                self.run_worker(self.create_row(title.strip()))

        def open_new(answer: str | None = "yes"):
            if answer:
                self.app.push_screen(EditModal("New persona title"), create)

        if self.dirty:
            self.app.push_screen(EditModal("Discard unsaved changes?", confirm=True), open_new)
        else:
            open_new()

    async def create_row(self, title):
        reply = await self.app.request("rp_create", title=title)
        if not self.show_error(reply) and reply.get("row"):
            row = reply["row"]
            self.rows[row["id"]] = row
            await self.load_row(row)
            await self.refresh_list()
            self.query_one("#rp-list", ListView).index = list(self.rows).index(row["id"])

    def action_delete(self):
        rid = self.selected_id
        if rid is not None:

            async def delete(answer):
                if answer:
                    reply = await self.app.request("rp_delete", id=rid)
                    if not self.show_error(reply):
                        await self.handle_daemon_event({"ev": "rp_deleted", "id": rid})

            self.app.push_screen(EditModal("Delete this persona and its portraits?", confirm=True), delete)

    def action_reset(self):
        async def reset(answer):
            if answer:
                self._resetting = True
                try:
                    reply = await self.app.request("rp_reset")
                    if not self.show_error(reply):
                        await self.handle_daemon_event(reply)
                finally:
                    self._resetting = False

        self.app.push_screen(
            EditModal(
                "Restore the default set? This deletes custom personas and unsaved edits.", confirm=True
            ),
            reset,
        )

    async def generate(self, what):
        rid = self.selected_id
        if rid is None:
            return

        async def run(answer: str | None = "yes"):
            if not answer:
                return
            if self.dirty and not await self.action_save():
                return
            reply = await self.app.request("rp_generate", id=rid, what=what)
            if not self.show_error(reply):
                self.query_one("#rp-error", Static).update("Generation queued")

        if what in {"text", "both"} and any(self.fields()[key].strip() for key in GENERATED):
            self.app.push_screen(EditModal("Replace the existing generated fields?", confirm=True), run)
        else:
            await run()

    async def action_ready(self):
        if self.selected_id is not None and (not self.dirty or await self.action_save()):
            reply = await self.app.request("rp_set_ready", id=self.selected_id)
            if not self.show_error(reply):
                await self.handle_daemon_event(reply)

    async def action_start(self):
        if self.selected_id is not None and (not self.dirty or await self.action_save()):
            reply = await self.app.request("rp_start", id=self.selected_id)
            if not self.show_error(reply):
                self.dismiss()

    def check_action(self, action, parameters):
        if action in {"new", "delete", "reset", "start"}:
            return isinstance(self.focused, ListView)
        return True

    def _dismiss_if_confirmed(self, answer: str | None) -> None:
        if answer:
            self.dismiss()

    def action_close(self):
        if self.dirty:
            self.app.push_screen(
                EditModal("Discard unsaved changes?", confirm=True),
                self._dismiss_if_confirmed,
            )
        else:
            self.dismiss()

    async def on_button_pressed(self, event: Button.Pressed):
        event.stop()
        key = event.button.id or ""
        if key == "rp-continue":
            self.run_worker(self.action_continue(), group="rp-action", exclusive=True)
        elif key in {"rp-new", "rp-delete", "rp-reset"}:
            getattr(self, "action_" + key[3:])()
        elif key in {"rp-save", "rp-ready", "rp-start"}:
            self.run_worker(getattr(self, "action_" + key[3:])(), group="rp-action", exclusive=True)
        elif key.startswith("rp-generate-"):
            self.run_worker(
                self.generate(key.removeprefix("rp-generate-")), group="rp-action", exclusive=True
            )
        elif key == "rp-reload" and self.selected_id is not None:

            async def reload(answer: str | None = "yes"):
                if answer:
                    await self.load_row(self.rows[self.selected_id])

            if self.dirty:
                self.app.push_screen(EditModal("Discard unsaved changes?", confirm=True), reload)
            else:
                await reload()
