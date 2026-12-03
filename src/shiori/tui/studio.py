"""Image Heaven: independent image batches with incremental result tiles."""

from __future__ import annotations

import asyncio

from textual import events
from textual.app import ComposeResult
from textual.binding import Binding
from textual.containers import Grid, Horizontal, Vertical, VerticalScroll
from textual.widgets import Button, Input, Label, ProgressBar, Select, Static, TextArea

from .screens import GalleryGrid, GalleryScreen, ScreenHeader
from .widgets import Photo


class StudioScreen(GalleryScreen):
    BINDINGS = [
        Binding("escape", "close", "Back", priority=True),
        Binding("ctrl+enter", "generate", "Generate", priority=True),
        ("f", "favorite", "Favourite"),
        ("d", "delete", "Delete"),
        ("left", "move(-1)", "Previous"),
        ("right", "move(1)", "Next"),
        ("up", "vertical(-1)", "Up"),
        ("down", "vertical(1)", "Down"),
        ("enter", "view", "View"),
    ]

    def __init__(self, *, prompt="", subject="shiori"):
        super().__init__()
        self.prefill_prompt, self.prefill_subject = prompt, subject
        self.jobs = {}
        self.current_job = None
        self.starting = False
        self.serial = 0
        self._job_lock = asyncio.Lock()

    @property
    def favorites(self):
        return False

    def compose(self) -> ComposeResult:
        yield ScreenHeader(
            "Image Heaven", "Ctrl+Enter generate   F favourite   D delete   Enter view   Esc back"
        )
        yield TextArea(
            id="studio-prompt",
            placeholder="Describe the image you want to make…",
            show_line_numbers=False,
            highlight_cursor_line=False,
        )
        with Grid(id="studio-controls"):
            with Horizontal(classes="studio-control"):
                yield Label("Count")
                yield Input("1", type="integer", id="studio-count", select_on_focus=True)
            with Horizontal(classes="studio-control"):
                yield Label("Spice")
                yield Select([(str(i), i) for i in range(4)], value=0, allow_blank=False, id="studio-spice")
            with Horizontal(classes="studio-control"):
                yield Label("Shape")
                yield Select(
                    [(name.title(), name) for name in ("portrait", "landscape", "square")],
                    value="portrait",
                    allow_blank=False,
                    id="studio-orientation",
                )
            with Horizontal(classes="studio-control"):
                yield Label("Subject")
                yield Select(
                    [("Shiori", "shiori"), ("None", "none")],
                    value="shiori",
                    allow_blank=False,
                    id="studio-subject",
                )
            with Horizontal(classes="studio-control"):
                yield Label("Seed")
                yield Input(placeholder="Random", id="studio-seed", type="integer")
            with Horizontal(id="studio-actions"):
                yield Button("Generate", id="studio-generate")
                yield Button("Cancel", id="studio-cancel", disabled=True)
        with Horizontal(classes="job-progress"):
            yield Static("Ready", id="studio-stage", markup=False)
            yield ProgressBar(total=100, show_eta=False, id="studio-progress")
        yield Static("", id="studio-error", classes="job-error", markup=False)
        yield VerticalScroll(id="gallery-grid")

    async def on_mount(self, event: events.Mount | None = None) -> None:
        if event is not None:
            event.prevent_default()  # Gallery's mount handler would replace the job grid.
        reply = await self.app.request("rp_list")
        self.set_subjects(reply.get("roleplays", []))
        self.query_one("#studio-prompt", TextArea).load_text(self.prefill_prompt)
        options = {value for _, value in self.query_one("#studio-subject", Select)._options}
        if self.prefill_subject in options:
            self.query_one("#studio-subject", Select).value = self.prefill_subject
        reply = await self.app.request("studio_history", limit=20)
        if reply.get("ev") == "error":
            self.error(reply.get("message", "Could not load earlier jobs"))
        else:
            for job in reply.get("jobs", []):
                await self.ensure_job(job["job_id"], job.get("prompt", ""), 0)
                for image in job.get("images", []):
                    await self.add_image(job["job_id"], image)
        for job_id, job in self.app.studio_jobs.items():
            await self.restore_job(job_id, job)
        self.query_one("#studio-prompt").focus()

    def set_subjects(self, rows):
        widget = self.query_one("#studio-subject", Select)
        selected = widget.value
        options = [("Shiori", "shiori"), ("None", "none")] + [
            (row["title"], row["slug"]) for row in rows if row.get("status") == "ready"
        ]
        widget.set_options(options)
        widget.value = selected if selected in {value for _, value in options} else "shiori"

    def error(self, text):
        self.query_one("#studio-error", Static).update(str(text))

    def set_running(self, running):
        self.query_one("#studio-generate", Button).disabled = running
        self.query_one("#studio-cancel", Button).disabled = not running or not self.current_job

    async def ensure_job(self, job_id, prompt="", count=0, *, first=False):
        async with self._job_lock:
            return await self._ensure_job(job_id, prompt, count, first=first)

    async def _ensure_job(self, job_id, prompt="", count=0, *, first=False):
        container = self.query_one("#gallery-grid")
        if job_id in self.jobs:
            job = self.jobs[job_id]
            if prompt:
                job["heading"].update(prompt)
            if first and container.children[0] is not job["group"]:
                container.move_child(job["group"], before=0)
        else:
            grid = GalleryGrid(classes="gallery-day studio-results")
            heading = Static(prompt or "Image batch", classes="section-title studio-job-prompt", markup=False)
            group = Vertical(heading, grid, classes="studio-job")
            self.jobs[job_id] = job = {
                "grid": grid,
                "heading": heading,
                "group": group,
                "images": {},
                "placeholders": [],
            }
            if first and container.children:
                await container.mount(group, before=0)
            else:
                await container.mount(group)
        for i in range(len(job["images"]) + len(job["placeholders"]), count):
            tile = Static(f"Image {i + 1}\nWaiting…", classes="studio-placeholder", markup=False)
            job["placeholders"].append(tile)
            await job["grid"].mount(tile)
        return job

    async def add_image(self, job_id, image):
        async with self._job_lock:
            await self._add_image(job_id, image)

    async def _add_image(self, job_id, image):
        job = await self._ensure_job(job_id)
        image_id = image["id"]
        if image_id in job["images"]:
            return
        tile = Photo(image, blur=self.app.blur_spicy, tile=True)
        job["images"][image_id] = tile
        if job["placeholders"]:
            placeholder = job["placeholders"].pop(0)
            await job["grid"].mount(tile, before=placeholder)
            await placeholder.remove()
        else:
            await job["grid"].mount(tile)
        self.rows = [photo.row for photo in self.query(Photo)]

    async def restore_job(self, job_id, data):
        await self.ensure_job(
            job_id, data.get("prompt", ""), data.get("count", 0) if not data.get("done") else 0, first=True
        )
        for image in data.get("images", {}).values():
            await self.add_image(job_id, image)
        if not data.get("done"):
            self.current_job = job_id
            self.set_running(True)
        if data.get("progress"):
            self.show_progress(data["progress"])
        if data.get("done"):
            await self.finish_job(job_id, data.get("error"))

    def show_progress(self, event):
        total, index = int(event.get("total", 1)), int(event.get("index", 0))
        self.query_one("#studio-stage", Static).update(f"image {index}/{total}")
        pct = 100 * (max(0, index - 1) + float(event.get("pct", 0)) / 100) / max(1, total)
        self.query_one("#studio-progress", ProgressBar).update(progress=max(0, min(100, pct)))

    async def finish_job(self, job_id, error=None):
        async with self._job_lock:
            await self._finish_job(job_id, error)

    async def _finish_job(self, job_id, error=None):
        if job_id in self.jobs:
            job = self.jobs[job_id]
            for tile in job["placeholders"]:
                await tile.remove()
            job["placeholders"].clear()
        if self.current_job == job_id:
            self.current_job = None
            self.set_running(False)
            self.query_one("#studio-stage", Static).update("Stopped" if error else "Complete")
            if not error:
                self.query_one("#studio-progress", ProgressBar).update(progress=100)
            if error:
                self.error(error)

    async def handle_daemon_event(self, event):
        if not self.is_mounted:
            return
        kind, job_id = event.get("ev"), event.get("job_id")
        if kind == "studio_progress" and job_id == self.current_job:
            self.show_progress(event)
        elif kind == "studio_image":
            if event.get("prompt") and job_id not in self.jobs:
                await self.ensure_job(job_id, event["prompt"], first=True)
            await self.add_image(job_id, event["image"])
        elif kind == "studio_done":
            await self.finish_job(job_id, event.get("error"))
        elif kind == "rp_list":
            self.set_subjects(event.get("roleplays", []))
        elif kind in {"rp_updated", "rp_created", "rp_deleted"}:
            self.set_subjects(list(self.app.roleplays.values()))

    async def action_generate(self):
        if self.current_job or self.starting:
            return
        prompt = self.query_one("#studio-prompt", TextArea).text.strip()
        try:
            count = int(self.query_one("#studio-count", Input).value)
            seed_text = self.query_one("#studio-seed", Input).value.strip()
            seed = int(seed_text) if seed_text else None
            if not prompt or not 1 <= count <= 8 or (seed is not None and not 0 <= seed < 2**63 - 8):
                raise ValueError
        except ValueError:
            self.error(
                "Enter a prompt, count 1–8, and an optional nonnegative seed below 9223372036854775800."
            )
            return
        fields = {
            "prompt": prompt,
            "count": count,
            "spice": self.query_one("#studio-spice", Select).value,
            "orientation": self.query_one("#studio-orientation", Select).value,
            "subject": self.query_one("#studio-subject", Select).value,
        }
        if seed is not None:
            fields["seed"] = seed
        self.starting = True
        self.set_running(True)
        self.error("")
        try:
            reply = await self.app.request("studio_generate", **fields)
            if reply.get("ev") != "studio_started":
                self.error(reply.get("message", "Could not start image batch"))
                self.set_running(False)
                return
            job_id = reply["job_id"]
            data = self.app.studio_jobs.setdefault(job_id, {"images": {}})
            data.update(prompt=prompt, count=count)
            self.current_job = job_id
            self.set_running(True)
            if message := reply.get("message"):
                self.error(message)
            if "spice_cap" in reply and fields["spice"] > reply["spice_cap"]:
                self.query_one("#studio-spice", Select).value = reply["spice_cap"]
            await self.restore_job(job_id, data)
            # Results may already have arrived while the correlated reply was in flight.
            if not data.get("done"):
                self.current_job = job_id
                self.set_running(True)
                if not data.get("progress"):
                    self.query_one("#studio-stage", Static).update(f"image 0/{count} · queued")
                    self.query_one("#studio-progress", ProgressBar).update(progress=0)
        finally:
            self.starting = False

    async def action_cancel(self):
        if self.current_job:
            reply = await self.app.request("studio_cancel", job_id=self.current_job)
            if reply.get("ev") == "error":
                self.error(reply.get("message", "Could not cancel"))
            else:
                self.query_one("#studio-stage", Static).update("Cancelling…")

    async def remove_tile(self, image_id):
        for job_id, job in self.jobs.items():
            tile = job["images"].pop(image_id, None)
            if tile:
                await tile.remove()
                cached = self.app.studio_jobs.get(job_id, {})
                cached.get("images", {}).pop(image_id, None)
                break
        self.rows = [photo.row for photo in self.query(Photo)]
        self.index = min(self.index, max(0, len(self.rows) - 1))
        if self.rows:
            self.focus_selected()

    def check_action(self, action, parameters):
        if action in {"favorite", "delete", "move", "vertical", "view"}:
            return isinstance(self.focused, Photo)
        return True

    async def on_button_pressed(self, event: Button.Pressed):
        if event.button.id in {"studio-generate", "studio-cancel"}:
            event.stop()
            self.run_worker(
                self.action_generate() if event.button.id == "studio-generate" else self.action_cancel(),
                group="studio-action",
                exclusive=True,
            )
