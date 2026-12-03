"""Messenger utility screens backed exclusively by socket requests."""

from __future__ import annotations

import asyncio
import copy
import re
import time
from datetime import datetime, timedelta
from itertools import groupby
from typing import Any

from rich.markup import escape
from rich.text import Text
from textual import events
from textual.app import ComposeResult
from textual.binding import Binding
from textual.containers import Grid, Horizontal, Vertical, VerticalScroll
from textual.screen import ModalScreen
from textual.widget import Widget
from textual.widgets import Button, Checkbox, Input, Label, ListItem, ListView, Markdown, Static, Switch

from shiori.config import DEFAULTS

from .appearance import ChatScreen
from .palette import ACCENTS, BACKGROUND_STYLES, GRADIENTS, SOLIDS, valid_hex
from .phrases import activity_phrase
from .typed import ShioriNode
from .widgets import Photo

HELP = """### Chat
Enter sends a message. Shift+Enter or Ctrl+J inserts a newline.
PageUp and PageDown scroll the conversation.

### Sharing pictures and files
Ctrl+V pastes a copied image as [Image #1]; delete the placeholder to leave it out.
Type @~/path/to/file (or @"~/with spaces.png") to show her a file from your PC.
Dropping a file onto the window works too. Images appear as photos and she sees
what they show; videos and other files appear as [Video] name, [PDF] name, and so on.

### Screens
Ctrl+B toggles the profile. Ctrl+G opens photos.
Ctrl+E opens memories. Ctrl+W opens her room. Ctrl+S opens settings. Ctrl+O opens models.
Escape returns to the conversation. Ctrl+Q quits; the daemon keeps running.

### Commands
/pic [0-3] description requests a photo. /regen regenerates the last reply.
Up on an empty message box edits your last message; Enter resends it and she replies again.
/dnd minutes pauses messages; /dnd off resumes them.
/gallery, /memories, /world, /mood, /settings, /models and /help open their screens.
/roleplay opens the persona manager. /roleplay start <title, character or slug> starts a scene.
/roleplay end returns to Shiori. Type ((out of character)) to speak outside the scene.
/remember <fact> adds a pinned memory that survives chat wipes. /search <words> searches all scenes.
/studio opens Image Heaven for independent image batches; Ctrl+Enter generates.
/wipe clears the chat after asking, /clear-crisis ends a crisis episode, /quit leaves (the daemon keeps running).

### Photos
Arrow keys or a click select a photo. Enter or a double click opens it. Show reveals it.
F toggles favorite.
D asks to delete. Tab cycles All, Favourites, Studio and Role-play. In the viewer, O opens externally, I toggles prompt info, R rerolls, and S remixes in Image Heaven.

### Memories
A adds a pinned memory, E edits, P pins, Delete removes, and + or - changes importance.
Tab switches Memories / Promises; D dismisses a promise. The role-play manager lists past scenes to Continue.
"""


class ScreenHeader(ShioriNode, Horizontal):
    def __init__(self, title: str, hints: str = "Esc back"):
        super().__init__(classes="screen-header")
        self.title, self.hints = title, hints

    def compose(self):
        yield Static(self.title, classes="screen-title", markup=False)
        yield Static(self.hints, classes="screen-hint", markup=False)


class BaseScreen(ChatScreen):
    BINDINGS = [Binding("escape", "close", "Back", priority=True)]

    def action_close(self) -> None:
        self.dismiss()


class RowItem(ShioriNode, ListItem):
    """A list row that remembers the database id it shows."""

    def __init__(self, *children: Widget, row_id: int) -> None:
        super().__init__(*children)
        self.row_id = row_id


class EditModal(ShioriNode, ModalScreen[str | None]):
    BINDINGS = [("escape", "cancel", "Cancel")]

    def __init__(self, title: str, value: str = "", *, confirm: bool = False):
        super().__init__()
        self.prompt, self.value, self.confirm = title, value, confirm

    def compose(self):
        with Vertical(id="modal-box"):
            yield Label(self.prompt, classes="modal-title")
            if not self.confirm:
                yield Input(self.value, id="edit-value")
            with Horizontal(classes="modal-actions"):
                yield Button("Cancel", id="cancel")
                yield Button("Confirm" if self.confirm else "Save", id="save")

    def on_input_submitted(self, event: Input.Submitted) -> None:
        self.dismiss(event.value)

    def on_button_pressed(self, event: Button.Pressed) -> None:
        self.dismiss(
            ("yes" if self.confirm else self.query_one(Input).value) if event.button.id == "save" else None
        )

    def action_cancel(self) -> None:
        self.dismiss(None)


class ImageViewer(BaseScreen):
    BINDINGS = [
        ("escape", "close", "Back"),
        ("f", "favorite", "Favorite"),
        ("o", "open", "Open externally"),
        ("i", "info", "Info"),
        ("r", "reroll", "Reroll"),
        ("s", "remix", "Remix"),
    ]

    def __init__(self, row: dict):
        super().__init__()
        self.row = row

    def compose(self):
        yield ScreenHeader("Photo", "I info   R reroll   S remix   F favorite   O open   Esc back")
        yield Photo(self.row, blur=False, full=True, id="full-photo")
        with VerticalScroll(id="photo-info"):
            yield Static("", id="photo-details", markup=False)

    def on_mount(self):
        self.query_one("#photo-info").display = False
        if self.row.get("id") is not None:
            self.run_worker(self.load_info(), group="photo-info")

    async def load_info(self):
        reply = await self.app.request("image_info", id=self.row["id"])
        if reply.get("image"):
            self.row.update(reply["image"])
        if self.is_mounted:
            self.update_info()

    def update_info(self):
        spec = self.row.get("spec") or {}
        self.query_one("#photo-details", Static).update(
            f"Spice {self.row.get('spice', 0)} · Seed {self.row.get('seed', 'Unknown')} · "
            f"{spec.get('orientation', 'Unknown')} · {self.row.get('source', 'chat')}\n"
            + self.row.get("prompt", "No prompt available")
        )

    def action_info(self):
        self.update_info()
        panel = self.query_one("#photo-info")
        panel.display = not panel.display

    async def action_reroll(self):
        if self.row.get("id") is None:
            self.notify("This picture is not in the gallery")
            return
        reply = await self.app.request("image_reroll", id=self.row["id"])
        if reply.get("ev") == "studio_started":
            self.notify("Reroll queued in Image Heaven")
        else:
            self.notify(reply.get("message", "Could not reroll"), severity="error")

    async def action_remix(self):
        if self.row.get("id") is None:
            self.notify("This picture is not in the gallery")
            return
        await self.load_info()
        from .studio import StudioScreen

        spec = self.row.get("spec") or {}
        subject = spec.get("subject", "shiori")
        if self.row.get("roleplay_id") and "subject" not in spec:
            reply = await self.app.request("rp_get", id=self.row["roleplay_id"])
            subject = (reply.get("row") or {}).get("slug", "shiori")
        self.app.push_screen(
            StudioScreen(
                prompt=spec.get("description") or spec.get("prompt") or self.row.get("prompt", ""),
                subject=subject,
            )
        )

    async def action_favorite(self) -> None:
        if self.row.get("id") is None:
            self.notify("Pictures you shared aren't in her gallery")
            return
        value = not bool(self.row.get("favorite"))
        reply = await self.app.request("image_fav", id=self.row["id"], favorite=value)
        if reply.get("ev") == "ok":
            self.row["favorite"] = value
            for screen in self.app.screen_stack:
                if isinstance(screen, GalleryScreen):
                    await screen.favorite_changed(self.row["id"], value)
            self.notify("Favorited" if value else "Removed favorite")

    async def action_open(self) -> None:
        try:
            proc = await asyncio.create_subprocess_exec(
                "xdg-open",
                self.row["path"],
                stdout=asyncio.subprocess.DEVNULL,
                stderr=asyncio.subprocess.DEVNULL,
            )
            self.run_worker(self.wait_open(proc))
        except OSError as exc:
            self.notify(escape(str(exc)), severity="error")

    async def wait_open(self, proc) -> None:
        try:
            code = await asyncio.wait_for(proc.wait(), 10)
            if code:
                self.notify("Could not open image externally", severity="error")
        except TimeoutError:
            proc.kill()
            await proc.wait()


class GalleryScreen(BaseScreen):
    FILTERS = [
        ("All", False, "all"),
        ("Favourites", True, "all"),
        ("Studio", False, "studio"),
        ("Role-play", False, "roleplay"),
    ]
    BINDINGS = [
        Binding("escape", "close", "Back", priority=True),
        Binding("tab", "filter", "Favorites", priority=True),
        ("f", "favorite", "Favorite"),
        ("d", "delete", "Delete"),
        ("left", "move(-1)", "Previous"),
        ("right", "move(1)", "Next"),
        Binding("up", "vertical(-1)", "Up", priority=True),
        Binding("down", "vertical(1)", "Down", priority=True),
        ("enter", "view", "View"),
    ]

    def __init__(self):
        super().__init__()
        self.filter_index = 0
        self.rows: list[dict] = []
        self.index = 0
        self.loading_more = False
        self.exhausted = False
        self._gallery_revision = 0

    @property
    def favorites(self) -> bool:
        return self.FILTERS[self.filter_index][1]

    def compose(self) -> ComposeResult:
        yield ScreenHeader(
            "Gallery · All", "Arrows select   Enter view   F favorite   D delete   Tab filter   Esc back"
        )
        yield VerticalScroll(id="gallery-grid")

    async def on_mount(self, event: events.Mount | None = None) -> None:
        await self.refresh_gallery()
        self.set_interval(0.25, self.maybe_load_more)

    @staticmethod
    def photo_day(row: dict):
        return datetime.fromtimestamp(float(row.get("ts", 0))).date()

    @staticmethod
    def day_heading(day) -> str:
        today = datetime.now().date()
        if day == today:
            return "Today"
        if day == today - timedelta(days=1):
            return "Yesterday"
        return f"{day:%a} {day.day} {day:%b}" + (f" {day.year}" if day.year != today.year else "")

    async def refresh_gallery(self) -> None:
        self._gallery_revision += 1
        self.exhausted = False
        reply = await self.app.request(
            "gallery", limit=150, favorites=self.favorites, source=self.FILTERS[self.filter_index][2]
        )
        self.rows = sorted(reply.get("images", []), key=lambda row: float(row.get("ts", 0)), reverse=True)
        self.exhausted = len(self.rows) < 150
        content = self.query_one("#gallery-grid")
        await content.remove_children()
        children = []
        for day, rows in groupby(self.rows, key=self.photo_day):
            children.append(Static(self.day_heading(day), classes="section-title day-heading"))
            photos = [Photo(row, blur=self.app.blur_spicy, tile=True) for row in rows]
            children.append(GalleryGrid(*photos, classes="gallery-day"))
        await content.mount(
            *(
                children
                or [Static("No favorites yet" if self.favorites else "No photos yet", classes="empty-state")]
            )
        )
        if self.rows:
            self.index = min(self.index, len(self.rows) - 1)
            self.action_move(0)

    def maybe_load_more(self) -> None:
        if self.loading_more or self.exhausted or not self.rows or self.app.screen is not self:
            return
        content = self.query_one("#gallery-grid")
        if content.scroll_y >= content.max_scroll_y - 12 or self.index >= len(self.rows) - 12:
            self.loading_more = True
            self.run_worker(self.load_more(), group="gallery-page")

    async def load_more(self) -> None:
        revision = self._gallery_revision
        try:
            reply = await self.app.request(
                "gallery",
                limit=150,
                before_id=min(row["id"] for row in self.rows),
                favorites=self.favorites,
                source=self.FILTERS[self.filter_index][2],
            )
            if revision != self._gallery_revision or reply.get("ev") == "error":
                return
            known = {row["id"] for row in self.rows}
            page = reply.get("images", [])
            incoming = [row for row in page if row["id"] not in known]
            incoming.sort(key=lambda row: float(row.get("ts", 0)), reverse=True)
            self.exhausted = len(page) < 150  # the daemon pages by id; duplicates don't mean the end
            content = self.query_one("#gallery-grid")
            last_day = self.photo_day(self.rows[-1])
            for day, group in groupby(incoming, key=self.photo_day):
                photos = [Photo(row, blur=self.app.blur_spicy, tile=True) for row in group]
                if day == last_day:
                    await content.query(GalleryGrid).last().mount(*photos)
                else:
                    await content.mount(
                        Static(self.day_heading(day), classes="section-title day-heading"),
                        GalleryGrid(*photos, classes="gallery-day"),
                    )
                last_day = day
            self.rows.extend(incoming)
        finally:
            self.loading_more = False

    def selected(self) -> dict | None:
        photos = list(self.query(Photo))
        focused = self.app.focused
        if isinstance(focused, Photo) and focused in photos:
            self.index = photos.index(focused)
        return self.rows[self.index] if self.rows else None

    def action_move(self, delta: int) -> None:
        photos = list(self.query(Photo))
        if self.rows and photos and len(photos) == len(self.rows):
            self.selected()
            self.index = max(0, min(len(self.rows) - 1, self.index + delta))
            self.focus_selected()

    def focus_selected(self) -> None:
        photos = list(self.query(Photo))
        if photos:
            self.index = max(0, min(self.index, len(photos) - 1))
            photos[self.index].focus(scroll_visible=False)
            self.query_one("#gallery-grid").scroll_to_widget(photos[self.index], animate=False)

    def action_vertical(self, delta: int) -> None:
        photos = list(self.query(Photo))
        if self.selected() and len(photos) == len(self.rows):
            current = photos[self.index].region
            ys = sorted({photo.region.y for photo in photos})
            target_row = ys.index(current.y) + delta
            if 0 <= target_row < len(ys):
                candidates = [i for i, photo in enumerate(photos) if photo.region.y == ys[target_row]]
                target = min(candidates, key=lambda i: abs(photos[i].region.center[0] - current.center[0]))
                self.action_move(target - self.index)

    async def action_view(self) -> None:
        photos = list(self.query(Photo))
        if self.selected() and self.index < len(photos):
            await photos[self.index].action_view()

    async def action_filter(self) -> None:
        self.filter_index = (self.filter_index + 1) % len(self.FILTERS)
        self.query_one(".screen-title", Static).update("Gallery · " + self.FILTERS[self.filter_index][0])
        self.index = 0
        await self.refresh_gallery()

    async def action_favorite(self) -> None:
        if row := self.selected():
            value = not bool(row.get("favorite"))
            reply = await self.app.request("image_fav", id=row["id"], favorite=value)
            if reply.get("ev") == "ok":
                await self.favorite_changed(row["id"], value)

    async def favorite_changed(self, image_id: int, value: bool) -> None:
        for photo in self.query(Photo):
            if photo.row["id"] == image_id:
                photo.row["favorite"] = value
                if self.favorites and not value:
                    await self.remove_tile(image_id)
                else:
                    photo.update_footer()
                break

    def action_delete(self) -> None:
        if row := self.selected():

            def confirmed(answer):
                if answer:
                    self.run_worker(self.delete_row(row["id"]))

            self.app.push_screen(EditModal("Move this photo to trash?", confirm=True), confirmed)

    async def delete_row(self, image_id: int) -> None:
        reply = await self.app.request("image_delete", id=image_id)
        if reply.get("ev") == "ok":
            await self.remove_tile(image_id)

    async def remove_tile(self, image_id: int) -> None:
        self.selected()
        index = self.index
        for i, photo in enumerate(self.query(Photo)):
            if photo.row["id"] == image_id:
                grid = photo.parent
                assert isinstance(grid, Widget) and isinstance(grid.parent, Widget)
                siblings = list(grid.parent.children)
                heading = siblings[siblings.index(grid) - 1]
                await photo.remove()
                self.rows.pop(i)
                if i < index:
                    index -= 1
                if not grid.children:
                    await grid.remove()
                    await heading.remove()
                break
        if self.rows:
            self.index = index
            self.focus_selected()
        else:
            await self.query_one("#gallery-grid").mount(
                Static("No favorites yet" if self.favorites else "No photos yet", classes="empty-state")
            )


class GalleryGrid(ShioriNode, Grid):
    columns = 3

    def on_resize(self) -> None:
        self.columns = max(1, self.size.width // 30)
        self.styles.grid_size_columns = self.columns


class MemoriesScreen(BaseScreen):
    def __init__(self):
        super().__init__()
        self.promises = False
        self.rows = []

    BINDINGS = [
        Binding("tab", "tab", "Memories / Promises", priority=True),
        ("a", "add", "Add"),
        ("escape", "close", "Back"),
        ("e", "edit", "Edit"),
        ("p", "pin", "Pin"),
        ("delete", "remove", "Delete"),
        ("d", "remove", "Delete"),
        ("+", "importance(1)", "More important"),
        ("-", "importance(-1)", "Less important"),
    ]

    def compose(self):
        yield ScreenHeader(
            "Memories",
            "A add   Tab memories / promises   E edit   P pin   D dismiss   + / - importance   Esc back",
        )
        yield ListView(id="memories")

    async def on_mount(self) -> None:
        await self.refresh_memories()

    async def refresh_memories(self) -> None:
        op = "promises" if self.promises else "memories"
        reply = await self.app.request(op)
        if reply.get("ev") == "error":
            self.rows = []
            await self.query_one(ListView).clear()
            self.notify(reply.get("message", "Could not load list"), severity="error")
            return
        self.rows = reply.get(op, [])
        self.query_one(".screen-title", Static).update("Promises" if self.promises else "Memories")
        view = self.query_one(ListView)
        index = view.index or 0
        await view.clear()
        await view.extend(
            (
                ListItem(Label(f"{row.get('who', '')}: {row['text']}", markup=False))
                if self.promises
                else MemoryItem(row)
            )
            for row in self.rows
        )
        if not self.rows:
            await view.append(
                ListItem(Label("No open promises" if self.promises else "No memories yet"), disabled=True)
            )
        if self.rows:
            view.index = min(index, len(self.rows) - 1)
        view.focus()

    def selected(self) -> dict | None:
        index = self.query_one(ListView).index
        return self.rows[index] if index is not None and index < len(self.rows) else None

    async def change(self, row: dict, **fields) -> None:
        if self.promises:
            return
        await self.app.request("memory_edit", id=row["id"], **fields)
        await self.refresh_memories()

    def action_edit(self) -> None:
        if self.promises:
            return
        if row := self.selected():

            def edited(value):
                if value is not None:
                    self.run_worker(self.change(row, text=value))

            self.app.push_screen(EditModal("Edit memory", row["text"]), edited)

    async def action_pin(self) -> None:
        if row := self.selected():
            await self.change(row, pinned=not bool(row.get("pinned")))

    async def action_remove(self) -> None:
        if row := self.selected():
            await self.app.request("promise_close" if self.promises else "memory_delete", id=row["id"])
            await self.refresh_memories()

    async def action_importance(self, delta: int) -> None:
        if self.promises:
            return
        if row := self.selected():
            await self.change(row, importance=max(1, min(5, int(row["importance"]) + delta)))

    async def action_tab(self):
        self.promises = not self.promises
        await self.refresh_memories()

    def action_add(self):
        async def added(value):
            if value and value.strip():
                reply = await self.app.request("memory_add", text=value.strip())
                if reply.get("ev") == "error":
                    self.notify(reply.get("message", "Could not add memory"), severity="error")
                    return
                self.promises = False
                await self.refresh_memories()

        self.app.push_screen(EditModal("Remember a fact"), added)


class SearchScreen(BaseScreen):
    def __init__(self, words):
        super().__init__()
        self.words = words

    def compose(self):
        yield ScreenHeader("Search", "Enter jump to message   Esc back")
        yield Static(self.words, classes="section-title", markup=False)
        yield Static("", id="search-status", classes="empty-state", markup=False)
        yield ListView(id="search-results")

    async def on_mount(self):
        reply = await self.app.request("search", text=self.words)
        rows = reply.get("messages", [])
        self.query_one("#search-status", Static).update(
            reply.get("message", "No matching messages") if not rows else f"{len(rows)} matches"
        )
        view = self.query_one(ListView)
        pattern = re.compile("|".join(re.escape(w) for w in self.words.split()), re.I)
        for row in rows:
            text = row.get("text", "").replace("\n", " ")
            match = pattern.search(text)
            start = max(0, match.start() - 70) if match else 0
            if match and start:  # begin the snippet on a whole word
                start = text.find(" ", start, match.start()) + 1 or start
            snippet = ("…" if start else "") + text[start : start + 240]
            label = Text(
                f"{datetime.fromtimestamp(row['ts']):%Y-%m-%d %H:%M} · {row['role']}"
                + (f" · {row['scene_title']}" if row.get("scene_title") else "")
                + "\n"
            )
            content = Text(snippet)
            for found in pattern.finditer(snippet):
                content.stylize(f"bold {self.app.palette.accent}", found.start(), found.end())
            label.append_text(content)
            await view.append(RowItem(Label(label), row_id=row["id"]))
        if rows:
            view.index = 0
        view.focus()

    async def on_list_view_selected(self, event: ListView.Selected) -> None:
        if not isinstance(event.item, RowItem):
            return
        mid = event.item.row_id
        reply = await self.app.request("history_around", id=mid, limit=60)
        if reply.get("ev") == "error":
            self.notify(reply.get("message", "Could not load message"), severity="error")
            return
        self.app._search_browsing = True
        self.app.chat.anchor(False)
        self.app.messages = reply.get("messages", [])
        self.app.newer_messages.clear()
        await self.app.render_messages()
        self.dismiss()

        def scroll():
            if self.app._search_browsing:
                self.app.chat.scroll_to_widget(
                    self.app.chat.query_one(f"#msg-{mid}"), animate=False, center=True
                )

        self.app.call_after_refresh(scroll)


class MemoryItem(ShioriNode, ListItem):
    def __init__(self, row: dict):
        super().__init__()
        self.row = row

    def compose(self):
        with Horizontal(classes="memory-line"):
            yield Static(str(self.row.get("text", "")), classes="memory-text", markup=False)
            yield Static(str(self.row.get("category", "")), classes="memory-category", markup=False)
            yield Static(
                "▰" * max(0, min(5, int(self.row.get("importance", 1)))), classes="memory-importance"
            )
            yield Static("pin" if self.row.get("pinned") else "", classes="memory-pin")


class WorldScreen(BaseScreen):
    def compose(self):
        yield ScreenHeader("Her room")
        yield VerticalScroll(id="world-content")

    async def on_mount(self) -> None:
        data = await self.app.request("world")
        current = data.get("current") or {}
        children: list[Widget] = [Static("Now", classes="section-title first-section")]
        children.append(ActivityRow(current, current=True))
        log = sorted(data.get("log", []), key=lambda row: row.get("ts", 0), reverse=True)
        children.append(Static("Recent activity", classes="section-title"))
        children.extend(ActivityRow(row) for row in log)
        if not log:
            children.append(Static("No recent activity", classes="empty-state"))
        await self.query_one("#world-content").mount(*children)


def setting_of(widget: Widget) -> tuple[str, str]:
    """The (section, key) a settings widget edits, from its "section--key" id."""
    section, _, key = (widget.id or "").partition("--")
    return section, key


def relative_time(timestamp: Any) -> str:
    try:
        seconds = max(0, time.time() - float(timestamp))
    except (ValueError, TypeError):
        return "Now"
    if seconds < 60:
        return "Just now"
    if seconds < 3600:
        return f"{int(seconds // 60)}m ago"
    if seconds < 86400:
        return f"{int(seconds // 3600)}h ago"
    return f"{int(seconds // 86400)}d ago"


class ActivityRow(ShioriNode, Horizontal):
    def __init__(self, row: dict, *, current: bool = False):
        super().__init__(classes="activity-row")
        self.row, self.current = row, current

    def compose(self):
        if self.current:
            since = relative_time(self.row.get("since"))
            label = (
                ""
                if since == "Now"
                else "Just started"
                if since == "Just now"
                else "for " + since.removesuffix(" ago")
            )
        else:
            label = relative_time(self.row.get("ts"))
        yield Static(label, classes="activity-time")
        yield Static(activity_phrase(self.row.get("activity", "")), classes="activity-phrase", markup=False)


class WipeChatModal(ShioriNode, ModalScreen[bool | None]):
    BINDINGS = [("escape", "cancel", "Cancel")]

    def compose(self):
        with Vertical(id="modal-box"):
            yield Label("Wipe chat?", classes="modal-title")
            yield Static(
                "Delete chat, summaries, open promises and learned memories. Seed memories stay.",
                classes="modal-body",
            )
            yield Checkbox("Also delete photos", id="wipe-extras")
            with Horizontal(classes="modal-actions"):
                yield Button("Cancel", id="cancel-wipe")
                yield Button("Wipe chat", id="confirm-wipe")

    def on_button_pressed(self, event: Button.Pressed) -> None:
        event.stop()
        self.dismiss(
            self.query_one("#wipe-extras", Checkbox).value if event.button.id == "confirm-wipe" else None
        )

    def action_cancel(self) -> None:
        self.dismiss(None)


PREFERENCE_LISTS = {
    "likes": "Likes",
    "dislikes": "Dislikes",
    "romance": "Romance",
    "limits": "Limits",
    "extra_tags": "Extra tags",
    "blocked_tags": "Blocked tags",
}


def preference_data(reply: dict) -> dict | None:
    """Accept a direct preference object or a daemon event envelope."""
    if reply.get("ev") == "error":
        return None
    data = reply.get("preferences", reply)
    if not isinstance(data, dict):
        return None
    if not all(
        isinstance(data.get(key), list) and all(isinstance(item, str) for item in data[key])
        for key in ("likes", "dislikes", "romance", "limits")
    ):
        return None
    image = data.get("image", {})
    if not isinstance(image, dict):
        return None
    if not all(
        isinstance(image.get(key), list) and all(isinstance(item, str) for item in image[key])
        for key in ("extra_tags", "blocked_tags")
    ):
        return None
    return {
        **{key: list(data[key]) for key in ("likes", "dislikes", "romance", "limits")},
        "image": {key: list(image[key]) for key in ("extra_tags", "blocked_tags")},
    }


class PreferenceListScreen(BaseScreen):
    BINDINGS = [
        Binding("escape", "close", "Back", priority=True),
        ("a", "add", "Add"),
        ("e", "edit", "Edit"),
        Binding("enter", "edit", "Edit", priority=True),
        ("d", "delete", "Delete"),
        ("r", "reset", "Reset"),
        ("s", "save", "Save"),
        ("ctrl+s", "save", "Save"),
    ]

    def __init__(self, key: str, preferences: dict):
        super().__init__()
        self.key = key
        self.preferences = copy.deepcopy(preferences)
        self.dirty = False

    @property
    def items(self) -> list[str]:
        return (
            self.preferences["image"][self.key]
            if self.key in ("extra_tags", "blocked_tags")
            else self.preferences[self.key]
        )

    def compose(self):
        yield ScreenHeader(
            f"Settings / {PREFERENCE_LISTS[self.key]}",
            "A add   Enter edit   D delete   R defaults   S save   Esc back",
        )
        yield ListView(id="preference-items")
        yield Static("", id="preference-state", markup=False)
        with Horizontal(classes="list-actions"):
            yield Button("Save", id="save-preferences")
            yield Button("Reset to defaults…", id="reset-preferences")

    async def on_mount(self) -> None:
        await self.refresh_items()
        self.query_one(ListView).focus()

    async def refresh_items(self, index: int = 0) -> None:
        view = self.query_one(ListView)
        await view.clear()
        await view.extend(ListItem(Label(value, markup=False)) for value in self.items)
        if self.items:
            view.index = max(0, min(index, len(self.items) - 1))
        self.query_one("#preference-state", Static).update(
            f"{len(self.items)} {'item' if len(self.items) == 1 else 'items'}   {'Unsaved changes' if self.dirty else 'Saved'}"
            if self.items
            else "No items. Press A to add" + ("   Unsaved changes" if self.dirty else "")
        )

    def selected_index(self) -> int | None:
        index = self.query_one(ListView).index
        return index if index is not None and 0 <= index < len(self.items) else None

    def edit_item(self, index: int | None) -> None:
        async def edited(value):
            if value is not None and value.strip():
                if index is None:
                    self.items.append(value.strip())
                else:
                    self.items[index] = value.strip()
                self.dirty = True
                await self.refresh_items(index if index is not None else len(self.items) - 1)

        self.app.push_screen(
            EditModal(
                f"{PREFERENCE_LISTS[self.key]} / {'Add' if index is None else 'Edit'} item",
                "" if index is None else self.items[index],
            ),
            edited,
        )

    def check_action(self, action: str, parameters: tuple) -> bool:
        if action == "edit":
            return isinstance(self.focused, ListView)
        return True

    def action_add(self) -> None:
        self.edit_item(None)

    def action_edit(self) -> None:
        if (index := self.selected_index()) is not None:
            self.edit_item(index)

    def action_delete(self) -> None:
        if (index := self.selected_index()) is not None:

            async def deleted(answer):
                if answer:
                    del self.items[index]
                    self.dirty = True
                    await self.refresh_items(index)

            self.app.push_screen(EditModal("Delete this item?", confirm=True), deleted)

    async def action_save(self) -> None:
        reply = await self.app.request("set_preferences", **self.preferences)
        data = preference_data(reply)
        if data is None:
            self.notify(
                str(
                    reply.get(
                        "message", "Could not save preferences; update the daemon if this command is unknown"
                    )
                ),
                severity="error",
                markup=False,
            )
            return
        self.preferences = data
        self.dirty = False
        await self.refresh_items(self.selected_index() or 0)
        self.notify("Preferences saved")

    def action_reset(self) -> None:
        self.app.push_screen(
            EditModal(f"Reset {PREFERENCE_LISTS[self.key]} to defaults?", confirm=True), self.reset_confirmed
        )

    async def reset_confirmed(self, answer) -> None:
        if not answer:
            return
        # The reset operation returns the complete default object. Restore the
        # other lists immediately so resetting one list cannot erase the rest.
        reply = await self.app.request("reset_preferences")
        defaults = preference_data(reply)
        if defaults is None:
            self.notify(
                str(reply.get("message", "Could not reset preferences")), severity="error", markup=False
            )
            return
        if self.key in ("extra_tags", "blocked_tags"):
            self.preferences["image"][self.key] = defaults["image"][self.key]
        else:
            self.preferences[self.key] = defaults[self.key]
        self.dirty = True
        await self.action_save()

    def action_close(self) -> None:
        if self.dirty:

            def discard(answer):
                if answer:
                    self.dismiss()

            self.app.push_screen(EditModal("Discard unsaved changes?", confirm=True), discard)
        else:
            super().action_close()

    async def on_button_pressed(self, event: Button.Pressed) -> None:
        if event.button.id == "save-preferences":
            await self.action_save()
        elif event.button.id == "reset-preferences":
            self.action_reset()


class ConfigSwitch(ShioriNode, Switch):
    """Text values keep a dense configuration list legible in every terminal."""

    def render(self):
        return Text(
            "on" if self.value else "off",
            style=self.app.palette.accent if self.value else self.app.palette.muted,
        )


class ColourChip(ShioriNode, Button):
    # Left/right move between the options of one setting; up/down (on the screen) move between settings.
    BINDINGS = [Binding("left", "step(-1)", show=False), Binding("right", "step(1)", show=False)]

    def action_step(self, delta: int) -> None:
        if self.parent is None:
            return
        chips = [chip for chip in self.parent.query(ColourChip) if chip.display]
        if self in chips:
            chips[(chips.index(self) + delta) % len(chips)].focus()

    def __init__(self, key: str, value: str, colours: tuple[str, ...] = ()):
        super().__init__("", id=f"chip-{key}-{value}", classes="colour-chip")
        self.key, self.value, self.colours = key, value, colours

    def on_mount(self) -> None:
        self.update_label()

    def update_label(self) -> None:
        palette = self.app.palette
        selected = self.app.cfg.get("tui", self.key, DEFAULTS["tui"][self.key]) == self.value
        text = Text("✓" if selected else " ", style=palette.accent)
        for colour in self.colours:
            text.append("●", style=colour or palette.accent)
        if self.colours:
            text.append(" ")
        text.append(self.value.capitalize(), style=palette.text)
        self.label = text
        self.set_class(selected, "chosen")


class ChipGrid(ShioriNode, Grid):
    def on_resize(self) -> None:
        self.styles.grid_size_columns = max(1, self.size.width // 15)


class SettingsScreen(BaseScreen):
    BINDINGS = [
        Binding("escape", "close", "Back", priority=True),
        Binding("up", "previous", show=False, priority=True),
        Binding("down", "next", show=False, priority=True),
    ]
    FIELDS = [
        ("models", "chat_think", bool),
        ("tui", "blur_spicy", bool),
        ("safety", "crisis_detection", bool),
        ("autonomy", "enabled", bool),
        ("image", "enabled", bool),
        ("autonomy", "max_autonomous_spice", int),
        ("autonomy", "max_messages_per_day", int),
        ("autonomy", "min_gap_minutes", int),
        ("image", "lora", str),
        ("image", "lora_trigger", str),
        ("image", "lora_strength", float),
    ]
    LABELS = {
        "chat_think": "Thinking mode",
        "blur_spicy": "Blur spicy photos",
        "crisis_detection": "Crisis detection",
        "enabled": "Enabled",
        "max_autonomous_spice": "Maximum spice (0–3)",
        "max_messages_per_day": "Messages per day",
        "min_gap_minutes": "Minimum gap (minutes)",
        "lora": "Image LoRA",
        "lora_trigger": "LoRA trigger",
        "lora_strength": "LoRA strength",
    }

    def __init__(self):
        super().__init__()
        self.preferences: dict | None = None

    HEX_FIELDS = (
        ("accent_hex", "Accent colour", "accent"),
        ("solid_hex", "Solid background", "solid"),
        ("gradient_top", "Gradient top", "gradient"),
        ("gradient_bottom", "Gradient bottom", "gradient"),
        # No preset: empty means the default (accent for hers, raised grey for yours).
        ("her_bubble_hex", "Her bubbles", None),
        ("my_bubble_hex", "Your bubbles", None),
    )
    BUBBLE_FIELDS = {"her_bubble_hex": "her", "my_bubble_hex": "me"}

    def compose(self):
        yield ScreenHeader("Settings", "Up/Down move   Left/Right choose   Enter select or save   Esc back")
        with VerticalScroll(id="settings-content"):
            yield Static("Look", classes="section-title first-section", id="look-title")
            with Horizontal(classes="look-setting"):
                yield Label("Accent")
                with ChipGrid(classes="chip-grid"):
                    for name, colour in ACCENTS.items():
                        yield ColourChip("accent", name, (colour,))
            with Horizontal(classes="look-setting"):
                yield Label("Background style")
                with ChipGrid(classes="chip-grid"):
                    for name in BACKGROUND_STYLES:
                        yield ColourChip("background", name)
            with Horizontal(classes="look-setting", id="solid-options"):
                yield Label("Solid colour")
                with ChipGrid(classes="chip-grid"):
                    for name, colour in SOLIDS.items():
                        yield ColourChip("solid", name, (colour,))
            with Horizontal(classes="look-setting", id="gradient-options"):
                yield Label("Gradient colours")
                with ChipGrid(classes="chip-grid"):
                    for name, colours in GRADIENTS.items():
                        yield ColourChip("gradient", name, colours)
            yield Static("Advanced colours", classes="section-title")
            for key, label, _preset in self.HEX_FIELDS:
                with Horizontal(classes="setting hex-setting"):
                    yield Label(label)
                    yield Input(
                        self.app.cfg.get("tui", key, DEFAULTS["tui"][key]),
                        id=f"tui--{key}",
                        classes="hex-input",
                        select_on_focus=True,
                    )
                    yield Static("", id=f"swatch-{key}", classes="hex-swatch")
                    yield Static("", id=f"error-{key}", classes="hex-error", markup=False)
            yield Static("General", classes="section-title")
            for section, key, typ in self.FIELDS:
                value = self.app.blur_spicy if section == "tui" else self.app.cfg.get(section, key)
                with Horizontal(classes="setting"):
                    label = f"{section.title()} enabled" if key == "enabled" else self.LABELS[key]
                    yield Label(label)
                    if typ is bool:
                        yield ConfigSwitch(bool(value), animate=False, id=f"{section}--{key}")
                    else:
                        yield Input(str(value), id=f"{section}--{key}", select_on_focus=True)
            with Horizontal(classes="setting"):
                yield Label("Models")
                yield Button("Choose and download models…", id="open-models")
            with Horizontal(classes="setting"):
                yield Label("Clear crisis")
                yield Button("Clear now", id="clear-crisis")
            with Horizontal(classes="setting"):
                yield Label("Wipe chat")
                yield Button("Wipe chat…", id="wipe-chat")
            for title, keys in (
                ("Preferences", ("likes", "dislikes", "romance", "limits")),
                ("Image tags", ("extra_tags", "blocked_tags")),
            ):
                yield Static(title, classes="section-title")
                for key in keys:
                    with Horizontal(classes="setting"):
                        yield Label(PREFERENCE_LISTS[key])
                        yield Button("Loading…", id=f"pref-{key}", classes="preference-link")

    async def on_mount(self) -> None:
        self.refresh_look_controls()
        self.query_one(ColourChip).focus()
        await self.load_preferences()

    def refresh_palette(self) -> None:
        self.refresh_look_controls()

    def refresh_look_controls(self) -> None:
        style = self.app.palette.style
        self.query_one("#solid-options").display = style in {"solid", "hearts"}
        self.query_one("#gradient-options").display = style == "gradient"
        for chip in self.query(ColourChip):
            chip.update_label()
        for key, _, _ in self.HEX_FIELDS:
            self.validate_colour(key, self.query_one(f"#tui--{key}", Input).value)

    def validate_colour(self, key: str, value: str) -> bool:
        default = key in self.BUBBLE_FIELDS and not value.strip()
        valid = default or valid_hex(value)
        message = "Default" if default else "" if valid else "Use a colour like #ff66aa"
        self.query_one(f"#error-{key}", Static).update(message)
        colour = getattr(self.app.palette, self.BUBBLE_FIELDS[key]) if default else value.strip()
        swatch = Text("▏", style=self.app.palette.border)
        swatch.append("███", style=colour if valid else self.app.palette.faint)
        swatch.append("▕", style=self.app.palette.border)
        self.query_one(f"#swatch-{key}", Static).update(swatch)
        self.query_one(f"#tui--{key}", Input).set_class(not valid, "invalid-colour")
        return valid

    def on_input_changed(self, event: Input.Changed) -> None:
        if event.input.has_class("hex-input") and self.is_mounted:
            self.validate_colour(setting_of(event.input)[1], event.value)

    async def load_preferences(self) -> None:
        reply = await self.app.request("get_preferences")
        self.preferences = preference_data(reply)
        if self.preferences is None:
            self.notify(
                str(
                    reply.get(
                        "message", "Preferences unavailable; update the daemon if this command is unknown"
                    )
                ),
                severity="warning",
                markup=False,
            )
        for key in PREFERENCE_LISTS:
            button = self.query_one(f"#pref-{key}", Button)
            values = (
                (
                    self.preferences["image"][key]
                    if key in ("extra_tags", "blocked_tags")
                    else self.preferences[key]
                )
                if self.preferences
                else []
            )
            button.label = Text(
                (", ".join(values) or "Empty") if self.preferences is not None else "Unavailable (retry)",
                overflow="ellipsis",
                no_wrap=True,
            )

    @staticmethod
    def _row_of(widget):
        """A chip grid counts as one row; every other focusable widget is its own row."""
        return next((node for node in widget.ancestors if isinstance(node, ChipGrid)), widget)

    def _move_row(self, delta: int) -> None:
        chain = list(self.focus_chain)
        if not chain:
            return
        rows = []
        for widget in chain:
            row = self._row_of(widget)
            if not rows or rows[-1] is not row:
                rows.append(row)
        current = self._row_of(self.focused) if self.focused in chain else None
        index = rows.index(current) + delta if current in rows else 0
        target = rows[max(0, min(len(rows) - 1, index))]
        if isinstance(target, ChipGrid):
            chips = [chip for chip in target.query(ColourChip) if chip in chain]
            target = next((chip for chip in chips if chip.has_class("chosen")), chips[0])
        target.focus()
        target.scroll_visible(animate=False)

    def action_previous(self) -> None:
        self._move_row(-1)

    def action_next(self) -> None:
        self._move_row(1)

    async def on_button_pressed(self, event: Button.Pressed) -> None:
        event.stop()
        if isinstance(event.button, ColourChip):
            chip = event.button
            if await self.save_value("tui", chip.key, chip.value):
                self.refresh_look_controls()
        elif (event.button.id or "").startswith("pref-"):
            await self.load_preferences()
            if self.preferences is not None:
                self.app.push_screen(
                    PreferenceListScreen((event.button.id or "")[5:], self.preferences),
                    self.preferences_closed,
                )
        elif event.button.id == "clear-crisis":
            result = await self.app.request("clear_crisis")
            if result.get("ev") == "ok":
                self.notify("Crisis episode cleared")
        elif event.button.id == "open-models":
            self.app.action_show("models")
        elif event.button.id == "wipe-chat":
            self.app.push_screen(WipeChatModal(), self.confirm_wipe)

    async def preferences_closed(self, result=None) -> None:
        await self.load_preferences()

    async def confirm_wipe(self, extras: bool | None) -> None:
        await self.app.confirm_wipe(extras)

    async def save(self, widget: Widget, value: Any) -> bool:
        return await self.save_value(*setting_of(widget), value)

    async def save_value(self, section: str, key: str, value) -> bool:
        value = type(DEFAULTS[section][key])(value)
        reply = await self.app.request("set", section=section, key=key, value=value)
        if reply.get("ev") != "ok":
            self.notify(str(reply.get("message", "Could not save setting")), severity="error", markup=False)
            return False
        self.app.cfg.data.setdefault(section, {})[key] = value
        if section == "tui":
            if key == "blur_spicy":
                await self.app.set_blur(value)
            else:
                self.app.apply_look()
        return True

    async def on_switch_changed(self, event: Switch.Changed) -> None:
        if event.value != self.app.cfg.get(*setting_of(event.switch)):
            await self.save(event.switch, event.value)

    async def on_input_submitted(self, event: Input.Submitted) -> None:
        section, key = setting_of(event.input)
        if event.input.has_class("hex-input"):
            if not self.validate_colour(key, event.value):
                return
            preset = next(preset for field, _, preset in self.HEX_FIELDS if field == key)
            if preset is None:
                if await self.save(event.input, event.value.strip().lower()):
                    self.refresh_look_controls()
                return
            # Preserve the other visible endpoint when customising a preset.
            if preset == "gradient" and self.app.cfg.get("tui", "gradient") != "custom":
                other = "gradient_bottom" if key == "gradient_top" else "gradient_top"
                if not await self.save_value("tui", other, getattr(self.app.palette, other)):
                    return
            if await self.save(event.input, event.value.strip().lower()):
                await self.save_value("tui", preset, "custom")
                self.refresh_look_controls()
            return
        typ = type(DEFAULTS[section][key])
        try:
            value = typ(event.value)
            if typ in (int, float) and (value < 0 or (key == "max_autonomous_spice" and value > 3)):
                raise ValueError
        except ValueError:
            self.notify("Enter a valid nonnegative value (spice: 0–3)", severity="error")
            return
        await self.save(event.input, value)


class HelpScreen(BaseScreen):
    def compose(self):
        yield ScreenHeader("Keys and commands")
        with VerticalScroll():
            yield Markdown(HELP)
