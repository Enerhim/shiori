"""Local messenger UI for the Shiori daemon."""

from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import time
from datetime import datetime, timedelta
from difflib import SequenceMatcher
from functools import partial
from pathlib import Path
from typing import cast

from rich.markup import escape
from rich.text import Text
from textual import events
from textual.app import App, ComposeResult
from textual.binding import Binding
from textual.color import Color
from textual.containers import Horizontal, Vertical
from textual.filter import Monochrome, NoColor
from textual.screen import ModalScreen
from textual.theme import Theme
from textual.widgets import Button, Input, Static, TextArea
from textual.widgets.text_area import Document

from shiori import config

from ..shared import as_dict
from . import attach
from .appearance import ChatScreen, Wallpaper
from .client import Client
from .models import ModelsScreen
from .palette import DEFAULT_VARIABLES, palette_from_config, theme_variables
from .phrases import ACTIVITY_PHRASES
from .roleplay import RoleplayScreen
from .screens import (
    GalleryScreen,
    HelpScreen,
    MemoriesScreen,
    PreferenceListScreen,
    SettingsScreen,
    WipeChatModal,
    WorldScreen,
)
from .sidebar import Sidebar, level, mood_word
from .studio import StudioScreen
from .widgets import Bubble, ChatLog, Composer, Photo, TypingBubble

log = logging.getLogger("shiori.tui.app")


def _read_preferences(path: Path) -> dict:
    try:
        return json.loads(path.read_text())
    except (OSError, ValueError):
        return {}


def _write_preferences(path: Path, value: bool, *, sidebar: bool | None = None) -> None:
    prefs = _read_preferences(path)
    prefs["blur_spicy"] = value
    if sidebar is not None:
        prefs["sidebar"] = sidebar
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(prefs))


class ShioriApp(App):
    """A bounded chat view with daemon-backed utility screens."""

    CSS_PATH = ["base.tcss", "chat.tcss", "sidebar.tcss", "screens.tcss", "creative.tcss"]
    _terminal_no_color = NoColor()
    TITLE = "Shiori"
    BINDINGS = [
        Binding(key, action, label, priority=True)
        for key, action, label in [
            ("ctrl+g", "show('gallery')", "Gallery"),
            ("ctrl+e", "show('memories')", "Memories"),
            ("ctrl+w", "show('world')", "World"),
            ("ctrl+s", "show('settings')", "Settings"),
            ("ctrl+o", "show('models')", "Models"),
            ("ctrl+b", "sidebar", "Sidebar"),
            ("ctrl+r", "regen", "Regenerate"),
            ("ctrl+q", "quit", "Quit"),
            ("ctrl+k", "focus_composer", "Message bar"),
            ("end", "latest", "Latest"),
            ("pageup", "page(-1)", "Older"),
            ("pagedown", "page(1)", "Newer"),
        ]
    ]

    def __init__(
        self,
        *,
        socket_path: Path | str | None = None,
        cfg=None,
        preferences_path: Path | None = None,
        thumb_dir: Path | None = None,
    ):
        super().__init__()
        # Loaded up front: child widgets read cfg in their own on_mount, before ours runs.
        self.cfg = cfg if cfg is not None else config.load_config()
        self.client = Client(socket_path)
        self.preferences_path = preferences_path or config.CONFIG_DIR / "tui.json"
        self.thumb_dir = thumb_dir or Path.home() / ".cache/shiori/thumbs"
        self.blur_spicy = True
        self.her_name = "Shiori"
        self.identity: dict = {}
        self.roleplays: dict[int, dict] = {}
        self.studio_jobs: dict[str, dict] = {}
        self._scope_revision = 0
        self._scope_loading = False
        self._transition_ids: set[int] = set()
        self.pasted: dict[
            int, Path
        ] = {}  # [Image #n] -> file; only sent while the placeholder is in the text
        self.paste_counter = 0
        self.state: dict = {}
        self.messages: list[dict] = []
        self.newer_messages: list[dict] = []
        self.editing_id: int | None = None  # his last message, while Up-arrow editing it
        self.typing_what = ""
        self.photo_pct: int | None = None
        self.last_keystroke = 0.0
        self.typing_sent = False
        self.sidebar_manual = False
        self.command_matches: list[str] = []
        self.command_index = 0
        self.completion_kind = "command"
        self.path_completer = attach.PathCompleter()
        self._completion_version = 0
        self._completion_span = (0, 0)
        self._search_browsing = False
        self.history_loading = False
        self.history_exhausted = False
        self._render_lock = asyncio.Lock()
        self._last_disconnect_toast = 0.0
        self._typing_disconnect_warned = False
        self._rp_ending = False
        self.install_palette()

    # Textual's own command palette would only duplicate the slash-command popup.
    ENABLE_COMMAND_PALETTE = False

    SLASH_COMMANDS = {
        "/pic": ("Request a photo", "[0-3] description"),
        "/regen": ("Regenerate the last reply", ""),
        "/roleplay": ("Manage or start a scene", "[start name|end]"),
        "/studio": ("Open Image Heaven", ""),
        "/gallery": ("Browse photos", ""),
        "/memories": ("Browse memories", ""),
        "/world": ("Visit her room", ""),
        "/mood": ("Show her mood", ""),
        "/dnd": ("Pause messages", "minutes|off"),
        "/settings": ("Configure your companion", ""),
        "/models": ("Choose and download models", ""),
        "/help": ("Keys and commands", ""),
        "/wipe": ("Wipe chat with confirmation", ""),
        "/clear-crisis": ("Clear the crisis episode", ""),
        "/quit": ("Leave the TUI", ""),
        "/remember": ("Pin a fact to memory", "fact"),
        "/search": ("Search past messages", "words"),
    }

    def get_line_filters(self):
        filters = super().get_line_filters()
        if self.has_class("terminal-transparent"):
            # Monochrome converts ANSI default to black; keep the terminal's
            # own background even when NO_COLOR is set.
            return [self._terminal_no_color if isinstance(item, Monochrome) else item for item in filters]
        return filters

    def get_default_screen(self):
        return ChatScreen(id="_default")

    def compose(self) -> ComposeResult:
        yield Wallpaper(id="wallpaper")
        with Horizontal(id="body"):
            with Vertical(id="conversation"):
                yield Static("connecting…", id="header")
                yield Static("", id="roleplay-banner", markup=False)
                with ChatLog(id="chat-log"):
                    yield TypingBubble(id="typing")
                yield Button("New messages", id="new-messages")
                with Vertical(id="input-area"):
                    yield Static("", id="commands", markup=False)
                    with Horizontal(id="input-box"):
                        yield Composer(
                            id="composer",
                            placeholder=f"Message {self.her_name}…",
                            show_line_numbers=False,
                            highlight_cursor_line=False,
                        )
                    with Horizontal(id="status-line"):
                        yield Static("", id="status-left", markup=False)
                        yield Static("", id="status-right", markup=False)
            yield Sidebar(id="sidebar")

    async def on_mount(self) -> None:
        prefs = await asyncio.to_thread(_read_preferences, self.preferences_path)
        self.blur_spicy = bool(prefs.get("blur_spicy", self.cfg.get("tui", "blur_spicy", True)))
        self.sidebar_manual = bool(prefs.get("sidebar", False))
        self.her_name = self.cfg.name
        self.chat = self.query_one("#chat-log", ChatLog)
        self.chat.anchor()
        self.new_messages_hint = self.query_one("#new-messages", Button)
        self.new_messages_hint.display = False
        self.composer = self.query_one(Composer)
        self.sidebar = self.query_one(Sidebar)
        self.header = self.query_one("#header", Static)
        self.typing_row = self.query_one("#typing", TypingBubble)
        self.status_left = self.query_one("#status-left", Static)
        self.status_right = self.query_one("#status-right", Static)
        self.commands_popup = self.query_one("#commands", Static)
        self.sidebar.display = self.sidebar_manual and self.size.width >= 110
        self.composer.placeholder = f"Message {self.her_name}…"
        self.query_one("#typing").display = False
        self.close_commands()
        self.composer.focus()
        self.apply_look()
        self.sidebar.update_state({})
        self.run_worker(self.listen(), group="socket")
        self.set_interval(0.4, self.tick)

    async def request(self, op: str, **fields) -> dict:
        try:
            reply = await self.client.request(op, **fields)
            if reply.get("ev") == "error":
                self.notify(str(reply.get("message", "Daemon error")), severity="error", markup=False)
            return reply
        except (OSError, ConnectionError, TimeoutError, ValueError) as exc:
            self.notify(escape(str(exc) or "Daemon request timed out"), severity="error")
            return {"ev": "error"}

    async def send_op(self, op: str, **fields) -> bool:
        try:
            await self.client.send(op, **fields)
            return True
        except (OSError, ConnectionError, ValueError) as exc:
            self.notify(escape(str(exc)), severity="warning")
            return False

    async def listen(self) -> None:
        async for obj in self.client.events():
            if not self.is_running:
                break
            try:
                await self.handle_event(obj)
            except Exception:
                log.exception("TUI event failed")
                self.notify("Could not display a daemon event", severity="error")

    async def handle_event(self, obj: dict) -> None:
        kind = obj.get("ev")
        if kind == "error" and "rid" in obj:
            return
        # Replies are also broadcast. Cache by id and let screens update in place.
        if kind == "rp_list":
            self.roleplays = {row["id"]: row for row in obj.get("roleplays", [])}
        elif kind in {"rp_updated", "rp_created", "rp_get"}:
            self.roleplays[obj["row"]["id"]] = obj["row"]
        elif kind == "rp_deleted":
            self.roleplays.pop(obj["id"], None)
        if kind and kind.startswith("studio_") and obj.get("job_id"):
            job = self.studio_jobs.setdefault(obj["job_id"], {"images": {}})
            if obj.get("prompt"):
                job["prompt"] = obj["prompt"]
            if kind == "studio_image":
                job["images"][obj["image"]["id"]] = obj["image"]
            elif kind == "studio_progress":
                job["progress"] = obj
            elif kind == "studio_done":
                job.update(done=True, error=obj.get("error"))
        for screen in tuple(self.screen_stack):
            if kind != "state" and isinstance(screen, (RoleplayScreen, StudioScreen, ModelsScreen)):
                await screen.handle_daemon_event(obj)
        if kind == "connection":
            if not obj["connected"]:
                self.typing_what = ""
                self.photo_pct = None
                self.typing_sent = False
                now = time.monotonic()
                if now - self._last_disconnect_toast >= 10:
                    self._last_disconnect_toast = now
                    self.notify(
                        "daemon not running — start with `shiori daemon` or `systemctl --user start shiori`",
                        timeout=8,
                    )
            else:
                self._typing_disconnect_warned = False
                await self.send_op("focus", focused=self.app_focus)
                await self.query_one(Wallpaper).persist_fallback()
        elif kind == "welcome":
            self.her_name = obj.get("name", self.her_name)
            self.state = obj.get("state", {})
            self.set_identity(
                obj.get("identity") or self.state.get("identity") or {"name": self.her_name, "mode": "shiori"}
            )
            self._search_browsing = False
            self._scope_revision += 1
            self._scope_loading = False
            self.messages = sorted(obj.get("history", []), key=lambda msg: msg["id"])[-300:]
            self.newer_messages.clear()
            self.history_exhausted = False
            await self.render_messages()
            self.chat.anchor()
            self.warn_missing_models(obj.get("missing_models") or {})
        elif kind == "message":
            msg = obj["msg"]
            if msg.get("kind") in {"rp_start", "rp_end"} and msg["id"] not in self._transition_ids:
                self._transition_ids.add(msg["id"])
                if len(self._transition_ids) > 500:
                    self._transition_ids = {msg["id"]}
                meta = msg.get("meta") or {}
                if msg["kind"] == "rp_start":
                    self.set_identity(
                        {
                            "name": meta.get("character", self.her_name),
                            "mode": "roleplay",
                            "session_id": msg.get("session"),
                            "roleplay_id": meta.get("roleplay_id"),
                            "title": meta.get("title", ""),
                        }
                    )
                else:
                    self._rp_ending = False
                    self.set_identity({"name": self.cfg.name, "mode": "shiori", "session_id": None})
                self.switch_scope()
            elif "session" in msg and msg.get("session") != self.identity.get("session_id"):
                return
            if self._search_browsing:
                self.new_messages_hint.display = True
                if msg["role"] == "her":
                    self.typing_what = ""
                    self.update_activity()
                return
            if self._scope_loading:
                if not any(row["id"] == msg["id"] for row in self.messages):
                    self.messages.append(msg)
                self.update_header()
                self.sidebar.update_state(self.state)
                return
            if self.newer_messages or (len(self.messages) >= 300 and not self.chat.near_bottom):
                with self.batch_update():
                    if not any(old["id"] == msg["id"] for old in self.messages + self.newer_messages):
                        self.newer_messages.append(msg)
                    if msg["role"] == "her":
                        self.typing_what = ""
                        self.photo_pct = None
                        self.update_activity()
                    self.new_messages_hint.display = bool(self.newer_messages)
                return
            if not any(old["id"] == msg["id"] for old in self.messages):
                follow = self.chat.near_bottom
                self.chat.follow_latest()
                previous = self.messages[-1] if self.messages else None
                self.messages.append(msg)
                bubble = self.make_bubble(msg, previous)
                with self.batch_update():
                    await self.chat.mount(bubble, before=self.typing_row)
                    if msg["role"] == "her":
                        self.typing_what = ""
                        self.photo_pct = None
                        self.update_activity()
                if len(self.messages) > 300:
                    self.messages.pop(0)
                    await self.chat.children[0].remove()
                    first = self.chat.query(Bubble).first()
                    if not first.day:
                        first.day = self.make_bubble(self.messages[0], None).day
                        first.remove_class("turn-start")
                        await first.mount(Static(first.day, classes="day", markup=False), before=0)
                    self.history_exhausted = False
                if not follow:
                    self.new_messages_hint.display = True
        elif kind == "history":
            if self._search_browsing:
                return
            if self._scope_loading or (
                "session" in obj and obj["session"] != self.identity.get("session_id")
            ):
                return
            self.chat.anchor(False)
            # Restore the same visible message, rather than using a height delta:
            # the bounded window may drop messages from its far end.
            visible = next(
                (
                    bubble
                    for bubble in self.chat.query(Bubble)
                    if bubble.region.bottom > self.chat.content_region.y
                ),
                None,
            )
            anchor_id = visible.id if visible else None
            offset = visible.region.y - self.chat.content_region.y if visible else 0
            existing = {row["id"] for row in self.messages + self.newer_messages}
            incoming = [row for row in obj.get("messages", []) if row["id"] not in existing]
            self.history_exhausted = not incoming
            if incoming:
                combined = sorted(incoming + self.messages, key=lambda msg: msg["id"])
                self.newer_messages = combined[300:] + self.newer_messages
                self.messages = combined[:300]
                await self.render_messages()

                def restore():
                    if anchor_id and self.chat.query(f"#{anchor_id}"):
                        target = self.chat.query_one(f"#{anchor_id}")
                        self.chat.scroll_to(
                            y=self.chat.scroll_y + target.region.y - self.chat.content_region.y - offset,
                            animate=False,
                            immediate=True,
                        )

                self.call_after_refresh(restore)
            self.history_loading = False
        elif kind == "chat_wiped":
            self.new_messages_hint.display = False
            self.messages.clear()
            self.newer_messages.clear()
            self.history_exhausted = True
            self.history_loading = False
            self.typing_what = ""
            self.photo_pct = None
            self.typing_sent = False
            await self.render_messages()
        elif kind == "edited":
            for msg in self.messages + self.newer_messages:
                if msg["id"] == obj.get("id"):
                    msg["text"] = obj.get("text", msg["text"])
            await self.replace_bubble(int(obj.get("id") or 0))
        elif kind == "deleted":
            ids = set(obj.get("ids", []))
            old = self.messages
            self.messages = [msg for msg in self.messages if msg["id"] not in ids]
            self.newer_messages = [msg for msg in self.newer_messages if msg["id"] not in ids]
            async with self._render_lock:
                with self.batch_update():
                    for mid in ids:
                        for bubble in self.chat.query(f"#msg-{mid}"):
                            await bubble.remove()
            # Only a surviving bubble whose predecessor changed needs regrouping.
            previous = None
            old_previous = {m["id"]: old[i - 1]["id"] if i else None for i, m in enumerate(old)}
            for msg in self.messages:
                if old_previous[msg["id"]] != previous:
                    await self.replace_bubble(msg["id"])
                previous = msg["id"]
        elif kind == "state":
            self.state = obj
            if obj.get("identity"):
                old_scope = (self.identity.get("mode"), self.identity.get("session_id"))
                self.set_identity(obj["identity"])
                if old_scope != (self.identity.get("mode"), self.identity.get("session_id")):
                    self.switch_scope()
        elif kind == "typing":
            self.typing_what = obj.get("what", "typing") if obj.get("on") else ""
            if not obj.get("on"):
                self.photo_pct = None
        elif kind == "image_progress":
            self.typing_what = "taking a photo"
            self.photo_pct = obj.get("pct")
        elif kind == "seen":
            for msg in self.messages + self.newer_messages:
                if msg["role"] == "user" and msg["id"] <= obj.get("upto", 0):
                    msg["seen"] = True
        elif kind == "error":
            if self._rp_ending:
                self._rp_ending = False
                self.set_identity(self.identity)
            self.notify(escape(str(obj.get("message", "Daemon error"))), severity="error")
        self.update_header()
        self.sidebar.update_state(self.state)
        if kind == "state":
            for screen in tuple(self.screen_stack):
                if isinstance(screen, (RoleplayScreen, StudioScreen)):
                    await screen.handle_daemon_event(obj)

    def set_identity(self, identity: dict) -> None:
        self.identity = dict(identity)
        if identity.get("mode") != "roleplay":
            self._rp_ending = False
        self.her_name = identity.get("name") or self.cfg.name
        self.title = self.her_name
        self.composer.placeholder = f"Message {self.her_name}…"
        banner = self.query_one("#roleplay-banner", Static)
        banner.display = identity.get("mode") == "roleplay"
        # The scene is Shiori playing a part, so the banner says who is playing whom.
        banner.update(
            "Ending scene…"
            if self._rp_ending
            else f"{self.cfg.name} as {self.her_name} in {identity.get('title', '')}  ·  /roleplay end to stop"
        )
        self.typing_row.speaker_name = self.her_name if identity.get("mode") == "roleplay" else ""
        self.typing_row.tooltip = f"{self.her_name} is typing"
        self.typing_row.draw_activity()

    def switch_scope(self) -> None:
        """Never await a socket request from its event-reader coroutine."""
        self._search_browsing = False
        self._scope_revision += 1
        self._scope_loading = True
        self.messages.clear()
        self.newer_messages.clear()
        self.history_loading = False
        self.history_exhausted = False
        self.new_messages_hint.display = False
        self.typing_what = ""
        self.photo_pct = None
        # Keep an unsent draft across scene changes; only an edit of a message from the old scope is dropped.
        self.cancel_edit(clear=self.editing_id is not None)
        self.run_worker(
            partial(self.reload_scope, self._scope_revision), group="scope-reload", exclusive=True
        )

    async def reload_scope(self, revision: int) -> None:
        await self.render_messages()
        reply = await self.request("history", limit=60)
        if revision != self._scope_revision:
            return
        if reply.get("ev") == "error":
            self._scope_loading = False
            return
        # Live messages received during the request belong to this same scope.
        rows = {row["id"]: row for row in reply.get("messages", []) + self.messages}
        self.messages = sorted(rows.values(), key=lambda row: row["id"])[-300:]
        self.history_exhausted = len(self.messages) < 60
        # Keep buffering until the rendered snapshot includes every live message
        # that arrived while mounting widgets. Appending and removing the same id
        # concurrently would otherwise create duplicate Textual children.
        while revision == self._scope_revision:
            snapshot = tuple(row["id"] for row in self.messages)
            await self.render_messages()
            if snapshot == tuple(row["id"] for row in self.messages):
                break
        if revision != self._scope_revision:
            return
        self._scope_loading = False
        self.chat.anchor()

    def make_bubble(self, msg: dict, previous: dict | None) -> Bubble:
        stamp = datetime.fromtimestamp(msg["ts"])
        day = ""
        gap = msg["ts"] - previous["ts"] if previous else 0
        # 30+ minutes apart (or a new day) gets a date and time bar; 5+ minutes gets extra air.
        if previous is None or datetime.fromtimestamp(previous["ts"]).date() != stamp.date() or gap >= 1800:
            today = datetime.now().date()
            date = stamp.date()
            label = (
                "Today"
                if date == today
                else "Yesterday"
                if date == today - timedelta(days=1)
                else stamp.strftime("%a %-d %b")
            )
            if date.year != today.year:
                label += stamp.strftime(" %Y")
            day = f"{label}, {stamp:%H:%M}"
        grouped = bool(
            previous
            and previous["role"] == msg["role"]
            and not day
            and gap < 300
            and previous.get("session") == msg.get("session")
        )
        # Normal history can contain historical sessions and their start markers.
        name = msg.get("character") or self.her_name
        if msg.get("session") is not None:
            marker = next(
                (
                    row
                    for row in reversed(self.messages)
                    if row.get("session") == msg["session"] and row.get("kind") == "rp_start"
                ),
                None,
            )
            if marker:
                name = (marker.get("meta") or {}).get("character") or name
        bubble = Bubble(msg, grouped=grouped, day=day, blur=self.blur_spicy, name=name)
        bubble.set_class(not day and gap >= 300, "pause")
        return bubble

    async def replace_bubble(self, mid: int) -> None:
        async with self._render_lock:
            for index, msg in enumerate(self.messages):
                if msg["id"] == mid:
                    matches = self.chat.query(f"#msg-{mid}")
                    if matches:
                        old = matches.first()
                        siblings = list(self.chat.children)
                        following = siblings[siblings.index(old) + 1]
                        await old.remove()
                        await self.chat.mount(
                            self.make_bubble(msg, self.messages[index - 1] if index else None),
                            before=following,
                        )
                    break

    async def render_messages(self) -> None:
        async with self._render_lock:
            with self.batch_update():
                await self.chat.query(Bubble).remove()
                previous = None
                bubbles = []
                for msg in {msg["id"]: msg for msg in self.messages}.values():
                    bubbles.append(self.make_bubble(msg, previous))
                    previous = msg
                if bubbles:
                    await self.chat.mount(*bubbles, before=self.typing_row)

    def update_header(self) -> None:
        if not self.header.is_mounted:
            return
        world = as_dict(self.state.get("world"))
        asleep = self.state.get("status") in {"asleep", "sleeping"} or world.get("activity") == "sleep"
        status = "reconnecting…" if not self.client.connected else "asleep" if asleep else "online"
        palette = self.palette
        dot = palette.accent if status == "online" else palette.muted
        activity = ACTIVITY_PHRASES.get(str(world.get("activity") or ""), "")
        header_key = (self.her_name, status, activity, palette)
        if header_key != getattr(self, "_header_key", None):
            self._header_key = header_key
            self.header.update(
                Text.assemble(
                    (self.her_name, f"bold {palette.accent}"),
                    (f"  ● {status}", dot),
                    (f"  {activity}" if activity and activity != status else "", palette.muted),
                )
            )
        mood = as_dict(self.state.get("mood"))
        energy = (
            level((mood.get("needs") or {}).get("energy")) if isinstance(mood.get("needs"), dict) else None
        )
        filled = round((energy or 0) * 6)
        status_key = (str(mood.get("label", "waiting")), filled)
        if status_key != getattr(self, "_status_key", None):
            self._status_key = status_key
            self.status_left.update(f"{mood_word(status_key[0])}  energy {'▰' * filled}{'▱' * (6 - filled)}")
            self.status_right.update("/ for commands")
        self.update_activity()

    def update_activity(self) -> None:
        if bool(self.typing_what) != self.typing_row.display:
            self.chat.follow_latest()
        self.typing_row.update_activity(self.typing_what)

    @property
    def commands_open(self) -> bool:
        return bool(self.command_matches) and self.commands_popup.display

    def selected_command(self) -> str:
        return self.command_matches[self.command_index] if self.command_matches else ""

    def close_commands(self) -> None:
        self._completion_version += 1
        self.command_matches = []
        self.commands_popup.display = False

    def submits_on_enter(self) -> str:
        """The command line Enter should run directly instead of completing, or ''."""
        value = self.selected_command()
        if self.completion_kind == "roleplay":
            return value
        if self.completion_kind == "command" and value in self.SLASH_COMMANDS:
            hint = self.SLASH_COMMANDS[value][1]
            if not hint or (hint.startswith("[") and hint.endswith("]") and value == "/roleplay"):
                return value
        return ""

    def complete_suggestion(self) -> None:
        value = self.selected_command()
        if self.completion_kind in {"command", "roleplay"}:
            self.composer.load_text(value + " ")
            self.composer.move_cursor((0, len(value) + 1))
            self.close_commands()
            return
        start, end = self._completion_span
        directory = value.endswith("/")
        token = f'@"{value}"' if " " in value else "@" + value
        text = self.composer.text
        replacement = token + ("" if directory else " ")
        self.composer.load_text(text[:start] + replacement + text[end:])
        cursor = start + len(token) - (1 if directory and " " in value else 0)
        if not directory:
            cursor += 1
        self.composer.move_cursor(cast(Document, self.composer.document).get_location_from_index(cursor))
        self.close_commands()
        if directory:
            self.call_after_refresh(self.update_completions)

    def move_command(self, delta: int) -> None:
        self.command_index = (self.command_index + delta) % len(self.command_matches)
        self.render_commands()

    def render_commands(self) -> None:
        lines = Text()
        width = self.commands_popup.content_size.width or self.composer.content_size.width
        first = max(0, self.command_index - 11)
        visible = self.command_matches[first : first + 12]
        for index, command in enumerate(visible, first):
            style = (
                f"bold {self.palette.accent} on {self.palette.raised}"
                if index == self.command_index
                else self.palette.muted
            )
            if self.completion_kind == "command":
                description, hint = self.SLASH_COMMANDS[command]
                label = f"{command} {hint}".rstrip()
                line = f"{label:<28} {description}"
            else:
                line = command
            lines.append(line.ljust(width), style)
            if index < first + len(visible) - 1:
                lines.append("\n")
        popup = self.commands_popup
        rows = len(self.command_matches)
        if rows != getattr(self, "_popup_rows", 0):
            # The popup height changes the chat height; keep the latest message in view.
            self._popup_rows = rows
            self.chat.follow_latest()
        popup.update(lines)
        popup.display = bool(self.command_matches)

    async def tick(self) -> None:
        # Children may already be gone while App teardown drains timer events.
        if not self.header.is_mounted or not self.sidebar.is_mounted or not self.sidebar.children:
            return
        self.update_header()
        self.sidebar.update_state(self.state)
        if self.typing_sent and time.monotonic() - self.last_keystroke >= 3:
            self.typing_sent = False
            await self.send_op("typing", on=False)

    def chat_scrolled(self, old: float, new: float) -> None:
        if self._search_browsing:
            return
        if new <= 1 and old > 1 and self.messages and not self.history_loading and not self.history_exhausted:
            self.history_loading = True
            self.run_worker(self.load_history(), group="history", exclusive=True)
        if self.newer_messages and self.chat.is_vertical_scroll_end and new > old + 1:
            self.run_worker(self.page_forward(), group="history-forward", exclusive=True)

    async def page_forward(self) -> None:
        """Move the next staged history page into the visible message window."""
        if not self.newer_messages or not self.messages:
            return
        self.chat.anchor(False)
        anchor = self.messages[-1]["id"]
        page = self.newer_messages[:60]
        del self.newer_messages[:60]
        self.messages = (self.messages + page)[-300:]
        self.history_exhausted = False
        await self.render_messages()
        self.call_after_refresh(
            lambda: self.chat.scroll_to_widget(self.chat.query_one(f"#msg-{anchor}"), top=True, animate=False)
        )

    async def load_history(self) -> None:
        reply = await self.request("history", before_id=self.messages[0]["id"], limit=60)
        if reply.get("ev") == "error":
            self.history_loading = False

    async def on_text_area_changed(self, event: TextArea.Changed) -> None:
        if event.text_area is not getattr(self, "composer", None):
            return
        self.update_completions()
        self.last_keystroke = time.monotonic()
        if self.editing_id is not None and not self.composer.text:
            self.cancel_edit()  # emptied the box: back to a new message
        if self.composer.text and not self.typing_sent:
            if not self.client.connected:
                if not self._typing_disconnect_warned:
                    self._typing_disconnect_warned = True
                    self.notify("daemon not connected", severity="warning")
                return
            self.typing_sent = await self.send_op("typing", on=True)

    def on_text_area_selection_changed(self, event: TextArea.SelectionChanged) -> None:
        if event.text_area is getattr(self, "composer", None):
            self.update_completions()

    def update_completions(self) -> None:
        self._completion_version += 1
        version = self._completion_version
        prefix = self.composer.text
        cursor = cast(Document, self.composer.document).get_index_from_location(self.composer.cursor_location)
        token = attach.completion_token(prefix, cursor)
        self.command_index = 0
        self.command_matches = []
        if token:
            self.completion_kind = "path"
            self._completion_span = token[:2]
            self.run_worker(
                partial(self.complete_paths, token[2], version), group="path-completion", exclusive=True
            )
        else:
            self.completion_kind = "command"
            if prefix.startswith("/roleplay start "):
                self.completion_kind = "roleplay"
                query = prefix[len("/roleplay start ") :].casefold()
                self.command_matches = [
                    "/roleplay start " + row["title"]
                    for row in self.roleplays.values()
                    if any(
                        query in str(row.get(key, "")).casefold() for key in ("title", "character", "slug")
                    )
                ]
                if not self.roleplays:
                    self.run_worker(
                        self.complete_roleplays(version), group="roleplay-completion", exclusive=True
                    )
            elif prefix.startswith("/") and " " not in prefix and "\n" not in prefix:
                self.command_matches = [
                    command for command in self.SLASH_COMMANDS if command.startswith(prefix)
                ]
        self.render_commands()

    async def complete_roleplays(self, version):
        reply = await self.request("rp_list")
        if reply.get("ev") == "rp_list":
            self.roleplays = {row["id"]: row for row in reply.get("roleplays", [])}
            if version == self._completion_version and self.roleplays:
                self.update_completions()

    async def complete_paths(self, typed: str, version: int) -> None:
        matches = await self.path_completer.matches(typed)
        if version == self._completion_version:
            self.command_matches = matches
            self.render_commands()

    async def on_composer_submitted(self, event: Composer.Submitted) -> None:
        # Empty the box right away so he can keep typing while this one is sent;
        # if sending fails, the text comes back unless he has started something new.
        if self.composer.text.strip() == event.text:
            self.composer.clear()
        if not await self.submit_text(event.text) and not self.composer.text.strip():
            self.composer.load_text(event.text)
            self.composer.move_cursor(self.composer.document.end)
        if self.typing_sent:
            self.typing_sent = False
            await self.send_op("typing", on=False)

    def warn_missing_models(self, missing: dict) -> None:
        """On a fresh install, say what is missing instead of letting her stay silent."""
        if missing.get("ollama_down"):
            text = "Ollama is not running, so she cannot answer. Start it with `ollama serve`."
        elif shown := missing.get("labels") or missing.get("names"):
            text = "Not downloaded yet: " + ", ".join(shown) + ". Open /models or run `shiori setup`."
        else:
            return
        self.notify(text, title="Models missing", severity="warning", timeout=20, markup=False)

    def start_edit(self) -> bool:
        """Load his last text message into the composer; Enter resends it and she answers again."""
        last = next((m for m in reversed(self.messages + self.newer_messages) if m["role"] == "user"), None)
        if not last or not (last.get("text") or "").strip() or last.get("image"):
            return False
        self.editing_id = last["id"]
        self.composer.load_text(last["text"])
        self.composer.move_cursor(
            (self.composer.document.line_count - 1, len(self.composer.document.lines[-1]))
        )
        box = self.query_one("#input-box")
        box.border_title = "editing your last message  Enter resend  Esc cancel"
        box.add_class("editing")
        return True

    def cancel_edit(self, clear: bool = False) -> None:
        self.editing_id = None
        box = self.query_one("#input-box")
        box.border_title = None
        box.remove_class("editing")
        if clear:
            self.composer.clear()

    def attach_image(self, path: Path) -> str:
        self.paste_counter += 1
        self.pasted[self.paste_counter] = path
        return f"[Image #{self.paste_counter}]"

    def _insert(self, text: str) -> None:
        self.composer.replace(text, *self.composer.selection)
        self.composer.focus()

    def _file_tokens(self, paths: list[Path]) -> str:
        return (
            " ".join(self.attach_image(p) if attach.is_image(p) else attach.at_token(p) for p in paths) + " "
        )

    def paste_files(self, text: str) -> bool:
        """Turn pasted file paths (one per line) into attachments; False leaves it a text paste."""
        lines = [line for line in text.strip().splitlines() if line.strip()]
        if (
            not lines
            or len(lines) > 20
            or not all(line.strip().strip("'\"").startswith(("/", "file://")) for line in lines)
        ):
            return False
        paths = [attach.resolve(line) for line in lines]
        found = [path for path in paths if path is not None]
        if len(found) != len(paths):
            return False
        self._insert(self._file_tokens(found))
        return True

    async def paste_clipboard(self) -> None:
        result = await attach.read_clipboard(self.thumb_dir.parent / "paste")
        if result is None:
            if self.clipboard:
                self._insert(self.clipboard)
            return
        kind, value = result
        if kind == "image":
            self._insert(self.attach_image(value) + " ")
        elif kind == "files":
            self._insert(self._file_tokens(value))
        elif value:
            self._insert(value)

    async def submit_text(self, text: str) -> bool:
        """Dispatch a composer message or slash command; retain failed messages."""
        if not text.startswith("/"):
            message, attachments, missing = attach.collect(text, self.pasted)
            for typed in missing:
                self.notify(f"No file at {typed}; sent it as text", severity="warning")
            if not message and not attachments:
                return False
            if self._search_browsing:
                self.switch_scope()
            fields = {"attachments": attachments} if attachments else {}
            # While editing, Enter replaces his last message; new attachments go right after it.
            if await self.send_op(
                "edit_last" if self.editing_id is not None else "send", text=message, **fields
            ):
                self.pasted.clear()
                self.cancel_edit()
                return True
            return False
        command, _, args = text[1:].partition(" ")
        args = args.strip()
        if command in {"gallery", "memories", "world", "settings", "help", "studio", "models"}:
            self.action_show(command)
        elif command == "remember":
            if not args.strip():
                self.notify("Usage: /remember <fact>", severity="warning")
                return False
            reply = await self.request("memory_add", text=args.strip())
            self.notify(
                reply.get("message", "Remembered") if reply.get("ev") == "error" else "Remembered",
                severity="error" if reply.get("ev") == "error" else "information",
            )
        elif command == "search":
            if not args.strip():
                self.notify("Usage: /search <words>", severity="warning")
                return False
            from .screens import SearchScreen

            self.push_screen(SearchScreen(args.strip()))
        elif command == "roleplay":
            action, _, name = args.partition(" ")
            if not action:
                self.action_show("roleplay")
            elif action == "end" and not name:
                self._rp_ending = True
                self.query_one("#roleplay-banner", Static).update("Ending scene…")
                reply = await self.request("rp_end")
                if reply.get("ev") == "error":
                    self._rp_ending = False
                    self.set_identity(self.identity)
                    return False
            elif action == "start" and name.strip():
                reply = await self.request("rp_list")
                self.roleplays = {row["id"]: row for row in reply.get("roleplays", [])}
                query = name.strip().casefold()

                def score(row):
                    values = [str(row.get(key, "")).casefold() for key in ("title", "character", "slug")]
                    return max(
                        (
                            1
                            if query == value
                            else 0.9
                            if query in value
                            else SequenceMatcher(None, query, value).ratio()
                        )
                        for value in values
                    )

                matches = sorted(self.roleplays.values(), key=score, reverse=True)
                if not matches or score(matches[0]) < 0.45:
                    self.notify("No matching persona. /roleplay opens the manager.", severity="warning")
                    return False
                if len(matches) > 1 and score(matches[0]) == score(matches[1]):
                    self.notify(
                        "More than one persona matches. Use its full title or slug.", severity="warning"
                    )
                    return False
                result = await self.request("rp_start", id=matches[0]["id"])
                if result.get("ev") == "error":
                    return False
            else:
                self.notify("Usage: /roleplay [start name|end]", severity="warning")
                return False
        elif command == "wipe":
            self.push_screen(WipeChatModal(), self.confirm_wipe)
        elif command == "clear-crisis":
            result = await self.request("clear_crisis")
            if result.get("ev") == "ok":
                self.notify("Crisis episode cleared")
        elif command == "quit":
            self.exit()
        elif command == "pic":
            first, _, rest = args.partition(" ")
            spice = int(first) if first in {"0", "1", "2", "3"} else 0
            return await self.send_op(
                "pic", description=rest if first in {"0", "1", "2", "3"} else args, spice=spice
            )
        elif command == "dnd":
            try:
                minutes = 0 if args == "off" else int(args)
                if minutes < 0:
                    raise ValueError
            except ValueError:
                self.notify("Usage: /dnd minutes|off", severity="warning")
                return False
            return await self.send_op("dnd", minutes=int(minutes))
        elif command == "regen":
            return await self.send_op("regen")
        elif command == "mood":
            self.notify(escape(str(self.state.get("mood", {}).get("label", "Waiting for her mood…"))))
            return await self.send_op("state")
        else:
            self.notify("Unknown command — /help lists commands", severity="warning")
        return True

    def action_show(self, name: str) -> None:
        if name == "settings" and isinstance(self.screen, RoleplayScreen):
            self.screen.run_worker(self.screen.action_save(), exclusive=True, group="rp-action")
            return
        if name == "settings" and isinstance(self.screen, PreferenceListScreen):
            self.screen.run_worker(self.screen.action_save(), exclusive=True, group="preferences-save")
            return
        screens = {
            "gallery": GalleryScreen,
            "memories": MemoriesScreen,
            "world": WorldScreen,
            "settings": SettingsScreen,
            "help": HelpScreen,
            "roleplay": RoleplayScreen,
            "studio": StudioScreen,
            "models": ModelsScreen,
        }
        screen_type = screens[name]
        existing = next((screen for screen in self.screen_stack if type(screen) is screen_type), None)
        if existing is not None:
            while self.screen is not existing:
                self.pop_screen()
            return
        self.push_screen(screen_type())

    async def confirm_wipe(self, extras: bool | None) -> None:
        if extras is not None:
            result = await self.request("wipe_chat", also_delete_photos=extras)
            if result.get("ev") == "ok":
                self.notify("Chat wiped")

    def action_sidebar(self) -> None:
        self.sidebar_manual = not self.sidebar_manual
        self.sidebar.display = self.sidebar_manual and self.size.width >= 110
        if self.sidebar_manual and self.size.width < 110:
            self.notify("Window is too narrow for the sidebar (110 columns needed)")
        self.run_worker(
            asyncio.to_thread(
                _write_preferences, self.preferences_path, self.blur_spicy, sidebar=self.sidebar_manual
            ),
            group="sidebar-preferences",
            exclusive=True,
        )

    def on_resize(self, event: events.Resize) -> None:
        if hasattr(self, "sidebar"):
            self.sidebar.display = self.sidebar_manual and event.size.width >= 110

    @property
    def accent_color(self) -> str:
        return self.palette.accent

    def get_theme_variable_defaults(self) -> dict[str, str]:
        # Lets the stylesheet parse before the first shiori theme is registered.
        return {**super().get_theme_variable_defaults(), **DEFAULT_VARIABLES}

    def install_palette(self) -> None:
        """Rebuild the colour tokens from config and switch to a theme carrying them."""
        self.palette = palette = palette_from_config(self.cfg.data.get("tui", {}))
        name = "shiori-" + hashlib.sha1(repr(palette).encode()).hexdigest()[:10]
        if name not in self.available_themes:
            self.register_theme(
                Theme(
                    name=name,
                    primary=palette.accent,
                    secondary=palette.accent,
                    accent=palette.accent,
                    foreground=palette.text,
                    background=palette.bg,
                    surface=palette.surface,
                    panel=palette.raised,
                    dark=Color.parse(palette.bg).brightness < 0.5,
                    variables=theme_variables(palette),
                )
            )
        self.theme = name

    def apply_look(self) -> None:
        from .appearance import apply_look

        apply_look(self)

    async def action_latest(self) -> None:
        if self._search_browsing:
            self.switch_scope()
            return
        if self.newer_messages:
            self.messages = (self.messages + self.newer_messages)[-300:]
            self.newer_messages.clear()
            self.history_exhausted = False
            await self.render_messages()
        self.new_messages_hint.display = False
        self.chat.anchor()

    async def on_button_pressed(self, event: Button.Pressed) -> None:
        if event.button.id == "new-messages":
            await self.action_latest()

    def check_action(self, action: str, parameters: tuple) -> bool | None:
        # Chat-only keys (End, PageUp/PageDown) must reach inputs and lists on other screens.
        if action in {"latest", "page"} and len(self.screen_stack) > 1:
            return False
        if action == "regen" and len(self.screen_stack) > 1:
            return False
        if action == "show":
            if parameters in {("world",), ("memories",)} and isinstance(self.focused, (Input, TextArea)):
                return False
            if len(self.screen_stack) > 1:
                if parameters == ("settings",) and isinstance(
                    self.screen, (RoleplayScreen, PreferenceListScreen)
                ):
                    return True
                # Switching pops screens without their unsaved-changes prompts: only from plain viewers.
                if isinstance(
                    self.screen, (ModalScreen, RoleplayScreen, PreferenceListScreen, StudioScreen)
                ) or isinstance(self.focused, (Input, TextArea)):
                    return False
        return super().check_action(action, parameters)

    def action_focus_composer(self) -> None:
        """Ctrl+K: jump to the message bar from anywhere in the chat."""
        from .screens import GalleryScreen, HelpScreen, ImageViewer, MemoriesScreen, WorldScreen

        # Read-only screens close; screens holding edits (settings, lists, modals) stay open.
        while (
            len(self.screen_stack) > 1
            and not isinstance(self.screen, StudioScreen)
            and isinstance(self.screen, (GalleryScreen, HelpScreen, ImageViewer, MemoriesScreen, WorldScreen))
        ):
            self.pop_screen()
        if len(self.screen_stack) == 1:
            self.composer.focus()

    async def action_regen(self) -> None:
        if len(self.screen_stack) == 1:
            await self.send_op("regen")

    def action_page(self, direction: int) -> None:
        if direction < 0:
            self.chat.scroll_page_up()
        else:
            self.chat.scroll_page_down()

    async def on_app_focus(self, event: events.AppFocus) -> None:
        if self.client.connected:
            await self.send_op("focus", focused=True)

    async def on_app_blur(self, event: events.AppBlur) -> None:
        if self.client.connected:
            await self.send_op("focus", focused=False)

    async def set_blur(self, value: bool) -> None:
        self.blur_spicy = value
        try:
            await asyncio.to_thread(_write_preferences, self.preferences_path, value)
        except OSError as exc:
            self.notify(escape(f"Could not save privacy preference: {exc}"), severity="error")
        for screen in self.screen_stack:
            for photo in screen.query(Photo):
                await photo.set_blurred(value)

    async def on_unmount(self) -> None:
        await self.client.close()


def run() -> None:
    """Run the terminal messenger; quitting leaves the daemon running."""
    ShioriApp().run()
