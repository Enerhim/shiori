"""Role-play and Image Heaven pilots use an isolated daemon double."""

import asyncio
import copy
import time
from contextlib import asynccontextmanager

import pytest
from PIL import Image
from textual.widgets import Input, ListView, ProgressBar, Select, Static, TextArea

from shiori import config
from shiori.tui.app import ShioriApp
from shiori.tui.roleplay import PortraitTile, RoleplayScreen
from shiori.tui.screens import EditModal, ImageViewer
from shiori.tui.studio import StudioScreen
from shiori.tui.widgets import Photo


def persona(rid=1, title="Rain at the observatory", character="Reina"):
    return {
        "id": rid,
        "slug": "observatory" if rid == 1 else f"scene-{rid}",
        "title": title,
        "character": character,
        "status": "ready",
        "builtin": True,
        "use_her_face": False,
        "inputs": {
            "description": "A patient astronomer, 30.",
            "scenario": "A storm closes the mountain road.",
            "likes": ["stargazing"],
            "dislikes": [],
            "romance": [],
            "limits": ["kindness"],
        },
        "persona": "You are Reina, an astronomer.",
        "scene": "You are in the observatory.",
        "user_pov": "You are her colleague, visiting the observatory after sunset. The road is closed by the storm.",
        "opening": "There is tea by the telescope.",
        "look": "black hair, blue eyes",
        "setting": "observatory, night, rain",
        "portraits": {},
    }


def message(mid, *, kind=None, session=None, text="", role="her", meta=None):
    return {
        "id": mid,
        "ts": time.time(),
        "role": role,
        "text": text,
        "session": session,
        "kind": kind,
        "meta": meta or {},
    }


class FakeCreativeClient:
    connected = True

    def __init__(self, rows=None):
        self.rows = copy.deepcopy(rows if rows is not None else [persona(), persona(2, "Tea shop", "Mika")])
        self.ops = []
        self.queue = asyncio.Queue()
        self.history = [message(1, text="Welcome home.")]
        self.identity = {"name": "Shiori", "mode": "shiori", "session_id": None}
        self.failures = {}
        self.jobs = []
        self.before_start = None

    async def events(self):
        yield {
            "ev": "welcome",
            "identity": self.identity,
            "history": self.history,
            "state": {"identity": self.identity, "status": "online", "mood": {"label": "happy"}},
        }
        while True:
            yield await self.queue.get()

    async def send(self, op, **fields):
        self.ops.append({"op": op, **copy.deepcopy(fields)})

    async def close(self):
        pass

    async def request(self, op, **fields):
        self.ops.append({"op": op, **copy.deepcopy(fields)})
        if op in self.failures:
            return {"ev": "error", "message": self.failures[op]}
        if op == "rp_list":
            reply = {"ev": op, "roleplays": copy.deepcopy(self.rows)}
        elif op in {"rp_update", "rp_set_ready"}:
            row = next(row for row in self.rows if row["id"] == fields["id"])
            row.update(copy.deepcopy(fields.get("fields", {})))
            row["status"] = "ready" if op == "rp_set_ready" else "draft"
            reply = {"ev": "rp_updated", "row": copy.deepcopy(row)}
        elif op == "rp_create":
            row = persona(3, fields["title"], "")
            row["status"] = "draft"
            self.rows.append(row)
            reply = {"ev": "rp_created", "row": copy.deepcopy(row)}
        elif op == "rp_delete":
            self.rows = [row for row in self.rows if row["id"] != fields["id"]]
            await self.queue.put({"ev": "rp_deleted", "id": fields["id"]})
            return {"ev": "ok"}
        elif op == "rp_reset":
            self.rows = [persona()]
            reply = {"ev": "rp_list", "roleplays": copy.deepcopy(self.rows)}
        elif op == "history":
            return {"ev": "history", "messages": copy.deepcopy(self.history)}
        elif op == "studio_history":
            return {"ev": op, "jobs": copy.deepcopy(self.jobs)}
        elif op == "studio_generate":
            if self.before_start:
                await self.before_start()
            return {"ev": "studio_started", "job_id": "job-1", "spice_cap": 1, "message": "Spice capped at 1"}
        elif op == "gallery":
            return {"ev": "gallery", "images": []}
        else:
            return {"ev": "ok"}
        # A real socket emits the same mutation through reply and broadcast.
        if op == "rp_list" and getattr(self, "reply_only", False):
            return reply
        await self.queue.put(copy.deepcopy(reply))
        await self.queue.put(copy.deepcopy(reply))
        return reply


@asynccontextmanager
async def creative_app(tmp_path, *, size=(100, 30), rows=None):
    cfg = config.Config(copy.deepcopy(config.DEFAULTS))
    cfg.data["companion"]["home_dir"] = str(tmp_path / "home")
    app = ShioriApp(cfg=cfg, preferences_path=tmp_path / "prefs.json", thumb_dir=tmp_path / "thumbs")
    app.client = client = FakeCreativeClient(rows)
    async with app.run_test(size=size) as pilot:
        await pilot.pause(0.1)
        yield app, pilot, client


async def settle(pilot, condition):
    for _ in range(100):
        if condition():
            return
        await pilot.pause(0.02)
    pytest.fail("UI did not settle")


async def test_manager_and_studio_fill_from_reply_received_during_mount(tmp_path):
    """Regression: the reply arrives inside on_mount, before Textual marks the screen mounted."""
    async with creative_app(tmp_path) as (app, pilot, client):
        client.reply_only = True
        await app.submit_text("/roleplay")
        await settle(pilot, lambda: isinstance(app.screen, RoleplayScreen) and app.screen.selected_id == 1)
        assert len(app.screen.query_one("#rp-list", ListView).children) == 2
        await pilot.press("escape")
        await app.submit_text("/studio")
        await settle(pilot, lambda: isinstance(app.screen, StudioScreen))
        await pilot.pause(0.1)
        options = [str(prompt) for prompt, _ in app.screen.query_one("#studio-subject", Select)._options]
        assert any("Rain at the observatory" in option for option in options)


@pytest.mark.parametrize("size", [(100, 30), (200, 55)])
async def test_manager_list_editor_save_and_incremental_progress(tmp_path, size):
    async with creative_app(tmp_path, size=size) as (app, pilot, client):
        await app.submit_text("/roleplay")
        await settle(pilot, lambda: isinstance(app.screen, RoleplayScreen) and app.screen.selected_id == 1)
        screen = app.screen
        assert len(screen.query_one("#rp-list", ListView).children) == 2
        assert "[default]" in str(screen.query_one("#rp-list Label").render())
        title = screen.query_one("#rp-title", Input)
        title.value = "Revised observatory"
        screen.query_one("#rp-likes", TextArea).load_text("tea\nrain")
        screen.query_one("#rp-user_pov", TextArea).load_text("You are a visiting scientist.")
        assert screen.dirty
        await screen.action_save()
        await pilot.pause(0.1)
        sent = next(op for op in client.ops if op["op"] == "rp_update")
        assert sent["fields"]["title"] == "Revised observatory"
        assert sent["fields"]["inputs"]["likes"] == ["tea", "rain"]
        assert sent["fields"]["user_pov"] == "You are a visiting scientist."
        assert "use_her_face" not in sent["fields"]
        assert not screen.dirty
        progress = screen.query_one("#rp-progress", ProgressBar)
        await app.handle_event(
            {"ev": "rp_progress", "id": 1, "stage": "portraits", "index": 3, "total": 16, "pct": 50}
        )
        assert screen.query_one("#rp-progress") is progress
        assert 0 < progress.progress < 100
        assert "portrait 3/16" in str(screen.query_one("#rp-stage", Static).render())
        assert screen.query_one("#rp-title") is title
        assert screen.query_one("#rp-save").region.overlaps(screen.region)
        assert screen.query_one("#rp-editor").size.height > 5


async def test_remote_update_protects_unsaved_edits_and_duplicates(tmp_path):
    async with creative_app(tmp_path) as (app, pilot, client):
        app.action_show("roleplay")
        await settle(pilot, lambda: isinstance(app.screen, RoleplayScreen) and app.screen.selected_id == 1)
        screen = app.screen
        screen.query_one("#rp-persona", TextArea).load_text("My unsaved character")
        updated = copy.deepcopy(client.rows[0])
        updated["persona"] = "A new generated character"
        event = {"ev": "rp_updated", "row": updated}
        await app.handle_event(event)
        await app.handle_event(copy.deepcopy(event))
        await pilot.pause()
        assert isinstance(app.screen, EditModal)
        assert len([s for s in app.screen_stack if isinstance(s, EditModal)]) == 1
        assert screen.query_one("#rp-persona", TextArea).text == "My unsaved character"
        await pilot.click("#cancel")
        screen.action_close()
        await pilot.pause()
        assert isinstance(app.screen, EditModal)
        assert "Discard unsaved changes?" in str(app.screen.query_one(".modal-title").render())
        await pilot.click("#cancel")
        screen.query_one("#rp-persona", TextArea).load_text(screen.baseline["persona"])
        await app.handle_event({"ev": "rp_updated", "row": updated | {"updated": 2}})
        assert screen.query_one("#rp-persona", TextArea).text == updated["persona"]
        assert len(screen.query_one("#rp-list").children) == 2


async def test_empty_manager_create_delete_reset_and_errors(tmp_path):
    async with creative_app(tmp_path, rows=[]) as (app, pilot, client):
        app.action_show("roleplay")
        await pilot.pause(0.15)
        screen = app.screen
        assert screen.query_one("#rp-empty").display
        await pilot.press("n")
        await pilot.pause()
        assert isinstance(app.screen, EditModal)
        app.screen.query_one(Input).value = "A new scene"
        await pilot.click("#save")
        await settle(pilot, lambda: screen.selected_id == 3)
        assert len(screen.query_one("#rp-list").children) == 1
        client.failures["rp_delete"] = "cannot delete the active role-play"
        screen.action_delete()
        await pilot.pause()
        await pilot.click("#save")
        await settle(pilot, lambda: "cannot delete" in str(screen.query_one("#rp-error").render()))
        assert 3 in screen.rows
        client.failures["rp_set_ready"] = "persona is missing"
        await screen.action_ready()
        assert "persona is missing" in str(screen.query_one("#rp-error").render())
        screen.action_reset()
        await pilot.pause()
        assert "deletes custom personas" in str(app.screen.query_one(".modal-title").render())
        await pilot.click("#save")
        await settle(pilot, lambda: 1 in screen.rows)
        assert len(screen.rows) == 1


async def test_generation_confirmation_and_progress_error(tmp_path):
    async with creative_app(tmp_path) as (app, pilot, client):
        app.action_show("roleplay")
        await settle(pilot, lambda: isinstance(app.screen, RoleplayScreen) and app.screen.selected_id == 1)
        screen = app.screen
        await screen.generate("both")
        await pilot.pause()
        assert isinstance(app.screen, EditModal)
        assert not any(op["op"] == "rp_generate" for op in client.ops)
        await pilot.click("#save")
        await settle(pilot, lambda: any(op["op"] == "rp_generate" for op in client.ops))
        assert next(op for op in client.ops if op["op"] == "rp_generate")["what"] == "both"
        await app.handle_event({"ev": "rp_progress", "id": 1, "stage": "text", "pct": 30})
        assert str(screen.query_one("#rp-stage").render()) == "writing"
        await app.handle_event({"ev": "rp_error", "id": 1, "message": "Renderer unavailable"})
        assert str(screen.query_one("#rp-error").render()) == "Renderer unavailable"


async def test_identity_scope_transitions_welcome_and_separators(tmp_path):
    async with creative_app(tmp_path, size=(200, 55)) as (app, pilot, client):
        p = persona()
        marker = message(
            20,
            kind="rp_start",
            role="system",
            session=7,
            meta={k: p[k] for k in ("title", "character", "user_pov")} | {"roleplay_id": 1},
        )
        opening = message(21, session=7, text=p["opening"])
        client.history = [marker, opening]
        await app.handle_event({"ev": "message", "msg": marker})
        await app.handle_event({"ev": "message", "msg": opening})
        identity = {
            "name": "Reina",
            "mode": "roleplay",
            "session_id": 7,
            "roleplay_id": 1,
            "title": p["title"],
            "portraits_dir": str(tmp_path / "reina"),
        }
        await app.handle_event({"ev": "state", "identity": identity, "mood": {"label": "happy"}})
        await settle(pilot, lambda: not app._scope_loading)
        assert app.her_name == "Reina"
        assert "Reina" in str(app.header.render())
        assert app.composer.placeholder == "Message Reina…"
        assert "Rain at the observatory" in str(app.query_one("#roleplay-banner").render())
        assert {m["id"] for m in app.messages} == {20, 21}
        assert len(app.chat.query(".scene-separator")) == 1
        assert p["user_pov"] in str(app.chat.query_one(".scene-description").render())
        assert str(app.chat.query_one(".bubble-name").render()) == "Reina"
        await app.handle_event({"ev": "typing", "on": True, "what": "typing"})
        assert "Reina is typing" in str(app.typing_row.render())
        await app.handle_event({"ev": "message", "msg": marker})
        assert len([m for m in app.messages if m["id"] == 20]) == 1
        ended = message(
            22,
            role="system",
            kind="rp_end",
            meta={"title": p["title"], "summary": "You watched the storm pass."},
        )
        client.history = [message(1, text="Welcome home."), ended]
        await app.handle_event({"ev": "message", "msg": ended})
        await settle(pilot, lambda: not app._scope_loading)
        assert app.her_name == "Shiori"
        assert not app.query_one("#roleplay-banner").display
        assert {m["id"] for m in app.messages} == {1, 22}
        assert "Scene ended:" in str(app.chat.query_one(".scene-title").render())
        assert "watched the storm" in str(app.chat.query_one(".scene-description").render())
        await app.handle_event(
            {
                "ev": "welcome",
                "identity": identity,
                "state": {"identity": identity},
                "history": [marker, opening],
            }
        )
        assert len(app.chat.query(".scene-separator")) == 1
        assert app.her_name == "Reina"


async def test_fuzzy_start_and_name_completion(tmp_path):
    async with creative_app(tmp_path) as (app, pilot, client):
        assert await app.submit_text("/roleplay start reinaa")
        assert {"op": "rp_start", "id": 1} in client.ops
        app.composer.load_text("/roleplay start ")
        await settle(pilot, lambda: bool(app.command_matches))
        assert "/roleplay start Rain at the observatory" in app.command_matches
        app.complete_suggestion()
        assert app.composer.text.startswith("/roleplay start Rain")
        assert await app.submit_text("/roleplay end")
        assert any(op["op"] == "rp_end" for op in client.ops)


@pytest.mark.parametrize("size", [(100, 30), (200, 55)])
async def test_studio_generation_results_cancel_and_history(tmp_path, size):
    image_path = tmp_path / "image.png"
    Image.new("RGB", (120, 180), "#506a89").save(image_path)
    image = {"id": 80, "path": str(image_path), "spice": 2, "ts": time.time(), "favorite": False}
    async with creative_app(tmp_path, size=size) as (app, pilot, client):
        client.jobs = [{"job_id": "older", "prompt": "An earlier image", "images": [image | {"id": 79}]}]
        await app.submit_text("/studio")
        await settle(pilot, lambda: isinstance(app.screen, StudioScreen) and "older" in app.screen.jobs)
        screen = app.screen
        screen.query_one("#studio-prompt", TextArea).load_text("Stars over the observatory")
        screen.query_one("#studio-count", Input).value = "3"
        screen.query_one("#studio-spice", Select).value = 3
        screen.query_one("#studio-orientation", Select).value = "landscape"
        screen.query_one("#studio-subject", Select).value = "observatory"
        screen.query_one("#studio-seed", Input).value = "42"
        await pilot.press("ctrl+enter")
        await settle(pilot, lambda: screen.current_job == "job-1")
        op = next(op for op in client.ops if op["op"] == "studio_generate")
        assert op == {
            "op": "studio_generate",
            "prompt": "Stars over the observatory",
            "count": 3,
            "spice": 3,
            "orientation": "landscape",
            "subject": "observatory",
            "seed": 42,
        }
        assert len(screen.query(".studio-placeholder")) == 3
        assert "Spice capped" in str(screen.query_one("#studio-error").render())
        assert screen.query_one("#studio-spice", Select).value == 1
        bar = screen.query_one("#studio-progress", ProgressBar)
        await app.handle_event(
            {"ev": "studio_progress", "job_id": "job-1", "index": 2, "total": 3, "pct": 50}
        )
        assert screen.query_one("#studio-progress") is bar
        assert bar.progress == 50
        assert "image 2/3" in str(screen.query_one("#studio-stage").render())
        event = {"ev": "studio_image", "job_id": "job-1", "image": image}
        await app.handle_event(event)
        await app.handle_event(copy.deepcopy(event))
        assert len(screen.query(".studio-placeholder")) == 2
        assert len(screen.query(Photo)) == 2  # one current, one earlier
        tile = screen.jobs["job-1"]["images"][80]
        assert tile.blurred
        tile.focus()
        await pilot.press("f")
        await settle(pilot, lambda: tile.row.get("favorite"))
        await pilot.press("enter")
        await pilot.pause()
        assert isinstance(app.screen, ImageViewer)
        app.pop_screen()
        await screen.action_cancel()
        assert {"op": "studio_cancel", "job_id": "job-1"} in client.ops
        await app.handle_event({"ev": "studio_done", "job_id": "job-1", "error": "cancelled"})
        assert not screen.current_job
        assert not screen.query(".studio-placeholder")
        assert screen.query_one("#studio-generate").disabled is False
        await screen.delete_row(80)
        assert len(screen.query(Photo)) == 1
        assert not screen.query("#studio-actions").first().region.bottom > screen.region.bottom


async def test_gallery_filter_cycle(tmp_path):
    async with creative_app(tmp_path) as (app, pilot, client):
        app.action_show("gallery")
        await pilot.pause(0.1)
        screen = app.screen
        for name, favorites, source in [
            ("Favourites", True, "all"),
            ("Studio", False, "studio"),
            ("Role-play", False, "roleplay"),
            ("All", False, "all"),
        ]:
            await pilot.press("tab")
            await pilot.pause(0.05)
            op = [op for op in client.ops if op["op"] == "gallery"][-1]
            assert (op["favorites"], op["source"]) == (favorites, source)
            assert name in str(screen.query_one(".screen-title").render())


async def test_portrait_identity_fallback_and_grid_viewer(tmp_path):
    directory = tmp_path / "reina"
    directory.mkdir()
    path = directory / "avatar.png"
    Image.new("RGB", (120, 180), "#5e6c85").save(path)
    async with creative_app(tmp_path, size=(200, 55)) as (app, pilot, client):
        app.action_sidebar()
        identity = {"mode": "roleplay", "name": "Reina", "session_id": 7, "portraits_dir": str(directory)}
        await app.handle_event({"ev": "state", "identity": identity, "mood": {"label": "sleepy"}})
        await settle(pilot, lambda: app.sidebar.portrait.loaded)
        assert app.sidebar.portrait.path == path
        client.rows[0]["portraits"]["avatar"] = str(path)
        app.action_show("roleplay")
        await settle(pilot, lambda: isinstance(app.screen, RoleplayScreen) and app.screen.selected_id == 1)
        screen = app.screen
        assert len(screen.query(PortraitTile)) == 16
        tile = screen.query(PortraitTile).first()
        await settle(pilot, lambda: tile.path is not None)
        tile.focus()
        await pilot.press("enter")
        await pilot.pause()
        assert isinstance(app.screen, ImageViewer)
        assert app.screen.row["path"] == str(path)


async def test_studio_events_before_start_reply_and_reopen(tmp_path):
    path = tmp_path / "early.png"
    Image.new("RGB", (80, 120), "#506a89").save(path)
    image = {"id": 90, "path": str(path), "spice": 0, "ts": time.time()}
    async with creative_app(tmp_path) as (app, pilot, client):
        app.action_show("studio")
        await settle(
            pilot, lambda: isinstance(app.screen, StudioScreen) and bool(app.screen.query("#studio-subject"))
        )
        await pilot.pause(0.1)
        screen = app.screen
        screen.query_one("#studio-prompt", TextArea).load_text("Early stars")
        screen.query_one("#studio-count", Input).value = "3"

        async def early():
            await app.handle_event({"ev": "studio_image", "job_id": "job-1", "image": image})
            await app.handle_event(
                {"ev": "studio_progress", "job_id": "job-1", "index": 2, "total": 3, "pct": 20}
            )

        client.before_start = early
        await screen.action_generate()
        assert len(screen.query(".studio-placeholder")) == 2
        assert len(screen.query(Photo)) == 1
        assert str(screen.jobs["job-1"]["heading"].render()) == "Early stars"
        screen.dismiss()
        await pilot.pause()
        await app.handle_event({"ev": "studio_image", "job_id": "job-1", "image": image | {"id": 91}})
        app.action_show("studio")
        await settle(
            pilot, lambda: isinstance(app.screen, StudioScreen) and len(app.screen.query(Photo)) == 2
        )
        assert len(app.screen.query(".studio-placeholder")) == 1
        assert app.screen.current_job == "job-1"
        await app.handle_event({"ev": "studio_done", "job_id": "job-1"})
        assert not app.screen.query(".studio-placeholder")
        assert app.screen.current_job is None


async def test_manager_save_preserves_edits_typed_during_request_and_reset_reloads(tmp_path):
    async with creative_app(tmp_path) as (app, pilot, client):
        app.action_show("roleplay")
        await settle(pilot, lambda: isinstance(app.screen, RoleplayScreen) and app.screen.selected_id == 1)
        screen = app.screen
        screen.query_one("#rp-title", Input).value = "Saved title"
        original = client.request

        async def delayed(op, **fields):
            reply = await original(op, **fields)
            if op == "rp_update":
                screen.query_one("#rp-title", Input).value = "Typed while saving"
                await pilot.pause(0.05)
            return reply

        client.request = delayed
        await screen.action_save()
        assert not isinstance(app.screen, EditModal)
        assert screen.query_one("#rp-title", Input).value == "Typed while saving"
        assert screen.baseline["title"] == "Saved title"
        assert screen.dirty
        screen.action_reset()
        await pilot.pause()
        await pilot.click("#save")
        await settle(pilot, lambda: screen.query_one("#rp-title", Input).value == persona()["title"])
        await pilot.pause(0.1)
        assert app.screen is screen
        assert not screen.dirty


async def test_portraits_load_on_editor_scroll_without_replacing_tiles(tmp_path):
    path = tmp_path / "avatar.png"
    Image.new("RGB", (80, 120), "#506a89").save(path)
    p = persona()
    p["portraits"] = {"bored": str(path)}
    async with creative_app(tmp_path, rows=[p]) as (app, pilot, _client):
        app.action_show("roleplay")
        await settle(pilot, lambda: isinstance(app.screen, RoleplayScreen) and bool(app.screen.query(Photo)))
        screen = app.screen
        photo = screen.query_one(Photo)
        assert not photo.loaded
        screen.query_one("#rp-editor").scroll_end(animate=False)
        await settle(pilot, lambda: photo.loaded)
        progress = screen.query_one("#rp-progress")
        await app.handle_event(
            {"ev": "rp_progress", "id": 1, "stage": "portraits", "index": 16, "total": 16, "pct": 100}
        )
        assert screen.query_one(Photo) is photo
        assert screen.query_one("#rp-progress") is progress


async def test_enter_runs_argument_free_commands_from_the_popup(tmp_path):
    async with creative_app(tmp_path) as (app, pilot, _client):
        app.composer.insert("/stu")
        await pilot.pause()
        assert app.commands_open and app.selected_command() == "/studio"
        await pilot.press("enter")
        await settle(pilot, lambda: isinstance(app.screen, StudioScreen))
        await pilot.press("escape")
        app.composer.load_text("/roleplay")
        await pilot.pause()
        await pilot.press("enter")
        await settle(pilot, lambda: isinstance(app.screen, RoleplayScreen))
        await pilot.press("escape")
        app.composer.load_text("/pi")
        await pilot.pause()
        await pilot.press("enter")  # /pic takes arguments: Enter completes it instead
        assert app.composer.text == "/pic " and not isinstance(app.screen, StudioScreen)


async def test_studio_labels_a_job_that_started_before_it_opened(tmp_path):
    async with creative_app(tmp_path) as (app, pilot, _client):
        await app.submit_text("/studio")
        await settle(pilot, lambda: isinstance(app.screen, StudioScreen))
        image = tmp_path / "late.png"
        Image.new("RGB", (8, 8)).save(image)
        await app.handle_event(
            {
                "ev": "studio_image",
                "job_id": "job-late",
                "prompt": "rainy cafe",
                "image": {"id": 9, "path": str(image), "spice": 0, "ts": time.time()},
            }
        )
        await pilot.pause(0.1)
        assert str(app.screen.jobs["job-late"]["heading"].render()) == "rainy cafe"
