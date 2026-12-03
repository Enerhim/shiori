"""Companion utility pilots backed exclusively by in-process fake clients."""

import copy

from PIL import Image
from textual.widgets import Input, ListView, Select, Static, TextArea

from shiori.tui.roleplay import RoleplayScreen
from shiori.tui.screens import EditModal, ImageViewer, MemoriesScreen, SearchScreen
from shiori.tui.studio import StudioScreen
from test_tui_creative import creative_app, message, settle


def fake_requests(client, replies):
    original = client.request

    async def request(op, **fields):
        if op in replies:
            client.ops.append({"op": op, **copy.deepcopy(fields)})
            result = replies[op]
            return copy.deepcopy(result(fields) if callable(result) else result)
        return await original(op, **fields)

    client.request = request


async def test_photo_info_reroll_remix_prefill(tmp_path):
    path = tmp_path / "photo.png"
    Image.new("RGB", (30, 40)).save(path)
    row = {
        "id": 12,
        "path": str(path),
        "spice": 1,
        "seed": 123,
        "source": "studio",
        "prompt": "positive tags, warm light",
        "spec": {"description": "Original description", "subject": "observatory", "orientation": "square"},
    }
    async with creative_app(tmp_path) as (app, pilot, client):
        fake_requests(
            client,
            {
                "image_info": {"ev": "image_info", "image": row},
                "image_reroll": {"ev": "studio_started", "job_id": "reroll-job"},
            },
        )
        app.push_screen(ImageViewer({"id": 12, "path": str(path)}))
        await pilot.pause(0.1)
        assert not app.screen.query_one("#photo-info").display
        await pilot.press("i")
        assert app.screen.query_one("#photo-info").display
        text = str(app.screen.query_one("#photo-details", Static).render())
        assert all(value in text for value in ("123", "square", "studio", "positive tags"))
        await pilot.press("r")
        assert any(op == {"op": "image_reroll", "id": 12} for op in client.ops)
        await pilot.press("s")
        await settle(pilot, lambda: isinstance(app.screen, StudioScreen))
        await pilot.pause(0.1)
        assert app.screen.query_one("#studio-prompt", TextArea).text == "Original description"
        assert app.screen.query_one("#studio-subject", Select).value == "observatory"
        before = len(client.ops)
        await pilot.press("i", "r", "s")
        assert not any(op["op"] == "image_reroll" for op in client.ops[before:])


async def test_memories_add_promises_dismiss_and_remember_command(tmp_path):
    async with creative_app(tmp_path) as (app, pilot, client):
        fake_requests(
            client,
            {
                "memories": {"ev": "memories", "memories": []},
                "memory_add": {"ev": "ok", "id": 7},
                "promises": {"ev": "promises", "promises": [{"id": 3, "text": "Bring tea", "who": "her"}]},
                "promise_close": {"ev": "ok"},
            },
        )
        await app.submit_text("/remember I like green tea")
        assert {"op": "memory_add", "text": "I like green tea"} in client.ops
        await app.submit_text("/memories")
        await settle(pilot, lambda: isinstance(app.screen, MemoriesScreen))
        await pilot.press("a")
        await settle(pilot, lambda: isinstance(app.screen, EditModal))
        app.screen.query_one(Input).value = "I keep late hours"
        await pilot.press("enter")
        await settle(pilot, lambda: isinstance(app.screen, MemoriesScreen))
        assert {"op": "memory_add", "text": "I keep late hours"} in client.ops
        await pilot.press("tab")
        assert app.screen.promises
        assert app.screen.rows[0]["text"] == "Bring tea"
        await pilot.press("d")
        assert {"op": "promise_close", "id": 3} in client.ops
        await pilot.press("tab")
        assert not app.screen.promises


async def test_search_highlights_and_jumps_to_scene_message(tmp_path):
    async with creative_app(tmp_path) as (app, pilot, client):
        target = message(42, text="Rain over the telescope", session=8, role="user")
        target["scene_title"] = "Observatory"
        fake_requests(
            client,
            {
                "search": {"ev": "search", "messages": [target]},
                "history_around": {"ev": "history_around", "id": 42, "messages": [target]},
            },
        )
        await app.submit_text("/search rain")
        await pilot.pause(0.1)
        await settle(
            pilot,
            lambda: (
                isinstance(app.screen, SearchScreen) and len(app.screen.query_one(ListView).children) == 1
            ),
        )
        label = app.screen.query_one(ListView).children[0].query_one("Label")
        text = label.render()
        assert "Observatory" in str(text) and "Rain" in str(text)
        assert label.content.spans  # Rich spans preserve the highlighted match.
        await pilot.press("enter")
        await settle(pilot, lambda: not isinstance(app.screen, SearchScreen))
        assert [m["id"] for m in app.messages] == [42]
        assert app.query_one("#msg-42").is_mounted
        assert {"op": "history_around", "id": 42, "limit": 60} in client.ops


async def test_past_scenes_load_serialized_and_continue(tmp_path):
    async with creative_app(tmp_path) as (app, pilot, client):
        fake_requests(
            client,
            {
                "rp_sessions": lambda f: {
                    "ev": "rp_sessions",
                    "roleplay_id": f["id"],
                    "sessions": [
                        {
                            "id": 20,
                            "started": 12345,
                            "ended": 12445,
                            "summary": "Tea by the telescope",
                            "length": 12,
                        }
                    ],
                },
                "rp_continue": {"ev": "ok"},
            },
        )
        await app.submit_text("/roleplay")
        await settle(pilot, lambda: isinstance(app.screen, RoleplayScreen) and bool(app.screen.sessions))
        screen = app.screen
        await pilot.pause(0.1)
        assert "Tea by the telescope" in str(
            screen.query_one("#rp-sessions").children[0].query_one("Label").render()
        )
        await screen.handle_daemon_event({"ev": "rp_sessions", "roleplay_id": 999, "sessions": []})
        assert len(screen.sessions) == 1
        screen.query_one("#rp-sessions", ListView).index = 0
        await screen.action_continue()
        await settle(pilot, lambda: not isinstance(app.screen, RoleplayScreen))
        assert {"op": "rp_continue", "session_id": 20} in client.ops


async def test_continued_marker_and_search_return_to_active_chat(tmp_path):
    async with creative_app(tmp_path) as (app, pilot, client):
        continued = message(
            40,
            kind="rp_start",
            session=8,
            role="system",
            text="Continued",
            meta={"title": "Observatory", "character": "Reina", "user_pov": "Visiting"},
        )
        target = message(42, text="Rain over the telescope", session=8)
        fake_requests(
            client,
            {
                "search": {"ev": "search", "messages": [target]},
                "history_around": {"ev": "history_around", "id": 42, "messages": [continued, target]},
            },
        )
        await app.submit_text("/search rain")
        await pilot.pause(0.1)
        await pilot.press("enter")
        await settle(pilot, lambda: not isinstance(app.screen, SearchScreen))
        assert "Continued: Observatory" in str(app.query_one(".scene-title", Static).render())
        assert app._search_browsing
        await app.handle_event({"ev": "message", "msg": message(100, text="Live chat", session=None)})
        assert [m["id"] for m in app.messages] == [40, 42]
        await pilot.press("end")
        await settle(pilot, lambda: not app._scope_loading and not app._search_browsing)
        assert [m["id"] for m in app.messages] == [1]


async def test_remix_of_a_draft_persona_falls_back_to_shiori(tmp_path):
    from test_tui_creative import persona

    row = persona()
    row["status"] = "draft"
    async with creative_app(tmp_path, rows=[row]) as (app, pilot, _client):
        app.push_screen(StudioScreen(prompt="Old description", subject=row["slug"]))
        await pilot.pause(0.1)
        # Image Heaven lists ready personas only; the prompt still carries over.
        assert app.screen.query_one("#studio-subject", Select).value == "shiori"
        assert app.screen.query_one("#studio-prompt").text == "Old description"
