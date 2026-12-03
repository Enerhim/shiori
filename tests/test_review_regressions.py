"""Reviewer regressions; all model, socket and image services are isolated doubles."""

import asyncio
import json
import logging
import time
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import httpx
import pytest
from textual.widgets import ListView, Static, TextArea

from shiori import imagegen, persona
from shiori.config import DEFAULTS, load_config
from shiori.imagegen import ImageService
from shiori.llm import LLM, LLMError
from shiori.tui.client import Client
from shiori.tui.roleplay import RoleplayScreen
from shiori.tui.screens import GalleryScreen
from shiori.tui.studio import StudioScreen
from shiori.tui.widgets import Bubble

# engine, service, cfg and setup are pytest fixtures, used by name.
from test_chat import engine, finish
from test_daemon import operation, service
from test_imagegen import cfg, service_with_transport
from test_roleplay import ready, setup
from test_studio_batch import fake_comfy, png
from test_tui_creative import creative_app, message, settle


@pytest.mark.parametrize(
    "announced,crisis,expected", [(True, False, True), (False, False, False), (True, True, False)]
)
async def test_rendered_photo_survives_input_only_if_announced(engine, announced, crisis, expected):
    chat, _events = engine
    iid = chat.db.add_image("/missing/photo.png", "", "", 0, {}, 1)

    async def render(*args, **kwargs):
        chat._revision += 1
        if crisis:
            from shiori.safety import set_crisis

            set_crisis(chat.db, 24)
        return chat.db.get_image(iid)

    chat.images.make_photo.side_effect = render
    assert (
        await chat._photo(
            persona.PicRequest(0, "adult woman smiling at camera"), 0, proactive=False, announced=announced
        )
        is expected
    )
    assert bool(chat.db.get_image(iid)["sent"]) is expected
    await chat.close()


async def test_cancel_batch_reacquiring_does_not_release_queued_job(setup, monkeypatch):
    images, _, _, _ = await fake_comfy(setup, monkeypatch)
    queued_started, release = asyncio.Event(), asyncio.Event()
    renders = 0

    async def render(*args):
        nonlocal renders
        renders += 1
        if renders == 2:
            queued_started.set()
            await release.wait()
        return png()

    images._queue_and_fetch = render
    queued = None

    async def progress(index, total, pct, path):
        nonlocal queued
        if index == 1 and pct == 100:
            queued = asyncio.create_task(images.render_batch([{"tags": "adult portrait"}]))
            await asyncio.sleep(0)

    batch = asyncio.create_task(images.render_batch([{"tags": "adult portrait"}] * 2, progress))
    await asyncio.wait_for(queued_started.wait(), 2)
    batch.cancel()
    with pytest.raises(asyncio.CancelledError):
        await batch
    assert images._job_lock.locked() and images._job_owner is queued
    release.set()
    assert len(await queued) == 1
    await images.shutdown()


async def test_fetch_deletes_only_owned_comfy_output(cfg, monkeypatch, tmp_path):
    images, _, _, _ = await service_with_transport(cfg, monkeypatch)
    output = Path(cfg["image"]["comfy_dir"]) / "output/shiori/shiori.png"
    output.parent.mkdir(parents=True)
    output.write_bytes(b"comfy copy")
    images._pending = 1
    async with images.llm.gpu_lock:
        await images.llm.unload_gpu_models()
        await images._queue_and_fetch({}, None)
    images._pending = 0
    assert not output.exists()
    outside = tmp_path / "outside.png"
    outside.write_bytes(b"keep")
    (output.parent / "link.png").symlink_to(outside)
    (output.parent / "dir").symlink_to(tmp_path, target_is_directory=True)
    images._delete_comfy_file("output/shiori", "link.png")
    images._delete_comfy_file("output/shiori", "dir/outside.png")
    images._delete_comfy_file("output/shiori", "../../outside.png")
    output.write_bytes(b"owned")
    images.clear_outputs()
    assert outside.read_bytes() == b"keep" and not output.exists()
    await images.shutdown()


async def test_uploaded_batch_inputs_removed_even_on_failure(setup, monkeypatch, tmp_path):
    images, _, _, _ = await fake_comfy(setup, monkeypatch)
    uploaded = Path(setup.cfg["image"]["comfy_dir"]) / "input/batch/base.png"
    uploaded.parent.mkdir(parents=True)
    uploaded.write_bytes(b"uploaded")
    base = tmp_path / "base.png"
    base.write_bytes(png())
    images._queue_and_fetch = AsyncMock(side_effect=RuntimeError("render failed"))
    with pytest.raises(RuntimeError):
        await images.render_batch([{"tags": "adult portrait", "base_image": base}])
    assert not uploaded.exists() and base.exists()
    await images.shutdown()


async def test_history_polled_on_final_event_not_every_progress(cfg, monkeypatch):
    images = ImageService(cfg, None, SimpleNamespace(gpu_lock=asyncio.Lock()))
    images._request = AsyncMock(
        side_effect=lambda method, path, **kw: httpx.Response(
            200, json={"prompt_id": "job"}, content=png() if path == "/view" else None
        )
    )
    images._history_output = AsyncMock(side_effect=[None, {"filename": "out.png"}])
    count = 0

    async def recv():
        nonlocal count
        count += 1
        return json.dumps(
            {
                "type": "progress" if count < 50 else "executing",
                "data": {"prompt_id": "job", "node": "1" if count < 50 else None, "value": count, "max": 100},
            }
        )

    ws = SimpleNamespace(recv=recv, close=AsyncMock())
    monkeypatch.setattr(imagegen.websockets, "connect", AsyncMock(return_value=ws))
    monkeypatch.setattr(imagegen, "time", SimpleNamespace(monotonic=lambda: 0))
    await images._queue_and_fetch({}, None)
    assert count == 50 and images._history_output.await_count == 2
    await images._client.aclose()


async def test_photo_returns_while_reload_holds_gpu(cfg, monkeypatch):
    images, _, _, _ = await service_with_transport(cfg, monkeypatch)
    started, release = asyncio.Event(), asyncio.Event()

    async def warm():
        assert images.llm.gpu_lock.locked()
        started.set()
        await release.wait()

    images.llm.warm = warm
    rendering, finish_render = asyncio.Event(), asyncio.Event()
    original = images._queue_and_fetch

    async def render(*args):
        rendering.set()
        await finish_render.wait()
        return await original(*args)

    images._queue_and_fetch = render
    photo = asyncio.create_task(images.make_photo("adult portrait smiling at camera", 0))
    await asyncio.wait_for(rendering.wait(), 1)
    next_chat = asyncio.create_task(images.llm.gpu_lock.acquire())
    await asyncio.sleep(0)
    finish_render.set()
    row = await asyncio.wait_for(photo, 3)
    await asyncio.wait_for(started.wait(), 1)
    assert row and Path(row["path"]).exists()
    assert not next_chat.done()
    release.set()
    await asyncio.wait_for(next_chat, 1)
    images.llm.gpu_lock.release()
    await images.shutdown()


async def test_generation_time_credits_only_first_bubble(engine, monkeypatch):
    chat, _ = engine
    chat.cfg["chat"].update(typing_cps=1, max_bubble_delay=2)
    sleeps = []

    async def sleep(delay):
        sleeps.append(delay)

    monkeypatch.setattr("shiori.chat.asyncio.sleep", sleep)
    await chat._deliver(persona.Reply(["first", "second"], None), 0, proactive=False, generation_seconds=5)
    assert sleeps == [0, 2]
    await chat.close()


async def test_new_input_cancels_ollama_generation_without_waiting(engine):
    chat, _ = engine
    started, cancelled = asyncio.Event(), asyncio.Event()
    calls = 0

    async def generate(*args, **kw):
        nonlocal calls
        calls += 1
        if calls == 1:
            started.set()
            try:
                await asyncio.Event().wait()
            finally:
                cancelled.set()
        return "fresh reply"

    chat.llm.chat = generate
    await chat.on_user_message("first")
    await asyncio.wait_for(started.wait(), 1)
    await chat.on_user_message("second")
    await asyncio.wait_for(cancelled.wait(), 1)
    await finish(chat)
    assert [m["text"] for m in chat.db.recent_messages() if m["role"] == "her"] == ["fresh reply"]
    await chat.close()


@pytest.mark.parametrize("op", ["regen", "edit"])
async def test_edit_regen_cancel_running_reply_before_reset_lock_wait(engine, op):
    chat, _ = engine
    chat.llm.release = asyncio.Event()
    await chat.on_user_message("original")
    await asyncio.wait_for(chat.llm.started.wait(), 1)
    mutation = chat.regen() if op == "regen" else chat.edit_last("edited")
    await asyncio.wait_for(mutation, 0.5)
    await asyncio.wait_for(chat.on_user_message("new input"), 0.5)
    await finish(chat)
    assert not chat._reset_lock.locked()
    await chat.close()


async def test_shared_file_is_not_edited(engine):
    chat, _ = engine
    original = chat.add_message("user", "[PDF] notes.pdf", meta={"upload": {"name": "notes.pdf"}})
    await chat.edit_last("a new thought")
    await finish(chat)
    assert chat.db.get_message(original["id"])["text"] == "[PDF] notes.pdf"
    assert chat.last_message("user")["text"] == "a new thought"
    await chat.close()


async def test_promises_expire_and_socket_can_close(service):
    old = service.db.add_promise("her", "old", None)
    recent = service.db.add_promise("her", "recent", None)
    service.db.execute("UPDATE promises SET ts=? WHERE id=?", (time.time() - 3 * 86400 - 1, old))
    result = await operation(service, "promises")
    assert [p["id"] for p in result["promises"]] == [recent]
    assert service.db.one("SELECT done FROM promises WHERE id=?", (old,))["done"]
    assert (await operation(service, "promise_close", id=recent))["ev"] == "ok"
    assert (await operation(service, "promises"))["promises"] == []


@pytest.mark.parametrize("failure", ["", RuntimeError("model unavailable")])
async def test_scene_end_survives_summary_failure(setup, failure, caplog):
    x = setup
    row = ready(x.chat.roleplays)
    await x.chat.start_roleplay(row["id"])
    sid = x.chat.session_id
    if isinstance(failure, Exception):
        x.llm.chat.side_effect = failure
    else:
        x.llm.chat.return_value = failure
    with caplog.at_level(logging.WARNING):
        await x.chat.end_roleplay()
    assert x.chat.session_id is None
    assert x.db.one("SELECT ended,summary FROM rp_sessions WHERE id=?", (sid,))["summary"] == ""
    assert x.chat.last_message()["kind"] == "rp_end"
    assert "summary" in caplog.text
    await x.chat.close()


async def test_inactive_end_does_not_cancel_reply(engine):
    chat, _ = engine
    chat.llm.release = asyncio.Event()
    await chat.on_user_message("hello")
    await chat.llm.started.wait()
    task = chat._reply_task
    with pytest.raises(ValueError, match="no role-play"):
        await chat.end_roleplay()
    assert not task.done() and not task.cancelling()
    chat.llm.release.set()
    await finish(chat)
    await chat.close()


async def test_wipe_deletes_mood_ended_sessions_preserves_activity(setup):
    x = setup
    row = ready(x.chat.roleplays)
    await x.chat.start_roleplay(row["id"])
    sid = x.chat.session_id
    x.db.log_mood({}, "chat")
    x.db.execute(
        "INSERT INTO activity(start_ts,end_ts,app,title) VALUES(?,?,?,?)",
        (time.time(), time.time(), "editor", "code"),
    )
    x.db.wipe_chat()
    assert x.db.one("SELECT id FROM rp_sessions WHERE id=?", (sid,)) is not None
    x.db.execute("UPDATE rp_sessions SET ended=? WHERE id=?", (time.time(), sid))
    x.db.wipe_chat()
    assert x.db.query("SELECT * FROM rp_sessions") == []
    assert x.db.query("SELECT * FROM mood_log") == []
    assert len(x.db.query("SELECT * FROM activity")) == 1
    await x.chat.close()


@pytest.mark.parametrize("op", ["rp_start", "rp_end"])
async def test_roleplay_request_ack_does_not_wait_for_gpu(service, op):
    entered, release = asyncio.Event(), asyncio.Event()

    async def transition(*args):
        entered.set()
        await release.wait()

    service.chat.start_roleplay = AsyncMock(side_effect=transition)
    service.chat.end_roleplay = AsyncMock(side_effect=transition)
    service.chat.session_id = 1
    service.roleplays = SimpleNamespace(get=lambda rid: {"status": "ready"})
    result = await asyncio.wait_for(operation(service, op, id=1), 0.3)
    assert result["ev"] == "ok"
    await entered.wait()
    release.set()
    await asyncio.gather(*list(service.tasks))


async def test_gallery_cursor_composes_with_filters(service, tmp_path):
    ids = []
    for i in range(5):
        path = tmp_path / f"{i}.png"
        path.write_bytes(png())
        iid = service.db.add_image(str(path), "", "", 0, {}, i, source="studio")
        service.db.set_image(iid, favorite=True)
        ids.append(iid)
    first = await operation(service, "gallery", limit=2, favorites=True, source="studio")
    second = await operation(
        service, "gallery", limit=2, before_id=first["images"][-1]["id"], favorites=True, source="studio"
    )
    assert [r["id"] for r in first["images"] + second["images"]] == list(reversed(ids))[:4]


async def test_chat_debug_metrics_and_permanent_http_errors(cfg, caplog, monkeypatch):
    llm = LLM(cfg)
    await llm.client.aclose()
    calls = []

    def handle(request):
        calls.append(request)
        return httpx.Response(400, text="bad request")

    llm.client = httpx.AsyncClient(transport=httpx.MockTransport(handle))
    with pytest.raises(LLMError, match="400"):
        await llm._post("/api/chat", {})
    assert len(calls) == 1
    llm._think_field = AsyncMock(return_value={})
    llm._chat_post = AsyncMock(
        return_value={
            "message": {"content": "reply"},
            "prompt_eval_count": 10,
            "prompt_eval_duration": 20,
            "eval_count": 30,
        }
    )
    with caplog.at_level(logging.DEBUG, logger="shiori.llm"):
        assert await llm.chat([{"role": "user", "content": "hello"}]) == "reply"
    assert "prompt_eval_count=10 prompt_eval_duration=20 eval_count=30" in caplog.text
    await llm.close()


async def test_glance_budget_and_schema_order(engine):
    chat, _ = engine
    chat.llm.structured = AsyncMock(return_value={"text_him": True, "about": "a new project"})
    assert await chat._glance_decision(chat._context([]), []) == "a new project"
    args = chat.llm.structured.call_args
    assert args.kwargs["max_tokens"] == 200
    assert next(iter(args.args[1]["properties"])) == "text_him"
    await chat.close()


def test_writer_default_and_legacy_config_loading(tmp_path, monkeypatch):
    assert DEFAULTS["image"]["writer_think"] is False
    assert (
        not {"max_images_per_day", "max_spicy_images_per_day", "spicy_images"} & DEFAULTS["autonomy"].keys()
    )
    from shiori.tui.screens import SettingsScreen

    assert all(key != "spicy_images" for section, key, kind in SettingsScreen.FIELDS)
    path = tmp_path / "config.toml"
    path.write_text("[image]\nwriter_think = true\n[autonomy]\nmax_images_per_day = 4\nspicy_images = true\n")
    from shiori import config

    monkeypatch.setattr(config, "CONFIG_FILE", path)
    monkeypatch.setattr(config, "ensure_dirs", lambda cfg: None)
    loaded = load_config()
    assert loaded["image"]["writer_think"] is True


async def test_tui_shortcuts_keep_text_and_studio_prompt(tmp_path):
    async with creative_app(tmp_path) as (app, pilot, client):
        app.composer.load_text("some text")
        await pilot.press("ctrl+e", "ctrl+w")
        assert len(app.screen_stack) == 1
        app.set_focus(None)
        await pilot.press("ctrl+g", "ctrl+g")
        assert sum(type(screen) is GalleryScreen for screen in app.screen_stack) == 1
        await pilot.press("ctrl+r")
        assert not any(op["op"] == "regen" for op in client.ops)
        await pilot.press("escape")
        app.action_show("studio")
        await settle(pilot, lambda: isinstance(app.screen, StudioScreen) and app.screen.is_mounted)
        screen = app.screen
        prompt = screen.query_one("#studio-prompt", TextArea)
        prompt.load_text("a quiet room")
        prompt.focus()
        await pilot.press("ctrl+e", "ctrl+w", "ctrl+k", "ctrl+r")
        assert app.screen is screen and len(app.screen_stack) == 2
        assert not any(op["op"] == "regen" for op in client.ops)
        app.action_show("studio")
        assert app.screen is screen and len(app.screen_stack) == 2


async def test_roleplay_click_selects_enter_starts_and_face_is_not_optional(tmp_path):
    async with creative_app(tmp_path, size=(120, 40)) as (app, pilot, client):
        app.action_show("roleplay")
        await settle(pilot, lambda: isinstance(app.screen, RoleplayScreen) and app.screen.selected_id == 1)
        screen = app.screen
        view = screen.query_one("#rp-list", ListView)
        await pilot.click(view.children[0])
        await pilot.pause(0.05)
        assert screen.selected_id == 1 and not any(op["op"] == "rp_start" for op in client.ops)
        # Every persona is Shiori in costume: no face switch, a note explains what can change.
        assert not screen.query("#rp-use-her-face")
        assert "hairstyle" in str(screen.query_one(".rp-face-note").render())
        field = screen.query_one("#rp-persona", TextArea)
        field.focus()
        await pilot.press("ctrl+w", "ctrl+e", "ctrl+r")
        assert app.screen is screen
        view.focus()
        await pilot.press("enter")
        await settle(pilot, lambda: any(op["op"] == "rp_start" for op in client.ops))


async def test_error_reply_is_toasted_once_not_broadcast(tmp_path):
    async with creative_app(tmp_path) as (app, _pilot, client):
        app.notify = Mock()
        client.failures["bad"] = "failed request"
        await app.request("bad")
        await app.handle_event({"ev": "error", "rid": "tui-1", "message": "failed request"})
        assert app.notify.call_count == 1
        await app.handle_event({"ev": "error", "message": "background failed"})
        assert app.notify.call_count == 2


async def test_sidebar_narrow_toast_and_persistent_preference(tmp_path):
    async with creative_app(tmp_path, size=(100, 30)) as (app, pilot, _client):
        app.notify = Mock()
        app.action_sidebar()
        await settle(pilot, lambda: app.preferences_path.exists())
        assert app.sidebar_manual and not app.sidebar.display
        assert "too narrow" in app.notify.call_args.args[0]
        assert json.loads(app.preferences_path.read_text())["sidebar"] is True
    async with creative_app(tmp_path, size=(120, 30)) as (app, pilot, _client):
        assert app.sidebar_manual and app.sidebar.display


async def test_typing_disconnected_warns_once_until_reconnect(tmp_path):
    async with creative_app(tmp_path) as (app, pilot, client):
        app.notify = Mock()
        client.connected = False
        for value in ["a", "ab", "abc"]:
            app.composer.load_text(value)
            await pilot.pause(0.02)
        assert app.notify.call_count == 1
        client.connected = True
        await app.handle_event({"ev": "connection", "connected": True})
        client.connected = False
        app.typing_sent = False
        app.composer.load_text("abcd")
        await pilot.pause(0.02)
        assert app.notify.call_count == 2


async def test_ending_scene_banner_waits_for_completion_message(tmp_path):
    async with creative_app(tmp_path) as (app, _pilot, _client):
        app.set_identity({"name": "Reina", "mode": "roleplay", "session_id": 11, "title": "Rain"})
        await app.submit_text("/roleplay end")
        banner = app.query_one("#roleplay-banner", Static)
        assert str(banner.render()) == "Ending scene…" and banner.display
        await app.handle_event({"ev": "state", "identity": app.identity})
        assert str(banner.render()) == "Ending scene…"
        await app.handle_event(
            {"ev": "message", "msg": message(2, kind="rp_end", role="system", meta={"title": "Rain"})}
        )
        assert not app._rp_ending and not banner.display


async def test_gallery_pages_on_scroll_without_replacing_tiles(tmp_path):
    async with creative_app(tmp_path, size=(100, 30)) as (app, pilot, client):
        original = client.request
        rows = [
            {"id": i, "ts": time.time() - (310 - i), "path": str(tmp_path / "missing.png"), "spice": 0}
            for i in range(310, 0, -1)
        ]

        async def request(op, **fields):
            if op == "gallery":
                client.ops.append({"op": op, **fields})
                images = [row for row in rows if row["id"] < fields.get("before_id", 1000)]
                return {"ev": "gallery", "images": images[: fields["limit"]]}
            return await original(op, **fields)

        client.request = request
        app.action_show("gallery")
        await settle(pilot, lambda: len(app.screen.rows) == 150)
        gallery = app.screen
        first = gallery.query_one("Photo")
        grid = gallery.query_one("#gallery-grid")
        grid.scroll_end(animate=False, immediate=True)
        await settle(pilot, lambda: len(gallery.rows) >= 300)
        assert gallery.query_one("Photo") is first
        gallery.index = len(gallery.rows) - 1
        gallery.maybe_load_more()
        await settle(pilot, lambda: len(gallery.rows) == 310)
        assert gallery.exhausted and len({row["id"] for row in gallery.rows}) == 310
        assert any(op.get("before_id") == 161 for op in client.ops)


async def test_edit_delete_preserve_unaffected_bubble_widgets(tmp_path):
    async with creative_app(tmp_path) as (app, _pilot, _client):
        app.messages = [
            message(i, role="user" if i % 2 else "her", text=f"message {i}") for i in range(1, 301)
        ]
        await app.render_messages()
        unaffected = app.chat.query_one("#msg-1", Bubble)
        before = app.chat.query_one("#msg-299", Bubble)
        app.render_messages = AsyncMock(side_effect=AssertionError("must not rebuild history"))
        await app.handle_event({"ev": "edited", "id": 299, "text": "updated"})
        assert app.chat.query_one("#msg-1") is unaffected
        assert app.chat.query_one("#msg-299") is not before
        assert app.chat.query_one("#msg-299").msg["text"] == "updated"
        await app.handle_event({"ev": "deleted", "ids": [300]})
        assert app.chat.query_one("#msg-1") is unaffected
        assert not app.chat.query("#msg-300") and len(app.messages) == 299


async def test_client_resolves_correlated_error_without_yielding_it(tmp_path):
    socket = tmp_path / "client.sock"
    finished = asyncio.Event()

    async def serve(reader, writer):
        try:
            await reader.readline()  # hello
            request = json.loads(await reader.readline())
            writer.write(
                (json.dumps({"ev": "error", "rid": request["rid"], "message": "bad"}) + "\n").encode()
            )
            writer.write(b'{"ev":"state","marker":true}\n')
            await writer.drain()
            await finished.wait()
        finally:
            writer.close()
            await writer.wait_closed()

    server = await asyncio.start_unix_server(serve, path=socket)
    client = Client(socket)
    events = client.events()
    try:
        assert (await anext(events))["connected"]
        request = asyncio.create_task(client.request("bad"))
        event = await anext(events)
        assert event == {"ev": "state", "marker": True}
        assert (await request)["ev"] == "error"
    finally:
        finished.set()
        await client.close()
        await events.aclose()
        server.close()
        await server.wait_closed()


async def test_http_log_levels_are_quiet_at_startup(cfg, tmp_path, monkeypatch):
    from shiori import config, daemon

    monkeypatch.setattr(config, "load_config", lambda: cfg)
    monkeypatch.setattr(config, "LOG_FILE", tmp_path / "daemon.log")
    monkeypatch.setattr(daemon.logging, "basicConfig", Mock())
    handler = Mock()
    monkeypatch.setattr(daemon, "RotatingFileHandler", Mock(return_value=handler))

    def stop_before_services(url):
        raise ValueError("test stops before service setup")

    monkeypatch.setattr(daemon, "_local_url", stop_before_services)
    old_levels = {name: logging.getLogger(name).level for name in ("httpx", "httpcore")}
    try:
        with pytest.raises(ValueError, match="test stops"):
            await daemon.main()
        assert all(logging.getLogger(name).level == logging.WARNING for name in old_levels)
    finally:
        for name, level in old_levels.items():
            logging.getLogger(name).setLevel(level)


async def test_retryable_http_failure_retries(cfg, monkeypatch):
    llm = LLM(cfg)
    await llm.client.aclose()
    responses = iter([httpx.Response(503), httpx.Response(200, json={"ok": True})])
    llm.client = httpx.AsyncClient(transport=httpx.MockTransport(lambda request: next(responses)))
    monkeypatch.setattr("shiori.llm.asyncio.sleep", AsyncMock())
    assert await llm._post("/api/chat", {}) == {"ok": True}
    await llm.close()


async def test_wipe_photos_clears_comfy_output(service):
    service.images.clear_outputs = Mock()
    await service.wipe_chat(True)
    service.images.clear_outputs.assert_called_once_with()


async def test_shutdown_waits_for_reload_queued_by_active_batch(setup, monkeypatch):
    images, _, _, _ = await fake_comfy(setup, monkeypatch)
    rendering, finish_render = asyncio.Event(), asyncio.Event()
    reloading, finish_reload = asyncio.Event(), asyncio.Event()

    async def render(*args):
        rendering.set()
        await finish_render.wait()
        return png()

    async def warm():
        reloading.set()
        await finish_reload.wait()

    images._queue_and_fetch = render
    images.llm.warm = warm
    batch = asyncio.create_task(images.render_batch([{"tags": "adult portrait"}]))
    await rendering.wait()
    shutdown = asyncio.create_task(images.shutdown())
    await asyncio.sleep(0)
    finish_render.set()
    await asyncio.wait_for(reloading.wait(), 2)
    await asyncio.sleep(0)
    assert not shutdown.done() and not images._client.is_closed
    finish_reload.set()
    await asyncio.wait_for(asyncio.gather(batch, shutdown), 2)
    assert images._client.is_closed


async def test_burst_cancelled_by_a_newer_message_is_still_answered(tmp_path):
    """A draft cancelled by a newer message already marked its burst seen; the next reply must include it."""
    from shiori.db import DB

    db = DB(tmp_path / "db")
    try:
        db.add_message("her", "hi")
        first = db.add_message("user", "first part")
        db.mark_seen(
            "user", first["id"] if isinstance(first, dict) else first
        )  # the cancelled draft got this far
        db.add_message("user", "second part")
        last_her = db.last_message("her")
        rows = db.conversation("role='user' AND (seen=0 OR id>?)", (last_her["id"],), session=None)
        assert [r["text"] for r in rows] == ["first part", "second part"]
    finally:
        db.close()


def test_echoed_mood_label_and_unclosed_stage_direction_are_dropped():
    from shiori.persona import parse_reply

    out = parse_reply(
        "playful and affectionate\nyeah it was pretty fucked up of me wasn't it?\n"
        "also how was your day?? did you eat? * Concern, genuine curiosity, and a little bit of energy\n"
        "Mood: hurt (a little)\ni'm happy you're here"
    )
    assert out.bubbles == [
        "yeah it was pretty fucked up of me wasn't it?",
        "also how was your day?? did you eat?",
        "i'm happy you're here",
    ]
    # A real sentence that merely contains mood words survives, and so does "5 * 3 is fifteen".
    assert parse_reply("happy").bubbles == ["happy"]
    assert parse_reply("tired and sad").bubbles == ["tired and sad"]  # the whole answer, not an echo
    assert parse_reply("i'm so happy and proud of you").bubbles == ["i'm so happy and proud of you"]
    assert parse_reply("lol 5 * 3 is 15").bubbles == ["lol 5 * 3 is 15"]


def test_tag_writer_section_headers_are_not_tags():
    from shiori.image_prompt import _allowed

    out = _allowed(
        [
            "general",
            "coffee shop",
            "appearance",
            "clothing",
            "autumn sweater",
            "pose",
            "cross legs",
            "content",
        ],
        0,
    )
    assert out == ["coffee shop", "autumn sweater", "cross legs"]


def test_roleplay_look_keeps_shiori_and_only_changes_hairstyle_glasses_clothes():
    from shiori.image_prompt import roleplay_look

    head, negative = roleplay_look(
        "long silver hair, curled black horns, golden eyes, glowing eyes, short bob, thin glasses, "
        "black lace dress, hourglass figure, thin tail, geometric tattoos, tall, small breasts"
    )
    assert {"black hair", "red eyes", "short bob", "thin glasses", "black lace dress"} <= set(head)
    assert not set(head) & {
        "long silver hair",
        "curled black horns",
        "golden eyes",
        "glowing eyes",
        "hourglass figure",
        "thin tail",
        "geometric tattoos",
        "tall",
        "small breasts",
        "twintails",
    }
    assert negative == ["twintails"]
    # Without a hairstyle of its own, the persona keeps her twintails.
    head, negative = roleplay_look("red dress, glasses")
    assert "twintails" in head and negative == []


async def test_roleplay_scene_photo_writer_sees_shiori_not_the_old_look():
    import asyncio
    from unittest.mock import AsyncMock

    from shiori.identity import Identity
    from shiori.image_prompt import compose_prompt, plan_image

    llm = AsyncMock()
    llm.gpu_lock = asyncio.Lock()
    llm.chat.return_value = "silver hair, golden eyes, horns, standing, black lace dress, petite, bedroom"
    ident = Identity(
        name="Nyx",
        mode="roleplay",
        look="long silver hair, golden eyes, horns, braid, black lace dress",
        setting="bedroom, candlelight",
        use_her_face=False,
    )
    spec = await plan_image(llm, "me on your desk", 0, identity=ident)
    sent = str(llm.chat.call_args.args[0])
    assert "black hair" in sent and "braid" in sent and "silver" not in sent and "golden" not in sent

    class Cfg(dict):
        pass

    cfg = Cfg(image={"lora_trigger": "shiolora"})
    positive, _negative = compose_prompt(spec, cfg, identity=ident)
    tags = set(positive.split(", "))
    assert {"shiolora", "black hair", "red eyes", "braid", "black lace dress", "standing"} <= tags
    assert not tags & {"silver hair", "golden eyes", "horns", "petite", "twintails"}


def test_nude_roleplay_photos_drop_the_scene_outfit_but_keep_her_and_accessories():
    from shiori.image_prompt import roleplay_look

    look = "short bob, thin glasses, white button-down shirt, charcoal pencil skirt, latex gloves, black latex bodysuit, high heels"
    dressed = roleplay_look(look, 0)[0]
    nude = roleplay_look(look, 3)[0]
    assert "white button-down shirt" in dressed and "black latex bodysuit" in dressed
    assert not set(nude) & {"white button-down shirt", "charcoal pencil skirt", "black latex bodysuit"}
    assert {"black hair", "red eyes", "short bob", "thin glasses", "latex gloves", "high heels"} <= set(nude)


def test_nude_photo_drops_outfit_tags_from_the_writer():
    from shiori.identity import Identity
    from shiori.image_prompt import ImageSpec, compose_prompt

    ident = Identity(
        name="Nyx", mode="roleplay", look="very long hair, black lace dress, choker", setting="bedroom"
    )
    cfg = {"image": {"lora_trigger": "shiolora"}}
    spec = ImageSpec(
        3,
        ["black lace dress", "red dress", "glasses", "lying on bed", "naked"],
        "portrait",
        1,
        "me lying back on your bed completely naked except my glasses, red dress on the floor",
    )
    positive, negative = compose_prompt(spec, cfg, identity=ident)
    tags = set(positive.split(", "))
    assert {
        "black hair",
        "red eyes",
        "very long hair",
        "choker",
        "glasses",
        "lying on bed",
        "completely nude",
    } <= tags
    assert not tags & {"black lace dress", "red dress"} and "clothes" in negative
    # Topless or half-dressed shots keep what the writer chose.
    spec = ImageSpec(2, ["open shirt", "black bra"], "portrait", 1, "me half naked in my open shirt and bra")
    tags = set(compose_prompt(spec, cfg, identity=ident)[0].split(", "))
    assert {"open shirt", "black bra"} <= tags and "completely nude" not in tags
