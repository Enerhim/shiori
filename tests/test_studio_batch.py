import asyncio
import io
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock

import httpx
import pytest
from PIL import Image, PngImagePlugin

from shiori import imagegen, safety
from shiori.daemon import Connection, Daemon
from shiori.identity import roleplay_identity
from shiori.image_prompt import ImageSpec, compose_prompt
from shiori.imagegen import ImageService, build_workflow, dimensions
from shiori.studio import Studio
from test_daemon import Writer, operation
from test_roleplay import INPUTS, TEXT, ready, setup


def png():
    stream = io.BytesIO()
    meta = PngImagePlugin.PngInfo()
    meta.add_text("prompt", "test batch workflow")
    Image.new("RGB", (32, 48), "pink").save(stream, format="PNG", pnginfo=meta)
    return stream.getvalue()


async def fake_comfy(x, monkeypatch):
    x.cfg["image"].update(lora="character.safetensors", lora_trigger="shiori")
    x.llm.unload_gpu_models = AsyncMock()
    x.llm.warm = AsyncMock()
    x.llm.reload_if_split = AsyncMock(return_value=False)
    images = ImageService(x.cfg, x.db, x.llm)
    await images._client.aclose()
    calls, graphs = [], []
    state = {"prompts": 0, "wait": False}

    def handle(request):
        path = request.url.path
        calls.append(path)
        if path == "/system_stats":
            return httpx.Response(200, json={})
        if path == "/object_info/ShioriDetailer":
            return httpx.Response(200, json={})
        if path == "/object_info/ControlNetLoader":
            return httpx.Response(
                200, json={"ControlNetLoader": {"input": {"required": {"control_net_name": [[]]}}}}
            )
        if path == "/object_info/UpscaleModelLoader":
            return httpx.Response(
                200, json={"UpscaleModelLoader": {"input": {"required": {"model_name": [[]]}}}}
            )
        if path == "/upload/image":
            assert b'name="image"' in request.content
            return httpx.Response(200, json={"name": "base.png", "subfolder": "batch"})
        if path == "/prompt":
            assert x.llm.gpu_lock.locked() and images.busy
            state["prompts"] += 1
            graphs.append(json.loads(request.content)["prompt"])
            return httpx.Response(200, json={"prompt_id": str(state["prompts"])})
        if path.startswith("/history/"):
            if state["wait"]:
                return httpx.Response(200, json={})
            return httpx.Response(
                200,
                json={
                    str(state["prompts"]): {
                        "status": {"completed": True},
                        "outputs": {"out": {"images": [{"filename": "result.png", "type": "output"}]}},
                    }
                },
            )
        if path == "/view":
            return httpx.Response(200, content=png())
        if path == "/free":
            assert x.llm.gpu_lock.locked()
            return httpx.Response(200, json={})
        if path == "/queue":
            return httpx.Response(200, json={"queue_running": []})
        if path == "/interrupt":
            return httpx.Response(200, json={})
        raise AssertionError(path)

    images._client = httpx.AsyncClient(transport=httpx.MockTransport(handle))
    monkeypatch.setattr(imagegen.websockets, "connect", AsyncMock(side_effect=OSError("poll instead")))
    return images, calls, graphs, state


async def test_batch_one_swap_progress_img2img_and_gallery(setup, monkeypatch, tmp_path):
    x = setup
    images, calls, graphs, _ = await fake_comfy(x, monkeypatch)
    avatar = tmp_path / "portraits/avatar.png"
    events = []

    async def progress(index, total, pct, path):
        events.append((index, total, pct, path))

    jobs = [
        {"tags": "smile, upper body", "spice": 0, "seed": 12, "destination": avatar},
        {
            "tags": "sleepy, upper body",
            "spice": 0,
            "seed": 12,
            "base_image": avatar,
            "denoise": 0.62,
            "lora": False,
            "orientation": "square",
            "source": "studio",
        },
    ]
    rows = await images.render_batch(jobs, progress)
    await asyncio.gather(*images._reload_tasks)
    assert len(rows) == 2 and Path(rows[0]["path"]) == avatar
    assert Path(rows[1]["path"]).read_bytes() == png()
    assert x.llm.unload_gpu_models.await_count == x.llm.warm.await_count == 1
    assert calls.count("/system_stats") == calls.count("/free") == 1
    assert calls.count("/upload/image") == 1
    assert any(n["class_type"] == "VAEEncode" for n in graphs[1].values())
    assert not any(n["class_type"] == "EmptyLatentImage" for n in graphs[1].values())
    assert not any(n["class_type"] == "LoraLoader" for n in graphs[1].values())
    first_sampler = next(n for n in graphs[1].values() if n["class_type"] == "KSampler")
    assert first_sampler["inputs"]["denoise"] == 0.62
    assert events[-1][0:3] == (2, 2, 100) and events[-1][3] == rows[1]["path"]
    assert rows[1]["source"] == "studio" and rows[1]["sent"] == 0
    assert not x.llm.gpu_lock.locked() and not images._job_lock.locked() and not images.busy
    await images.shutdown()


async def test_batch_cancellation_interrupts_owned_prompt_frees_and_reloads(setup, monkeypatch):
    x = setup
    images, calls, _, state = await fake_comfy(x, monkeypatch)
    state["wait"] = True
    started = asyncio.Event()

    async def progress(index, total, pct, path):
        if pct == 10:
            started.set()

    task = asyncio.create_task(images.render_batch([{"tags": "adult portrait"}], progress))
    await asyncio.wait_for(started.wait(), 1)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert "/interrupt" in calls and calls[-1] == "/free"
    assert x.llm.warm.await_count == 1
    assert not x.llm.gpu_lock.locked() and not images.busy
    assert x.db.list_images() == []
    await images.shutdown()


async def test_batch_yields_between_jobs_for_whole_chat_turn(setup, monkeypatch):
    x = setup
    images, calls, graphs, _ = await fake_comfy(x, monkeypatch)
    x.chat.images = images
    images.chat_pending = lambda: x.chat.busy and not x.chat._photo_waiting
    images.yield_to_chat = x.chat._yield_to_chat
    markers = []

    async def answer(*args, **kw):
        markers.append(("chat", len(graphs)))
        return "*I smile.* Hello."

    x.llm.chat = answer

    async def progress(index, total, pct, path):
        if index == 1 and path:
            markers.append(("first", len(graphs)))
            await x.chat.on_user_message("Are you here?")
        if index == 2 and path:
            markers.append(("second", len(graphs)))

    await asyncio.wait_for(images.render_batch([{"tags": "smile"}, {"tags": "sleepy"}], progress), 2)
    await asyncio.gather(*images._reload_tasks)
    assert markers.index(("chat", 1)) < markers.index(("second", 2))
    assert x.llm.unload_gpu_models.await_count == 2 and calls.count("/free") == 2
    await x.chat.close()
    await images.shutdown()


async def test_chat_photo_during_batch_does_not_deadlock(setup, monkeypatch):
    x = setup
    images, _calls, graphs, _ = await fake_comfy(x, monkeypatch)
    x.chat.images = images
    images.chat_pending = lambda: x.chat.busy and not x.chat._photo_waiting
    images.yield_to_chat = x.chat._yield_to_chat
    x.llm.chat.return_value = "Here you go.\n<pic spice=0>adult portrait</pic>"
    x.llm.structured.return_value = {"asked_for_photo": True}

    async def progress(index, total, pct, path):
        if index == 1 and path:
            await x.chat.on_user_message("Send me a photo")

    await asyncio.wait_for(images.render_batch([{"tags": "smile"}, {"tags": "sleepy"}], progress), 2)
    await asyncio.wait_for(x.chat._reply_task, 2)
    assert len(graphs) == 3
    await x.chat.close()
    await images.shutdown()


async def test_batch_failure_and_crisis_change_never_publish_disallowed_image(setup, monkeypatch):
    x = setup
    images, calls, _, _ = await fake_comfy(x, monkeypatch)
    fetch = images._queue_and_fetch

    async def fetch_and_crisis(*args):
        result = await fetch(*args)
        safety.set_crisis(x.db, 24)
        return result

    images._queue_and_fetch = fetch_and_crisis
    with pytest.raises(ValueError, match="disallowed"):
        await images.render_batch([{"tags": "nude, nipples", "spice": 3}])
    assert x.db.list_images() == [] and calls[-1] == "/free"
    assert not images.busy and not x.llm.gpu_lock.locked()
    await images.shutdown()


async def test_studio_tags_once_seed_series_events_history_and_safe_none_subject(setup, monkeypatch):
    x = setup
    images, _calls, graphs, _ = await fake_comfy(x, monkeypatch)
    x.llm.chat.return_value = (
        "1boy, adult, blonde hair, blue eyes, suit, city, school uniform, loli, nude, nipples"
    )
    studio = Studio(x.cfg, x.db, x.llm, images, x.chat.roleplays, x.broadcast)
    options = studio.validate(
        {
            "prompt": "an adult man in a city",
            "count": 3,
            "spice": 0,
            "orientation": "square",
            "subject": "none",
            "seed": 50,
        }
    )
    await studio.run("job1", options)
    x.llm.chat.assert_awaited_once()
    writer = x.llm.chat.call_args.args[0]
    assert "Write danbooru tags for this picture request" in writer[0]["content"]
    assert "Photo she is sending" not in str(writer)
    rows = x.db.list_images(source="studio")
    assert [r["seed"] for r in reversed(rows)] == [50, 51, 52]
    assert all(
        r["sent"] == 0 and r["spec"]["job_id"] == "job1" and r["caption"] == options["prompt"] for r in rows
    )
    assert all(
        not {"nude", "nipples", "school uniform", "loli", "mature female"} & set(r["prompt"].split(", "))
        for r in rows
    )
    assert all({"1boy", "blonde hair", "blue eyes", "adult"} <= set(r["prompt"].split(", ")) for r in rows)
    assert all(not any(n["class_type"] == "LoraLoader" for n in graph.values()) for graph in graphs)
    assert all(dimensions(ImageSpec(0, orientation="square"), x.cfg) == (832, 832) for r in rows)
    assert x.db.studio_history(1)[0]["job_id"] == "job1" and len(x.db.studio_history(1)[0]["images"]) == 3
    assert len([e for e in x.events if e["ev"] == "studio_image"]) == 3
    assert x.events[-1] == {"ev": "studio_done", "job_id": "job1"}
    assert x.db.recent_messages() == []
    await images.shutdown()


async def test_studio_subject_roleplay_is_shiori_in_costume(setup, monkeypatch):
    x = setup
    images, _calls, graphs, _ = await fake_comfy(x, monkeypatch)
    row = ready(x.chat.roleplays, use_her_face=False)
    x.chat.roleplays.update(
        row["id"], {"look": "silver hair, green eyes, braid, glasses, red dress, slender build, horns"}
    )
    studio = Studio(x.cfg, x.db, x.llm, images, x.chat.roleplays, x.broadcast)
    x.llm.chat.return_value = "portrait, smile, bar, small breasts, blonde hair"
    await studio.run("ownface", studio.validate({"prompt": "an adult bartender", "subject": row["slug"]}))
    image = x.db.list_images(source="studio")[0]
    tags = set(image["prompt"].split(", "))
    # Her hair colour, eyes and figure stay; the scene changes hairstyle, glasses and clothes.
    assert {"black hair", "red eyes", "braid", "glasses", "red dress", "bar"} <= tags
    assert not tags & {
        "silver hair",
        "green eyes",
        "slender build",
        "horns",
        "small breasts",
        "blonde hair",
        "twintails",
    }
    assert "twintails" in image["negative"]
    assert image["roleplay_id"] == row["id"]
    assert any(n["class_type"] == "LoraLoader" for n in graphs[0].values())
    await images.shutdown()


async def test_roleplay_chat_photo_gallery_metadata_face_lora_and_setting(setup, monkeypatch):
    x = setup
    images, _calls, graphs, _ = await fake_comfy(x, monkeypatch)
    row = ready(x.chat.roleplays)
    await x.chat.start_roleplay(row["id"])
    x.llm.chat.return_value = "upper body, smile"
    photo = await images.make_photo("what he sees at the bar", 0, identity=x.chat.identity)
    assert (
        photo["source"] == "roleplay"
        and photo["session"] == x.chat.session_id
        and photo["roleplay_id"] == row["id"]
    )
    assert "bar" in photo["prompt"] and "ponytail" in photo["prompt"] and "twintails" not in photo["prompt"]
    assert any(n["class_type"] == "LoraLoader" for n in graphs[0].values())
    await x.chat.close()
    await images.shutdown()


@pytest.mark.parametrize(
    "payload",
    [
        {"prompt": "schoolgirl"},
        {"prompt": "a child"},
        {"prompt": "adult", "count": 9},
        {"prompt": "adult", "count": True},
        {"prompt": "adult", "spice": 4},
        {"prompt": "adult", "orientation": "wide"},
        {"prompt": "adult", "seed": -1},
        {"prompt": "adult", "subject": "missing"},
        {"prompt": "adult", "subject": 1},
    ],
)
def test_studio_rejects_invalid_requests_before_model(setup, payload):
    x = setup
    studio = Studio(x.cfg, x.db, x.llm, x.images, x.chat.roleplays, x.broadcast)
    with pytest.raises(ValueError):
        studio.validate(payload)
    x.llm.chat.assert_not_called()


async def test_studio_crisis_caps_spice_and_cancel_emits_done(setup, monkeypatch):
    x = setup
    images, _calls, _graphs, state = await fake_comfy(x, monkeypatch)
    studio = Studio(x.cfg, x.db, x.llm, images, x.chat.roleplays, x.broadcast)
    safety.set_crisis(x.db, 24)
    x.llm.chat.return_value = "nude, nipples, smile, portrait"
    await studio.run("crisis", studio.validate({"prompt": "an adult portrait", "spice": 3}))
    image = x.db.list_images()[0]
    assert image["spice"] == 0 and "nude" not in image["prompt"]
    state["wait"] = True
    task = asyncio.create_task(studio.run("cancel", studio.validate({"prompt": "an adult portrait"})))
    studio.jobs["cancel"] = task
    while state["prompts"] < 2:
        await asyncio.sleep(0)
    studio.cancel("cancel")
    with pytest.raises(asyncio.CancelledError):
        await task
    assert x.events[-1] == {"ev": "studio_done", "job_id": "cancel", "error": "cancelled"}
    assert "cancel" not in studio.jobs
    await images.shutdown()


@pytest.fixture
def service(setup):
    x = setup
    daemon = Daemon(
        x.cfg,
        x.db,
        x.llm,
        x.sensors,
        x.activity,
        x.mood,
        x.world,
        SimpleNamespace(on_user_message=lambda: None),
        x.images,
        x.memory,
        x.chat,
    )
    # Capture events without spawning desktop notifications or writer tasks.
    daemon.broadcast = x.broadcast
    daemon.studio.broadcast = x.broadcast
    return daemon


async def test_roleplay_daemon_ops_welcome_history_state_and_errors(service, setup):
    x = setup
    service.db.add_message("user", "NORMAL")
    created = await operation(service, "rp_create", title="Bar", character="Mika", inputs=INPUTS)
    assert created["ev"] == "rp_created" and created["row"]["status"] == "draft"
    rid = created["row"]["id"]
    assert (await operation(service, "rp_update", id=rid, fields=TEXT))["ev"] == "rp_updated"
    assert (await operation(service, "rp_set_ready", id=rid))["row"]["status"] == "ready"
    listed = [r["id"] for r in (await operation(service, "rp_list"))["roleplays"]]
    assert listed[-1] == rid and listed == sorted(listed)  # the bundled scenes come first
    assert (await operation(service, "rp_get", id=rid))["row"]["persona"] == TEXT["persona"]
    assert (await operation(service, "rp_start", id=rid))["ev"] == "ok"
    await asyncio.gather(*list(service.tasks))
    welcome = await operation(service, "hello")
    assert welcome["identity"]["mode"] == "roleplay" and welcome["name"] == "Mika"
    assert all(m["text"] != "NORMAL" for m in welcome["history"])
    assert welcome["state"]["identity"] == welcome["identity"]
    state = await operation(service, "state")
    assert state["world"] == state["system"] == state["user_activity"] == {}
    assert all(m["session"] == service.session_id for m in (await operation(service, "history"))["messages"])
    assert (await operation(service, "rp_delete", id=rid))["ev"] == "error"
    assert (await operation(service, "rp_reset"))["ev"] == "error"
    assert (await operation(service, "rp_end"))["ev"] == "ok"
    await asyncio.gather(*list(service.tasks))
    assert (await operation(service, "rp_end"))["message"] == "no role-play is running"
    assert (await operation(service, "rp_delete", id=rid))["ev"] == "ok"
    await x.chat.close()


async def test_generation_daemon_events_and_gallery_source_filters(service, setup):
    x = setup
    row = x.chat.roleplays.create("Bar", inputs=INPUTS)
    x.llm.structured.return_value = TEXT
    assert (await operation(service, "rp_generate", id=row["id"], what="text"))["ev"] == "ok"
    await asyncio.gather(*list(service._rp_jobs.values()))
    assert any(e["ev"] == "rp_updated" and e["row"]["character"] == "Mika" for e in x.events)
    assert any(e["ev"] == "rp_progress" and e["pct"] == 100 for e in x.events)
    x.llm.structured.return_value = TEXT | {"scene": "a child"}
    await operation(service, "rp_generate", id=row["id"], what="text")
    await asyncio.gather(*list(service._rp_jobs.values()))
    assert any(e["ev"] == "rp_error" and "blocked" in e["message"] for e in x.events)
    for source in ("chat", "studio", "roleplay"):
        path = x.cfg.home_dir / f"{source}.png"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(png())
        x.db.add_image(str(path), "", "", 0, {"job_id": source, "prompt": "test"}, 1, source=source)
    assert len((await operation(service, "gallery", source="all"))["images"]) == 3
    for source in ("chat", "studio", "roleplay"):
        assert len((await operation(service, "gallery", source=source))["images"]) == 1
    assert (await operation(service, "gallery", source="wrong"))["ev"] == "error"
    assert len((await operation(service, "studio_history", limit=1))["jobs"]) == 1
    await x.chat.close()


async def test_daemon_studio_generate_cancel_and_errors(service, setup, monkeypatch):
    x = setup
    images, _calls, _graphs, state = await fake_comfy(x, monkeypatch)
    service.images = service.studio.images = images
    assert (await operation(service, "studio_generate", prompt="child portrait"))["ev"] == "error"
    state["wait"] = True
    result = await operation(service, "studio_generate", prompt="an adult portrait", count=2)
    assert result["ev"] == "studio_started"
    while not state["prompts"]:
        await asyncio.sleep(0)
    task = service.studio.jobs[result["job_id"]]
    assert (await operation(service, "studio_cancel", job_id=result["job_id"]))["ev"] == "ok"
    await asyncio.gather(task, return_exceptions=True)
    assert any(e["ev"] == "studio_done" and e.get("error") == "cancelled" for e in x.events)
    await x.chat.close()
    await images.shutdown()


async def test_cancel_before_studio_task_starts_still_reports_done(service, setup):
    job_id = service.studio.start({"prompt": "adult portrait"}, service.spawn)
    task = service.studio.jobs[job_id]
    service.studio.cancel(job_id)
    await asyncio.gather(task, return_exceptions=True)
    await asyncio.sleep(0)
    await asyncio.gather(*list(service.tasks))
    assert job_id not in service.studio.jobs
    assert any(e == {"ev": "studio_done", "job_id": job_id, "error": "cancelled"} for e in setup.events)


async def test_roleplay_stops_world_activity_perception_and_autonomy_loops(service, setup):
    x = setup
    await x.chat.start_roleplay(ready(x.chat.roleplays)["id"])
    x.sensors.snapshot = AsyncMock(return_value=object())
    x.sensors.detect_events = AsyncMock()
    x.activity.record = AsyncMock()
    x.world.tick = AsyncMock()
    service.perception.poll = AsyncMock()
    service.autonomy.decide = AsyncMock()
    service.cfg["sensors"]["poll_seconds"] = 0.1
    service.cfg["autonomy"]["tick_seconds"] = 0.1
    tasks = [
        asyncio.create_task(service.sensor_loop()),
        asyncio.create_task(service.image_perception_loop()),
        asyncio.create_task(service.autonomy_loop()),
    ]
    await asyncio.sleep(0.03)
    for task in tasks:
        task.cancel()
    await asyncio.gather(*tasks, return_exceptions=True)
    x.sensors.snapshot.assert_not_awaited()
    x.activity.record.assert_not_called()
    x.world.tick.assert_not_called()
    service.perception.poll.assert_not_called()
    service.autonomy.decide.assert_not_called()
    await x.chat.close()


async def test_wiping_gallery_during_portrait_handoff_does_not_deadlock(service, setup, monkeypatch):
    x = setup
    images, _calls, _graphs, _ = await fake_comfy(x, monkeypatch)
    x.chat.images = service.images = images
    images.chat_pending = lambda: x.chat.busy and not x.chat._photo_waiting
    images.yield_to_chat = x.chat._yield_to_chat
    row = ready(x.chat.roleplays)
    first = asyncio.Event()

    async def progress(index, total, pct, path):
        if index == 1 and path:
            first.set()
            await asyncio.sleep(0.01)

    task = service.spawn(x.chat.roleplays.portraits(row["id"], images, progress), "test-portraits")
    service._rp_jobs[row["id"]] = task
    await first.wait()
    # The wipe gets the job lock between portrait renders instead of waiting for the whole batch.
    await asyncio.wait_for(service.wipe_chat(True), 2)
    assert not task.done() and x.db.list_images() == []
    await asyncio.wait_for(task, 5)
    assert not images._job_lock.locked()
    await x.chat.close()
    await images.shutdown()


async def test_raw_batch_prompts_and_list_tags_keep_safety_guards(setup, monkeypatch):
    x = setup
    images, _, _, _ = await fake_comfy(x, monkeypatch)
    rows = await images.render_batch(
        [
            {"tags": ["smile", "hoodie", "schoolgirl"], "spice": 0},
            {
                "positive": "1boy, adult, loli, nude, nipples, suit",
                "negative": "watermark",
                "spice": 0,
                "subject_none": True,
            },
        ]
    )
    assert "smile" in rows[0]["prompt"] and "schoolgirl" not in rows[0]["prompt"]
    assert {"1boy", "adult", "suit"} <= set(rows[1]["prompt"].split(", "))
    assert not {"loli", "nude", "nipples"} & set(rows[1]["prompt"].split(", "))
    assert "underage" in rows[1]["negative"] and "watermark" in rows[1]["negative"]
    await images.shutdown()
