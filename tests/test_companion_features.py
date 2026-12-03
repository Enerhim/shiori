"""Socket and persistence coverage for companion utilities; no live services."""

import asyncio
import itertools
import json
from dataclasses import asdict
from pathlib import Path
from unittest.mock import AsyncMock

import pytest

from shiori import config, safety
from shiori.backup import create_backup
from shiori.db import DB
from shiori.image_prompt import ImageSpec
from shiori.persona import build_chat_messages
from shiori.studio import Studio
from test_daemon import operation, service
from test_roleplay import ready, setup


async def test_memory_add_pinned_user_survives_wipe(service):
    reply = await operation(service, "memory_add", text="I like rainy evenings")
    assert reply["ev"] == "ok"
    row = service.db.list_memories()[0]
    assert row["text"] == "I like rainy evenings"
    assert (row["pinned"], row["importance"], row["source"]) == (1, 3, "user")
    service.db.add_memory("life", "from chat", 2, None)
    service.db.wipe_chat()
    assert [r["id"] for r in service.db.list_memories()] == [row["id"]]
    for fields in ({"text": ""}, {"text": 4}, {"text": "x", "pinned": "yes"}, {"text": "x" * 30001}):
        assert (await operation(service, "memory_add", **fields))["ev"] == "error"
    assert (await operation(service, "memory_add", text="another", importance=5, pinned=False))["ev"] == "ok"


async def test_promises_reused(service):
    service.db.execute("INSERT INTO promises(ts,who,text) VALUES(strftime('%s','now'),'her','Bring tea')")
    reply = await operation(service, "promises")
    assert reply["promises"][0]["text"] == "Bring tea"
    assert (await operation(service, "promise_close", id=reply["promises"][0]["id"]))["ev"] == "ok"
    assert (await operation(service, "promises"))["promises"] == []


@pytest.mark.parametrize("fts", [True, False])
async def test_search_ops_and_history_around(service, fts):
    db = service.db
    db.fts = fts
    a = db.add_message("user", "rainy evening")
    b = db.add_message("her", "a rainy evening too")
    sid = db.execute(
        "INSERT INTO rp_sessions(roleplay_id,started,ended,snapshot,mood_snapshot,summary) VALUES(1,1,2,?,'{}','Rain')",
        (json.dumps({"title": "Observatory"}),),
    ).lastrowid
    c = db.add_message("her", "rainy mountain evening", session=sid)
    d = db.add_message("user", "then tea", session=sid)
    reply = await operation(service, "search", text="rainy evening")
    assert [m["id"] for m in reply["messages"]] == [c["id"], b["id"], a["id"]]
    assert reply["messages"][0]["scene_title"] == "Observatory"
    around = await operation(service, "history_around", id=c["id"], limit=10)
    assert [m["id"] for m in around["messages"]] == [c["id"], d["id"]]
    assert (await operation(service, "history_around", id=999))["ev"] == "error"
    db.update_message_text(a["id"], "cloudy morning")
    db.execute("DELETE FROM messages WHERE id=?", (b["id"],))
    assert [m["id"] for m in (await operation(service, "search", text="rainy"))["messages"]] == [c["id"]]
    assert (await operation(service, "search", text='" OR *'))["ev"] == "search"
    assert (await operation(service, "search", text=""))["messages"] == []


def test_fts_backfill_reopen_and_like_literals(tmp_path):
    path = tmp_path / "db"
    db = DB(path)
    db.add_message("user", "100%_true")
    for name in ("messages_fts_insert", "messages_fts_update", "messages_fts_delete"):
        db.execute("DROP TRIGGER " + name)
    db.execute("DROP TABLE messages_fts")
    db.close()
    db = DB(path)
    assert len(db.search_messages("true")) == 1
    db.fts = False
    assert len(db.search_messages("%_")) == 1
    assert db.search_messages("missing") == []
    db.close()
    db = DB(path)
    assert len(db.search_messages("true")) == 1
    db.close()


async def test_continue_snapshot_context_and_guards(setup):
    x = setup
    row = ready(x.chat.roleplays)
    await x.chat.start_roleplay(row["id"])
    old_sid = x.chat.session_id
    for i in range(14):
        x.chat.add_message("user" if i % 2 else "her", f"earlier turn {i}")
    await x.chat.end_roleplay()
    summary = x.db.one("SELECT summary FROM rp_sessions WHERE id=?", (old_sid,))["summary"]
    x.chat.roleplays.update(row["id"], {"character": "Changed", "persona": "Changed persona"})
    await x.chat.start_roleplay(row["id"], continuation=old_sid)
    assert x.chat.session_id != old_sid
    assert x.chat.identity.name == "Mika"
    rows = x.chat.recent_messages()
    assert next(r["kind"] for r in rows) == "rp_start" and rows[0]["text"] == "Continued"
    # He had the last word in the old scene, so no line of hers opens the continuation.
    assert len(rows) == 1
    ctx = x.chat._context([])
    assert (
        summary in ctx.summary and "earlier turn 13" in ctx.summary and "earlier turn 0\n" not in ctx.summary
    )
    model = build_chat_messages(
        x.cfg, ctx, [*rows, {"role": "user", "text": "Go on", "kind": "chat", "ts": 10}]
    )
    assert "earlier turn 13" in model[0]["content"]
    # The Mistral template needs user/assistant alternation right after the system prompt.
    roles = [m["role"] for m in model[1:]]
    assert roles[0] == "user" and all(a != b for a, b in itertools.pairwise(roles))
    assert "PRIVATE_PROFILE" not in str(model)
    # Once she has answered in the continued scene, the old tail leaves the prompt; the summary stays.
    x.chat.add_message("user", "Go on")
    assert "earlier turn 13" in x.chat._context([]).summary
    x.chat.add_message("her", "picked it up")
    later = x.chat._context([]).summary
    assert "earlier turn 13" not in later and summary in later
    with pytest.raises(ValueError):
        await x.chat.start_roleplay(row["id"], continuation=old_sid)
    sid = x.chat.session_id
    x.chat.add_message("her", "her final line")
    await x.chat.end_roleplay()
    with pytest.raises(ValueError):
        await x.chat.start_roleplay(row["id"], continuation=99999)
    # When she had the last word, her line opens the continued scene.
    await x.chat.start_roleplay(row["id"], continuation=sid)
    assert [m["text"] for m in x.chat.recent_messages() if m["role"] == "her"] == ["her final line"]


async def test_continue_and_sessions_ops(service):
    service.chat.session_id = None
    service.chat.start_roleplay = AsyncMock()
    sid = service.db.execute(
        "INSERT INTO rp_sessions(roleplay_id,started,ended,snapshot,mood_snapshot,summary) VALUES(7,1,2,'{}','{}','Old scene')"
    ).lastrowid
    service.db.add_message("user", "past", session=sid)
    reply = await operation(service, "rp_sessions", id=7)
    assert reply["sessions"][0]["length"] == 1
    assert reply["sessions"][0]["summary"] == "Old scene"
    assert (await operation(service, "rp_continue", session_id=sid))["ev"] == "ok"
    await asyncio.gather(*list(service.tasks))
    service.chat.start_roleplay.assert_awaited_once_with(7, continuation=sid)
    service.chat.session_id = 99
    assert (await operation(service, "rp_continue", session_id=sid))["ev"] == "error"
    assert (await operation(service, "rp_continue", session_id=999))["ev"] == "error"


async def test_image_reroll_uses_saved_spec_studio_events_and_validation(setup, monkeypatch):
    x = setup
    x.images._render_batch_locked = AsyncMock()
    studio = Studio(x.cfg, x.db, x.llm, x.images, x.chat.roleplays, x.broadcast)
    spec = ImageSpec(0, ["smile", "sweater"], "square", 123, "An adult in a sweater")
    iid = x.db.add_image("unused.png", "smile, sweater", "bad anatomy", 0, asdict(spec), 123)
    tasks = []

    def spawn(coro, name):
        task = asyncio.create_task(coro)
        tasks.append(task)
        return task

    job = studio.reroll(iid, spawn)
    await asyncio.gather(*tasks)
    jobs, progress = x.images._render_batch_locked.call_args.args
    assert len(jobs) == 1 and jobs[0]["source"] == "studio"
    generated = jobs[0]["spec"]
    assert generated.tags == spec.tags and generated.description == spec.description
    assert generated.orientation == spec.orientation and generated.seed != spec.seed
    assert jobs[0]["metadata"]["job_id"] == job
    assert x.llm.chat.await_count == 0
    await progress(1, 1, 50, None)
    assert any(e["ev"] == "studio_progress" for e in x.events)
    assert any(e["ev"] == "studio_done" and "error" not in e for e in x.events)
    x.cfg["image"]["enabled"] = False
    with pytest.raises(ValueError, match="disabled"):
        studio.reroll(iid, spawn)
    with pytest.raises(ValueError, match="does not exist"):
        studio.reroll(999, spawn)


async def test_reroll_roleplay_identity_survives_edit(setup):
    x = setup
    row = ready(x.chat.roleplays)
    await x.chat.start_roleplay(row["id"])
    spec = ImageSpec(0, ["smile"], "portrait", 1, "An adult smiling")
    iid = x.db.add_image(
        "unused",
        "smile",
        "",
        0,
        asdict(spec),
        1,
        roleplay_id=row["id"],
        session=x.chat.session_id,
        source="roleplay",
    )
    await x.chat.end_roleplay()
    x.chat.roleplays.update(row["id"], {"character": "Changed", "look": "red hair"})
    x.images._render_batch_locked = AsyncMock()
    tasks = []
    studio = Studio(x.cfg, x.db, x.llm, x.images, x.chat.roleplays, x.broadcast)

    def spawn(coro, name):
        task = asyncio.create_task(coro)
        tasks.append(task)
        return task

    studio.reroll(iid, spawn)
    await asyncio.gather(*tasks)
    identity = x.images._render_batch_locked.call_args.args[0][0]["identity"]
    assert identity.name == "Mika" and identity.look == row["look"]


async def test_image_ops(service):
    iid = service.db.add_image("unused", "adult sweater", "", 0, {"description": "adult sweater"}, 2)
    assert (await operation(service, "image_info", id=iid))["image"]["seed"] == 2
    assert (await operation(service, "image_info", id=999))["ev"] == "error"
    service.studio.reroll = lambda image_id, spawn: "test-job"
    assert (await operation(service, "image_reroll", id=iid))["job_id"] == "test-job"


def test_backup_online_snapshot_selected_files_manifest(tmp_path, monkeypatch):
    data, home, cfgdir = [tmp_path / s for s in ("data", "home", "config")]
    for directory in (data, home, cfgdir):
        directory.mkdir()
    monkeypatch.setattr(config, "DATA_DIR", data)
    monkeypatch.setattr(config, "DB_FILE", data / "shiori.db")
    monkeypatch.setattr(config, "CONFIG_DIR", cfgdir)
    cfg = config.Config({"companion": {"home_dir": str(home)}})
    db = DB(config.DB_FILE)
    db.add_message("user", "consistent snapshot")
    for root, relative in (
        (home, "gallery/photo.png"),
        (home, "moods/happy.png"),
        (home, "avatar.png"),
        (home, "shared/private.png"),
        (home, "gallery/.trash/deleted.png"),
        (data, "roleplays/mika/avatar.png"),
        (data, "roleplay_defaults/defaults.json"),
        (cfgdir, "config.toml"),
        (cfgdir, "discord.toml"),
    ):
        path = root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("sample")
    (home / "shared-link").symlink_to(home / "shared", target_is_directory=True)
    out = create_backup(tmp_path / "backup", cfg=cfg)
    snapshot = DB(out / "data/shiori.db")
    assert snapshot.last_message()["text"] == "consistent snapshot"
    snapshot.close()
    assert not (out / "home/shared").exists()
    assert not (out / "home/shared-link").exists()
    assert not (out / "home/gallery/.trash").exists()
    assert not (out / "config/discord.toml").exists()
    assert (out / "home/moods/happy.png").exists()
    assert (out / "data/roleplays/mika/avatar.png").exists()
    assert (out / "data/roleplay_defaults/defaults.json").exists()
    manifest = json.loads((out / "manifest.json").read_text())
    assert manifest["counts"]["messages"] == 1
    assert manifest["bytes"] == sum(manifest["files"].values())
    assert manifest["file_count"] == len(manifest["files"])
    with pytest.raises(ValueError, match="already exists"):
        create_backup(out, cfg=cfg)
    with pytest.raises(ValueError, match="outside"):
        create_backup(home / "bad", cfg=cfg)
    db.close()


def test_no_fts5_uses_like(tmp_path, monkeypatch):
    import sqlite3

    connect = sqlite3.connect

    class WithoutFTS(sqlite3.Connection):
        def executescript(self, sql):
            if "CREATE VIRTUAL TABLE" in sql:
                raise sqlite3.OperationalError("no such module: fts5")
            return super().executescript(sql)

    monkeypatch.setattr(sqlite3, "connect", lambda *a, **kw: connect(*a, factory=WithoutFTS, **kw))
    db = DB(tmp_path / "nofts")
    assert not db.fts
    db.add_message("user", "rainy day")
    assert len(db.search_messages("rainy")) == 1
    db.close()


async def test_reroll_rejects_blocked_description(setup):
    x = setup
    studio = Studio(x.cfg, x.db, x.llm, x.images, x.chat.roleplays, x.broadcast)
    iid = x.db.add_image("unused", "smile", "", 0, {"description": "a child in lingerie"}, 1)
    with pytest.raises(ValueError, match="blocked"):
        studio.reroll(iid, lambda *args: pytest.fail("blocked reroll spawned a job"))


def test_search_maximum_and_history_before_after(tmp_path):
    db = DB(tmp_path / "search")
    rows = [db.add_message("user", f"telescope {i}") for i in range(120)]
    assert len(db.search_messages("telescope", 1000)) == 100
    assert db.search_messages("telescope")[0]["id"] == rows[-1]["id"]
    around = db.history_around(rows[60]["id"], 11)
    assert [row["id"] for row in around] == [r["id"] for r in rows[55:66]]
    db.wipe_chat()
    assert db.search_messages("telescope") == []
    db.close()


def test_backup_cli_and_default_destination(tmp_path, monkeypatch, capsys):
    import sys
    from unittest.mock import Mock

    from shiori import backup, cli

    output = tmp_path / "chosen"
    create = Mock(return_value=output)
    monkeypatch.setattr(backup, "create_backup", create)
    monkeypatch.setattr(sys, "argv", ["shiori", "backup", "--out", str(output)])
    cli.main()
    create.assert_called_once_with(output)
    assert capsys.readouterr().out.strip() == str(output)
    create.reset_mock()
    monkeypatch.setattr(sys, "argv", ["shiori", "backup"])
    cli.main()
    create.assert_called_once_with(None)


@pytest.mark.parametrize("crisis", [False, True])
async def test_reroll_pipeline_persists_gallery_and_broadcasts(setup, monkeypatch, crisis):
    from test_studio_batch import fake_comfy

    x = setup
    images, _, _, _ = await fake_comfy(x, monkeypatch)
    if crisis:
        safety.set_crisis(x.db, 24)
    spec = ImageSpec(3, ["smile", "sweater"], "square", 123, "An adult in a sweater")
    iid = x.db.add_image("original.png", "smile, sweater", "", 3, asdict(spec), 123)
    studio = Studio(x.cfg, x.db, x.llm, images, x.chat.roleplays, x.broadcast)
    tasks = []

    def spawn(coro, name):
        task = asyncio.create_task(coro)
        tasks.append(task)
        return task

    job = studio.reroll(iid, spawn)
    try:
        await asyncio.gather(*tasks)
        await asyncio.gather(*images._reload_tasks)
        event = next(e for e in x.events if e["ev"] == "studio_image")
        image = event["image"]
        assert image["source"] == "studio" and image["sent"] == 0
        assert image["seed"] != 123 and Path(image["path"]).is_file()
        assert image["spice"] == (0 if crisis else 3)
        assert image["spec"]["job_id"] == job
        assert x.db.studio_history()[0]["images"][0]["id"] == image["id"]
        assert x.db.list_images(source="studio")[0]["id"] == image["id"]
        assert x.events[-1] == {"ev": "studio_done", "job_id": job}
    finally:
        await images.shutdown()


def test_search_matches_word_prefixes(tmp_path):
    from shiori.db import DB

    db = DB(tmp_path / "p.db")
    db.add_message("her", "it was rainy all day")
    db.add_message("her", 'quote "odd" input')
    assert [m["text"] for m in db.search_messages("rain")] == ["it was rainy all day"]
    assert [m["text"] for m in db.search_messages('"odd')] == ['quote "odd" input']
    db.search_messages("* AND OR NEAR(")  # FTS syntax characters are quoted, never raised
