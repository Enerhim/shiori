"""Wire additions needed by the creative screens, without model or image services."""

from types import SimpleNamespace
from unittest.mock import Mock

from shiori.identity import Identity
from test_daemon import operation, service


async def test_boundary_history_scopes_and_identity_asset_paths(service, tmp_path):
    normal = service.db.add_message("her", "Normal message")
    start = service.db.add_message(
        "system",
        "",
        kind="rp_start",
        session=11,
        meta={"title": "Observatory", "character": "Reina", "user_pov": "You are visiting."},
    )
    opening = service.db.add_message("her", "Scene dialogue", session=11)
    end = service.db.add_message(
        "system", "", kind="rp_end", meta={"title": "Observatory", "summary": "You shared tea."}
    )
    rows = (await operation(service, "hello"))["history"]
    assert [r["id"] for r in rows] == [normal["id"], start["id"], end["id"]]
    assert rows[1]["meta"]["user_pov"] == "You are visiting."
    paged = await operation(service, "history", before_id=end["id"], limit=1)
    assert [r["id"] for r in paged["messages"]] == [start["id"]]
    assert paged["session"] is None
    welcome = await operation(service, "hello")
    assert welcome["identity"]["portraits_dir"] == str(service.cfg.home_dir)
    service.chat.identity = Identity(name="Reina", mode="roleplay", roleplay_id=1, session_id=11)
    service.chat.session_id = 11
    service.roleplays = SimpleNamespace(
        root=tmp_path / "personas", active=lambda: {"snapshot": {"slug": "observatory"}}
    )
    welcome = await operation(service, "hello")
    assert [r["id"] for r in welcome["history"]] == [start["id"], opening["id"]]
    assert welcome["identity"]["portraits_dir"] == str(tmp_path / "personas" / "observatory")
    assert welcome["state"]["identity"] == welcome["identity"]


async def test_studio_cap_message(service):
    from shiori.safety import set_crisis

    set_crisis(service.db, 30)
    service.studio.start = Mock(return_value="job-1")
    reply = await operation(service, "studio_generate", prompt="An observatory", spice=3)
    assert reply["ev"] == "studio_started"
    assert reply["spice_cap"] == 0
    assert "capped at 0" in reply["message"]


async def test_roleplay_notifications_use_snapshot_name_and_portrait(service, tmp_path):
    import json
    import time

    from shiori import daemon
    from test_tui_creative import persona

    row = persona()
    root = tmp_path / "portraits"
    avatar = root / row["slug"] / "avatar.png"
    avatar.parent.mkdir(parents=True)
    avatar.write_bytes(b"portrait")
    service.roleplays.root = root
    sid = service.db.execute(
        "INSERT INTO rp_sessions(roleplay_id,started,snapshot,mood_snapshot) VALUES(?,?,?,?)",
        (row["id"], time.time(), json.dumps(row), "{}"),
    ).lastrowid
    await service._notify_message({"session": sid, "text": "Tea by the telescope."})
    assert daemon.notify.notify.await_args.args[1] == "Reina"
    assert daemon.notify.notify.await_args.args[3] == avatar
