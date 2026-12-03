import copy
import logging
import os
import random
import time
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace

import psutil
import pytest

from shiori import world as world_module
from shiori.config import DEFAULTS, Config
from shiori.db import DB
from shiori.mood import MoodEngine
from shiori.world import ACTIVITIES, SLEEP_TEXT, Activity, Explorer, World, _walk


def fake_home(tmp_path):
    home = tmp_path / "home"
    repo = home / "Programming" / "energrad"
    (repo / ".git" / "logs").mkdir(parents=True)
    (repo / ".git" / "logs" / "HEAD").write_text(
        "a b Him <h@x> 1 +0000\tcommit (initial): start\nb c Him <h@x> 2 +0000\tcommit: fix matmul backward\n"
    )
    (repo / "src").mkdir()
    (repo / "src" / "tensor.py").write_text("x")
    (repo / ".venv").mkdir()
    (repo / ".venv" / "junk.py").write_text("x")
    (home / "Pictures").mkdir()
    (home / "Pictures" / "girl.png").write_bytes(b"png")
    (home / "Downloads").mkdir()
    (home / "Downloads" / "paper.pdf").write_bytes(b"pdf")
    (home / "Music").mkdir()
    (home / "Music" / "Reckoner.flac").write_bytes(b"f")
    (home / ".zsh_history").write_text(": 1:0;git status\n: 2:0;export TOKEN=abc\n: 3:0;nvim world.py\n")
    return home


def make_cfg(tmp_path, home):
    cfg = Config(copy.deepcopy(DEFAULTS))
    cfg.data["companion"]["home_dir"] = str(tmp_path / "Shiori")
    cfg.data["sensors"]["shell_history_file"] = str(home / ".zsh_history")
    return cfg


def test_explorer_reads_real_things_read_only(tmp_path):
    home = fake_home(tmp_path)
    ex = Explorer(make_cfg(tmp_path, home), random.Random(1), home)
    assert "energrad" in ex.commits() and "fix matmul backward" in ex.commits()
    assert "energrad/src/tensor.py" in ex.edits() and ".venv" not in ex.edits()
    assert "Pictures/girl.png" in ex.pictures()
    assert "paper.pdf" in ex.downloads()
    assert "Reckoner" in ex.music()
    shell = ex.shell()
    assert "git status" in shell and "nvim world.py" in shell and "TOKEN" not in shell
    assert ex.processes() and ex.vitals()
    assert ex.gallery() is None


def test_schedule_sleeps_wakes_and_persists(tmp_path):
    home = fake_home(tmp_path)
    cfg = make_cfg(tmp_path, home)
    db = DB(":memory:")
    mood = MoodEngine(db, cfg)
    world = World(db, cfg, home)
    world.rng = random.Random(42)
    now = datetime(2026, 1, 1, 7).timestamp()
    assert world.tick(now, mood, False)
    assert world.status() == "asleep"
    assert not world.tick(now + 1, mood, False)
    assert world.tick(now + 2, mood, True)
    assert world.status() != "asleep"
    assert world.current()["detail"] and world.describe().startswith("You were ")
    assert World(db, cfg, home).current() == world.current()
    assert "Your home is" in world.room_text()
    assert db.world_since(0)[-1]["detail"] == world.current()["detail"]
    db.close()


def test_his_work_is_weighted_above_background_activities(tmp_path):
    db = DB(":memory:")
    cfg = Config(copy.deepcopy(DEFAULTS))
    mood, world = MoodEngine(db, cfg), World(db, cfg)
    acts = {a.key: a for a in ACTIVITIES}
    assert world._weight(acts["commits"], mood) > world._weight(acts["network"], mood)
    mood.state.emotions["jealousy"] = 1
    assert world._weight(acts["pictures"], mood) > world._weight(acts["commits"], mood)
    db.close()


# ---- helpers for the probes below -------------------------------------------------


def write(path, text=""):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)
    return path


def age(path, seconds):
    """Backdate a file so the probes see it as last touched `seconds` ago."""
    stamp = time.time() - seconds
    os.utime(path, (stamp, stamp))
    return path


def explorer(tmp_path):
    home = tmp_path / "home"
    home.mkdir(exist_ok=True)
    return Explorer(make_cfg(tmp_path, home), random.Random(7), home), home


def git_head(home, repo, lines):
    return write(home / "Programming" / repo / ".git" / "logs" / "HEAD", "".join(lines))


@pytest.fixture
def pacman_log(monkeypatch):
    """Serve /var/log/pacman.log from a dict, so the real machine's log never leaks into a test."""
    state = {"text": None, "error": None}
    real_read_text = Path.read_text

    def fake_read_text(self, *args, **kwargs):
        if str(self) == "/var/log/pacman.log":
            if state["error"]:
                raise state["error"]
            if state["text"] is None:
                raise FileNotFoundError(str(self))
            return state["text"]
        return real_read_text(self, *args, **kwargs)

    monkeypatch.setattr(Path, "read_text", fake_read_text)
    return state


# ---- _walk ------------------------------------------------------------------------


def test_walk_skips_missing_roots_and_stops_at_its_limit(tmp_path):
    assert list(_walk(tmp_path / "absent", 3)) == []
    for i in range(5):
        write(tmp_path / "root" / f"f{i}.txt")
    assert len(list(_walk(tmp_path / "root", 3, limit=3))) == 3


def test_walk_respects_depth_and_ignores_heavy_or_hidden_dirs(tmp_path):
    root = tmp_path / "root"
    write(root / "top.txt")
    write(root / "a" / "mid.txt")
    write(root / "a" / "b" / "deep.txt")
    write(root / "node_modules" / "lib.js")
    write(root / ".hidden" / "secret.txt")
    names = sorted(p.name for p in _walk(root, 1))
    assert names == ["mid.txt", "top.txt"]


# ---- Explorer.commits ---------------------------------------------------------------


def test_commits_reports_the_repo_touched_most_recently(tmp_path):
    ex, home = explorer(tmp_path)
    age(git_head(home, "alpha", ["x\tcommit: old work\n"]), 3600)
    age(git_head(home, "beta", ["x\tcommit: new work\n"]), 60)
    out = ex.commits()
    assert out.startswith('reading his latest git activity in beta: "new work" (')
    assert out.endswith(" ago)")


@pytest.mark.parametrize(
    "raw, shown",
    [
        ("commit (amend): tidy up", "tidy up"),
        ("commit (initial): start", "start"),
        ("checkout: moving from main to dev", "moving from main to dev"),
        ("merge feature/x: Fast-forward", "Fast-forward"),
        ("rebase -i (finish): done", "done"),
    ],
)
def test_commits_drops_the_git_action_prefix(tmp_path, raw, shown):
    ex, home = explorer(tmp_path)
    git_head(home, "alpha", [f"a b Him <h@x> 1 +0000\t{raw}\n"])
    assert f'"{shown}"' in ex.commits()


def test_commits_truncates_long_messages_to_120_chars(tmp_path):
    ex, home = explorer(tmp_path)
    git_head(home, "alpha", ["a b Him <h@x> 1 +0000\tcommit: " + "w" * 200 + "\n"])
    out = ex.commits()
    assert f'"{"w" * 120}"' in out and "w" * 121 not in out


def test_commits_is_none_without_a_usable_log(tmp_path):
    ex, home = explorer(tmp_path)
    assert ex.commits() is None  # no repos at all
    git_head(home, "empty", [])
    assert ex.commits() is None  # empty HEAD: nothing to read
    git_head(home, "untabbed", ["no tab on this line\n"])
    assert ex.commits() is None  # no message to show
    head = home / "Programming" / "dir" / ".git" / "logs" / "HEAD"
    head.mkdir(parents=True)  # HEAD is a directory: read fails
    assert ex.commits() is None


def test_commits_ignores_a_dangling_head_link(tmp_path):
    ex, home = explorer(tmp_path)
    dangling = home / "Programming" / "broken" / ".git" / "logs" / "HEAD"
    dangling.parent.mkdir(parents=True)
    os.symlink(home / "nowhere", dangling)
    assert ex.commits() is None
    age(git_head(home, "alpha", ["x\tcommit: still here\n"]), 0)
    assert '"still here"' in ex.commits()


# ---- Explorer.edits -------------------------------------------------------------------


def test_edits_names_the_three_most_recent_files_across_projects(tmp_path):
    ex, home = explorer(tmp_path)
    prog = home / "Programming"
    age(write(prog / "alpha" / "main.py"), 3600 * 3)
    age(write(prog / "beta" / "a.py"), 120)
    age(write(prog / "gamma" / "src" / "deep.py"), 600)
    age(write(prog / "delta" / "x.py"), 86400)
    assert ex.edits() == (
        "peeking at the files he edited most recently: "
        "beta/a.py (2 min ago), gamma/src/deep.py (10 min ago), alpha/main.py (3h00m ago)"
    )


def test_edits_skips_logs_caches_hidden_projects_and_heavy_dirs(tmp_path):
    ex, home = explorer(tmp_path)
    prog = home / "Programming"
    write(prog / "alpha" / "run.log")
    write(prog / "alpha" / "mod.pyc")
    write(prog / "alpha" / "uv.lock")
    write(prog / "alpha" / "node_modules" / "dep.js")
    write(prog / "alpha" / ".git" / "config")
    write(prog / ".hidden_project" / "h.py")
    assert ex.edits() is None


def test_edits_is_none_without_a_projects_folder(tmp_path):
    ex, _ = explorer(tmp_path)
    assert ex.edits() is None


def test_edits_skips_broken_links_it_cannot_stat(tmp_path):
    ex, home = explorer(tmp_path)
    prog = home / "Programming"
    write(prog / "alpha" / "real.py")
    os.symlink(home / "gone", prog / "alpha" / "dangling.py")
    assert ex.edits() == "peeking at the files he edited most recently: alpha/real.py (0 min ago)"


# ---- Explorer.processes ------------------------------------------------------------------


def _proc(name, gb):
    return SimpleNamespace(info={"name": name, "memory_info": SimpleNamespace(rss=int(gb * 2**30))})


class _DeniedProc:
    @property
    def info(self):
        raise psutil.AccessDenied()


def test_processes_lists_the_three_biggest_distinct_names(monkeypatch, tmp_path):
    ex, _ = explorer(tmp_path)
    procs = [
        _proc("python", 2),
        _proc("python", 1.5),
        _proc("firefox", 3),
        _proc("Xorg", 1),
        _proc("code", 0.5),
        _proc("htop", 0.1),
        _proc(None, 9),
        SimpleNamespace(info={"name": "ghost", "memory_info": None}),
        _DeniedProc(),
    ]
    monkeypatch.setattr(world_module.psutil, "process_iter", lambda *a, **k: iter(procs))
    assert ex.processes() == (
        "people-watching his processes; the biggest right now: "
        "firefox (3.0 GB), python (2.0 GB), Xorg (1.0 GB)"
    )


def test_processes_is_none_when_nothing_is_visible(monkeypatch, tmp_path):
    ex, _ = explorer(tmp_path)
    monkeypatch.setattr(world_module.psutil, "process_iter", lambda *a, **k: iter([_DeniedProc()]))
    assert ex.processes() is None


# ---- Explorer.pacman ----------------------------------------------------------------------

PACMAN_LOG = (
    "[2026-11-30T10:00:00+0000] [ALPM] installed foo (1.0)\n"
    "[2026-12-01T09:00:00+0000] [ALPM] upgraded linux (6.1 -> 6.2)\n"
    "[2026-12-01T09:01:00+0000] [ALPM] upgraded git (2.1 -> 2.2)\n"
    "[2026-12-01T09:02:00+0000] [ALPM] upgraded zsh (5.8 -> 5.9)\n"
    "[2026-12-01T09:03:00+0000] [ALPM] upgraded fzf (0.4 -> 0.5)\n"
    "[2026-12-01T09:04:00+0000] [ALPM] upgraded htop (3.2 -> 3.3)\n"
)


def test_pacman_summarises_the_latest_upgrade_day(tmp_path, pacman_log):
    ex, _ = explorer(tmp_path)
    pacman_log["text"] = PACMAN_LOG + "[2026-12-02T08:00:00+0000] [ALPM] upgraded mesa (1 -> 2)\n"
    assert ex.pacman() == "reading pacman.log: on 2026-12-02 he upgraded 1 packages, including mesa"
    pacman_log["text"] = PACMAN_LOG
    assert ex.pacman() == (
        "reading pacman.log: on 2026-12-01 he upgraded 5 packages, including git, zsh, fzf, htop"
    )


def test_pacman_is_none_without_a_readable_log_or_upgrades(tmp_path, pacman_log):
    ex, _ = explorer(tmp_path)
    assert ex.pacman() is None  # file missing
    pacman_log["error"] = PermissionError("denied")
    assert ex.pacman() is None  # file unreadable
    pacman_log["error"] = None
    pacman_log["text"] = "[2026-12-01T09:00:00+0000] [ALPM] installed foo (1.0)\n"
    assert ex.pacman() is None  # no upgrade lines


# ---- Explorer.shell -----------------------------------------------------------------------


def test_shell_reports_the_last_three_usable_commands(tmp_path):
    ex, home = explorer(tmp_path)
    write(
        home / ".zsh_history",
        ": 1:0;make build\n: 2:0;cd ..\n: 3:0;echo hunter2 | password\n"
        ": 4:0;ls -la\n: 5:0;nvim world.py\n: 6:0;git push\n",
    )
    assert ex.shell() == (
        "scrolling his shell history; the last things he ran: ls -la · nvim world.py · git push"
    )


def test_shell_drops_secrets_before_taking_the_last_three(tmp_path):
    ex, home = explorer(tmp_path)
    write(home / ".zsh_history", ": 1:0;ls\n: 2:0;cat a\n: 3:0;make\n: 4:0;TOKEN=1 deploy\n: 5:0;git push\n")
    assert ex.shell().endswith("cat a · make · git push")


def test_shell_cuts_each_command_at_80_chars(tmp_path):
    ex, home = explorer(tmp_path)
    write(home / ".zsh_history", ": 1:0;" + "x" * 100 + "\n")
    out = ex.shell()
    assert "x" * 80 in out and "x" * 81 not in out


def test_shell_only_reads_the_tail_of_a_big_history(tmp_path):
    ex, home = explorer(tmp_path)
    write(home / ".zsh_history", "OLD_MARKER\n" + "filler line\n" * 600 + ": 9:0;recent thing\n")
    out = ex.shell()
    assert "recent thing" in out and "OLD_MARKER" not in out


def test_shell_is_none_when_history_is_missing_or_blank(tmp_path):
    ex, home = explorer(tmp_path)
    assert ex.shell() is None  # no history file
    write(home / ".zsh_history", "\n   \n")
    assert ex.shell() is None  # nothing but blank lines


# ---- Explorer.pictures / downloads / music / gallery -----------------------------------------


def test_pictures_only_pick_images_and_are_deterministic_per_seed(tmp_path):
    home = tmp_path / "home"
    write(home / "Pictures" / "a.png")
    write(home / "Pictures" / "trip" / "B.JPG")
    write(home / "Pictures" / "notes.txt")
    picked = []
    for _ in range(2):
        ex = Explorer(make_cfg(tmp_path, home), random.Random(5), home)
        picked.append(ex.pictures())
    assert picked[0] == picked[1]
    assert picked[0].split("stopped at ")[1] in {"Pictures/a.png", "Pictures/trip/B.JPG"}


def test_pictures_is_none_without_images(tmp_path):
    ex, home = explorer(tmp_path)
    assert ex.pictures() is None
    write(home / "Pictures" / "readme.txt")
    assert ex.pictures() is None


def test_downloads_show_the_three_newest_and_skip_broken_links(tmp_path):
    ex, home = explorer(tmp_path)
    downloads = home / "Downloads"
    age(write(downloads / "a.pdf"), 60)
    age(write(downloads / "b.png"), 120)
    age(write(downloads / "c.zip"), 180)
    age(write(downloads / "d.iso"), 240)
    os.symlink(home / "gone", downloads / "e.bin")
    assert ex.downloads() == (
        "snooping through his Downloads; newest: a.pdf (1 min ago), b.png (2 min ago), c.zip (3 min ago)"
    )


def test_downloads_is_none_when_empty_or_missing(tmp_path):
    ex, home = explorer(tmp_path)
    assert ex.downloads() is None
    (home / "Downloads").mkdir()
    assert ex.downloads() is None


def test_music_only_picks_audio_files(tmp_path):
    ex, home = explorer(tmp_path)
    write(home / "Music" / "Album" / "Reckoner.flac")
    write(home / "Music" / "readme.txt")
    assert ex.music() == "digging through his music folder; found Reckoner"


def test_music_search_stops_at_its_depth_limit(tmp_path):
    ex, home = explorer(tmp_path)
    write(home / "Music" / "a" / "b" / "c" / "d" / "deep.mp3")
    write(home / "Music" / "a" / "b" / "c" / "d" / "e" / "too_deep.mp3")
    assert ex.music() == "digging through his music folder; found deep"


def test_music_is_none_without_audio(tmp_path):
    ex, home = explorer(tmp_path)
    assert ex.music() is None
    write(home / "Music" / "cover.jpg")
    assert ex.music() is None


def test_gallery_counts_her_png_photos_recursively(tmp_path):
    ex, _ = explorer(tmp_path)
    assert ex.gallery() is None
    gallery = tmp_path / "Shiori" / "gallery"
    write(gallery / "a.png")
    write(gallery / "sets" / "b.png")
    write(gallery / "c.jpg")
    assert ex.gallery() == (
        "going through your gallery of 2 photos of yourself, deciding which ones he hasn't seen"
    )


# ---- Explorer.vitals / network -----------------------------------------------------------------


def test_vitals_report_uptime_ram_and_disk(tmp_path, monkeypatch):
    ex, _ = explorer(tmp_path)
    boot = time.time() - 5400  # fixed, so the uptime is 1h30m plus a few microseconds
    monkeypatch.setattr(world_module.psutil, "boot_time", lambda: boot)
    monkeypatch.setattr(world_module.psutil, "disk_usage", lambda path: SimpleNamespace(percent=41.6))
    monkeypatch.setattr(world_module.psutil, "virtual_memory", lambda: SimpleNamespace(percent=73.2))
    assert ex.vitals() == ("stretching inside the machine: up for 1h30m, RAM 73% used, disk 42% full")


def test_vitals_is_none_when_the_machine_cannot_be_read(tmp_path, monkeypatch):
    ex, _ = explorer(tmp_path)

    def denied(*_args):
        raise OSError("no statvfs here")

    monkeypatch.setattr(world_module.psutil, "disk_usage", denied)
    assert ex.vitals() is None


def test_network_reports_traffic_since_boot(tmp_path, monkeypatch):
    ex, _ = explorer(tmp_path)
    monkeypatch.setattr(
        world_module.psutil,
        "net_io_counters",
        lambda: SimpleNamespace(bytes_recv=3 * 2**30, bytes_sent=2**29),
    )
    assert ex.network() == "watching packets go by: 3.0 GB down and 0.5 GB up since boot"


def test_network_is_none_when_counters_fail(tmp_path, monkeypatch):
    ex, _ = explorer(tmp_path)

    def denied():
        raise psutil.Error("no counters")

    monkeypatch.setattr(world_module.psutil, "net_io_counters", denied)
    assert ex.network() is None


# ---- World: choosing, waiting, failing gracefully ----------------------------------------------

AFTERNOON = datetime(2026, 1, 1, 14).timestamp()  # awake hours, so sleep never interferes


def _world(tmp_path, seed=3):
    home = tmp_path / "home"
    home.mkdir(exist_ok=True)
    cfg = make_cfg(tmp_path, home)
    db = DB(":memory:")
    world = World(db, cfg, home)
    world.rng = random.Random(seed)
    return world, db, MoodEngine(db, cfg)


def _stub_every_awake_probe(world, answer=True):
    """Replace each awake probe with a fixed finding ("<key> detail"), or with nothing when answer is False."""
    for activity in ACTIVITIES:
        if activity.status != "asleep":
            reply = (lambda k: f"{k} detail") if answer else (lambda k: None)
            setattr(world.explorer, activity.key, (lambda k=activity.key, r=reply: r(k)))


def test_failing_probe_is_logged_and_skipped_for_the_next_one(tmp_path, caplog):
    world, db, mood = _world(tmp_path)

    def broken():
        raise RuntimeError("disk on fire")

    for activity in ACTIVITIES:
        if activity.status != "asleep" and activity.key != "vitals":
            setattr(world.explorer, activity.key, broken)
    world.explorer.vitals = lambda: "stretching inside the machine: fine"
    with caplog.at_level(logging.ERROR, logger="shiori.world"):
        events = world.tick(AFTERNOON, mood, True)
    assert events == [("world_activity", world.current())]
    assert world.current()["activity"] == "vitals"
    assert world.describe().startswith("You were stretching inside the machine")
    assert [row["activity"] for row in db.world_since(0)] == ["vitals"]
    assert "exploring" in caplog.text and "failed" in caplog.text
    db.close()


def test_tick_is_silent_when_no_probe_has_anything_to_say(tmp_path):
    world, db, mood = _world(tmp_path)
    _stub_every_awake_probe(world, answer=False)
    assert world.tick(AFTERNOON, mood, True) == []
    assert world.current()["activity"] == "" and world.status() == "online"
    assert db.world_since(0) == []
    db.close()


def test_activity_window_holds_then_she_moves_on_to_something_else(tmp_path):
    world, db, mood = _world(tmp_path)
    _stub_every_awake_probe(world)
    first = world.tick(AFTERNOON, mood, True)[0][1]["activity"]
    assert world.tick(AFTERNOON + 1, mood, True) == []  # still inside its window
    later = world.tick(AFTERNOON + 3 * 3600, mood, True)  # well past the 45 minute maximum
    assert later and later[0][1]["activity"] != first
    db.close()


def test_open_activity_window_survives_a_restart(tmp_path):
    world, db, mood = _world(tmp_path)
    _stub_every_awake_probe(world)
    world.tick(AFTERNOON, mood, True)
    reloaded = World(db, world.cfg, world.explorer.home)
    assert reloaded.tick(AFTERNOON + 1, mood, True) == []
    assert reloaded.current() == world.current()
    db.close()


def test_saved_state_naming_an_unknown_activity_is_dropped(tmp_path):
    home = tmp_path / "home"
    home.mkdir()
    db = DB(":memory:")
    db.kv_set("world_state", {"activity": "teleport", "detail": "old news", "since": 5, "until": 9e12})
    reloaded = World(db, make_cfg(tmp_path, home), home)
    assert reloaded.current()["activity"] == ""
    assert reloaded.describe() == "" and reloaded.status() == "online"
    db.close()


def test_describe_says_what_she_was_doing_and_for_how_long(tmp_path):
    world, db, mood = _world(tmp_path)
    _stub_every_awake_probe(world)
    world.tick(AFTERNOON, mood, True)
    assert world.describe() == f"You were {world.current()['detail']} (for 0 min)"
    db.close()


def test_sleep_text_is_used_without_probing_the_machine(tmp_path):
    world, db, _ = _world(tmp_path)
    assert world._explore(Activity("sleep", "asleep")) == SLEEP_TEXT
    db.close()


def test_room_text_describes_what_is_really_in_her_home(tmp_path):
    world, db, _ = _world(tmp_path)
    home = world.cfg.home_dir
    assert world.room_text() == (
        f"Your home is {home}: 0 photos in your gallery, 0 notes. "
        "Everything else on this PC is his, and you can look at all of it.\n"
    )
    write(home / "gallery" / "a.png")
    write(home / "gallery" / "set" / "b.png")
    write(home / "notes" / "deep" / "idea.md")
    assert "2 photos in your gallery, 1 notes" in world.room_text()
    db.close()


def test_log_returns_the_last_day_of_world_entries(tmp_path):
    world, db, _ = _world(tmp_path)
    db.log_world("commits", "fixing things")
    assert [row["activity"] for row in world.log(time.time())] == ["commits"]
    assert world.log(time.time() + 2 * 86400) == []
    db.close()
