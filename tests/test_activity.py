import copy

from shiori.activity import ActivityTracker, category_for
from shiori.config import DEFAULTS, Config
from shiori.db import DB
from shiori.sensors import SystemSnapshot


def test_categories():
    for app, title, expected in [
        ("kitty", "nvim autograd.c", "coding"),
        ("firefox", "YouTube", "YouTube"),
        ("firefox", "Tinder", "dating"),
        ("mpv", "video", "media"),
        ("firefox", "arxiv", "learning"),
    ]:
        assert category_for(app, title) == expected


def test_record_summary_idle_and_privacy(tmp_path):
    db = DB(":memory:")
    tracker = ActivityTracker(db, Config(copy.deepcopy(DEFAULTS)))
    tracker.record(SystemSnapshot(1000, active_class="kitty", active_title="nvim  thing.c", idle_seconds=0))
    tracker.record(SystemSnapshot(1015, active_class="kitty", active_title="nvim thing.c", idle_seconds=0))
    rows = db.activity_since(0)
    assert len(rows) == 1 and rows[0]["end_ts"] == 1015
    assert tracker.current()["since"] == 1000 and "coding" in tracker.summary()
    tracker.record(
        SystemSnapshot(1030, active_class="firefox", active_title="password supersecret", idle_seconds=0)
    )
    assert db.activity_since(0)[-1]["title"] == "(private)"
    tracker.record(SystemSnapshot(2000, active_class="kitty", idle_seconds=500))
    assert len(db.activity_since(0)) == 2
    assert tracker.current()["current_app"] == "kitty"
    assert "appears idle; focused window" in tracker.summary()
    db.close()


def test_day_clips_intervals():
    from datetime import datetime

    db = DB(":memory:")
    tracker = ActivityTracker(db, Config(copy.deepcopy(DEFAULTS)))
    start = datetime(2026, 1, 2).timestamp()
    db.extend_or_add_activity("kitty", "nvim code", "coding", start - 60, 30)
    db.extend_or_add_activity("kitty", "nvim code", "coding", start + 60, 180)
    totals, _ = tracker._totals(start, start + 86400)
    assert round(totals["coding"]) == 60
    db.close()


def test_shell_commands_are_never_shown_to_her():
    """She fixated on raw terminal commands, so they stay out of her context entirely."""
    db = DB(":memory:")
    tracker = ActivityTracker(db, Config(copy.deepcopy(DEFAULTS)))
    tracker.record(SystemSnapshot(1000, idle_seconds=0, recent_shell=["make", "git push"]))
    tracker.record(SystemSnapshot(1100, idle_seconds=0, recent_shell=["make", "git push", "pwd"]))
    assert "`" not in tracker.summary(fresh_since=1050) and "terminal" not in tracker.summary()
    assert tracker.fresh(1050) == []
    db.close()


def test_raw_titles_duration_music_games_and_unknown_idle_are_preserved():
    db = DB(":memory:")
    tracker = ActivityTracker(db, Config(copy.deepcopy(DEFAULTS)))
    for i, title in enumerate(["✳ AI girlfriend TUI on Arch Linux", "ChatGPT — Firefox", "project notes"]):
        for offset in (0, 15, 30, 45, 60):
            tracker.record(
                SystemSnapshot(
                    1000 + i * 120 + offset,
                    active_class="kitty",
                    active_title=title,
                    idle_seconds=None,
                    now_playing="Artist — Track",
                    notable_procs=["minecraft"],
                )
            )
    text = tracker.summary()
    assert "✳ AI girlfriend TUI on Arch Linux (1 min)" in text
    assert "ChatGPT — Firefox (1 min)" in text
    assert "Now playing: Artist — Track" in text and "Running apps/games: minecraft" in text
    assert "Right now: kitty — project notes (1 min)" in text
    db.close()


def test_new_things_since_her_last_text_are_marked_and_old_ones_are_not():
    db = DB(":memory:")
    tracker = ActivityTracker(db, Config(copy.deepcopy(DEFAULTS)))
    tracker.record(
        SystemSnapshot(
            1000,
            active_class="kitty",
            active_title="nvim safety.py",
            idle_seconds=0,
            recent_shell=["vim safety.py"],
        )
    )
    tracker.record(
        SystemSnapshot(
            1100, active_class="kitty", active_title="Shiori", idle_seconds=0, recent_shell=["vim safety.py"]
        )
    )
    her_last_text = 1200
    tracker.record(
        SystemSnapshot(
            1300,
            active_class="firefox",
            active_title="r/anime — Firefox",
            idle_seconds=0,
            recent_shell=["vim safety.py", "git push"],
        )
    )
    fresh = tracker.fresh(her_last_text)
    assert fresh == ["firefox — r/anime — Firefox"]
    summary = tracker.summary(fresh_since=her_last_text)
    assert "git push" not in summary
    assert "r/anime — Firefox (0 min) (new)" in summary and "nvim safety.py (" in summary
    assert "nvim safety.py (1 min) (new)" not in summary
    db.close()
