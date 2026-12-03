import asyncio
import copy
import json
from datetime import datetime
from types import SimpleNamespace
from unittest.mock import AsyncMock

import psutil
import pytest

import shiori.sensors as sensors
from shiori.config import DEFAULTS, Config
from shiori.sensors import (
    Sensors,
    SystemSnapshot,
    _tail,
    parse_history,
    parse_json,
    parse_temperature,
    parse_upgrades,
    to_wire,
)


def cfg():
    return Config(copy.deepcopy(DEFAULTS))


def test_parsers_and_secrets():
    assert parse_json('{"class":"kitty","address":"0x123"}')["class"] == "kitty"
    assert parse_json("broken") == {}
    assert (
        parse_temperature(
            '{"acpitz-acpi-0":{"temp1":{"temp1_input":44}},"k10temp-pci-0":{"Tctl":{"temp1_input":86}}}'
        )
        == 86
    )
    assert parse_temperature("garbage") is None
    commands = parse_history(
        ": 1700000000:0;ls\nexport API_KEY=secret\nmysql -phunter2\ncurl --token abcdef\necho " + "a" * 40
    )
    assert commands[0] == "ls"
    assert all(secret not in " ".join(commands) for secret in ("hunter2", "abcdef", "a" * 40, "=secret"))
    assert parse_upgrades("[2026-01-01] [ALPM] upgraded linux (1 -> 2)\n[ALPM] installed foo") == ["linux"]


def test_hysteresis_idle_and_wire():
    sensor = Sensors(cfg())
    a = SystemSnapshot(1000, cpu_temp=91, idle_seconds=0, active_class="kitty", recent_shell=["secret"])
    assert "cpu_hot" in dict(sensor.detect_events(None, a))
    b = SystemSnapshot(1400, cpu_temp=87, idle_seconds=400, active_class="kitty")
    events = dict(sensor.detect_events(a, b))
    assert "cpu_hot" not in events and "cpu_cool" not in events and "user_idle" in events
    c = SystemSnapshot(1800, cpu_temp=80, idle_seconds=0, active_class="kitty")
    events = dict(sensor.detect_events(b, c))
    assert events["user_back"]["away_seconds"] == 400 and "cpu_cool" in events
    assert "recent_shell" not in to_wire(a)
    assert sensor.describe_for_her(SystemSnapshot(0)) == "comfortable, cool"


def test_snapshot_caches_privacy_and_failures(monkeypatch):
    sensor = Sensors(cfg())
    clock = [1000]
    monkeypatch.setattr("shiori.sensors.time.time", lambda: clock[0])
    sensor._local = dict
    calls = []

    async def run(*args):
        calls.append(args)
        return {
            (
                "hyprctl",
                "-j",
                "activewindow",
            ): '{"class":"firefox","title":"Private Browsing","address":"1","fullscreen":0}',
            ("hyprctl", "-j", "cursorpos"): '{"x":1,"y":2}',
            ("hyprctl", "-j", "activeworkspace"): '{"name":"2"}',
            ("sensors", "-j"): "{}",
            ("pacman", "-Qu"): None,
        }.get(args)

    sensor._run = run
    monkeypatch.setattr("shiori.sensors.psutil.sensors_temperatures", dict)

    async def exercise():
        first = await sensor.snapshot()
        clock[0] += 15
        second = await sensor.snapshot()
        assert first.active_title == "(private)" and second.idle_seconds == 15
        assert second.gpu_util is None and second.pending_updates is None

    asyncio.run(exercise())
    assert sum(c[0] == "nvidia-smi" for c in calls) == 1
    assert calls.count(("pacman", "-Qu")) == 1


def test_subprocess_timeout_reaps(monkeypatch):
    process = AsyncMock()
    process.returncode = None
    process.kill = lambda: None
    process.communicate.side_effect = TimeoutError
    monkeypatch.setattr("shiori.sensors.asyncio.create_subprocess_exec", AsyncMock(return_value=process))
    assert asyncio.run(Sensors(cfg())._run("missing")) is None
    process.wait.assert_awaited_once()


def test_quoted_secret_is_fully_masked():
    assert parse_history('export SECRET_KEY="multiple secret words"') == ["export SECRET_KEY=[redacted]"]
    assert parse_history("curl --password 'multiple secret words'") == ["curl --password [redacted]"]
    assert parse_history('mysql -p"multiple secret words"') == ["mysql -p[redacted]"]


def test_more_event_transitions():
    sensor = Sensors(cfg())
    first = SystemSnapshot(
        1000,
        active_class="kitty",
        active_title="nvim",
        idle_seconds=0,
        charging=False,
        online=True,
        pending_updates=49,
    )
    sensor.detect_events(None, first)
    current = SystemSnapshot(
        13000,
        active_class="kitty",
        active_title="nvim",
        idle_seconds=0,
        charging=True,
        online=False,
        pending_updates=51,
        now_playing="Artist — Song",
        notable_procs=["minecraft"],
    )
    events = dict(sensor.detect_events(first, current))
    assert {
        "long_session",
        "charging_started",
        "offline",
        "music_changed",
        "game_started",
        "updates_available",
    } <= events.keys()
    assert events["long_session"]["category"] == "coding"
    current.ts += 15
    assert "long_session" not in dict(sensor.detect_events(current, current))


def test_history_secret_forms_and_ordinary_paths():
    commands = [
        "sshpass -p hunter2 ssh host",
        "docker login -u me -p hunter2",
        "mysql -p hunter2",
        "mysql --password hunter2",
        "git clone https://user:pass@github.com/x",
        'curl -H "Authorization: Bearer xyz"',
        "export GITHUB_TOKEN=hunter2",
        "curl --token xyz",
        "curl --api-key xyz",
    ]
    for command in commands:
        masked = parse_history(command)[0]
        assert "[redacted]" in masked
        assert all(secret not in masked for secret in ("hunter2", "user:pass", "xyz"))
    for path in ("/home/me/" + "a" * 40 + "/file", "./" + "a" * 40, "a" * 40 + ".txt"):
        assert parse_history("cat " + path) == ["cat " + path]
    for secret in ("a" * 40, "AbCd1234+=" * 4):
        assert parse_history("echo " + secret) == ["echo [redacted]"]


def test_pacman_no_updates_exit_status(monkeypatch):
    for code, output, expected in ((1, b"", ""), (1, b"error", None), (0, b"foo 1 -> 2\n", "foo 1 -> 2")):
        process = AsyncMock()
        process.returncode = code
        process.communicate.return_value = (output, b"")
        monkeypatch.setattr("shiori.sensors.asyncio.create_subprocess_exec", AsyncMock(return_value=process))
        assert asyncio.run(Sensors(cfg())._run("pacman", "-Qu")) == expected


def test_update_poll_six_hour_cache(monkeypatch):
    sensor = Sensors(cfg())
    clock = [1000]
    monkeypatch.setattr("shiori.sensors.time.time", lambda: clock[0])
    monkeypatch.setattr("shiori.sensors.psutil.sensors_temperatures", dict)
    sensor._local = dict
    calls = []

    async def run(*args):
        calls.append(args)
        return "" if args == ("pacman", "-Qu") else None

    sensor._run = run

    async def exercise():
        assert (await sensor.snapshot()).pending_updates == 0
        clock[0] += 21599
        await sensor.snapshot()
        assert calls.count(("pacman", "-Qu")) == 1
        clock[0] += 1
        await sensor.snapshot()
        assert calls.count(("pacman", "-Qu")) == 2
        assert all(c[0] != "checkupdates" for c in calls)

    asyncio.run(exercise())


async def test_keyboard_title_and_shell_progress_reset_idle_without_cursor_motion(monkeypatch):
    sensor = Sensors(cfg())
    clock = [1000]
    title, commands = ["editing file"], [[]]
    monkeypatch.setattr("shiori.sensors.time.time", lambda: clock[0])
    monkeypatch.setattr("shiori.sensors.psutil.sensors_temperatures", dict)
    sensor._local = lambda: {"recent_shell": commands[0]}

    async def run(*args):
        import json

        if args[-1] == "activewindow":
            return json.dumps({"class": "kitty", "title": title[0], "address": "1"})
        if args[-1] == "cursorpos":
            return '{"x":1,"y":2}'
        return None

    sensor._run = run
    assert (await sensor.snapshot()).idle_seconds == 0
    clock[0] += 500
    title[0] = "editing another file"
    assert (await sensor.snapshot()).idle_seconds == 0
    clock[0] += 500
    commands[0] = ["make"]
    assert (await sensor.snapshot()).idle_seconds == 0


def sensor_for(tmp_path, **sensor_overrides):
    """Config whose shell history lives in tmp_path, so no test reads the real home folder."""
    config = cfg()
    config["sensors"]["shell_history_file"] = str(tmp_path / "history")
    config["sensors"].update(sensor_overrides)
    return Sensors(config)


def fake_run(outputs):
    """Stand-in for Sensors._run keyed by the exact argument tuple; unlisted tools report as missing."""
    calls = []

    async def run(*args):
        calls.append(args)
        return outputs.get(args)

    run.calls = calls
    return run


def quiet(monkeypatch, sensor, local=None):
    """Replace local probes and psutil temperatures so snapshots only see what a test provides."""
    sensor._local = lambda: dict(local or {})
    monkeypatch.setattr(sensors.psutil, "sensors_temperatures", dict)


def freeze_clock(monkeypatch, start):
    clock = [start]
    monkeypatch.setattr(sensors.time, "time", lambda: clock[0])
    return clock


def feed(sensor, *snaps):
    """Run detect_events over consecutive snapshots; return the event kinds emitted at each step."""
    prev, steps = None, []
    for snap in snaps:
        steps.append([kind for kind, _ in sensor.detect_events(prev, snap)])
        prev = snap
    return steps


def write_host(root, path, text):
    target = root / path.lstrip("/")
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(text)


@pytest.fixture
def host(tmp_path, monkeypatch):
    """A fixed machine: /sys and /var/log resolve under host/, psutil probes and processes are faked."""
    root = tmp_path / "host"
    real_path = sensors.Path

    def redirect(*parts):
        path = real_path(*parts)
        return root / str(path).lstrip("/") if str(path).startswith(("/sys/", "/var/log/")) else path

    monkeypatch.setattr(sensors, "Path", redirect)
    monkeypatch.setattr(sensors.psutil, "cpu_percent", lambda: 12.5)
    monkeypatch.setattr(sensors.psutil, "virtual_memory", lambda: SimpleNamespace(percent=40.0))
    monkeypatch.setattr(sensors.psutil, "swap_memory", lambda: SimpleNamespace(percent=3.0))
    monkeypatch.setattr(sensors.psutil, "disk_usage", lambda path: SimpleNamespace(percent=55.0))
    monkeypatch.setattr(sensors.psutil, "boot_time", lambda: 1000.0)
    monkeypatch.setattr(
        sensors.psutil,
        "net_if_stats",
        lambda: {"lo": SimpleNamespace(isup=True), "wlan0": SimpleNamespace(isup=True)},
    )
    monkeypatch.setattr(sensors.psutil, "process_iter", lambda *args, **kwargs: iter([]))
    monkeypatch.setattr(sensors.time, "time", lambda: 5000.0)
    return root


def reading(label, current):
    return SimpleNamespace(label=label, current=current)


def test_temperature_ranking_and_malformed_entries():
    assert (
        parse_temperature(
            json.dumps(
                {
                    "acpitz-acpi-0": {"temp1": {"temp1_input": 50}},
                    "coretemp-isa-0000": {"Package id 0": {"temp1_input": 70}},
                }
            )
        )
        == 70
    )
    assert parse_temperature(json.dumps({"nvme-pci-0100": {"Composite": {"temp1_input": 99}}})) is None
    raw = json.dumps(
        {
            "broken-chip": "text",
            "acpitz-acpi-0": {
                "temp1": "x",
                "temp2": {"temp2_input": "51", "temp2_max": 100},
                "temp3": {"temp3_input": 47.5, "temp3_max": 90},
            },
        }
    )
    assert parse_temperature(raw) == 47.5
    assert parse_temperature(None) is None


def test_tail_reads_only_the_end_of_files(tmp_path):
    big = tmp_path / "big.log"
    big.write_bytes(b"a" * 100 + b"END")
    assert _tail(big, limit=10) == "a" * 7 + "END"
    small = tmp_path / "small.log"
    small.write_text("short")
    assert _tail(small) == "short"
    assert _tail(tmp_path / "missing.log") == ""
    binary = tmp_path / "binary.log"
    binary.write_bytes(b"ok\xff")
    assert _tail(binary) == "ok�"


def test_history_keeps_last_five_lines_and_caps_length():
    assert parse_history("\n".join(f"cmd{i}" for i in range(7))) == ["cmd2", "cmd3", "cmd4", "cmd5", "cmd6"]
    long_line = "echo " + " ".join(["word"] * 100)
    assert [len(c) for c in parse_history("\n\n" + long_line)] == [300]


def test_local_probes_battery_and_network(host, tmp_path):
    write_host(host, "/sys/class/power_supply/BAT0/capacity", "15\n")
    write_host(host, "/sys/class/power_supply/BAT0/status", "Discharging\n")
    result = sensor_for(tmp_path)._local()
    assert result["cpu_percent"] == 12.5 and result["ram_percent"] == 40.0 and result["swap_percent"] == 3.0
    assert result["disk_percent"] == 55.0 and result["uptime_s"] == 4000.0 and result["online"] is True
    assert result["battery_pct"] == 15.0 and result["charging"] is False
    assert result["notable_procs"] == [] and result["recent_shell"] == []


@pytest.mark.parametrize("status,charging", [("Charging", True), ("Full", True), ("Not charging", False)])
def test_local_charging_states(host, tmp_path, status, charging):
    write_host(host, "/sys/class/power_supply/BAT0/capacity", "80")
    write_host(host, "/sys/class/power_supply/BAT0/status", status)
    assert sensor_for(tmp_path)._local()["charging"] is charging


def test_local_failed_probes_become_unknown(host, tmp_path, monkeypatch):
    def broken(*args, **kwargs):
        raise OSError("no permission")

    monkeypatch.setattr(sensors.psutil, "disk_usage", broken)
    monkeypatch.setattr(sensors.psutil, "net_if_stats", broken)
    write_host(host, "/sys/class/power_supply/BAT0/capacity", "not-a-number")
    result = sensor_for(tmp_path)._local()
    assert result["disk_percent"] is None and result["online"] is None
    assert result["cpu_percent"] == 12.5
    assert "battery_pct" not in result and "charging" not in result


def test_local_notable_processes_follow_the_rules(host, tmp_path, monkeypatch):
    class Proc:
        def __init__(self, name, cmdline=(), gone=False):
            self._info = {"name": name, "cmdline": list(cmdline)}
            self._gone = gone

        @property
        def info(self):
            if self._gone:
                raise psutil.NoSuchProcess(1)
            return self._info

    procs = [
        Proc("Steam"),
        Proc("java", ["java", "-jar", "Minecraft.jar"]),
        Proc("java", ["java", "-jar", "Other.jar"]),
        Proc("python3", ["python3", "train.py", "import", "torch"]),
        Proc("nvim"),
        Proc("firefox", ["firefox"]),
        Proc(None),
        Proc("gone", gone=True),
    ]
    monkeypatch.setattr(sensors.psutil, "process_iter", lambda *args, **kwargs: iter(procs))
    sensor = sensor_for(tmp_path)
    sensor._gpu = [45.0, None, None]
    assert sensor._local()["notable_procs"] == ["minecraft", "nvim", "python3", "steam"]
    sensor._gpu = [10.0, None, None]
    assert sensor._local()["notable_procs"] == ["minecraft", "nvim", "steam"]


def test_local_shell_history_is_redacted_and_optional(host, tmp_path):
    (tmp_path / "history").write_text(": 1700000000:0;export API_TOKEN=abc123\nls -la\n")
    recent = sensor_for(tmp_path)._local()["recent_shell"]
    assert len(recent) == 2 and recent[1] == "ls -la"
    assert "abc123" not in " ".join(recent)
    assert sensor_for(tmp_path, watch_shell_history=False)._local()["recent_shell"] == []


def test_local_reports_pacman_upgrades_once_per_new_line(host, tmp_path):
    first = "[2026-12-01T10:00] [ALPM] upgraded linux (6.1 -> 6.2)\n"
    write_host(host, "/var/log/pacman.log", first)
    sensor = sensor_for(tmp_path)
    sensor._local()
    assert sensor._new_upgrades == []
    names = ["mesa", "vim", "git", "zsh", "curl", "wget"]
    later = "".join(f"[2026-12-02T10:00] [ALPM] upgraded {name} (1 -> 2)\n" for name in names)
    later += "[2026-12-02T10:00] [ALPM] installed foo\n"
    (host / "var/log/pacman.log").write_text(first + later)
    sensor._local()
    assert sensor._new_upgrades == names
    sensor._local()
    assert sensor._new_upgrades == names


def test_pacman_upgrades_become_one_system_updated_event(host, tmp_path):
    sensor = sensor_for(tmp_path)
    write_host(host, "/var/log/pacman.log", "[t0] [ALPM] upgraded linux (1 -> 2)\n")
    first = sensor._local()
    names = ["a", "b", "c", "d", "e", "f"]
    (host / "var/log/pacman.log").write_text(
        "[t0] [ALPM] upgraded linux (1 -> 2)\n"
        + "".join(f"[t1] [ALPM] upgraded {n} (1 -> 2)\n" for n in names)
    )
    second = SystemSnapshot(1000, **sensor._local())
    events = sensor.detect_events(SystemSnapshot(500, **first), second)
    assert ("system_updated", {"count": 6, "packages": names[:5]}) in events
    assert all(kind != "system_updated" for kind, _ in sensor.detect_events(second, second))


@pytest.mark.parametrize(
    "code,output,expected",
    [(0, b'  {"x": 1}\n', '{"x": 1}'), (2, b"partial", "partial"), (1, b"denied", None), (127, b"", None)],
)
async def test_run_accepts_success_and_partial_exit_codes(monkeypatch, code, output, expected):
    process = AsyncMock()
    process.returncode = code
    process.communicate.return_value = (output, b"")
    spawn = AsyncMock(return_value=process)
    monkeypatch.setattr("shiori.sensors.asyncio.create_subprocess_exec", spawn)
    assert await Sensors(cfg())._run("hyprctl", "-j", "cursorpos") == expected
    assert spawn.await_args.args == ("hyprctl", "-j", "cursorpos")


async def test_run_missing_tool_reports_none(monkeypatch):
    async def missing(*args, **kwargs):
        raise FileNotFoundError(args[0])

    monkeypatch.setattr("shiori.sensors.asyncio.create_subprocess_exec", missing)
    assert await Sensors(cfg())._run("hyprctl", "-j", "activewindow") is None


@pytest.mark.parametrize("raw", ["garbage", "1, 2", "[N/A], 50, 100", "", None])
async def test_unparseable_gpu_output_is_unknown(monkeypatch, tmp_path, raw):
    freeze_clock(monkeypatch, 1000.0)
    sensor = sensor_for(tmp_path)
    quiet(monkeypatch, sensor)
    sensor._run = fake_run({GPU_QUERY: raw})
    snap = await sensor.snapshot()
    assert (snap.gpu_util, snap.gpu_temp, snap.gpu_mem_used_mb) == (None, None, None)


GPU_QUERY = (
    "nvidia-smi",
    "--query-gpu=utilization.gpu,temperature.gpu,memory.used",
    "--format=csv,noheader,nounits",
)
PACMAN = ("pacman", "-Qu")


async def test_gpu_and_package_polls_follow_their_own_schedules(monkeypatch, tmp_path):
    clock = freeze_clock(monkeypatch, 1000.0)
    sensor = sensor_for(tmp_path)
    quiet(monkeypatch, sensor)
    run = fake_run({GPU_QUERY: "37, 61, 2048", PACMAN: "a 1\nb 2"})
    sensor._run = run
    first = await sensor.snapshot()
    assert (first.gpu_util, first.gpu_temp, first.gpu_mem_used_mb, first.pending_updates) == (
        37.0,
        61.0,
        2048.0,
        2,
    )
    clock[0] = 1029.0
    await sensor.snapshot()
    clock[0] = 1030.0
    await sensor.snapshot()
    clock[0] = 22600.0
    await sensor.snapshot()
    assert sum(c == GPU_QUERY for c in run.calls) == 3
    assert sum(c == PACMAN for c in run.calls) == 2


@pytest.mark.parametrize(
    "chips,expected",
    [
        ({"k10temp": [reading("Tctl", 84.0)]}, 84.0),
        ({"coretemp": [reading("Core 0", 61.0), reading("Package id 0", 66.0)]}, 66.0),
        ({"coretemp": [reading("Core 0", 61.0), reading("Core 1", 63.0)]}, 61.0),
        ({"acpitz": [reading("", 48.0)], "coretemp": [reading("Package id 0", 66.0)]}, 66.0),
        ({"nvme": [reading("Composite", 40.0)]}, None),
    ],
)
async def test_temperature_falls_back_to_psutil_sensors(monkeypatch, tmp_path, chips, expected):
    sensor = sensor_for(tmp_path)
    quiet(monkeypatch, sensor)
    monkeypatch.setattr(sensors.psutil, "sensors_temperatures", lambda: chips)
    sensor._run = fake_run({})
    assert (await sensor.snapshot()).cpu_temp == expected


async def test_sensors_json_wins_and_psutil_errors_are_tolerated(monkeypatch, tmp_path):
    sensor = sensor_for(tmp_path)
    quiet(monkeypatch, sensor)
    consulted = []
    monkeypatch.setattr(sensors.psutil, "sensors_temperatures", lambda: consulted.append(1) or {})
    sensor._run = fake_run(
        {("sensors", "-j"): json.dumps({"k10temp-pci-00c3": {"Tctl": {"temp1_input": 77}}})}
    )
    assert (await sensor.snapshot()).cpu_temp == 77
    assert consulted == []

    def broken():
        raise RuntimeError("no sensor bus")

    monkeypatch.setattr(sensors.psutil, "sensors_temperatures", broken)
    sensor._run = fake_run({})
    assert (await sensor.snapshot()).cpu_temp is None


async def test_snapshot_without_hyprland_has_no_window_or_idle(monkeypatch, tmp_path):
    freeze_clock(monkeypatch, 1000.0)
    sensor = sensor_for(tmp_path)
    quiet(monkeypatch, sensor)
    sensor._run = fake_run({})
    snap = await sensor.snapshot()
    assert snap.active_class is None and snap.active_title is None and snap.workspace is None
    assert snap.fullscreen is None and snap.idle_seconds is None and snap.now_playing is None


@pytest.mark.parametrize(
    "status,now_playing", [("Playing", "Boards of Canada — Roygbiv"), ("Paused", None), (None, None)]
)
async def test_snapshot_maps_window_workspace_and_media(monkeypatch, tmp_path, status, now_playing):
    freeze_clock(monkeypatch, 1000.0)
    sensor = sensor_for(tmp_path)
    quiet(monkeypatch, sensor)
    track = None if status is None else f"{status}|Boards of Canada — Roygbiv"
    sensor._run = fake_run(
        {
            ("hyprctl", "-j", "activewindow"): json.dumps(
                {"class": "mpv", "title": "film.mkv", "address": "0x1", "fullscreen": 2}
            ),
            ("hyprctl", "-j", "cursorpos"): '{"x": 5, "y": 6}',
            ("hyprctl", "-j", "activeworkspace"): '{"id": 3}',
            ("playerctl", "metadata", "--format", "{{status}}|{{artist}} — {{title}}"): track,
        }
    )
    snap = await sensor.snapshot()
    assert (snap.active_class, snap.active_title, snap.workspace, snap.fullscreen) == (
        "mpv",
        "film.mkv",
        3,
        True,
    )
    assert snap.now_playing == now_playing


@pytest.mark.parametrize(
    "cls,title,shown",
    [
        ("KeePassXC", "Vault", "(private)"),
        ("kitty", "Bitwarden - unlock", "(private)"),
        ("firefox", "Private Browsing", "(private)"),
        ("kitty", "notes.md - nvim", "notes.md - nvim"),
    ],
)
async def test_privacy_ignore_matches_class_or_title(monkeypatch, tmp_path, cls, title, shown):
    sensor = sensor_for(tmp_path)
    quiet(monkeypatch, sensor)
    sensor._run = fake_run(
        {("hyprctl", "-j", "activewindow"): json.dumps({"class": cls, "title": title, "address": "1"})}
    )
    assert (await sensor.snapshot()).active_title == shown


async def test_privacy_terms_come_from_config(monkeypatch, tmp_path):
    sensor = sensor_for(tmp_path, privacy_ignore=["journal"])
    quiet(monkeypatch, sensor)
    sensor._run = fake_run(
        {("hyprctl", "-j", "activewindow"): json.dumps({"class": "kitty", "title": "my journal"})}
    )
    assert (await sensor.snapshot()).active_title == "(private)"
    sensor._run = fake_run(
        {("hyprctl", "-j", "activewindow"): json.dumps({"class": "kitty", "title": "bitwarden"})}
    )
    assert (await sensor.snapshot()).active_title == "bitwarden"


@pytest.mark.parametrize(
    "field,value,phrase",
    [
        ("cpu_temp", 80, "you feel warm and feverish"),
        ("cpu_temp", 79.9, None),
        ("ram_percent", 86, "your head feels foggy"),
        ("ram_percent", 85, None),
        ("disk_percent", 92, "your room feels cramped"),
        ("disk_percent", 91.9, None),
        ("battery_pct", 15, "you feel hungry"),
        ("battery_pct", 16, None),
        ("charging", True, "charging feels cozy"),
        ("online", False, "your window is shut"),
        ("online", None, None),
        ("uptime_s", 259201, "you feel sleepy after days awake"),
        ("uptime_s", 259200, None),
        ("gpu_util", 81, "his job is humming through you"),
        ("gpu_util", 80, None),
    ],
)
def test_describe_thresholds(field, value, phrase):
    text = Sensors(cfg()).describe_for_her(SystemSnapshot(0, **{field: value}))
    assert text == (phrase or "comfortable, cool")


def test_describe_orders_phrases_and_uses_configured_thresholds(tmp_path):
    sensor = Sensors(cfg())
    assert (
        sensor.describe_for_her(SystemSnapshot(0, cpu_temp=95, charging=True, now_playing="X"))
        == "you feel warm and feverish; charging feels cozy; you hear X"
    )
    custom = sensor_for(tmp_path, disk_low_pct=50, battery_low_pct=40)
    assert (
        custom.describe_for_her(SystemSnapshot(0, disk_percent=60, battery_pct=35))
        == "your room feels cramped; you feel hungry"
    )


def test_cpu_hot_hysteresis_steps():
    sensor = Sensors(cfg())
    temps = [89.9, 90, 82.1, 82, 95]
    snaps = [SystemSnapshot(1000 * (i + 1), cpu_temp=t) for i, t in enumerate(temps)]
    assert feed(sensor, *snaps) == [[], ["cpu_hot"], [], ["cpu_cool"], ["cpu_hot"]]


def test_ram_pressure_hysteresis_steps():
    sensor = Sensors(cfg())
    snaps = [SystemSnapshot(1000 * (i + 1), ram_percent=v) for i, v in enumerate([84, 85, 80, 78, 85])]
    assert feed(sensor, *snaps) == [[], ["ram_high"], [], [], ["ram_high"]]


def test_disk_pressure_hysteresis_steps():
    sensor = Sensors(cfg())
    snaps = [SystemSnapshot(1000 * (i + 1), disk_percent=v) for i, v in enumerate([91, 92, 90, 89, 92])]
    assert feed(sensor, *snaps) == [[], ["disk_low"], [], [], ["disk_low"]]


def test_battery_low_rearms_only_after_recovering_above_twenty():
    sensor = Sensors(cfg())
    snaps = [SystemSnapshot(1000 * (i + 1), battery_pct=v) for i, v in enumerate([16, 15, 18, 21, 14])]
    assert feed(sensor, *snaps) == [[], ["battery_low"], [], [], ["battery_low"]]


def test_charging_and_connectivity_transitions_are_debounced():
    sensor = Sensors(cfg())
    snaps = [
        SystemSnapshot(1000, charging=False, online=True),
        SystemSnapshot(1100, charging=True, online=False),
        SystemSnapshot(1110, charging=False, online=True),
        SystemSnapshot(1115, charging=True, online=False),
    ]
    assert feed(sensor, *snaps)[1:] == [["charging_started", "offline"], ["charging_stopped", "online"], []]


def test_user_idle_and_return_use_configured_minutes(tmp_path):
    sensor = sensor_for(tmp_path, idle_minutes=1)
    snaps = [
        SystemSnapshot(1000, idle_seconds=59),
        SystemSnapshot(1100, idle_seconds=60),
        SystemSnapshot(1200, idle_seconds=61),
        SystemSnapshot(1300, idle_seconds=59),
    ]
    assert feed(sensor, *snaps) == [[], ["user_idle"], [], ["user_back"]]
    back = sensor_for(tmp_path, idle_minutes=1)
    back.detect_events(None, snaps[0])
    events = dict(back.detect_events(snaps[2], snaps[3]))
    assert events["user_back"] == {"away_seconds": 61}


def test_music_change_reports_the_new_track_only():
    sensor = Sensors(cfg())
    snaps = [
        SystemSnapshot(1000),
        SystemSnapshot(1100, now_playing="A — X"),
        SystemSnapshot(1200, now_playing="A — X"),
        SystemSnapshot(1300, now_playing=None),
    ]
    assert feed(sensor, *snaps) == [[], ["music_changed"], [], []]


def test_update_backlog_is_announced_once_per_six_hours():
    sensor = Sensors(cfg())
    counts = [49, 50, 60, 49, 50]
    snaps = [SystemSnapshot(1000 + 100 * i, pending_updates=n) for i, n in enumerate(counts)]
    assert feed(sensor, *snaps) == [[], ["updates_available"], [], [], []]


def test_app_opened_when_first_seen_and_again_after_six_hours_away():
    sensor = Sensors(cfg())
    snaps = [
        SystemSnapshot(1000, active_class="kitty", idle_seconds=0),
        SystemSnapshot(1100, active_class="kitty", idle_seconds=0),
        SystemSnapshot(1200, active_class=None, idle_seconds=0),
        SystemSnapshot(1100 + 21600, active_class="kitty", idle_seconds=0),
    ]
    assert feed(sensor, *snaps) == [["app_opened"], [], [], ["app_opened"]]


def test_long_session_fires_once_per_category_run():
    sensor = Sensors(cfg())
    coding = {"active_class": "kitty", "active_title": "nvim", "idle_seconds": 0}
    video = {"active_class": "firefox", "active_title": "Cool video - YouTube", "idle_seconds": 0}
    snaps = [
        SystemSnapshot(1000, **coding),
        SystemSnapshot(11800, **coding),
        SystemSnapshot(11900, **coding),
        SystemSnapshot(12000, **video),
        SystemSnapshot(22800, **video),
    ]
    payloads = []
    prev = None
    for snap in snaps:
        payloads.append([data for kind, data in sensor.detect_events(prev, snap) if kind == "long_session"])
        prev = snap
    assert payloads == [[], [{"category": "coding"}], [], [], [{"category": "YouTube"}]]


def test_game_start_fires_for_each_new_game_process():
    sensor = Sensors(cfg())
    snaps = [
        SystemSnapshot(500),
        SystemSnapshot(1000, notable_procs=["steam"]),
        SystemSnapshot(2000, notable_procs=["steam", "minecraft"]),
        SystemSnapshot(3000, notable_procs=["steam", "minecraft", "nvim"]),
        SystemSnapshot(4000, notable_procs=["nvim"]),
    ]
    assert feed(sensor, *snaps) == [[], ["game_started"], ["game_started"], [], []]


def test_late_night_notice_once_per_local_day():
    sensor = Sensors(cfg())

    def at(day, hour, minute, idle):
        return SystemSnapshot(datetime(2026, 12, day, hour, minute).timestamp(), idle_seconds=idle)

    snaps = [
        at(3, 1, 59, 5),
        at(3, 2, 0, 5),
        at(3, 3, 0, 5),
        at(3, 3, 30, 90),
        at(4, 2, 0, 5),
        at(4, 5, 0, 5),
    ]
    assert ["late_night" in step for step in feed(sensor, *snaps)] == [False, True, False, False, True, False]


def test_to_wire_adds_short_aliases_and_hides_history():
    snap = SystemSnapshot(
        1.0,
        cpu_percent=12.5,
        ram_percent=40.0,
        gpu_util=None,
        battery_pct=77.0,
        recent_shell=["secret"],
        notable_procs=["steam"],
    )
    wire = to_wire(snap)
    assert (wire["cpu"], wire["ram"], wire["gpu"], wire["battery"]) == (12.5, 40.0, None, 77.0)
    assert wire["cpu_percent"] == 12.5 and wire["notable_procs"] == ["steam"]
    assert "recent_shell" not in wire
    assert Sensors(cfg()).to_wire(snap) == wire
    assert snap.recent_shell == ["secret"]
    json.dumps(wire)


def test_game_already_running_when_the_daemon_starts_is_not_announced():
    sensor = Sensors(cfg())
    snaps = [
        SystemSnapshot(1000, notable_procs=["steam"]),
        SystemSnapshot(1100, notable_procs=["steam"]),
        SystemSnapshot(1200, notable_procs=["steam", "minecraft"]),
    ]
    assert feed(sensor, *snaps) == [[], [], ["game_started"]]
