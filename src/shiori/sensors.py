"""Cheap, failure-tolerant local machine observations."""

from __future__ import annotations

import asyncio
import json
import logging
import re
import time
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

import psutil

from .activity import category_for
from .idle import WaylandIdleMonitor

log = logging.getLogger("shiori.sensors")


@dataclass
class SystemSnapshot:
    ts: float
    active_class: str | None = None
    active_title: str | None = None
    workspace: str | int | None = None
    fullscreen: bool | None = None
    idle_seconds: float | None = None
    cpu_percent: float | None = None
    cpu_temp: float | None = None
    gpu_util: float | None = None
    gpu_temp: float | None = None
    gpu_mem_used_mb: float | None = None
    ram_percent: float | None = None
    swap_percent: float | None = None
    disk_percent: float | None = None
    battery_pct: float | None = None
    charging: bool | None = None
    online: bool | None = None
    uptime_s: float | None = None
    now_playing: str | None = None
    notable_procs: list[str] = field(default_factory=list)
    pending_updates: int | None = None
    recent_shell: list[str] = field(default_factory=list)


def parse_json(raw: str | None) -> dict:
    try:
        value = json.loads(raw or "{}")
        return value if isinstance(value, dict) else {}
    except (ValueError, TypeError):
        return {}


def parse_temperature(raw: str | None) -> float | None:
    data = parse_json(raw)
    choices = []
    for chip, features in data.items():
        if not isinstance(features, dict):
            continue
        for feature, values in features.items():
            if not isinstance(values, dict):
                continue
            rank = (
                0
                if "k10temp" in chip and "Tctl" in feature
                else 1
                if "coretemp" in chip and "Package" in feature
                else 2
                if "acpitz" in chip
                else 9
            )
            for key, value in values.items():
                if rank < 9 and key.endswith("_input") and isinstance(value, (int, float)):
                    choices.append((rank, float(value)))
    return min(choices)[1] if choices else None


def parse_history(raw: str) -> list[str]:
    commands = []
    for line in raw.splitlines()[-5:]:
        line = re.sub(r"^: \d+:\d+;", "", line).strip()
        value = r"""(?:"[^"\n]*"|'[^'\n]*'|\S+)"""
        line = re.sub(
            r"(?i)((?:export\s+)?[\w]*(?:key|token|password|secret)[\w]*\s*=\s*)" + value,
            r"\1[redacted]",
            line,
        )
        line = re.sub(r"(?i)(--?(?:password|token|api-key|secret)(?:=|\s+))" + value, r"\1[redacted]", line)
        line = re.sub(r"(?<!\S)(-p)(?:\s+)?" + value, r"\1[redacted]", line)
        line = re.sub(r"(?i)(https?://)[^/\s@]+@", r"\1[redacted]@", line)
        line = re.sub(r"(?i)(authorization\s*:\s*)(?:bearer|basic)\s+[^\s\"\']+", r"\1[redacted]", line)
        line = re.sub(r"""(?<![^\s\"'])(?:[A-Za-z0-9_+=-]{32,})(?![^\s\"'])""", "[redacted]", line)
        if line:
            commands.append(line[:300])
    return commands


def parse_upgrades(raw: str) -> list[str]:
    return re.findall(r"\[ALPM\] upgraded (\S+)", raw)


def _tail(path: Path, limit: int = 32768) -> str:
    try:
        with path.open("rb") as stream:
            stream.seek(0, 2)
            stream.seek(max(0, stream.tell() - limit))
            return stream.read().decode("utf-8", errors="replace")
    except OSError:
        return ""


class Sensors:
    def __init__(self, cfg: Any) -> None:
        self.cfg = cfg
        self.idle = WaylandIdleMonitor()
        self._identity: Any = None
        self._active_since: float | None = None
        self._gpu_ts = self._updates_ts = float("-inf")
        self._gpu: list[float] | list[None] = [None, None, None]
        self._updates: int | None = None
        self.last_fired: dict[str, float] = {}
        self._seen_apps: dict[str, float] = {}
        self._flags: dict[str, bool] = {}
        self._category = None
        self._category_since = 0.0
        self._session_fired = False
        self._night = ""
        self._pacman_lines: list[str] | None = None
        self._new_upgrades: list[str] = []

    async def _run(self, *args: str) -> str | None:
        proc = None
        try:
            async with asyncio.timeout(3):
                proc = await asyncio.create_subprocess_exec(
                    *args, stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.DEVNULL
                )
                out, _ = await proc.communicate()
                raw = out.decode(errors="replace").strip()
                if proc.returncode == 1 and args == ("pacman", "-Qu") and not raw:
                    return ""
                return raw if proc.returncode in (0, 2) else None
        except (OSError, TimeoutError):
            if proc and proc.returncode is None:
                proc.kill()
                await proc.wait()
            return None

    def _local(self) -> dict:
        result = {}
        probes = {
            "cpu_percent": lambda: psutil.cpu_percent(),
            "ram_percent": lambda: psutil.virtual_memory().percent,
            "swap_percent": lambda: psutil.swap_memory().percent,
            "disk_percent": lambda: psutil.disk_usage("/").percent,
            "uptime_s": lambda: time.time() - psutil.boot_time(),
            "online": lambda: any(v.isup for k, v in psutil.net_if_stats().items() if k != "lo"),
        }
        for key, probe in probes.items():
            try:
                result[key] = probe()
            except Exception:
                result[key] = None
        try:
            result["battery_pct"] = float(Path("/sys/class/power_supply/BAT0/capacity").read_text())
            result["charging"] = Path("/sys/class/power_supply/BAT0/status").read_text().strip() in (
                "Charging",
                "Full",
            )
        except (OSError, ValueError):
            pass
        names = set()
        for proc in psutil.process_iter(["name", "cmdline"]):
            try:
                name = (proc.info["name"] or "").lower()
                cmd = " ".join(proc.info["cmdline"] or []).lower()
                if (
                    name
                    in (
                        "steam",
                        "minecraft",
                        "wine",
                        "lutris",
                        "heroic",
                        "godot",
                        "cargo",
                        "rustc",
                        "nvcc",
                        "make",
                        "cmake",
                        "mpv",
                        "vlc",
                        "spotify",
                        "discord",
                        "vesktop",
                        "telegram",
                        "zoom",
                        "whatsapp",
                        "nvim",
                        "code",
                        "zed",
                    )
                    or (name == "java" and "minecraft" in cmd)
                    or ("python" in name and "torch" in cmd and (self._gpu[0] or 0) > 30)
                ):
                    names.add("minecraft" if name == "java" else name)
            except (psutil.Error, OSError):
                continue
        result["notable_procs"] = sorted(names)
        result["recent_shell"] = (
            parse_history(_tail(Path(self.cfg["sensors"]["shell_history_file"]).expanduser()))
            if self.cfg["sensors"]["watch_shell_history"]
            else []
        )
        lines = _tail(Path("/var/log/pacman.log")).splitlines()
        if self._pacman_lines is not None:
            # Find the last old line, preserving duplicate upgrade records.
            old_last = self._pacman_lines[-1] if self._pacman_lines else None
            index = next((i for i in range(len(lines) - 1, -1, -1) if lines[i] == old_last), -1)
            self._new_upgrades.extend(parse_upgrades("\n".join(lines[index + 1 :])))
        self._pacman_lines = lines
        return result

    async def snapshot(self) -> SystemSnapshot:
        now = time.time()
        window, cursor, workspace, temperatures, track = await asyncio.gather(
            self._run("hyprctl", "-j", "activewindow"),
            self._run("hyprctl", "-j", "cursorpos"),
            self._run("hyprctl", "-j", "activeworkspace"),
            self._run("sensors", "-j"),
            self._run("playerctl", "metadata", "--format", "{{status}}|{{artist}} — {{title}}"),
        )
        if now - self._gpu_ts >= 30:
            self._gpu_ts = now
            raw = await self._run(
                "nvidia-smi",
                "--query-gpu=utilization.gpu,temperature.gpu,memory.used",
                "--format=csv,noheader,nounits",
            )
            try:
                self._gpu = [float(x.strip()) for x in (raw or "").splitlines()[0].split(",")][:3]
                if len(self._gpu) != 3:
                    raise ValueError
            except (ValueError, IndexError):
                self._gpu = [None, None, None]
        if now - self._updates_ts >= 21600:
            self._updates_ts = now
            raw = await self._run("pacman", "-Qu")
            self._updates = len(raw.splitlines()) if raw is not None else None
        w, c, ws = parse_json(window), parse_json(cursor), parse_json(workspace)
        local = await asyncio.to_thread(self._local)
        # Cursor-only idleness misses keyboard work in a stationary terminal.
        # Title changes and shell progress are evidence of activity too.
        identity = (
            w.get("address"),
            w.get("title"),
            c.get("x"),
            c.get("y"),
            tuple(local.get("recent_shell", [])),
        )
        idle = None
        if window is not None and cursor is not None and c:
            if identity != self._identity or self._active_since is None:
                self._active_since = now
            idle = now - self._active_since
            self._identity = identity
        input_idle = self.idle.seconds()
        if input_idle is not None:
            idle = input_idle
        title = w.get("title")
        if any(
            x.lower() in f"{w.get('class', '')} {title or ''}".lower()
            for x in self.cfg["sensors"]["privacy_ignore"]
        ):
            title = "(private)"
        temp = parse_temperature(temperatures)
        if temp is None:
            try:
                fallback = await asyncio.to_thread(psutil.sensors_temperatures)
                for chip in ("k10temp", "coretemp", "acpitz"):
                    if fallback.get(chip):
                        temp = next(
                            (v.current for v in fallback[chip] if v.label in ("Tctl", "Package id 0")),
                            fallback[chip][0].current,
                        )
                        break
            except Exception:
                pass
        return SystemSnapshot(
            now,
            w.get("class"),
            title,
            ws.get("name", ws.get("id")),
            bool(w.get("fullscreen")) if w else None,
            idle,
            cpu_temp=temp,
            gpu_util=self._gpu[0],
            gpu_temp=self._gpu[1],
            gpu_mem_used_mb=self._gpu[2],
            pending_updates=self._updates,
            now_playing=track.split("|", 1)[1] if track and track.startswith("Playing|") else None,
            **local,
        )

    def describe_for_her(self, snap: SystemSnapshot) -> str:
        parts = []
        for condition, phrase in [
            ((snap.cpu_temp or 0) >= 80, "you feel warm and feverish"),
            ((snap.ram_percent or 0) > 85, "your head feels foggy"),
            ((snap.disk_percent or 0) >= self.cfg["sensors"]["disk_low_pct"], "your room feels cramped"),
            (
                snap.battery_pct is not None and snap.battery_pct <= self.cfg["sensors"]["battery_low_pct"],
                "you feel hungry",
            ),
            (snap.charging, "charging feels cozy"),
            (snap.online is False, "your window is shut"),
            ((snap.uptime_s or 0) > 259200, "you feel sleepy after days awake"),
            ((snap.gpu_util or 0) > 80, "his job is humming through you"),
        ]:
            if condition:
                parts.append(phrase)
        if snap.now_playing:
            parts.append(f"you hear {snap.now_playing}")
        return "; ".join(parts) if parts else "comfortable, cool"

    def detect_events(self, prev: SystemSnapshot | None, cur: SystemSnapshot) -> list[tuple[str, dict]]:
        events: list[tuple[str, dict]] = []

        def fire(kind: str, data: dict | None = None, cooldown: float = 300) -> None:
            if cur.ts - self.last_fired.get(kind, float("-inf")) >= cooldown:
                events.append((kind, data or {}))
                self.last_fired[kind] = cur.ts

        for key, value, high, low, kind in [
            (
                "hot",
                cur.cpu_temp,
                self.cfg["sensors"]["cpu_hot_c"],
                self.cfg["sensors"]["cpu_hot_c"] - 8,
                "cpu_hot",
            ),
            ("ram", cur.ram_percent, 85, 78, "ram_high"),
            (
                "disk",
                cur.disk_percent,
                self.cfg["sensors"]["disk_low_pct"],
                self.cfg["sensors"]["disk_low_pct"] - 3,
                "disk_low",
            ),
        ]:
            if value is None:
                continue
            was = self._flags.get(key, False)
            if value >= high and not was:
                self._flags[key] = True
                fire(kind)
            elif value <= low and was:
                self._flags[key] = False
                if key == "hot":
                    fire("cpu_cool")
        if cur.battery_pct is not None:
            if cur.battery_pct <= self.cfg["sensors"]["battery_low_pct"] and not self._flags.get("battery"):
                fire("battery_low")
                self._flags["battery"] = True
            elif cur.battery_pct > self.cfg["sensors"]["battery_low_pct"] + 5:
                self._flags["battery"] = False
        if prev:
            for field_name, yes, no in [
                ("charging", "charging_started", "charging_stopped"),
                ("online", "online", "offline"),
            ]:
                old, new = getattr(prev, field_name), getattr(cur, field_name)
                if old is not None and new is not None and old != new:
                    fire(yes if new else no, cooldown=30)
            cutoff = self.cfg["sensors"]["idle_minutes"] * 60
            if prev.idle_seconds is not None and cur.idle_seconds is not None:
                if prev.idle_seconds < cutoff <= cur.idle_seconds:
                    fire("user_idle", {"away_seconds": cur.idle_seconds}, 0)
                if prev.idle_seconds >= cutoff > cur.idle_seconds:
                    fire("user_back", {"away_seconds": prev.idle_seconds}, 0)
            if cur.now_playing and cur.now_playing != prev.now_playing:
                fire("music_changed", {"track": cur.now_playing})
            if (cur.pending_updates or 0) >= 50 > (prev.pending_updates or 0):
                fire("updates_available", {"count": cur.pending_updates}, 21600)
        app = cur.active_class
        if app and cur.ts - self._seen_apps.get(app, float("-inf")) >= 21600:
            fire("app_opened", {"app": app}, 0)
        if app:
            self._seen_apps[app] = cur.ts
        cat = category_for(app, cur.active_title)
        if cat != self._category or (
            cur.idle_seconds is None or cur.idle_seconds >= self.cfg["sensors"]["idle_minutes"] * 60
        ):
            self._category, self._category_since, self._session_fired = cat, cur.ts, False
        elif cur.ts - self._category_since >= 10800 and not self._session_fired:
            fire("long_session", {"category": cat}, 0)
            self._session_fired = True
        games = {"steam", "minecraft", "wine", "lutris", "heroic", "godot"}
        # The first snapshot is only a baseline: a game already open when the daemon starts is not news.
        if prev is not None and (set(cur.notable_procs) & games) - (set(prev.notable_procs) & games):
            fire("game_started")
        local = datetime.fromtimestamp(cur.ts)
        if (
            2 <= local.hour < 5
            and cur.idle_seconds is not None
            and cur.idle_seconds < 60
            and self._night != local.date().isoformat()
        ):
            fire("late_night", cooldown=0)
            self._night = local.date().isoformat()
        if self._new_upgrades:
            fire("system_updated", {"count": len(self._new_upgrades), "packages": self._new_upgrades[:5]}, 0)
            self._new_upgrades.clear()
        return events

    def to_wire(self, snap: SystemSnapshot) -> dict:
        return to_wire(snap)


def to_wire(snap: SystemSnapshot) -> dict:
    """Public TUI fields; never include command history."""
    result = asdict(snap)
    result.pop("recent_shell")
    result.update(cpu=snap.cpu_percent, ram=snap.ram_percent, gpu=snap.gpu_util, battery=snap.battery_pct)
    return result
