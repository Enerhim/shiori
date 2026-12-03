import asyncio
import contextlib
import logging
import struct
import time
from pathlib import Path
from unittest.mock import AsyncMock

import pytest

from shiori.idle import WaylandIdleMonitor, _frame, _message, _string, _uint


@pytest.mark.parametrize("version,opcode", [(1, 1), (2, 2)])
async def test_real_socket_idle_and_resume_without_any_cursor_change(tmp_path, version, opcode):
    path = tmp_path / "wayland"
    observed = asyncio.Event()
    resumed = asyncio.Event()
    monitor = WaylandIdleMonitor()
    clients = []
    tasks = []

    async def serve(reader, writer):
        clients.append(writer)
        tasks.append(asyncio.current_task())
        try:
            assert await _frame(reader) == (1, 1, _uint(2))
            assert await _frame(reader) == (1, 0, _uint(3))
            writer.write(_message(2, 0, _uint(10) + _string("wl_seat") + _uint(8)))
            writer.write(_message(2, 0, _uint(11) + _string("ext_idle_notifier_v1") + _uint(version)))
            writer.write(_message(3, 0, _uint(1)))
            await writer.drain()
            for _ in range(2):
                obj, op, _data = await _frame(reader)
                assert (obj, op) == (2, 0)
            assert await _frame(reader) == (4, opcode, _uint(6) + _uint(1000) + _uint(5))
            writer.write(_message(6, 0))
            await writer.drain()
            observed.set()
            await resumed.wait()
            writer.write(_message(6, 1))
            await writer.drain()
            await reader.read()
        finally:
            writer.close()
            await writer.wait_closed()

    server = await asyncio.start_unix_server(serve, path)
    task = asyncio.create_task(monitor._session(path))
    try:
        await asyncio.wait_for(observed.wait(), 1)
        await asyncio.sleep(0.01)
        assert monitor.seconds() >= 1
        resumed.set()
        await asyncio.sleep(0.01)
        assert monitor.seconds() == 0
    finally:
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)
        for writer in clients:
            writer.close()
        await asyncio.gather(*tasks)
        server.close()
        await server.wait_closed()
    assert monitor.seconds() is None


async def test_input_idle_overrides_stationary_window_estimate(monkeypatch):
    import copy

    from shiori.config import DEFAULTS, Config
    from shiori.sensors import Sensors

    sensor = Sensors(Config(copy.deepcopy(DEFAULTS)))
    sensor._local = dict
    sensor._run = AsyncMock(return_value=None)
    monkeypatch.setattr("shiori.sensors.psutil.sensors_temperatures", dict)
    sensor.idle.ready = True
    assert (await sensor.snapshot()).idle_seconds == 0
    sensor.idle._idled_at = __import__("time").monotonic() - 500
    assert (await sensor.snapshot()).idle_seconds >= 500


GLOBALS = [(10, "wl_seat", 8), (11, "ext_idle_notifier_v1", 1)]


@contextlib.asynccontextmanager
async def _compositor(path, handler):
    """Serve one fake compositor on a unix socket and close every client when the block exits."""
    writers = []

    async def serve(reader, writer):
        writers.append(writer)
        with contextlib.suppress(asyncio.IncompleteReadError, ConnectionError):
            await handler(reader, writer)

    server = await asyncio.start_unix_server(serve, path)
    try:
        yield path
    finally:
        for writer in writers:
            writer.close()
        server.close()
        await server.wait_closed()


async def _announce(reader, writer, globals_, received, error=False):
    """Compositor side of discovery: record the two client requests, then advertise globals and sync."""
    received.append(await _frame(reader))
    received.append(await _frame(reader))
    if error:
        writer.write(_message(1, 0, _uint(3) + _uint(0) + _string("rejected")))
    for name, interface, version in globals_:
        writer.write(_message(2, 0, _uint(name) + _string(interface) + _uint(version)))
    writer.write(_message(3, 0, _uint(1)))
    await writer.drain()


async def _read_binds(reader, received):
    for _ in range(3):
        received.append(await _frame(reader))


async def _until(condition, limit=1.0):
    loop = asyncio.get_running_loop()
    deadline = loop.time() + limit
    while not condition():
        assert loop.time() < deadline, "condition never became true"
        await asyncio.sleep(0.005)


async def test_frame_round_trip_and_size_validation():
    reader = asyncio.StreamReader()
    reader.feed_data(_message(7, 3, _uint(42)))
    assert await _frame(reader) == (7, 3, _uint(42))
    for size in (4, 10):
        bad = asyncio.StreamReader()
        bad.feed_data(struct.pack("=II", 1, size << 16))
        with pytest.raises(ValueError, match="invalid Wayland frame"):
            await _frame(bad)


async def test_discovery_rejection_is_reported_and_state_stays_clear(tmp_path):
    received = []

    async def handler(reader, writer):
        await _announce(reader, writer, GLOBALS, received, error=True)
        await reader.read()

    async with _compositor(tmp_path / "wayland", handler) as path:
        monitor = WaylandIdleMonitor()
        with pytest.raises(RuntimeError, match="rejected idle discovery"):
            await monitor._session(path)
        assert monitor.ready is False
        assert monitor.seconds() is None
    assert received[:2] == [(1, 1, _uint(2)), (1, 0, _uint(3))]


@pytest.mark.parametrize("globals_", [[(10, "wl_seat", 8)], [(11, "ext_idle_notifier_v1", 1)], []])
async def test_session_needs_both_seat_and_idle_notifier(tmp_path, globals_):
    async def handler(reader, writer):
        await _announce(reader, writer, globals_, [])
        await reader.read()

    async with _compositor(tmp_path / "wayland", handler) as path:
        monitor = WaylandIdleMonitor()
        with pytest.raises(RuntimeError, match="no ext-idle-notify support"):
            await monitor._session(path)
        assert monitor.ready is False


async def test_notifier_is_bound_at_most_version_two_and_inhibitors_ignored(tmp_path):
    received = []

    async def handler(reader, writer):
        await _announce(reader, writer, [(10, "wl_seat", 8), (11, "ext_idle_notifier_v1", 3)], received)
        await _read_binds(reader, received)
        writer.write(_message(6, 0))
        await writer.drain()
        await reader.read()

    async with _compositor(tmp_path / "wayland", handler) as path:
        monitor = WaylandIdleMonitor()
        task = asyncio.create_task(monitor._session(path))
        try:
            await _until(lambda: (monitor.seconds() or 0) >= 1)
        finally:
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)
    assert received[2:] == [
        (2, 0, _uint(11) + _string("ext_idle_notifier_v1") + _uint(2) + _uint(4)),
        (2, 0, _uint(10) + _string("wl_seat") + _uint(1) + _uint(5)),
        (4, 2, _uint(6) + _uint(1000) + _uint(5)),
    ]


async def test_error_after_ready_clears_idle_state(tmp_path):
    async def handler(reader, writer):
        await _announce(reader, writer, GLOBALS, [])
        await _read_binds(reader, [])
        writer.write(_message(6, 0))
        writer.write(_message(1, 0, _uint(6) + _uint(1) + _string("bad notification")))
        await writer.drain()
        await reader.read()

    async with _compositor(tmp_path / "wayland", handler) as path:
        monitor = WaylandIdleMonitor()
        with pytest.raises(RuntimeError, match="rejected idle notification"):
            await monitor._session(path)
        assert monitor.ready is False
        assert monitor.seconds() is None


@pytest.mark.parametrize("removed", [10, 11])
async def test_removing_seat_or_notifier_global_stops_session(tmp_path, removed):
    async def handler(reader, writer):
        await _announce(reader, writer, GLOBALS, [])
        await _read_binds(reader, [])
        writer.write(_message(2, 1, _uint(removed)))
        await writer.drain()
        await reader.read()

    async with _compositor(tmp_path / "wayland", handler) as path:
        monitor = WaylandIdleMonitor()
        with pytest.raises(RuntimeError, match="idle global disappeared"):
            await monitor._session(path)
        assert monitor.ready is False


async def test_unrelated_global_removal_keeps_monitoring(tmp_path):
    async def handler(reader, writer):
        await _announce(reader, writer, GLOBALS, [])
        await _read_binds(reader, [])
        writer.write(_message(2, 1, _uint(99)))
        writer.write(_message(6, 0))
        await writer.drain()
        await reader.read()

    async with _compositor(tmp_path / "wayland", handler) as path:
        monitor = WaylandIdleMonitor()
        task = asyncio.create_task(monitor._session(path))
        try:
            await _until(lambda: (monitor.seconds() or 0) >= 1)
            assert not task.done()
        finally:
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)


def test_seconds_is_unknown_until_ready_and_never_negative():
    monitor = WaylandIdleMonitor()
    assert monitor.seconds() is None
    monitor.ready = True
    assert monitor.seconds() == 0.0
    monitor._idled_at = time.monotonic() + 100
    assert monitor.seconds() == 0


async def test_run_without_display_logs_and_retries_after_a_minute(monkeypatch, caplog):
    monkeypatch.delenv("WAYLAND_DISPLAY", raising=False)
    sleeps = []

    async def stop_at_first_pause(seconds):
        sleeps.append(seconds)
        raise asyncio.CancelledError

    monkeypatch.setattr("shiori.idle.asyncio.sleep", stop_at_first_pause)
    with caplog.at_level(logging.WARNING, logger="shiori.idle"):
        with pytest.raises(asyncio.CancelledError):
            await WaylandIdleMonitor().run()
    assert sleeps == [60]
    assert "Wayland idle unavailable" in caplog.text
    assert "WAYLAND_DISPLAY is unset" in caplog.text


async def test_run_resolves_relative_display_and_survives_session_errors(monkeypatch, tmp_path, caplog):
    monkeypatch.setenv("WAYLAND_DISPLAY", "wayland-7")
    monkeypatch.setenv("XDG_RUNTIME_DIR", str(tmp_path))
    monitor = WaylandIdleMonitor()
    seen, sleeps = [], []

    async def session(path):
        seen.append(path)
        if len(seen) == 1:
            raise OSError("socket vanished")

    async def pause(seconds):
        sleeps.append(seconds)
        if len(sleeps) == 1:
            monkeypatch.setenv("WAYLAND_DISPLAY", str(tmp_path / "absolute"))
        else:
            raise asyncio.CancelledError

    monitor._session = session
    monkeypatch.setattr("shiori.idle.asyncio.sleep", pause)
    with caplog.at_level(logging.WARNING, logger="shiori.idle"):
        with pytest.raises(asyncio.CancelledError):
            await monitor.run()
    assert seen == [tmp_path / "wayland-7", tmp_path / "absolute"]
    assert sleeps == [60, 60]
    assert "socket vanished" in caplog.text


async def test_relative_display_defaults_to_user_runtime_dir(monkeypatch):
    monkeypatch.setenv("WAYLAND_DISPLAY", "wayland-1")
    monkeypatch.delenv("XDG_RUNTIME_DIR", raising=False)
    monkeypatch.setattr("shiori.idle.os.getuid", lambda: 4242)
    seen = []
    monitor = WaylandIdleMonitor()

    async def session(path):
        seen.append(path)
        raise asyncio.CancelledError

    monitor._session = session
    with pytest.raises(asyncio.CancelledError):
        await monitor.run()
    assert seen == [Path("/run/user/4242/wayland-1")]


async def test_run_warns_once_while_idle_stays_unavailable(monkeypatch, caplog):
    # X11 and headless machines never get Wayland idle; a warning every minute would flood the log.
    monkeypatch.delenv("WAYLAND_DISPLAY", raising=False)
    sleeps = []

    async def pause(seconds):
        sleeps.append(seconds)
        if len(sleeps) == 5:
            raise asyncio.CancelledError

    monkeypatch.setattr("shiori.idle.asyncio.sleep", pause)
    with caplog.at_level(logging.WARNING, logger="shiori.idle"):
        with pytest.raises(asyncio.CancelledError):
            await WaylandIdleMonitor().run()
    assert len(sleeps) == 5
    assert [r.levelno for r in caplog.records] == [logging.WARNING]
