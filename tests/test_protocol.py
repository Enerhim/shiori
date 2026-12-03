import asyncio
import json

import pytest

from shiori.protocol import MAX_LINE, Client, encode, msg_to_wire, read_obj


@pytest.mark.asyncio
async def test_real_socket_round_trip_and_rid_routing(tmp_path):
    async def handler(reader, writer):
        try:
            while (request := await read_obj(reader)) is not None:
                writer.write(encode({"ev": "typing", "on": True}))
                writer.write(encode({"ev": request["op"], "rid": request["rid"], "text": "雪 ☕"}))
                await writer.drain()
        finally:
            writer.close()
            await writer.wait_closed()

    path = tmp_path / "socket"
    server = await asyncio.start_unix_server(handler, path, limit=MAX_LINE)
    client = await Client().connect(path)
    try:
        first, second = await asyncio.gather(client.request("one"), client.request("two"))
        assert first["ev"] == "one" and second["ev"] == "two"
        assert first["text"] == "雪 ☕"
        events = client.events()
        assert (await anext(events))["ev"] == "typing"
        assert (await anext(events))["ev"] == "typing"
        await events.aclose()
    finally:
        await client.close()
        server.close()
        await server.wait_closed()


@pytest.mark.asyncio
async def test_reconnect_replays_hello_but_not_mutations(tmp_path):
    connections = 0
    reconnected = asyncio.Event()
    release = asyncio.Event()
    received = []

    async def handler(reader, writer):
        nonlocal connections
        connections += 1
        number = connections
        try:
            request = await read_obj(reader)
            received.append(request)
            writer.write(encode({"ev": "welcome", "rid": request.get("rid")}))
            await writer.drain()
            if number == 1:
                return
            reconnected.set()
            await release.wait()
        finally:
            writer.close()
            await writer.wait_closed()

    path = tmp_path / "socket"
    server = await asyncio.start_unix_server(handler, path, limit=MAX_LINE)
    client = await Client(path).connect()
    try:
        assert (await client.request("hello", client="tui"))["ev"] == "welcome"
        await asyncio.wait_for(reconnected.wait(), 3)
        assert len(received) == 2
        assert received[1] == {"op": "hello", "client": "tui"}
    finally:
        release.set()
        await client.close()
        server.close()
        await server.wait_closed()


@pytest.mark.asyncio
@pytest.mark.parametrize("frame", [b"[]\n", b"garbage\n", b'{"x":1}', b"\xff\n"])
async def test_invalid_frames_are_rejected(frame):
    reader = asyncio.StreamReader(limit=MAX_LINE)
    reader.feed_data(frame)
    reader.feed_eof()
    with pytest.raises((ValueError, UnicodeError)):
        await read_obj(reader)


@pytest.mark.asyncio
async def test_eof_and_large_frame():
    reader = asyncio.StreamReader(limit=MAX_LINE)
    reader.feed_eof()
    assert await read_obj(reader) is None
    payload = {"text": "x" * 100_000}
    reader = asyncio.StreamReader(limit=MAX_LINE)
    reader.feed_data(encode(payload))
    assert await read_obj(reader) == payload
    with pytest.raises(ValueError):
        encode({"text": "x" * MAX_LINE})
    reader = asyncio.StreamReader(limit=MAX_LINE)
    reader.feed_data(b"x" * (MAX_LINE + 1) + b"\n")
    with pytest.raises(ValueError):
        await read_obj(reader)


def test_wire_fields_do_not_leak_internal_metadata(tmp_path):
    path = tmp_path / "p.png"
    path.touch()
    result = msg_to_wire(
        {
            "id": 7,
            "ts": 10,
            "role": "her",
            "text": "hi",
            "meta": {"private": 1},
            "seen": 1,
            "image_id": 5,
            "image_path": str(path),
            "image_spice": 2,
        }
    )
    assert result == {
        "id": 7,
        "ts": 10,
        "role": "her",
        "text": "hi",
        "kind": "chat",
        "seen": True,
        "image": {"id": 5, "path": str(path), "spice": 2},
    }
    assert json.loads(encode(result)) == result


def test_encode_sanitizes_nested_nonfinite_floats_without_mutating_input():
    payload = {
        "system": {"temperature": float("nan"), "load": float("inf")},
        "values": [-float("inf"), 1.25, (float("nan"), 3)],
    }
    assert json.loads(encode(payload)) == {
        "system": {"temperature": None, "load": None},
        "values": [None, 1.25, [None, 3]],
    }
    assert payload["system"]["load"] == float("inf")
