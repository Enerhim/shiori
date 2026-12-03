import base64
import copy
from types import SimpleNamespace
from unittest.mock import AsyncMock

import httpx
import pytest

from shiori.config import DEFAULTS, Config
from shiori.llm import LLM, LLMError
from shiori.perception import ImagePerception


def setup(tmp_path):
    cfg = Config(copy.deepcopy(DEFAULTS))
    cfg["sensors"]["image_watch_dirs"] = [str(tmp_path)]
    llm = SimpleNamespace(caption_image=AsyncMock(return_value="a cat on a desk"))
    return ImagePerception(cfg, llm), llm


async def test_new_file_caption_context_event_and_no_repeats(tmp_path):
    watcher, llm = setup(tmp_path)
    old = tmp_path / "old.png"
    old.write_bytes(b"old")
    assert await watcher.poll() == []  # Do not caption all historical downloads.
    path = tmp_path / "cat.PNG"
    path.write_bytes(b"fake local image")
    events = await watcher.poll()
    assert events[0][0] == "image_seen"
    assert "he just saved an image: a cat on a desk" in watcher.describe()
    llm.caption_image.assert_awaited_once_with(base64.b64encode(path.read_bytes()).decode())
    assert await watcher.poll() == []
    snap = SimpleNamespace(active_class="imv", active_title=str(path))
    assert "opened" in (await watcher.poll(snap))[0][1]["observation"]
    assert llm.caption_image.await_count == 1  # Same image uses its cached caption.
    assert await watcher.poll(snap) == []


@pytest.mark.parametrize("app", ["imv", "feh", "eog", "loupe", "gwenview", "firefox"])
async def test_viewers_and_filename_fallback(tmp_path, app):
    watcher, llm = setup(tmp_path)
    path = tmp_path / "photo.jpg"
    path.write_bytes(b"image")
    llm.caption_image.side_effect = RuntimeError("model does not support images")
    events = await watcher.poll(SimpleNamespace(active_class=app, active_title="photo.jpg — viewer"))
    assert "opened an image: photo.jpg" in events[0][1]["observation"]
    assert path.read_bytes() == b"image"


async def test_limits_privacy_and_remote_titles(tmp_path):
    watcher, llm = setup(tmp_path)
    await watcher.poll()
    (tmp_path / "large.png").write_bytes(b"x" * (20 * 1024 * 1024 + 1))
    (tmp_path / "ignored.txt").write_text("not image")
    remote = await watcher.poll(
        SimpleNamespace(active_class="firefox", active_title="https://example.com/remote.png")
    )
    assert "opened an image: remote.png" in remote[0][1]["observation"]
    assert await watcher.poll(SimpleNamespace(active_class="imv", active_title="(private)")) == []
    llm.caption_image.assert_not_awaited()


async def test_vision_refuses_a_remote_ollama():
    cfg = Config(copy.deepcopy(DEFAULTS))
    cfg["models"]["ollama_url"] = "http://other-host:9999"
    llm = LLM(cfg)
    sent = []
    await llm.client.aclose()
    llm.client = httpx.AsyncClient(
        transport=httpx.MockTransport(lambda r: sent.append(r) or httpx.Response(200))
    )
    try:
        with pytest.raises(LLMError):
            await llm.caption_image("encoded")
    finally:
        await llm.close()
    assert sent == []


async def test_vision_http_payload_is_cpu_and_loopback():
    cfg = Config(copy.deepcopy(DEFAULTS))
    cfg["models"]["ollama_url"] = "http://127.0.0.1:9999"
    llm = LLM(cfg)
    captured = []

    def transport(request):
        import json

        captured.append((str(request.url), json.loads(request.content)))
        return httpx.Response(200, json={"message": {"content": "a cat"}})

    await llm.client.aclose()
    llm.client = httpx.AsyncClient(transport=httpx.MockTransport(transport))
    try:
        assert await llm.caption_image("encoded") == "a cat"
    finally:
        await llm.close()
    url, body = captured[0]
    assert url == "http://127.0.0.1:9999/api/chat"
    assert body["model"] == "qwen3.5:2b"
    assert body["options"]["num_gpu"] == 0
    assert body["options"]["num_predict"] == 260
    prompt = body["messages"][0]["content"]
    assert "one plain paragraph" in prompt and "without markdown or lists" in prompt
    assert all(word in prompt for word in ("people", "clothing", "objects", "setting", "readable text"))
    assert body["messages"][0]["images"] == ["encoded"]
