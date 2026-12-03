import copy
import json
import logging
from unittest.mock import AsyncMock

import httpx
import numpy as np
import pytest

from shiori import llm as llm_module
from shiori.config import DEFAULTS, Config
from shiori.llm import LLM, LLMError, strip_think


@pytest.mark.parametrize("tag", ["think", "thinking"])
@pytest.mark.parametrize(
    "template,expected",
    [
        ("<{tag}>private\nreasoning</{tag}> visible", "visible"),
        ("before <{tag}>secret</{tag}> after <{tag}>more</{tag}> done", "before after done"),
        ("<{tag}>unfinished private reasoning", ""),
        ("visible<{tag}>unfinished private reasoning", "visible"),
        ("private reasoning</{tag}> visible", "visible"),
        ("private</{tag}> more private</{tag}> visible", "visible"),
        ("  visible reply  ", "visible reply"),
    ],
)
def test_strip_think(tag, template, expected):
    assert strip_think(template.format(tag=tag)) == expected


@pytest.mark.parametrize("native,think", [(False, True), (False, False), (True, True), (True, False)])
async def test_prompted_thinking_only_for_models_without_native_support(native, think):
    llm = LLM(Config(copy.deepcopy(DEFAULTS)))
    llm._post = AsyncMock(return_value={"message": {"content": "<thinking>private reasoning</thinking>hi"}})
    llm.capabilities = AsyncMock(return_value={"thinking"} if native else {"completion"})
    messages = [{"role": "system", "content": "system"}, {"role": "user", "content": "hi"}]
    original = copy.deepcopy(messages)
    try:
        for _ in range(2):
            assert await llm.chat(messages, model="test-model", think=think, max_tokens=123) == "hi"
        assert messages == original
        llm.capabilities.assert_awaited_with("test-model")
        for call in llm._post.await_args_list:
            payload = call.args[1]
            assert payload["model"] == "test-model"
            assert payload["messages"] is not messages
            assert payload["messages"][-1] is not messages[-1]
            prompted = think and not native
            assert payload["options"]["num_predict"] == 123 + (600 if prompted else 0)
            assert payload["messages"][:-1] == original[:-1]
            assert payload["messages"][-1]["content"] == "hi" + (
                "\n\n(First think it through privately inside <thinking></thinking>: what he means, "
                "how you feel, what you'll say and whether a photo fits. "
                "Then write only your reply after </thinking>.)"
                if prompted
                else ""
            )
            assert ("think" in payload) is native
            if native:
                assert payload["think"] is think
    finally:
        await llm.close()


@pytest.mark.parametrize("think", [True, False])
async def test_chat_thinking_is_private_and_sampling_options_are_sent(think):
    llm = LLM(Config(copy.deepcopy(DEFAULTS)))
    llm._post = AsyncMock(
        return_value={
            "message": {
                "thinking": "private reasoning",
                "content": "<think>legacy private</think>visible reply",
            }
        }
    )
    llm.capabilities = AsyncMock(return_value={"completion", "thinking"})
    try:
        assert (
            await llm.chat([{"role": "user", "content": "hi"}], think=think, max_tokens=1200)
            == "visible reply"
        )
        payload = llm._post.await_args.args[1]
        assert payload["think"] is think
        assert "think" not in payload["options"]
        assert payload["options"] == {
            "num_ctx": 16384,
            "temperature": 0.85,
            "min_p": 0.05,
            "top_p": 1.0,
            "top_k": 0,
            "repeat_penalty": 1.06,
            "repeat_last_n": 256,
            "presence_penalty": 0.0,
            "num_predict": 1200,
        }
    finally:
        await llm.close()


async def test_nonconversational_calls_do_not_think():
    llm = LLM(Config(copy.deepcopy(DEFAULTS)))
    llm._post = AsyncMock(return_value={"message": {"thinking": "secret", "content": '{"ok": true}'}})
    llm.capabilities = AsyncMock(return_value={"completion", "thinking"})
    try:
        await llm.chat([{"role": "user", "content": "summary"}])
        await llm.helper("help")
        await llm.structured("extract", {}, use_chat_model=True)
        await llm.structured("classify", {})
        assert len(llm._post.await_args_list) == 4
        assert all(call.args[1]["think"] is False for call in llm._post.await_args_list)
    finally:
        await llm.close()


async def test_think_is_omitted_for_models_without_thinking():
    llm = LLM(Config(copy.deepcopy(DEFAULTS)))
    llm._post = AsyncMock(return_value={"message": {"content": "hi"}})
    llm.capabilities = AsyncMock(return_value={"completion"})
    try:
        await llm.chat([{"role": "user", "content": "hi"}], think=True)
        await llm.structured("classify", {}, use_chat_model=True)
        assert all("think" not in call.args[1] for call in llm._post.await_args_list)
    finally:
        await llm.close()


@pytest.mark.parametrize("vram,reloaded", [(3.5e9, True), (10e9, False)])
async def test_split_chat_model_is_reloaded_onto_gpu(vram, reloaded):
    llm = LLM(Config(copy.deepcopy(DEFAULTS)))
    response = type(
        "R",
        (),
        {"json": lambda self: {"models": [{"name": llm.chat_model, "size": 10e9, "size_vram": vram}]}},
    )()
    llm.client.get = AsyncMock(return_value=response)
    llm.unload_gpu_models = AsyncMock()
    llm.warm = AsyncMock()
    try:
        assert await llm.reload_if_split() is reloaded
        assert llm.unload_gpu_models.await_count == llm.warm.await_count == int(reloaded)
    finally:
        await llm.close()


# ---------------------------------------------------------------------------
# HTTP-level tests: a MockTransport stands in for Ollama, nothing touches the network.
# ---------------------------------------------------------------------------


async def make_llm(handler, **models):
    cfg = Config(copy.deepcopy(DEFAULTS))
    cfg["models"].update(models)
    llm = LLM(cfg)
    await llm.client.aclose()
    llm.client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    return llm


def body_of(request):
    return json.loads(request.content)


@pytest.fixture
def sleeps(monkeypatch):
    """Record backoff delays instead of waiting for them."""
    recorded = []

    async def fake_sleep(delay, *args, **kwargs):
        recorded.append(delay)

    monkeypatch.setattr(llm_module.asyncio, "sleep", fake_sleep)
    return recorded


def chat_reply(content=None, **message):
    body = {
        "message": {"role": "assistant", **({"content": content} if content is not None else {}), **message}
    }
    return httpx.Response(200, json=body)


async def test_post_returns_json_on_success(sleeps):
    llm = await make_llm(lambda request: httpx.Response(200, json={"done": True}))
    try:
        assert await llm._post("/api/chat", {"model": "m"}) == {"done": True}
        assert sleeps == []
    finally:
        await llm.close()


async def test_post_4xx_is_not_retried_and_reports_status(sleeps):
    seen = []

    def handler(request):
        seen.append(request)
        return httpx.Response(400, text="bad model " + "x" * 500)

    llm = await make_llm(handler)
    try:
        with pytest.raises(LLMError) as exc:
            await llm._post("/api/chat", {"model": "m"})
        assert len(seen) == 1
        assert sleeps == []
        assert str(exc.value).startswith("ollama /api/chat 400: bad model")
        assert len(str(exc.value)) <= len("ollama /api/chat 400: ") + 300  # response text is truncated
    finally:
        await llm.close()


async def test_post_5xx_is_retried_with_growing_backoff(sleeps):
    statuses = iter([500, 503, 200])

    def handler(request):
        status = next(statuses)
        if status == 200:
            return httpx.Response(200, json={"done": True})
        return httpx.Response(status, text="busy")

    llm = await make_llm(handler)
    try:
        assert await llm._post("/api/chat", {}) == {"done": True}
        assert sleeps == [1.5, 3.0]
    finally:
        await llm.close()


async def test_post_gives_up_after_retries_on_persistent_5xx(sleeps):
    seen = []

    def handler(request):
        seen.append(request)
        return httpx.Response(500, text="down")

    llm = await make_llm(handler)
    try:
        with pytest.raises(LLMError, match="500: down"):
            await llm._post("/api/chat", {})
        assert len(seen) == 3  # one attempt plus two retries
        assert sleeps == [1.5, 3.0]  # no sleep after the final attempt
    finally:
        await llm.close()


async def test_post_retries_transport_errors_then_succeeds(sleeps):
    attempts = []

    def handler(request):
        attempts.append(request)
        if len(attempts) == 1:
            raise httpx.ConnectError("refused")
        return httpx.Response(200, json={"ok": 1})

    llm = await make_llm(handler)
    try:
        assert await llm._post("/api/chat", {}) == {"ok": 1}
        assert len(attempts) == 2
        assert sleeps == [1.5]
    finally:
        await llm.close()


async def test_post_transport_error_without_retries_raises_llm_error(sleeps):
    attempts = []

    def handler(request):
        attempts.append(request)
        raise httpx.ConnectError("refused")

    llm = await make_llm(handler)
    try:
        with pytest.raises(LLMError, match="refused"):
            await llm._post("/api/chat", {}, retries=0)
        assert len(attempts) == 1
        assert sleeps == []
    finally:
        await llm.close()


async def test_post_non_json_body_is_an_llm_error_and_not_retried(sleeps):
    seen = []

    def handler(request):
        seen.append(request)
        return httpx.Response(200, text="<html>not json</html>")

    llm = await make_llm(handler)
    try:
        with pytest.raises(LLMError):
            await llm._post("/api/chat", {})
        assert len(seen) == 1
        assert sleeps == []
    finally:
        await llm.close()


async def test_chat_sends_model_options_and_returns_visible_reply():
    bodies = []

    def handler(request):
        if request.url.path == "/api/show":
            return httpx.Response(200, json={"capabilities": ["completion"]})
        bodies.append(body_of(request))
        return chat_reply("<think>plan</think>Hello there", thinking="plan")

    llm = await make_llm(handler)
    try:
        reply = await llm.chat(
            [{"role": "user", "content": "hi"}],
            model="other-model",
            max_tokens=50,
            stop=["\n\nUser:"],
            top_k=7,
        )
        assert reply == "Hello there"
        body = bodies[0]
        assert body["model"] == "other-model"
        assert body["stream"] is False
        assert body["keep_alive"] == "30m"
        assert "think" not in body  # model has no thinking capability
        assert body["options"]["num_predict"] == 50
        assert body["options"]["stop"] == ["\n\nUser:"]
        assert body["options"]["top_k"] == 7  # keyword overrides the configured sampling value
        assert body["options"]["num_ctx"] == 16384
    finally:
        await llm.close()


async def test_chat_defaults_to_configured_chat_model_and_handles_empty_reply():
    bodies = []

    def handler(request):
        if request.url.path == "/api/show":
            return httpx.Response(200, json={"capabilities": ["completion"]})
        bodies.append(body_of(request))
        return httpx.Response(200, json={})

    llm = await make_llm(handler)
    try:
        assert await llm.chat([{"role": "user", "content": "hi"}]) == ""
        assert bodies[0]["model"] == llm.chat_model
        assert "stop" not in bodies[0]["options"]
    finally:
        await llm.close()


async def test_chat_turns_thinking_off_once_when_model_thinks_without_capability():
    bodies = []
    replies = iter(
        [
            {"message": {"content": "", "thinking": "private"}},
            {"message": {"content": "Visible"}},
            {"message": {"content": "Again"}},
        ]
    )

    def handler(request):
        if request.url.path == "/api/show":
            return httpx.Response(200, json={"capabilities": ["completion"]})
        bodies.append(body_of(request))
        return httpx.Response(200, json=next(replies))

    llm = await make_llm(handler)
    try:
        assert await llm.chat([{"role": "user", "content": "hi"}], model="gguf") == "Visible"
        assert "think" not in bodies[0]
        assert bodies[1]["think"] is False
        assert bodies[1]["model"] == "gguf"
        assert "gguf" in llm._thinks_anyway
        # Remembered for later calls: the first request already carries think=false.
        assert await llm.chat([{"role": "user", "content": "hi"}], model="gguf") == "Again"
        assert len(bodies) == 3
        assert bodies[2]["think"] is False
    finally:
        await llm.close()


async def test_chat_does_not_retry_empty_reply_when_thinking_was_requested():
    bodies = []

    def handler(request):
        if request.url.path == "/api/show":
            return httpx.Response(200, json={"capabilities": ["completion"]})
        bodies.append(body_of(request))
        return chat_reply("", thinking="only reasoning")

    llm = await make_llm(handler)
    try:
        assert await llm.chat([{"role": "user", "content": "hi"}], think=True) == ""
        assert len(bodies) == 1
        assert "think" not in bodies[0]
        assert "gguf" not in llm._thinks_anyway
    finally:
        await llm.close()


async def test_capabilities_are_fetched_once_per_model_and_cached():
    shown = []

    def handler(request):
        shown.append(body_of(request)["model"])
        return httpx.Response(200, json={"capabilities": ["completion", "vision"]})

    llm = await make_llm(handler)
    try:
        assert await llm.capabilities("m1") == {"completion", "vision"}
        assert await llm.capabilities("m1") == {"completion", "vision"}
        assert await llm.capabilities("m2") == {"completion", "vision"}
        assert shown == ["m1", "m2"]
    finally:
        await llm.close()


async def test_failed_capability_lookup_is_not_cached():
    responses = iter(
        [httpx.Response(500, text="loading"), httpx.Response(200, json={"capabilities": ["thinking"]})]
    )

    llm = await make_llm(lambda request: next(responses))
    try:
        assert await llm.capabilities("m") == set()
        assert "m" not in llm._capabilities
        assert await llm.capabilities("m") == {"thinking"}
    finally:
        await llm.close()


async def test_empty_capability_list_is_not_cached():
    responses = iter(
        [
            httpx.Response(200, json={"capabilities": []}),
            httpx.Response(200, json={"capabilities": ["completion"]}),
        ]
    )

    llm = await make_llm(lambda request: next(responses))
    try:
        assert await llm.capabilities("m") == set()
        assert await llm.capabilities("m") == {"completion"}
    finally:
        await llm.close()


async def test_capability_lookup_transport_error_returns_empty_set(caplog):
    def handler(request):
        raise httpx.ConnectError("no ollama")

    llm = await make_llm(handler)
    try:
        with caplog.at_level(logging.WARNING, logger="shiori.llm"):
            assert await llm.capabilities("m") == set()
        assert "ollama show m failed" in caplog.text
        assert "m" not in llm._capabilities
    finally:
        await llm.close()


async def test_helper_sends_system_prompt_cpu_options_and_returns_visible_text():
    bodies = []

    def handler(request):
        if request.url.path == "/api/show":
            return httpx.Response(200, json={"capabilities": ["completion"]})
        bodies.append(body_of(request))
        return chat_reply("<think>hmm</think>Short note")

    llm = await make_llm(handler)
    try:
        assert (
            await llm.helper("Summarise", system="Be brief", max_tokens=20, temperature=0.1) == "Short note"
        )
        body = bodies[0]
        assert body["model"] == llm.helper_model
        assert body["messages"] == [
            {"role": "system", "content": "Be brief"},
            {"role": "user", "content": "Summarise"},
        ]
        assert body["keep_alive"] == "2h"
        assert body["stream"] is False
        assert body["options"] == {"num_ctx": 4096, "temperature": 0.1, "num_gpu": 0, "num_predict": 20}
        assert "think" not in body
    finally:
        await llm.close()


async def test_helper_on_gpu_without_system_prompt_uses_defaults():
    bodies = []

    def handler(request):
        if request.url.path == "/api/show":
            return httpx.Response(200, json={"capabilities": ["thinking"]})
        bodies.append(body_of(request))
        return chat_reply("ok")

    llm = await make_llm(handler, helper_on_cpu=False)
    try:
        assert await llm.helper("hi") == "ok"
        body = bodies[0]
        assert body["messages"] == [{"role": "user", "content": "hi"}]
        assert body["options"] == {"num_ctx": 4096, "temperature": 0.3, "num_predict": 300}
        assert body["think"] is False  # helper models with thinking support are told not to think
    finally:
        await llm.close()


async def test_structured_uses_helper_model_and_parses_json():
    bodies = []

    def handler(request):
        if request.url.path == "/api/show":
            return httpx.Response(200, json={"capabilities": ["completion"]})
        bodies.append(body_of(request))
        return chat_reply('{"mood": "calm"}')

    schema = {"type": "object", "properties": {"mood": {"type": "string"}}}
    llm = await make_llm(handler)
    try:
        assert await llm.structured("classify", schema, system="sys") == {"mood": "calm"}
        body = bodies[0]
        assert body["model"] == llm.helper_model
        assert body["format"] == schema
        assert body["keep_alive"] == "2h"
        assert body["options"] == {"num_ctx": 4096, "temperature": 0.2, "num_gpu": 0, "num_predict": 500}
        assert body["messages"] == [
            {"role": "system", "content": "sys"},
            {"role": "user", "content": "classify"},
        ]
    finally:
        await llm.close()


async def test_structured_with_chat_model_uses_chat_options_and_model_override():
    bodies = []

    def handler(request):
        if request.url.path == "/api/show":
            return httpx.Response(200, json={"capabilities": ["completion"]})
        bodies.append(body_of(request))
        return chat_reply('{"ok": true}')

    llm = await make_llm(handler)
    try:
        assert await llm.structured("extract", {}, use_chat_model=True, max_tokens=77, temperature=0.4) == {
            "ok": True
        }
        assert await llm.structured("extract", {}, use_chat_model=True, model="writer-x") == {"ok": True}
        first, second = bodies
        assert first["model"] == llm.chat_model
        assert first["keep_alive"] == "30m"
        assert first["options"]["num_predict"] == 77
        assert first["options"]["temperature"] == 0.4
        assert first["options"]["num_ctx"] == 16384
        assert "num_gpu" not in first["options"]
        assert second["model"] == "writer-x"
    finally:
        await llm.close()


@pytest.mark.parametrize(
    "content,expected",
    [
        ("[1, 2]", {"items": [1, 2]}),
        ('Sure! {"mood": "happy"} hope it helps', {"mood": "happy"}),
        ('<think>hmm</think>{"mood": "ok"}', {"mood": "ok"}),
        ('```json\n{"mood": "fenced"}\n```', {"mood": "fenced"}),
        ("nope {bad json} text", {}),
        ("plain words, no object", {}),
    ],
)
async def test_structured_output_parsing_fallbacks(content, expected):
    llm = await make_llm(
        lambda request: (
            chat_reply(content)
            if request.url.path == "/api/chat"
            else httpx.Response(200, json={"capabilities": ["completion"]})
        )
    )
    try:
        assert await llm.structured("classify", {}) == expected
    finally:
        await llm.close()


async def test_structured_returns_empty_dict_when_ollama_fails(sleeps, caplog):
    llm = await make_llm(lambda request: httpx.Response(400, text="unknown model"))
    try:
        with caplog.at_level(logging.ERROR, logger="shiori.llm"):
            assert await llm.structured("classify", {}, use_chat_model=True) == {}
        assert "structured call failed" in caplog.text
    finally:
        await llm.close()


async def test_structured_returns_empty_dict_after_server_errors_exhaust_retries(sleeps):
    seen = []

    def handler(request):
        if request.url.path == "/api/show":
            return httpx.Response(200, json={"capabilities": ["completion"]})
        seen.append(request)
        return httpx.Response(500, text="crashed")

    llm = await make_llm(handler)
    try:
        assert await llm.structured("classify", {}) == {}
        assert len(seen) == 3  # one attempt plus two retries on the generation call
        assert sleeps == [1.5, 3.0]
    finally:
        await llm.close()


async def test_caption_image_sends_image_to_local_vision_model_and_strips_reasoning():
    seen = []

    def handler(request):
        seen.append(request)
        return httpx.Response(200, json={"message": {"content": "<think>x</think>A desk with a cat."}})

    llm = await make_llm(handler, ollama_url="http://localhost:11434/")
    try:
        assert await llm.caption_image("BASE64") == "A desk with a cat."
        assert len(seen) == 1
        assert seen[0].url.path == "/api/chat"
        body = body_of(seen[0])
        assert body["model"] == llm.vision_model
        assert body["stream"] is False
        assert body["think"] is False
        assert body["messages"][0]["images"] == ["BASE64"]
        assert "Do not guess identities" in body["messages"][0]["content"]
        assert body["options"]["num_gpu"] == 0
    finally:
        await llm.close()


async def test_caption_image_accepts_ipv6_loopback():
    llm = await make_llm(lambda request: chat_reply("A window."), ollama_url="http://[::1]:11434")
    try:
        assert await llm.caption_image("BASE64") == "A window."
    finally:
        await llm.close()


@pytest.mark.parametrize(
    "url", ["http://192.168.1.20:11434", "http://example.com:11434", "http://[2001:db8::1]:11434"]
)
async def test_caption_image_refuses_remote_ollama_without_sending_anything(url):
    seen = []

    def handler(request):
        seen.append(request)
        return chat_reply("never")

    llm = await make_llm(handler, ollama_url=url)
    try:
        with pytest.raises(LLMError, match="only sent to a local Ollama"):
            await llm.caption_image("BASE64")
        assert seen == []
    finally:
        await llm.close()


async def test_caption_image_non_200_is_an_error_without_retry(sleeps):
    seen = []

    def handler(request):
        seen.append(request)
        return httpx.Response(500, text="oom")

    llm = await make_llm(handler)
    try:
        with pytest.raises(LLMError, match="local vision returned 500"):
            await llm.caption_image("BASE64")
        assert len(seen) == 1
        assert sleeps == []
    finally:
        await llm.close()


async def test_embed_returns_float32_matrix_for_inputs():
    seen = []

    def handler(request):
        seen.append(request)
        return httpx.Response(200, json={"embeddings": [[0.5, 1, 2], [3, 4, 5]]})

    llm = await make_llm(handler)
    try:
        out = await llm.embed(["search: a", "search: b"])
        assert out.dtype == np.float32
        assert out.shape == (2, 3)
        np.testing.assert_allclose(out, [[0.5, 1, 2], [3, 4, 5]])
        assert seen[0].url.path == "/api/embed"
        body = body_of(seen[0])
        assert body["model"] == llm.embed_model == "nomic-embed-text"
        assert body["input"] == ["search: a", "search: b"]
        assert body["options"] == {"num_gpu": 0}
        assert body["keep_alive"] == "2h"
    finally:
        await llm.close()


async def test_embed_empty_input_returns_empty_matrix_without_calling_ollama():
    seen = []

    def handler(request):
        seen.append(request)
        return httpx.Response(200, json={"embeddings": []})

    llm = await make_llm(handler)
    try:
        out = await llm.embed([])
        assert out.shape == (0, 0)  # no embedding seen yet: width unknown
        assert out.dtype == np.float32
        assert seen == []
    finally:
        await llm.close()


async def test_embed_server_error_raises_after_retries(sleeps):
    llm = await make_llm(lambda request: httpx.Response(500, text="no embed model"))
    try:
        with pytest.raises(LLMError, match="no embed model"):
            await llm.embed(["x"])
        assert sleeps == [1.5, 3.0]
    finally:
        await llm.close()


class FakeOllama:
    """Just enough of Ollama's ps/generate endpoints to exercise GPU eviction."""

    def __init__(self, vram, *, free_after_polls=0, fail_ps=False, fail_unload=()):
        self.vram = dict(vram)
        self.free_after_polls = free_after_polls
        self.fail_ps = fail_ps
        self.fail_unload = set(fail_unload)
        self.unloads = []
        self.pending_free = None

    def __call__(self, request):
        if request.url.path == "/api/ps":
            if self.fail_ps:
                raise httpx.ConnectError("ps down")
            if self.pending_free is not None:
                if self.pending_free <= 0:
                    self.vram = dict.fromkeys(self.vram, 0)
                    self.pending_free = None
                else:
                    self.pending_free -= 1
            models = [{"name": name, "size": 10e9, "size_vram": vram} for name, vram in self.vram.items()]
            return httpx.Response(200, json={"models": models})
        if request.url.path == "/api/generate":
            body = body_of(request)
            self.unloads.append(body)
            if body["model"] in self.fail_unload:
                raise httpx.ConnectError("unload failed")
            self.pending_free = self.free_after_polls
            return httpx.Response(200, json={})
        return httpx.Response(404)


async def test_unload_evicts_vram_models_and_waits_for_vram_to_clear(sleeps):
    fake = FakeOllama({"chat-model": 8e9}, free_after_polls=2)
    llm = await make_llm(fake)
    try:
        await llm.unload_gpu_models()
        assert fake.unloads == [{"model": "chat-model", "keep_alive": 0, "prompt": ""}]
        assert fake.vram == {"chat-model": 0}
        assert sleeps == [0.5, 0.5]
    finally:
        await llm.close()


async def test_unload_skips_models_that_are_not_on_the_gpu():
    fake = FakeOllama({"cpu-only": 0, "on-gpu": 5e9})
    llm = await make_llm(fake)
    try:
        await llm.unload_gpu_models()
        assert [u["model"] for u in fake.unloads] == ["on-gpu"]
    finally:
        await llm.close()


async def test_unload_falls_back_to_chat_model_when_ps_fails(sleeps):
    fake = FakeOllama({}, fail_ps=True)
    llm = await make_llm(fake)
    try:
        await llm.unload_gpu_models()
        assert [u["model"] for u in fake.unloads] == [llm.chat_model]
        assert sleeps == []
    finally:
        await llm.close()


async def test_unload_continues_after_one_unload_fails(sleeps):
    fake = FakeOllama({"a": 1, "b": 1}, fail_unload={"a"})
    llm = await make_llm(fake)
    try:
        await llm.unload_gpu_models()
        assert [u["model"] for u in fake.unloads] == ["a", "b"]
    finally:
        await llm.close()


async def test_unload_gives_up_after_twenty_polls_if_vram_never_clears(sleeps):
    fake = FakeOllama({"chat-model": 1}, free_after_polls=10**6)
    llm = await make_llm(fake)
    try:
        await llm.unload_gpu_models()  # returns instead of looping forever
        assert sleeps == [0.5] * 20
    finally:
        await llm.close()


async def test_unload_ignores_entries_without_a_name_and_accepts_model_key(sleeps):
    unloads = []

    def handler(request):
        if request.url.path == "/api/ps":
            models = [] if unloads else [{"size_vram": 5}, {"model": "by-model-key", "size_vram": 5}]
            return httpx.Response(200, json={"models": models})
        unloads.append(body_of(request))
        return httpx.Response(200, json={})

    llm = await make_llm(handler)
    try:
        await llm.unload_gpu_models()
        assert [u["model"] for u in unloads] == ["by-model-key"]
        assert sleeps == []
    finally:
        await llm.close()


@pytest.mark.parametrize(
    "entry",
    [
        {"name": "chat-model", "size": 0, "size_vram": 0},
        {"name": "chat-model", "size_vram": 1e9},
        {"name": "other-model", "size": 10e9, "size_vram": 1e9},
    ],
)
async def test_reload_not_needed_when_chat_model_is_fully_on_gpu_or_absent(entry):
    unload = AsyncMock()
    warm = AsyncMock()
    llm = await make_llm(lambda request: httpx.Response(200, json={"models": [entry]}))
    llm.unload_gpu_models = unload
    llm.warm = warm
    try:
        assert await llm.reload_if_split() is False
        unload.assert_not_awaited()
        warm.assert_not_awaited()
    finally:
        await llm.close()


async def test_reload_if_split_reports_false_when_ps_fails():
    def handler(request):
        raise httpx.ConnectError("down")

    llm = await make_llm(handler)
    llm.unload_gpu_models = AsyncMock()
    llm.warm = AsyncMock()
    try:
        assert await llm.reload_if_split() is False
        llm.unload_gpu_models.assert_not_awaited()
        llm.warm.assert_not_awaited()
    finally:
        await llm.close()


async def test_reload_unloads_before_warming_the_split_model():
    order = []
    llm = await make_llm(
        lambda request: httpx.Response(
            200, json={"models": [{"name": DEFAULTS["models"]["chat"], "size": 10e9, "size_vram": 2e9}]}
        )
    )
    llm.unload_gpu_models = AsyncMock(side_effect=lambda: order.append("unload"))
    llm.warm = AsyncMock(side_effect=lambda: order.append("warm"))
    try:
        assert await llm.reload_if_split() is True
        assert order == ["unload", "warm"]
    finally:
        await llm.close()


async def test_warm_loads_chat_model_with_matching_context_and_keep_alive():
    seen = []

    def handler(request):
        seen.append(request)
        return httpx.Response(200, json={})

    llm = await make_llm(handler, chat_keep_alive="45m", chat_ctx=8192)
    try:
        await llm.warm()
        assert seen[0].url.path == "/api/generate"
        assert body_of(seen[0]) == {
            "model": llm.chat_model,
            "prompt": "",
            "keep_alive": "45m",
            "options": {"num_ctx": 8192},
        }
    finally:
        await llm.close()


async def test_warm_failure_is_logged_not_raised(caplog):
    def handler(request):
        raise httpx.ConnectError("down")

    llm = await make_llm(handler)
    try:
        with caplog.at_level(logging.WARNING, logger="shiori.llm"):
            await llm.warm()
        assert "warm failed" in caplog.text
    finally:
        await llm.close()


@pytest.mark.parametrize(
    "text,expected",
    [
        ("", ""),
        ("I think so", "I think so"),
        ("a  b", "a  b"),
        ("<think>a</think>b<think>c", "b"),
        ("<thinking>a</think>b", "b"),
        ("<think>a<think>b", ""),
        ("<think>\nplan\n</think>\n\nreply", "reply"),
    ],
)
def test_strip_think_edge_cases(text, expected):
    assert strip_think(text) == expected


async def test_model_names_fall_back_and_none_options_are_dropped():
    llm = LLM(Config(copy.deepcopy(DEFAULTS)))
    try:
        assert llm.url == "http://127.0.0.1:11434"
        assert llm.writer_model == llm.chat_model  # writer is empty by default
        llm.cfg["models"]["writer"] = "writer-model"
        assert llm.writer_model == "writer-model"
        llm.cfg["models"]["min_p"] = None
        options = llm._chat_options(num_predict=9)
        assert "min_p" not in options
        assert options["num_predict"] == 9
    finally:
        await llm.close()
    assert llm.client.is_closed


async def test_embed_empty_input_keeps_the_width_of_the_embedding_model():
    def handler(request):
        return httpx.Response(200, json={"embeddings": [[0.1, 0.2, 0.3, 0.4]]})

    llm = await make_llm(handler)
    try:
        assert (await llm.embed(["search_document: hi"])).shape == (1, 4)
        assert (await llm.embed([])).shape == (0, 4)
    finally:
        await llm.close()


async def test_structured_model_override_also_applies_to_the_helper():
    sent = []

    def handler(request):
        sent.append(json.loads(request.content))
        return httpx.Response(200, json={"message": {"content": '{"ok": true}'}})

    llm = await make_llm(handler)
    llm.capabilities = AsyncMock(return_value=set())
    try:
        assert await llm.structured("p", {"type": "object"}, model="tiny:1b") == {"ok": True}
        assert sent[-1]["model"] == "tiny:1b" and sent[-1]["options"]["num_gpu"] == 0
    finally:
        await llm.close()
