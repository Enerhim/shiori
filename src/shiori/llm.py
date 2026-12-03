"""Async Ollama client: chat, structured JSON, embeddings, GPU unload.

Conversational callers can enable native or prompted thinking; only visible content is returned.
"""

from __future__ import annotations

import asyncio
import json
import logging
import re
from typing import Any
from urllib.parse import urlsplit

import httpx
import numpy as np

from .config import Config

log = logging.getLogger("shiori.llm")
_THINK_RE = re.compile(r"<(think|thinking)>.*?</\1>\s*", re.S)
_THINK_PROMPT = (
    "\n\n(First think it through privately inside <thinking></thinking>: what he means, "
    "how you feel, what you'll say and whether a photo fits. "
    "Then write only your reply after </thinking>.)"
)


def strip_think(text: str) -> str:
    text = _THINK_RE.sub("", text)
    # A model may omit the opening tag, or run out of tokens before closing it.
    text = re.split(r"</(?:think|thinking)>", text)[-1]
    text = re.split(r"<(?:think|thinking)>", text, maxsplit=1)[0]
    return text.strip()


class LLMError(RuntimeError):
    pass


_MISSING_MODEL_RE = re.compile(r"model '([^']+)' not found")


def missing_model(exc: BaseException) -> str | None:
    """The model name when Ollama refused a request because that model is not downloaded."""
    while exc is not None:
        if match := _MISSING_MODEL_RE.search(str(exc)):
            return match.group(1)
        exc = exc.__cause__  # type: ignore[assignment]
    return None


class LLM:
    def __init__(self, cfg: Config):
        self.cfg = cfg
        self.client = httpx.AsyncClient(timeout=httpx.Timeout(300.0, connect=5.0), trust_env=False)
        # Chat-model calls and image generation share the GPU; the daemon holds this
        # lock around both so they never overlap.
        self.gpu_lock = asyncio.Lock()
        self._capabilities: dict[str, set[str]] = {}
        self._thinks_anyway: set[str] = set()
        self._embed_dim = 0

    # Model names are read from the config on every call, so the model picker
    # takes effect without restarting the daemon.
    @property
    def url(self) -> str:
        return self.cfg["models"]["ollama_url"].rstrip("/")

    @property
    def chat_model(self) -> str:
        return self.cfg["models"]["chat"]

    @property
    def helper_model(self) -> str:
        return self.cfg["models"]["helper"]

    @property
    def vision_model(self) -> str:
        return self.cfg["models"]["vision"]

    @property
    def embed_model(self) -> str:
        return self.cfg["models"]["embed"]

    @property
    def writer_model(self) -> str:
        return self.cfg["models"].get("writer") or self.chat_model

    async def close(self) -> None:
        await self.client.aclose()

    def _chat_options(self, **over: Any) -> dict[str, Any]:
        m = self.cfg["models"]
        opts = {"num_ctx": m["chat_ctx"]}
        for key in (
            "temperature",
            "top_p",
            "top_k",
            "min_p",
            "repeat_penalty",
            "repeat_last_n",
            "presence_penalty",
            "frequency_penalty",
        ):
            if m.get(key) is not None:
                opts[key] = m[key]
        opts.update(over)
        return opts

    async def capabilities(self, model: str) -> set[str]:
        """Ollama's capability list for a model (e.g. 'thinking', 'vision'), cached."""
        if model not in self._capabilities:
            try:
                r = await self.client.post(self.url + "/api/show", json={"model": model})
                caps = r.json().get("capabilities") if r.status_code == 200 else None
                if not caps:
                    return set()  # don't cache a failed lookup; try again next call
                self._capabilities[model] = set(caps)
            except Exception as e:
                log.warning("ollama show %s failed: %s", model, e)
                return set()
        return self._capabilities[model]

    async def _think_field(self, model: str, think: bool) -> dict[str, Any]:
        # Ollama rejects "think" for models without the thinking capability, so only send it when
        # supported, or when the model turned out to think anyway (some GGUF templates do).
        if model in self._thinks_anyway or "thinking" in await self.capabilities(model):
            return {"think": think}
        return {}

    async def _chat_post(self, payload: dict[str, Any], think: bool) -> dict[str, Any]:
        """POST /api/chat; if a model that claims no thinking spent the reply on reasoning, turn it off."""
        data = await self._post("/api/chat", payload)
        message = data.get("message", {})
        if not think and "think" not in payload and not message.get("content") and message.get("thinking"):
            log.info("%s thinks despite no thinking capability; sending think=false", payload["model"])
            self._thinks_anyway.add(payload["model"])
            data = await self._post("/api/chat", payload | {"think": False})
        return data

    def _helper_options(self, **over: Any) -> dict[str, Any]:
        opts: dict[str, Any] = {"num_ctx": 4096, "temperature": 0.3}
        if self.cfg["models"]["helper_on_cpu"]:
            opts["num_gpu"] = 0
        opts.update(over)
        return opts

    async def _post(self, path: str, payload: dict[str, Any], retries: int = 2) -> dict[str, Any]:
        last: Exception | None = None
        for attempt in range(retries + 1):
            try:
                r = await self.client.post(self.url + path, json=payload)
                if 400 <= r.status_code < 500:
                    raise ValueError(f"ollama {path} {r.status_code}: {r.text[:300]}")
                if r.status_code >= 500:
                    raise LLMError(f"ollama {path} {r.status_code}: {r.text[:300]}")
                return r.json()
            except ValueError as e:
                raise LLMError(str(e)) from e
            except (httpx.TransportError, LLMError) as e:
                last = e
                log.warning("ollama %s failed (attempt %d): %s", path, attempt + 1, e)
                if attempt < retries:
                    await asyncio.sleep(1.5 * (attempt + 1))
        raise LLMError(str(last))

    async def chat(
        self,
        messages: list[dict[str, str]],
        *,
        model: str | None = None,
        max_tokens: int = 400,
        stop: list[str] | None = None,
        think: bool = False,
        **opts: Any,
    ) -> str:
        """Main conversational call on the chat model. Returns the reply text."""
        model = model or self.chat_model
        messages = [dict(message) for message in messages]
        think_field = await self._think_field(model, think)
        if think and not think_field and messages:
            messages[-1]["content"] = messages[-1].get("content", "") + _THINK_PROMPT
            max_tokens += 600
        options = self._chat_options(num_predict=max_tokens, **opts)
        if stop:
            options["stop"] = stop
        payload = {
            "model": model,
            "messages": messages,
            "stream": False,
            **think_field,
            "keep_alive": self.cfg["models"]["chat_keep_alive"],
            "options": options,
        }
        data = await self._chat_post(payload, think)
        log.debug(
            "chat prompt_eval_count=%s prompt_eval_duration=%s eval_count=%s",
            data.get("prompt_eval_count"),
            data.get("prompt_eval_duration"),
            data.get("eval_count"),
        )
        # Ollama returns private reasoning in message.thinking. Never concatenate it.
        return strip_think(data.get("message", {}).get("content", ""))

    async def helper(
        self, prompt: str, *, system: str = "", max_tokens: int = 300, temperature: float = 0.3
    ) -> str:
        """Free-text call on the small helper model."""
        msgs = ([{"role": "system", "content": system}] if system else []) + [
            {"role": "user", "content": prompt}
        ]
        payload = {
            "model": self.helper_model,
            "messages": msgs,
            "stream": False,
            **await self._think_field(self.helper_model, False),
            "keep_alive": "2h",
            "options": self._helper_options(num_predict=max_tokens, temperature=temperature),
        }
        data = await self._post("/api/chat", payload)
        return strip_think(data.get("message", {}).get("content", ""))

    async def structured(
        self,
        prompt: str,
        schema: dict[str, Any],
        *,
        system: str = "",
        use_chat_model: bool = False,
        max_tokens: int = 500,
        temperature: float = 0.2,
        model: str | None = None,
    ) -> dict[str, Any]:
        """JSON-schema constrained call. Uses the helper unless use_chat_model.

        Returns {} if the model output cannot be parsed (callers must handle that).
        """
        msgs = ([{"role": "system", "content": system}] if system else []) + [
            {"role": "user", "content": prompt}
        ]
        if use_chat_model:
            model, options, keep = (
                model or self.chat_model,
                self._chat_options(num_predict=max_tokens, temperature=temperature),
                self.cfg["models"]["chat_keep_alive"],
            )
        else:
            model, options, keep = (
                model or self.helper_model,
                self._helper_options(num_predict=max_tokens, temperature=temperature),
                "2h",
            )
        payload = {
            "model": model,
            "messages": msgs,
            "stream": False,
            **await self._think_field(model, False),
            "format": schema,
            "keep_alive": keep,
            "options": options,
        }
        try:
            data = await self._chat_post(payload, False)
        except LLMError as e:
            log.error("structured call failed: %s", e)
            return {}
        raw = strip_think(data.get("message", {}).get("content", ""))
        try:
            out = json.loads(raw)
            return out if isinstance(out, dict) else {"items": out}
        except json.JSONDecodeError:
            m = re.search(r"\{.*\}", raw, re.S)
            if m:
                try:
                    return json.loads(m.group(0))
                except json.JSONDecodeError:
                    pass
            log.warning("structured output not JSON: %r", raw[:200])
            return {}

    async def caption_image(self, encoded: str) -> str:
        """Describe an image (base64) with the vision model, on the CPU."""
        payload = {
            "model": self.vision_model,
            "stream": False,
            "think": False,
            "messages": [
                {
                    "role": "user",
                    "content": "Describe the whole image concretely in one plain paragraph, "
                    "without markdown or lists. Include visible people, clothing, objects, setting, "
                    "activity, and readable text. Do not guess identities.",
                    "images": [encoded],
                }
            ],
            "options": {"num_gpu": 0, "num_ctx": 4096, "num_predict": 260, "temperature": 0.2},
            "keep_alive": "2h",
        }
        # Screen captures and shared photos never leave this machine.
        if urlsplit(self.url).hostname not in ("127.0.0.1", "localhost", "::1"):
            raise LLMError("images are only sent to a local Ollama")
        response = await self.client.post(
            self.url + "/api/chat", json=payload, timeout=40, follow_redirects=False
        )
        if response.status_code != 200:
            raise LLMError(f"local vision returned {response.status_code}")
        data = response.json()
        return strip_think(data.get("message", {}).get("content", ""))

    async def embed(self, texts: list[str]) -> np.ndarray:
        """(n, d) float32 embeddings. nomic-embed-text wants task prefixes."""
        if not texts:
            # Width of the last real embedding, so an empty result still stacks with real ones.
            return np.zeros((0, self._embed_dim), dtype=np.float32)
        payload = {"model": self.embed_model, "input": texts, "keep_alive": "2h", "options": {"num_gpu": 0}}
        data = await self._post("/api/embed", payload)
        vectors = np.asarray(data["embeddings"], dtype=np.float32)
        if vectors.ndim == 2:
            self._embed_dim = vectors.shape[1]
        return vectors

    async def unload_gpu_models(self) -> None:
        """Evict the chat model from VRAM (before image generation)."""
        try:
            ps = (await self.client.get(self.url + "/api/ps")).json().get("models", [])
        except Exception as e:
            log.warning("ollama ps failed: %s", e)
            ps = [{"name": self.chat_model}]
        for m in ps:
            name = m.get("name") or m.get("model")
            if not name or m.get("size_vram", 1) == 0:
                continue
            try:
                await self.client.post(
                    self.url + "/api/generate", json={"model": name, "keep_alive": 0, "prompt": ""}
                )
            except Exception as e:
                log.warning("unload %s failed: %s", name, e)
        # Ollama frees VRAM asynchronously; give it a moment.
        for _ in range(20):
            try:
                ps = (await self.client.get(self.url + "/api/ps")).json().get("models", [])
                if not any(m.get("size_vram", 0) > 0 for m in ps):
                    return
            except Exception:
                return
            await asyncio.sleep(0.5)

    async def reload_if_split(self) -> bool:
        """Reload the chat model if Ollama has it partly on CPU (it loaded while VRAM was busy).

        Call with the GPU otherwise idle; returns True if a reload happened."""
        try:
            ps = (await self.client.get(self.url + "/api/ps")).json().get("models", [])
        except Exception as e:
            log.warning("ollama ps failed: %s", e)
            return False
        for m in ps:
            if (
                (m.get("name") or m.get("model")) == self.chat_model
                and m.get("size", 0)
                and m.get("size_vram", 0) < 0.97 * m["size"]
            ):
                log.warning(
                    "chat model is only %.0f%% on GPU; reloading", 100 * m.get("size_vram", 0) / m["size"]
                )
                await self.unload_gpu_models()
                await self.warm()
                return True
        return False

    async def warm(self) -> None:
        """Load the chat model so the first reply is fast."""
        try:
            await self.client.post(
                self.url + "/api/generate",
                json={
                    "model": self.chat_model,
                    "prompt": "",
                    "keep_alive": self.cfg["models"]["chat_keep_alive"],
                    # Same context size as chat calls, or the first reply would reload the model.
                    "options": {"num_ctx": self.cfg["models"]["chat_ctx"]},
                },
            )
        except Exception as e:
            log.warning("warm failed: %s", e)
