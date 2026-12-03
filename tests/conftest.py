"""Shared fixtures: keep every test away from the real config, data and home folders."""

from __future__ import annotations

import httpx
import pytest

from shiori import config, models


@pytest.fixture(autouse=True)
def isolated_paths(tmp_path_factory, monkeypatch):
    """Point every Shiori path at a throwaway directory for the duration of one test."""
    root = tmp_path_factory.mktemp("shiori-paths")
    config_dir = root / "config"
    data_dir = root / "data"
    monkeypatch.setattr(config, "CONFIG_DIR", config_dir)
    monkeypatch.setattr(config, "CONFIG_FILE", config_dir / "config.toml")
    monkeypatch.setattr(config, "DATA_DIR", data_dir)
    monkeypatch.setattr(config, "CACHE_DIR", root / "cache")
    monkeypatch.setattr(config, "DB_FILE", data_dir / "shiori.db")
    monkeypatch.setattr(config, "LOG_FILE", data_dir / "daemon.log")
    monkeypatch.setitem(config.DEFAULTS["companion"], "home_dir", str(root / "home"))
    return root


@pytest.fixture(autouse=True)
def no_real_ollama(monkeypatch):
    """A model-picker Ollama client built without a test transport never reaches a real server.

    Tests that need Ollama answers pass their own client or replace models.Ollama.
    """
    original = models.Ollama.__init__

    def refuse(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("tests never talk to a real Ollama", request=request)

    def init(self, url, client=None):
        original(self, url, client or httpx.AsyncClient(transport=httpx.MockTransport(refuse)))

    monkeypatch.setattr(models.Ollama, "__init__", init)
