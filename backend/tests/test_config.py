"""Settings from the environment (AMY_*)."""

import pytest

from app.config import Settings


@pytest.mark.parametrize("value", ["", "   ", "not json", '{"name": "x"}', "[1, 2]"])
def test_bad_or_blank_providers_dont_stop_the_platform(monkeypatch, value):
    # An empty Unraid template field sent AMY_PROVIDERS="" and the platform exited with code 1.
    monkeypatch.setenv("AMY_PROVIDERS", value)
    assert Settings(_env_file=None).providers == []


def test_providers_from_json(monkeypatch):
    monkeypatch.setenv("AMY_PROVIDERS", '[{"name": "vllm", "base_url": "http://h:8000/v1"}]')
    s = Settings(_env_file=None)
    assert [(p.name, p.base_url, p.api_key) for p in s.providers] == [
        ("vllm", "http://h:8000/v1", None)
    ]
    monkeypatch.setenv(
        "AMY_PROVIDERS", '{"name": "one", "base_url": "http://o/v1", "api_key": "k"}'
    )
    assert Settings(_env_file=None).providers[0].name == "one"


def test_blank_ollama_url_still_means_none(monkeypatch):
    monkeypatch.setenv("AMY_OLLAMA_URL", "")
    assert Settings(_env_file=None).ollama_url == ""
