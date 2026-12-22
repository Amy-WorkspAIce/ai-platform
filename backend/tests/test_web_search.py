import asyncio
from pathlib import Path

import httpx
import pytest
from fastapi.testclient import TestClient

from app.config import Settings
from app.main import create_app
from app.tools import web
from app.tools.web import WebError, parse_duckduckgo

PAGES = Path(__file__).parent / "fixtures" / "search"
KEY = "test-key-123456"
AUTH = {"Authorization": f"Bearer {KEY}"}


def page(name: str) -> str:
    return (PAGES / name).read_text(encoding="utf-8")


def ddg_only(html: str):
    client = httpx.AsyncClient(
        transport=httpx.MockTransport(lambda r: httpx.Response(200, text=html))
    )
    return web._duckduckgo("weather forecast", client)


def test_saved_duckduckgo_pages_of_each_kind():
    direct = parse_duckduckgo(page("ddg_direct.html"))
    assert [r.url for r in direct] == [
        "https://weather.example.com/forecast",
        "https://news.example.org/storms",
    ]
    assert direct[0].title == "Weather Forecast - Example Weather"
    assert direct[0].snippet == "The 10-day forecast for your area."
    wrapped = parse_duckduckgo(page("ddg_redirect.html"))
    assert [r.url for r in wrapped] == ["https://weather.example.com/forecast"]


def test_duckduckgo_layout_change_is_a_clear_error():
    with pytest.raises(WebError, match="page has changed"):
        asyncio.run(ddg_only(page("ddg_changed.html")))


def test_duckduckgo_real_no_results_is_empty():
    assert asyncio.run(ddg_only(page("ddg_no_results.html"))) == []


def test_saved_searxng_answer():
    seen = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return httpx.Response(200, text=page("searxng.json"))

    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    settings = Settings(searxng_url="http://searx.lan:8888")
    provider, results, skipped = asyncio.run(web.search_detail("weather", settings, client))
    assert provider == "searxng" and skipped == []
    assert [r.url for r in results] == [
        "https://weather.example.com/forecast",
        "https://news.example.org/storms",
    ]
    assert seen[0].url.params["format"] == "json" and seen[0].url.path == "/search"


def test_settings_searxng_url_overrides_the_environment():
    class Prefs:
        searxng_url = "http://mine:8080"

    s = web.with_user_settings(Settings(searxng_url="http://env:8888"), Prefs())
    assert web.searxng_endpoint(s) == "http://mine:8080"
    assert web.with_user_settings(Settings(), None).searxng_url is None


@pytest.fixture
def client(tmp_path):
    settings = Settings(data_dir=tmp_path, api_key=KEY, ollama_url="", static_dir=tmp_path)
    with TestClient(create_app(settings)) as c:
        yield c


def test_search_settings_and_test_button(client):
    info = client.get("/api/settings", headers=AUTH).json()["search"]
    assert info["searxng_url"] is None and info["providers"] == ["duckduckgo"]
    bad = client.put("/api/settings/search", headers=AUTH, json={"searxng_url": "searx.lan"})
    assert bad.status_code == 400
    info = client.put(
        "/api/settings/search", headers=AUTH, json={"searxng_url": "http://searx.lan:8888/"}
    ).json()
    assert info["searxng_url"] == "http://searx.lan:8888"
    assert info["providers"] == ["searxng", "duckduckgo"]

    def upstream(request: httpx.Request) -> httpx.Response:
        if request.url.host == "searx.lan":
            return httpx.Response(403)
        return httpx.Response(200, text=page("ddg_direct.html"))

    client.app.state.http = httpx.AsyncClient(transport=httpx.MockTransport(upstream))
    r = client.post("/api/settings/search/test", headers=AUTH, json={"query": "weather"}).json()
    assert r["ok"] and r["provider"] == "duckduckgo" and len(r["results"]) == 2
    assert "JSON" in r["skipped"][0]

    def broken(request: httpx.Request) -> httpx.Response:
        if request.url.host == "searx.lan":
            return httpx.Response(503)
        return httpx.Response(200, text=page("ddg_changed.html"))

    client.app.state.http = httpx.AsyncClient(transport=httpx.MockTransport(broken))
    r = client.post("/api/settings/search/test", headers=AUTH, json={}).json()
    assert not r["ok"] and "page has changed" in r["error"]

    info = client.put("/api/settings/search", headers=AUTH, json={"searxng_url": None}).json()
    assert info["searxng_url"] is None
