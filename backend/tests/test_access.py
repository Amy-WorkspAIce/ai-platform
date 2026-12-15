"""Settings > API keys and Settings > Providers."""

import httpx
import pytest
from fastapi.testclient import TestClient

from app.config import ProviderConfig, Settings
from app.main import create_app

KEY = "test-key"
MAIN = {"Authorization": f"Bearer {KEY}"}


@pytest.fixture
def client(tmp_path):
    settings = Settings(
        data_dir=tmp_path,
        api_key=KEY,
        ollama_url="",
        static_dir=tmp_path,
        providers=[ProviderConfig(name="envone", base_url="http://env/v1", api_key="s3")],
    )
    with TestClient(create_app(settings)) as c:
        yield c


def bearer(key: str) -> dict:
    return {"Authorization": f"Bearer {key}"}


def test_extra_keys(client, tmp_path):
    made = client.post("/api/keys", json={"name": "Open WebUI", "scope": "openai"}, headers=MAIN)
    assert made.status_code == 201
    key, record = made.json()["key"], made.json()["record"]
    assert key.startswith("amy-k-") and "hash" not in record and record["scope"] == "openai"
    # Only a hash is stored.
    assert key not in (tmp_path / "secrets" / "api_keys.json").read_text()

    # An OpenAI-only key reaches /v1 but nothing else.
    assert client.get("/v1/models", headers=bearer(key)).status_code == 200
    denied = client.get("/api/keys", headers=bearer(key))
    assert denied.status_code == 403 and "Open WebUI" in denied.json()["detail"]

    full = client.post("/api/keys", json={"name": "Script", "scope": "full"}, headers=MAIN).json()
    listed = client.get("/api/keys", headers=bearer(full["key"])).json()
    assert listed["you"] == "Script" and listed["main"]["source"] == "env"
    assert [k["name"] for k in listed["keys"]] == ["Open WebUI", "Script"]
    assert all(k["last_used_at"] for k in listed["keys"])

    assert client.delete(f"/api/keys/{record['id']}", headers=MAIN).status_code == 204
    assert client.get("/v1/models", headers=bearer(key)).status_code == 401
    assert client.delete(f"/api/keys/{record['id']}", headers=MAIN).status_code == 404
    assert client.get("/v1/models", headers=bearer("amy-k-made-up")).status_code == 401
    bad = client.post("/api/keys", json={"name": "x", "scope": "admin"}, headers=MAIN)
    assert bad.status_code == 422


def fake_upstream(monkeypatch, models=("llama", "qwen"), status=200):
    real = httpx.AsyncClient.get

    async def get(self, url, *args, **kwargs):
        if str(url).startswith("http://lan"):
            if status != 200:
                return httpx.Response(status, request=httpx.Request("GET", url))
            body = {"data": [{"id": m} for m in models]}
            return httpx.Response(200, json=body, request=httpx.Request("GET", url))
        return await real(self, url, *args, **kwargs)

    monkeypatch.setattr(httpx.AsyncClient, "get", get)


def test_providers(client, tmp_path, monkeypatch):
    fake_upstream(monkeypatch)
    listed = client.get("/api/providers", headers=MAIN).json()
    assert listed == [
        {"name": "envone", "kind": "openai", "base_url": "http://env/v1", "key_set": True,
         "enabled": True, "source": "env"}
    ]  # fmt: skip

    made = client.post(
        "/api/providers",
        json={"name": "lmstudio", "base_url": "http://lan:1234/v1/", "api_key": "sk-secret"},
        headers=MAIN,
    )
    assert made.status_code == 201, made.text
    assert made.json()["test"] == {"ok": True, "models": 2, "sample": ["llama", "qwen"]}
    added = made.json()["providers"][1]
    assert added["base_url"] == "http://lan:1234/v1" and added["key_set"]
    assert "sk-secret" not in made.text
    # Its models show up under its name straight away.
    ids = {m["id"] for m in client.get("/v1/models", headers=MAIN).json()["data"]}
    assert {"lmstudio/llama", "lmstudio/qwen"} <= ids

    assert client.post("/api/providers/lmstudio/test", headers=MAIN).json()["ok"]
    # Names: unique, lowercase; addresses must be http(s).
    for body in (
        {"name": "lmstudio", "base_url": "http://lan/v1"},
        {"name": "envone", "base_url": "http://lan/v1"},
        {"name": "Bad Name", "base_url": "http://lan/v1"},
        {"name": "ok", "base_url": "file:///etc"},
    ):
        assert client.post("/api/providers", json=body, headers=MAIN).status_code == 400
    # Env providers can't be changed here.
    assert (
        client.patch("/api/providers/envone", json={"enabled": False}, headers=MAIN).status_code
        == 400
    )
    assert client.delete("/api/providers/envone", headers=MAIN).status_code == 400

    # Turn off, clear the key, remove.
    off = client.patch(
        "/api/providers/lmstudio", json={"enabled": False, "clear_key": True}, headers=MAIN
    ).json()
    assert off[1]["enabled"] is False and off[1]["key_set"] is False
    ids = {m["id"] for m in client.get("/v1/models", headers=MAIN).json()["data"]}
    assert "lmstudio/llama" not in ids
    assert client.delete("/api/providers/lmstudio", headers=MAIN).status_code == 204
    assert client.delete("/api/providers/lmstudio", headers=MAIN).status_code == 404
    assert len(client.get("/api/providers", headers=MAIN).json()) == 1


def test_provider_check_failures(client, monkeypatch):
    fake_upstream(monkeypatch, status=401)
    body = {"name": "groq", "base_url": "http://lan/v1", "api_key": "wrong"}
    resp = client.post("/api/providers", json=body, headers=MAIN)
    assert resp.status_code == 400 and "refused the API key" in resp.json()["detail"]
    # Saved anyway when asked.
    resp = client.post("/api/providers", json=body | {"skip_test": True}, headers=MAIN)
    assert resp.status_code == 201 and resp.json()["test"] is None


def test_saved_providers_survive_restart(tmp_path, monkeypatch):
    fake_upstream(monkeypatch)
    settings = Settings(data_dir=tmp_path, api_key=KEY, ollama_url="", static_dir=tmp_path)
    with TestClient(create_app(settings)) as c:
        body = {"name": "vllm", "base_url": "http://lan/v1", "skip_test": True}
        c.post("/api/providers", json=body, headers=MAIN)
    with TestClient(create_app(settings)) as c:
        assert [p["name"] for p in c.get("/api/providers", headers=MAIN).json()] == ["vllm"]


def test_hub_service_accounts_from_before_scopes_only_read(client, tmp_path):
    """AMY-115 grants ({} and {"chats": true}) still mean what they did, now as scopes."""
    import hashlib

    key = "amy_" + "r" * 43
    body = {
        "name": "Claude-Bot",
        "key_hash": hashlib.sha256(key.encode()).hexdigest(),
        "grants": {},
    }
    # Only the hub (the main key) manages them.
    other = client.post("/api/keys", json={"name": "x", "scope": "full"}, headers=MAIN).json()
    assert client.put("/api/service-accounts/hub/abc", json=body,
                      headers=bearer(other["key"])).status_code == 403  # fmt: skip
    put = client.put("/api/service-accounts/hub/abc", json=body, headers=MAIN)
    assert put.status_code == 200 and put.json()["notes"] == []
    assert key not in (tmp_path / "secrets" / "api_keys.json").read_text()

    me = bearer(key)
    for path in ("/api/system", "/api/models/installed", "/api/providers", "/api/connectors",
                 "/v1/models"):  # fmt: skip
        assert client.get(path, headers=me).status_code not in (401, 403), path  # 409: no Ollama
    for method, path in [("GET", "/api/keys"), ("GET", "/api/settings"),
                         ("GET", "/api/conversations"), ("GET", "/api/memory"),
                         ("POST", "/api/providers"), ("POST", "/v1/chat/completions"),
                         ("DELETE", "/api/connectors/x"), ("PUT", "/api/service-accounts/hub/abc")]:  # fmt: skip
        r = client.request(method, path, headers=me, json={})
        detail = r.json()["detail"]
        assert r.status_code == 403 and ("scope" in detail or "can't" in detail), (method, path)

    # Listed in Settings > API keys, but removed only from the hub.
    listed = client.get("/api/keys", headers=MAIN).json()["keys"]
    hub = next(k for k in listed if k.get("source") == "hub")
    assert hub["name"] == "Claude-Bot" and hub["scope"] == "hub" and "hash" not in hub
    assert hub["scopes"] == ["connectors:read", "models:read", "providers:read", "status:read"]
    assert client.delete(f"/api/keys/{hub['id']}", headers=MAIN).status_code == 400

    # The chats grant adds conversations and memory, still read-only.
    body["grants"] = {"chats": True}
    client.put("/api/service-accounts/hub/abc", json=body, headers=MAIN)
    assert client.get("/api/conversations", headers=me).status_code == 200
    assert client.get("/api/memory", headers=me).status_code == 200
    assert client.post("/api/conversations", headers=me, json={}).status_code == 403

    assert client.delete("/api/service-accounts/hub/abc", headers=MAIN).status_code == 204
    assert client.get("/api/system", headers=me).status_code == 401


def test_hub_service_accounts_get_scopes(client):
    """AMY-116: the hub grants scopes; each route needs its own, and a 403 names it."""
    import hashlib
    import json
    from pathlib import Path

    from app.scopes import SCOPES

    assert SCOPES.uncovered(client.app) == []
    manifest = json.loads((Path(__file__).parents[2] / "amy-app.json").read_text("utf-8"))
    assert manifest["scopes"] == SCOPES.manifest()

    key = "amy_" + "s" * 43
    body = {"name": "Mem-Bot", "key_hash": hashlib.sha256(key.encode()).hexdigest(),
            "grants": {"scopes": ["memory:read", "memory:write", "fly:write"]}}  # fmt: skip
    put = client.put("/api/service-accounts/hub/m1", json=body, headers=MAIN)
    assert put.json()["notes"] == ["The AI Platform has no scope fly:write"]
    me = bearer(key)
    assert client.get("/api/memory", headers=me).status_code == 200
    r = client.post("/api/memory", headers=me, json={"text": "Likes tea"})
    assert r.status_code not in (401, 403), r.text
    r = client.get("/api/system", headers=me)
    assert r.status_code == 403 and "status:read" in r.json()["detail"]
    assert client.get("/api/keys", headers=me).status_code == 403
    got = client.get("/api/service-accounts/me", headers=me).json()
    assert got["scopes"] == ["memory:read", "memory:write"]
    assert client.get("/api/service-accounts/me", headers=MAIN).json()["scopes"] is None
