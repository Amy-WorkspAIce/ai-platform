"""Per-person accounts (AMY-140): own chats, folders, memories and media; members chat,
admins manage; Amy calls the suite's apps as the person she's helping."""

import asyncio
import time

import httpx
import pytest
from amy_common.identity import Actor, _actor, sign_token, use
from fastapi.testclient import TestClient

from app.accounts import Accounts, member_may
from app.config import Settings
from app.main import create_app

KEY = "test-key"
SECRET = "hub-secret"
MAIN = {"Authorization": f"Bearer {KEY}"}


@pytest.fixture
def client(tmp_path):
    settings = Settings(data_dir=tmp_path, api_key=KEY, ollama_url="", static_dir=tmp_path,
                        hub_secret=SECRET, hub_url="http://amy-hub:8480")  # fmt: skip
    with TestClient(create_app(settings)) as c:
        yield c


def sign_in(client, name: str, role: str) -> dict:
    claims = {"name": name, "role": role, "aud": "ai-platform", "jti": f"{name}-{time.time()}",
              "exp": time.time() + 60}  # fmt: skip
    r = client.post("/api/auth/hub", json={"token": sign_token(SECRET, claims)})
    assert r.status_code == 200, r.text
    return {"Authorization": f"Bearer {r.json()['session']}"}


def test_each_person_has_their_own_chats(client):
    before = client.post("/api/conversations", headers=MAIN, json={"title": "From before"}).json()
    alex = sign_in(client, "alex", "admin")
    sam = sign_in(client, "sam", "member")

    assert [c["title"] for c in client.get("/api/conversations", headers=alex).json()] == [
        "From before"
    ]
    assert client.get("/api/conversations", headers=sam).json() == []
    mine = client.post("/api/conversations", headers=sam, json={"title": "Sam's"}).json()
    assert [c["title"] for c in client.get("/api/conversations", headers=sam).json()] == ["Sam's"]
    assert "Sam's" not in [
        c["title"] for c in client.get("/api/conversations", headers=alex).json()
    ]
    assert client.get(f"/api/conversations/{before['id']}", headers=sam).status_code == 404
    assert client.patch(f"/api/conversations/{before['id']}", headers=sam,
                        json={"title": "x"}).status_code == 404  # fmt: skip
    assert client.delete(f"/api/conversations/{before['id']}", headers=sam).status_code == 404
    assert client.post(f"/api/conversations/{before['id']}/messages", headers=sam,
                       json={"role": "user", "content": "hi"}).status_code == 404  # fmt: skip
    assert client.get(f"/api/conversations/{mine['id']}", headers=alex).status_code == 404

    folder = client.post("/api/folders", headers=sam, json={"name": "Work"}).json()
    assert client.get("/api/folders", headers=alex).json() == []
    assert client.patch(f"/api/folders/{folder['id']}", headers=alex,
                        json={"name": "x"}).status_code == 404  # fmt: skip
    assert client.delete(f"/api/folders/{folder['id']}", headers=alex).status_code == 404
    assert client.patch(f"/api/conversations/{mine['id']}", headers=sam,
                        json={"folder_id": folder["id"]}).status_code == 200  # fmt: skip


def test_each_person_has_their_own_memories(client):
    alex = sign_in(client, "alex", "admin")
    sam = sign_in(client, "sam", "member")
    client.post("/api/memory", headers=alex, json={"text": "Alex likes tea"})
    fact = client.post("/api/memory", headers=sam, json={"text": "Sam likes coffee"}).json()

    def texts(who):
        body = client.get("/api/memory", headers=who).json()
        facts = body["facts"] if isinstance(body, dict) else body
        return [f["text"] for f in facts]

    assert texts(alex) == ["Alex likes tea"] and texts(MAIN) == ["Alex likes tea"]
    assert texts(sam) == ["Sam likes coffee"]
    assert client.delete(f"/api/memory/{fact['id']}", headers=alex).status_code == 404
    assert client.delete(f"/api/memory/{fact['id']}", headers=sam).status_code == 204


def test_members_chat_and_admins_manage(client):
    sign_in(client, "alex", "admin")
    sam = sign_in(client, "sam", "member")
    assert client.get("/api/system", headers=sam).status_code == 200
    assert client.get("/api/keys", headers=sam).status_code == 403
    assert (
        client.put("/api/settings/context", headers=sam, json={"tokens": 8192}).status_code == 403
    )
    assert client.post("/api/models/pull", headers=sam, json={"name": "x"}).status_code == 403
    assert client.get("/api/rules", headers=sam).status_code == 403
    assert client.get("/api/workspaces", headers=sam).status_code == 403
    agent = {"model": "any", "message": "ls", "mode": "agent"}
    r = client.post("/api/agent/chat", headers=sam, json=agent)
    assert r.status_code == 403 and "agent mode" in r.json()["detail"]
    assert client.get("/api/keys", headers=sign_in(client, "kim", "admin")).status_code == 200
    assert client.post("/api/conversations", headers={"Authorization": "Bearer aip_nope"},
                       json={}).status_code == 401  # fmt: skip


def test_member_routes():
    assert member_may("POST", "/api/conversations/abc/messages")
    assert member_may("POST", "/v1/chat/completions")
    assert not member_may("PUT", "/api/memory/settings")
    assert not member_may("DELETE", "/api/connectors/tasks")
    assert not member_may("POST", "/api/voices")


def hub_answering(status: int):
    calls = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(request)
        if status != 200:
            return httpx.Response(status, json={"detail": "no"})
        return httpx.Response(200, json={"access": "person-token", "expires_in": 300})

    return httpx.AsyncClient(transport=httpx.MockTransport(handler)), calls


class FakePeople:
    class identity:
        secret = SECRET

        @staticmethod
        def owner():
            return "alex"


def test_amy_calls_apps_as_the_person():
    http, calls = hub_answering(200)
    accounts = Accounts(FakePeople(), "http://amy-hub:8480", KEY, lambda: http)

    async def run(actor):
        use(actor)
        return await accounts.token_for("tasks")

    assert asyncio.run(run(Actor("you", "service"))) is None
    assert asyncio.run(run(Actor("sam", "member"))) == "person-token"
    assert asyncio.run(run(Actor("sam", "member"))) == "person-token"
    assert len(calls) == 1
    sent = calls[0]
    assert sent.url == "http://amy-hub:8480/api/people/tokens"
    assert sent.headers["authorization"] == f"Bearer {KEY}"

    down, _ = hub_answering(404)
    accounts = Accounts(FakePeople(), "http://amy-hub:8480", KEY, lambda: down)
    assert asyncio.run(run(Actor("alex", "admin"))) is None
    with pytest.raises(PermissionError):
        asyncio.run(run(Actor("sam", "member")))


def test_whose_data():
    accounts = Accounts(FakePeople(), None, KEY, lambda: None)

    def who(actor):
        token = use(actor)
        try:
            return accounts.owner_key()
        finally:
            _actor.reset(token)

    assert who(Actor("you", "service")) == ("", True)
    assert who(Actor("alex", "admin")) == ("", False)
    assert who(Actor("sam", "member")) == ("sam", False)
