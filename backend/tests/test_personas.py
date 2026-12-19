"""Personas (AMY-23): saved assistants to pick per chat."""

import json

import httpx
import pytest
from amy_common.identity import SERVICE, use
from fastapi.testclient import TestClient

from app.config import ProviderConfig, Settings
from app.main import create_app
from tests.test_accounts import MAIN, SECRET, sign_in
from tests.test_memory_context import FakeLLM


@pytest.fixture
def client(tmp_path):
    settings = Settings(data_dir=tmp_path, api_key="test-key", ollama_url="", static_dir=tmp_path,
                        hub_secret=SECRET, hub_url="http://amy-hub:8480",
                        providers=[ProviderConfig(name="fake", base_url="http://fake/v1")])  # fmt: skip
    with TestClient(create_app(settings)) as c:
        yield c
    use(SERVICE)


def chat(client, llm, headers, **body):
    client.app.state.http = httpx.AsyncClient(transport=httpx.MockTransport(llm))
    body = {"model": "fake/m", "message": "Hello there", **body}
    with client.stream("POST", "/api/agent/chat", headers=headers, json=body) as resp:
        assert resp.status_code == 200, resp.read()
        return [json.loads(line[6:]) for line in resp.iter_lines() if line.startswith("data: ")]


def test_personas_are_your_own_unless_shared(client):
    alex = sign_in(client, "alex", "admin")
    sam = sign_in(client, "sam", "member")
    coach = client.post("/api/personas", headers=sam, json={"name": "Coach", "emoji": "🏃",
                        "instructions": "Be upbeat and brief."}).json()  # fmt: skip
    assert coach["mine"] and not coach["shared"] and coach["memory"]
    assert [p["name"] for p in client.get("/api/personas", headers=alex).json()] == []
    shared = client.post("/api/personas", headers=sam, json={"name": "Team", "shared": True})
    assert shared.status_code == 403
    editor = client.post(
        "/api/personas", headers=alex, json={"name": "Editor", "shared": True}
    ).json()
    assert [p["name"] for p in client.get("/api/personas", headers=sam).json()] == [
        "Coach",
        "Editor",
    ]
    assert (
        client.patch(f"/api/personas/{editor['id']}", headers=sam, json={"name": "x"}).status_code
        == 403
    )
    assert client.delete(f"/api/personas/{coach['id']}", headers=alex).status_code == 404
    changed = client.patch(f"/api/personas/{coach['id']}", headers=sam, json={"web": False}).json()
    assert changed["web"] is False and changed["name"] == "Coach"
    assert client.delete(f"/api/personas/{coach['id']}", headers=sam).status_code == 204
    assert [p["name"] for p in client.get("/api/personas", headers=sam).json()] == ["Editor"]


def test_a_chat_follows_its_persona(client):
    persona = client.post("/api/personas", headers=MAIN, json={
        "name": "Pirate", "instructions": "Talk like a pirate.", "web": False, "memory": False,
    }).json()  # fmt: skip
    client.app.state.db.add_memory("Prefers concise answers", "preferences")
    llm = FakeLLM()
    events = chat(client, llm, MAIN, persona_id=persona["id"])
    system = llm.chat_requests[0]["messages"][0]["content"]
    assert system.startswith("You are Pirate,") and "Talk like a pirate." in system
    assert "Prefers concise answers" not in system
    tools = {t["function"]["name"] for t in llm.chat_requests[0].get("tools", [])}
    assert "web_search" not in tools and "recall_memory" not in tools
    assert llm.extract_requests == []

    conv = next(e for e in events if e.get("conversation_id"))["conversation_id"]
    assert (
        client.get(f"/api/conversations/{conv}", headers=MAIN).json()["settings"]["persona"]
        == persona["id"]
    )
    chat(client, llm, MAIN, conversation_id=conv)
    assert llm.chat_requests[-1]["messages"][0]["content"].startswith("You are Pirate,")
    chat(client, llm, MAIN, conversation_id=conv, persona_id="")
    assert llm.chat_requests[-1]["messages"][0]["content"].startswith("You are Amy,")


def test_a_persona_can_choose_the_model(client):
    persona = client.post(
        "/api/personas", headers=MAIN, json={"name": "Writer", "model": "fake/w"}
    ).json()
    llm = FakeLLM()
    chat(client, llm, MAIN, model="auto", persona_id=persona["id"])
    assert llm.chat_requests[0]["model"] == "w"
    chat(client, llm, MAIN, model="fake/m", persona_id=persona["id"])
    assert llm.chat_requests[-1]["model"] == "m"
    assert client.post("/api/agent/chat", headers=MAIN,
                       json={"model": "fake/m", "message": "hi", "persona_id": "nope"}).status_code == 404  # fmt: skip
