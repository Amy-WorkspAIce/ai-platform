"""Chat list (AMY-70): search, pin, archive, project folder instructions."""

import pytest
from amy_common.identity import SERVICE, use
from fastapi.testclient import TestClient

from app.config import ProviderConfig, Settings
from app.main import create_app
from tests.test_accounts import MAIN, SECRET, sign_in
from tests.test_memory_context import FakeLLM
from tests.test_personas import chat


@pytest.fixture
def client(tmp_path):
    settings = Settings(data_dir=tmp_path, api_key="test-key", ollama_url="", static_dir=tmp_path,
                        hub_secret=SECRET, hub_url="http://amy-hub:8480",
                        providers=[ProviderConfig(name="fake", base_url="http://fake/v1")])  # fmt: skip
    with TestClient(create_app(settings)) as c:
        yield c
    use(SERVICE)


def new_chat(client, title, headers=MAIN, *messages):
    conv = client.post("/api/conversations", headers=headers, json={"title": title}).json()
    for role, text in messages:
        client.post(f"/api/conversations/{conv['id']}/messages", headers=headers,
                    json={"role": role, "content": text})  # fmt: skip
    return conv["id"]


def titles(client, headers=MAIN, **params):
    return [
        c["title"] for c in client.get("/api/conversations", headers=headers, params=params).json()
    ]


def test_pinned_chats_come_first_and_archived_ones_leave_the_list(client):
    old = new_chat(client, "Old")
    new_chat(client, "New")
    gone = new_chat(client, "Gone")
    pinned = client.patch(f"/api/conversations/{old}", headers=MAIN, json={"pinned": True}).json()
    assert pinned["pinned"] is True
    assert titles(client) == ["Old", "Gone", "New"]
    client.patch(f"/api/conversations/{gone}", headers=MAIN, json={"archived": True})
    assert titles(client) == ["Old", "New"]
    assert titles(client, archived="true") == ["Gone"]
    client.patch(f"/api/conversations/{gone}", headers=MAIN, json={"archived": False})
    assert "Gone" in titles(client)
    assert (
        client.patch("/api/conversations/nope", headers=MAIN, json={"pinned": True}).status_code
        == 404
    )


def test_search_finds_titles_and_messages_but_only_your_own(client):
    new_chat(client, "Trip to Lisbon", MAIN, ("user", "Plan three days"))
    new_chat(
        client,
        "Groceries",
        MAIN,
        ("user", "eggs, milk"),
        ("assistant", "Got it. The Lisbon market sells eggs too."),
    )
    new_chat(client, "Other", MAIN, ("user", "nothing here"))
    sam = sign_in(client, "sam", "member")
    new_chat(client, "Sam in Lisbon", sam)
    found = client.get("/api/conversations/search", headers=MAIN, params={"q": "lisbon"}).json()
    assert {c["title"] for c in found} == {"Trip to Lisbon", "Groceries"}
    groceries = next(c for c in found if c["title"] == "Groceries")
    assert "Lisbon market" in groceries["match"]
    both = client.get("/api/conversations/search", headers=MAIN, params={"q": "lisbon eggs"}).json()
    assert [c["title"] for c in both] == ["Groceries"]
    assert (
        client.get("/api/conversations/search", headers=MAIN, params={"q": ""}).status_code == 422
    )


def test_a_folders_instructions_reach_every_chat_in_it(client):
    folder = client.post("/api/folders", headers=MAIN, json={"name": "Garden"}).json()
    changed = client.patch(f"/api/folders/{folder['id']}", headers=MAIN,
                           json={"instructions": "We grow vegetables in raised beds."}).json()  # fmt: skip
    assert changed["instructions"] == "We grow vegetables in raised beds."
    llm = FakeLLM()
    chat(client, llm, MAIN, folder_id=folder["id"])
    system = llm.chat_requests[0]["messages"][0]["content"]
    assert 'project folder "Garden"' in system and "raised beds" in system
    chat(client, llm, MAIN)
    assert "raised beds" not in llm.chat_requests[-1]["messages"][0]["content"]
