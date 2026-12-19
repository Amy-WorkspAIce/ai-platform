"""Plugin hooks (AMY-23): signed event webhooks and context hooks."""

import hashlib
import hmac
import json
import time

import httpx
import pytest
from amy_common.identity import SERVICE, use
from fastapi.testclient import TestClient

from app.config import ProviderConfig, Settings
from app.hooks import sign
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


class Plugin:
    """A pretend plugin service at http://plugin, behind the same transport as the model."""

    def __init__(self, llm, context="The office closes at 5pm on Fridays.", status=200):
        self.llm = llm
        self.context = context
        self.status = status
        self.calls: list[httpx.Request] = []

    def __call__(self, request: httpx.Request) -> httpx.Response:
        if request.url.host != "plugin":
            return self.llm(request)
        self.calls.append(request)
        if request.url.path == "/context":
            return httpx.Response(self.status, json={"context": self.context})
        return httpx.Response(self.status, json={})

    def bodies(self, path: str) -> list[dict]:
        return [json.loads(r.content) for r in self.calls if r.url.path == path]


def use_plugin(client, plugin):
    client.app.state.http = httpx.AsyncClient(transport=httpx.MockTransport(plugin))


def chat(client, headers, **body):
    body = {"model": "fake/m", "message": "When does the office close?", **body}
    with client.stream("POST", "/api/agent/chat", headers=headers, json=body) as resp:
        assert resp.status_code == 200, resp.read()
        return [json.loads(line[6:]) for line in resp.iter_lines() if line.startswith("data: ")]


def wait_for(check, seconds=3.0):
    end = time.time() + seconds
    while time.time() < end:
        if check():
            return True
        time.sleep(0.02)
    return False


def test_only_admins_manage_hooks(client):
    sam = sign_in(client, "sam", "member")
    alex = sign_in(client, "alex", "admin")
    body = {"name": "Log", "url": "http://plugin/events", "events": ["chat.replied"]}
    assert client.post("/api/hooks", headers=sam, json=body).status_code == 403
    assert client.get("/api/hooks", headers=sam).status_code == 403
    hook = client.post("/api/hooks", headers=alex, json=body).json()
    assert hook["secret"].startswith("whsec_") and hook["enabled"] and not hook["everyone"]
    listed = client.get("/api/hooks", headers=alex).json()
    assert [h["name"] for h in listed["hooks"]] == ["Log"] and "media.created" in listed["events"]
    bad = client.post("/api/hooks", headers=alex, json=body | {"events": ["nope"]})
    assert bad.status_code == 400
    assert client.post("/api/hooks", headers=alex, json=body | {"events": []}).status_code == 400
    fresh = client.patch(f"/api/hooks/{hook['id']}", headers=alex, json={"new_secret": True})
    assert fresh.json()["secret"] != hook["secret"]
    off = client.patch(f"/api/hooks/{hook['id']}", headers=alex, json={"enabled": False}).json()
    assert off["enabled"] is False
    assert client.delete(f"/api/hooks/{hook['id']}", headers=alex).status_code == 204
    assert client.delete(f"/api/hooks/{hook['id']}", headers=alex).status_code == 404


def test_a_finished_reply_is_sent_signed(client):
    plugin = Plugin(FakeLLM())
    use_plugin(client, plugin)
    hook = client.post("/api/hooks", headers=MAIN, json={
        "name": "Log", "url": "http://plugin/events", "events": ["chat.replied"],
    }).json()  # fmt: skip
    chat(client, MAIN)
    assert wait_for(lambda: plugin.bodies("/events"))
    request = next(r for r in plugin.calls if r.url.path == "/events")
    stamp = request.headers["X-Amy-Timestamp"]
    mac = hmac.new(hook["secret"].encode(), f"{stamp}.".encode() + request.content, hashlib.sha256)
    assert request.headers["X-Amy-Signature"] == "sha256=" + mac.hexdigest()
    assert request.headers["X-Amy-Event"] == "chat.replied"
    sent = json.loads(request.content)
    assert sent["data"]["reply"] == "Sure!" and sent["data"]["message"].startswith("When does")
    assert wait_for(lambda: client.get("/api/hooks", headers=MAIN).json()["hooks"][0]["last_status"] == 200)  # fmt: skip


def test_context_hooks_add_to_what_amy_knows(client):
    llm = FakeLLM()
    plugin = Plugin(llm)
    use_plugin(client, plugin)
    client.post("/api/hooks", headers=MAIN, json={
        "name": "Office wiki", "url": "http://plugin/context", "kind": "context",
    })  # fmt: skip
    chat(client, MAIN)
    system = llm.chat_requests[0]["messages"][0]["content"]
    assert "From Office wiki:\nThe office closes at 5pm on Fridays." in system
    asked = plugin.bodies("/context")[0]
    assert asked["data"]["message"] == "When does the office close?"

    plugin.status = 500
    chat(client, MAIN)
    assert "Office wiki" not in llm.chat_requests[-1]["messages"][0]["content"]
    hook = client.get("/api/hooks", headers=MAIN).json()["hooks"][0]
    assert hook["last_status"] == 500 and hook["last_error"]


def test_members_chats_reach_a_hook_only_when_it_says_everyone(client):
    llm = FakeLLM()
    plugin = Plugin(llm)
    use_plugin(client, plugin)
    sam = sign_in(client, "sam", "member")
    hook = client.post("/api/hooks", headers=MAIN, json={
        "name": "Wiki", "url": "http://plugin/context", "kind": "context",
    }).json()  # fmt: skip
    chat(client, sam)
    assert plugin.bodies("/context") == []
    client.patch(f"/api/hooks/{hook['id']}", headers=MAIN, json={"everyone": True})
    chat(client, sam)
    assert plugin.bodies("/context")[0]["person"] == "sam"


def test_the_test_button_reports_what_happened(client):
    plugin = Plugin(FakeLLM(), status=404)
    use_plugin(client, plugin)
    hook = client.post("/api/hooks", headers=MAIN, json={
        "name": "Broken", "url": "http://plugin/events", "events": ["media.created"],
    }).json()  # fmt: skip
    result = client.post(f"/api/hooks/{hook['id']}/test", headers=MAIN).json()
    assert result == {"ok": False, "status": 404, "error": result["error"]}
    assert "404" in result["error"]
    assert plugin.bodies("/events")[0]["type"] == "ping"


def test_sign_matches_tasks_webhooks():
    assert sign("s", "1", b"{}") == "sha256=" + hmac.new(b"s", b"1.{}", hashlib.sha256).hexdigest()
