"""AMY-24 and AMY-131 over /v1: text completions, embeddings from any provider, embedding
models in /v1/models, connected-app tools (amy_tools) under the approval rules, and Ollama
getting the chosen context length with every request."""

import json

import httpx
import pytest
from fastapi.testclient import TestClient

from app.config import ProviderConfig, Settings
from app.connectors import ChatApp
from app.main import create_app
from app.tools import Tool

KEY = "test-key-123456"
AUTH = {"Authorization": f"Bearer {KEY}"}


@pytest.fixture
def ollama(tmp_path):
    settings = Settings(
        data_dir=tmp_path,
        api_key=KEY,
        ollama_url="http://ollama:11434",
        static_dir=tmp_path,
        catalog_warmup=False,
        providers=[ProviderConfig(name="cloud", base_url="http://cloud/v1", api_key="k")],
    )
    with TestClient(create_app(settings)) as c:
        yield c


def mock(client, handler):
    seen: list[httpx.Request] = []

    def record(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return handler(request)

    client.app.state.http = httpx.AsyncClient(transport=httpx.MockTransport(record))
    return seen


def test_chat_carries_the_chosen_context_length(ollama):
    ollama.put("/api/settings/context", headers=AUTH, json={"tokens": 32768})
    seen = mock(
        ollama,
        lambda r: httpx.Response(200, json={"message": {"content": "hi"}, "done": True}),
    )
    r = ollama.post(
        "/v1/chat/completions",
        headers=AUTH,
        json={"model": "ollama/qwen3:8b", "messages": [{"role": "user", "content": "yo"}]},
    )
    assert r.status_code == 200 and r.json()["choices"][0]["message"]["content"] == "hi"
    sent = json.loads(seen[0].content)
    assert seen[0].url.path == "/api/chat" and sent["options"]["num_ctx"] == 32768


def test_text_completions_continue_the_prompt(ollama):
    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        if body.get("stream"):
            lines = [{"response": "lo "}, {"response": "world"}, {"done": True}]
            return httpx.Response(200, content="".join(json.dumps(x) + "\n" for x in lines))
        return httpx.Response(200, json={"response": " world", "done": True, "eval_count": 2})

    seen = mock(ollama, handler)
    r = ollama.post(
        "/v1/completions",
        headers=AUTH,
        json={"model": "ollama/qwen2.5-coder:7b", "prompt": "hello", "max_tokens": 5},
    )
    body = r.json()
    assert body["object"] == "text_completion" and body["choices"][0]["text"] == " world"
    sent = json.loads(seen[0].content)
    assert seen[0].url.path == "/api/generate" and sent["raw"] is True
    assert sent["options"]["num_predict"] == 5 and sent["options"]["num_ctx"] > 0

    r = ollama.post(
        "/v1/completions",
        headers=AUTH,
        json={"model": "ollama/qwen2.5-coder:7b", "prompt": "hel", "stream": True},
    )
    chunks = [
        json.loads(line[5:])
        for line in r.text.splitlines()
        if line.startswith("data:") and "[DONE]" not in line
    ]
    assert "".join(c["choices"][0]["text"] for c in chunks) == "lo world"
    assert r.text.rstrip().endswith("data: [DONE]")


def test_completions_and_embeddings_pass_through_other_providers(ollama):
    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        if request.url.path == "/v1/completions":
            return httpx.Response(200, json={"object": "text_completion", "model": body["model"],
                                             "choices": [{"text": "!", "index": 0}]})  # fmt: skip
        assert request.url.path == "/v1/embeddings" and body["dimensions"] == 64
        return httpx.Response(
            200, json={"object": "list", "data": [{"index": 0, "embedding": [0.1, 0.2]}]}
        )

    seen = mock(ollama, handler)
    r = ollama.post("/v1/completions", headers=AUTH, json={"model": "cloud/old", "prompt": "x"})
    assert r.json()["choices"][0]["text"] == "!" and seen[0].headers["authorization"] == "Bearer k"
    r = ollama.post(
        "/v1/embeddings",
        headers=AUTH,
        json={"model": "cloud/text-embedding-3-small", "input": "hi", "dimensions": 64},
    )
    assert r.json()["model"] == "cloud/text-embedding-3-small"
    assert r.json()["data"][0]["embedding"] == [0.1, 0.2]


def test_embeddings_by_provider_and_model(ollama):
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/api/tags":
            return httpx.Response(
                200,
                json={"models": [
                    {"name": "bge-m3:latest", "capabilities": ["embedding"]},
                    {"name": "qwen3:8b", "capabilities": ["completion", "tools"]},
                ]},
            )  # fmt: skip
        if request.url.path == "/api/embed":
            body = json.loads(request.content)
            assert body["model"] == "bge-m3:latest"
            return httpx.Response(200, json={"embeddings": [[1.0] for _ in body["input"]]})
        if request.url.path == "/v1/models":
            return httpx.Response(200, json={"data": [{"id": "bge-m3:latest"}, {"id": "qwen3:8b"}]})
        return httpx.Response(404)

    mock(ollama, handler)
    ollama.app.state.ollama_admin.client = ollama.app.state.http
    r = ollama.post(
        "/v1/embeddings", headers=AUTH, json={"model": "ollama/bge-m3", "input": ["a", "b"]}
    )
    assert r.status_code == 200 and len(r.json()["data"]) == 2
    bad = ollama.post("/v1/embeddings", headers=AUTH, json={"model": "qwen3:8b", "input": "a"})
    assert bad.status_code == 400
    models = {m["id"]: m for m in ollama.get("/v1/models", headers=AUTH).json()["data"]}
    assert models["ollama/bge-m3:latest"]["capability"] == "embedding"
    assert models["ollama/qwen3:8b"]["capability"] == "chat"
    assert models["ollama/qwen3:8b"]["tools"] is True


def apps_with(ran: list):
    async def read(args: dict) -> str:
        ran.append(("read", args))
        return "3 tasks due today"

    async def write(args: dict) -> str:
        ran.append(("write", args))
        return "created"

    schema = {"type": "object", "properties": {"title": {"type": "string"}}}
    tools = [
        Tool("tasks_list_tasks", "List tasks", schema, read),
        Tool("tasks_create_task", "Create a task", schema, write, mutating=True),
    ]
    return [ChatApp("tasks", "Tasks", "Tasks keeps the to-do list.", tools)]


def scripted(turns: list[dict], sent: list):
    def handler(request: httpx.Request) -> httpx.Response:
        sent.append(json.loads(request.content))
        return httpx.Response(200, json={**turns[len(sent) - 1], "done": True})

    return handler


def call(name: str, args: dict) -> dict:
    return {
        "message": {"content": "", "tool_calls": [{"function": {"name": name, "arguments": args}}]}
    }


def test_amy_tools_run_reads_and_refuse_unapproved_changes(ollama, monkeypatch):
    ran: list = []

    async def for_chat():
        return apps_with(ran)

    monkeypatch.setattr(ollama.app.state.connectors, "for_chat", for_chat)
    sent: list = []
    mock(
        ollama,
        scripted(
            [
                call("tasks_list_tasks", {}),
                call("tasks_create_task", {"title": "Buy milk"}),
                {"message": {"content": "You have 3 tasks; I couldn't add Buy milk."}},
            ],
            sent,
        ),
    )
    r = ollama.post(
        "/v1/chat/completions",
        headers=AUTH,
        json={"model": "ollama/qwen3:8b", "amy_tools": True,
              "messages": [{"role": "user", "content": "what's due? add buy milk"}]},
    )  # fmt: skip
    body = r.json()
    assert body["choices"][0]["message"]["content"].startswith("You have 3 tasks")
    assert ran == [("read", {})]
    assert body["amy_tool_calls"] == [
        {"name": "tasks_list_tasks", "ok": True},
        {"name": "tasks_create_task", "ok": False, "refused": "needs approval"},
    ]
    assert "amy_tools" not in sent[0]
    assert {t["function"]["name"] for t in sent[0]["tools"]} >= {"tasks_create_task"}
    assert (
        sent[0]["messages"][0]["role"] == "system" and "Tasks" in sent[0]["messages"][0]["content"]
    )
    refused = [m for m in sent[2]["messages"] if m["role"] == "tool"][-1]
    assert "approval" in refused["content"]


def test_amy_tools_change_when_an_always_allow_rule_covers_it(ollama, monkeypatch):
    ran: list = []

    async def for_chat():
        return apps_with(ran)

    monkeypatch.setattr(ollama.app.state.connectors, "for_chat", for_chat)
    monkeypatch.setattr(
        ollama.app.state.approval_rules,
        "allowed_by",
        lambda tool, args, ws, destructive=False: "Always: create task",
    )
    sent: list = []
    mock(
        ollama,
        scripted(
            [call("tasks_create_task", {"title": "Buy milk"}), {"message": {"content": "Added."}}],
            sent,
        ),
    )
    r = ollama.post(
        "/v1/chat/completions",
        headers=AUTH,
        json={"model": "ollama/qwen3:8b", "amy_tools": True, "stream": True,
              "messages": [{"role": "user", "content": "add buy milk"}]},
    )  # fmt: skip
    assert ran == [("write", {"title": "Buy milk"})]
    first = json.loads(r.text.split("\n\n")[0][5:])
    assert first["choices"][0]["delta"]["content"] == "Added."
    assert first["amy_tool_calls"][0]["allowed_by"] == "Always: create task"
    assert r.text.rstrip().endswith("data: [DONE]")


def test_amy_tools_refuses_mixing_with_client_tools(ollama, monkeypatch):
    async def for_chat():
        return apps_with([])

    monkeypatch.setattr(ollama.app.state.connectors, "for_chat", for_chat)
    r = ollama.post(
        "/v1/chat/completions",
        headers=AUTH,
        json={"model": "ollama/m", "amy_tools": True, "messages": [],
              "tools": [{"type": "function", "function": {"name": "x", "parameters": {}}}]},
    )  # fmt: skip
    assert r.status_code == 400
