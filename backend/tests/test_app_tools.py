"""Connected apps' tools load on demand when they'd crowd the context window."""

import asyncio

from app import connectors
from app.connectors import ChatApp, choose_open, open_app_tool
from app.tools import Tool, Toolset
from tests.test_agent import AUTH, client  # noqa: F401 - the client fixture


def app(app_id: str, name: str, tools: int = 30, size: int = 600) -> ChatApp:
    async def run(args: dict) -> str:
        return "ok"

    schema = {"type": "object", "properties": {"x": {"type": "string", "description": "y" * size}}}
    made = [Tool(f"{app_id}_tool{i}", f"{name} tool {i}", schema, run) for i in range(tools)]
    return ChatApp(app_id, name, f"{name} does things.\nMore detail.", made)


def test_small_tool_sets_are_all_open():
    apps = [app("tasks", "Tasks", tools=3, size=10), app("docs", "Docs", tools=3, size=10)]
    assert choose_open(apps, "hello", [], 16384) is False
    assert all(a.open for a in apps)


def test_big_tool_sets_open_only_what_the_chat_needs():
    apps = [app("tasks", "Tasks"), app("docs", "Docs"), app("sheets", "Sheets")]
    assert sum(a.tokens() for a in apps) > 16384 * connectors.APP_TOOL_SHARE
    assert choose_open(apps, "What's on my task board today?", [], 16384) is True
    assert [a.id for a in apps if a.open] == ["tasks"]

    # an app the conversation used recently stays open
    history = [{"role": "assistant", "content": "", "tool_calls": [
        {"function": {"name": "docs_tool3", "arguments": "{}"}}]}]  # fmt: skip
    choose_open(apps, "and now?", history, 16384)
    assert [a.id for a in apps if a.open] == ["docs"]

    text = connectors.prompt(apps)
    assert (
        "Sheets (closed: open_app(app='sheets'))" in text
        and "More detail" not in text.split("Sheets")[1]
    )


def test_open_app_loads_tools_into_the_running_chat():
    apps = [app("tasks", "Tasks"), app("docs", "Docs")]
    choose_open(apps, "hi", [], 16384)
    toolset = Toolset()
    opener = open_app_tool(apps, toolset)
    toolset.add(opener)
    assert set(toolset.tools) == {"open_app"}
    out = asyncio.run(opener.run({"app": "Tasks"}))
    assert "Tasks is open" in out and "tasks_tool0" in toolset.tools and apps[0].open
    assert len([n for n in toolset.tools if n.startswith("docs_")]) == 0


def test_context_length_setting(client):  # noqa: F811 - the fixture imported above
    info = client.get("/api/settings", headers=AUTH).json()["context"]
    assert info["tokens"] == info["default"] and info["chosen"] is None
    assert (
        client.put("/api/settings/context", headers=AUTH, json={"tokens": 12345}).status_code == 400
    )
    r = client.put("/api/settings/context", headers=AUTH, json={"tokens": 32768}).json()
    assert r["tokens"] == 32768 and r["chosen"] == 32768 and r["restarted"] is False
    r = client.put("/api/settings/context", headers=AUTH, json={"tokens": None}).json()
    assert r["tokens"] == r["default"]
