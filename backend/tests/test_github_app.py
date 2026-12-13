"""GitHub as a connected app: its tools (against a stand-in GitHub API) and its settings."""

import asyncio
import base64
import json

import httpx
import pytest

from app import github_app
from app.tools.workspace import ToolError
from tests.test_agent import AUTH, client  # noqa: F401 - the client fixture

ISSUE = {"number": 7, "title": "Crash on start", "state": "open", "user": {"login": "alex"},
         "comments": 1, "labels": [{"name": "bug"}], "assignees": [], "body": "It crashes.",
         "html_url": "https://github.com/o/r/issues/7"}  # fmt: skip


def fake_github(calls: list):
    def handle(request: httpx.Request) -> httpx.Response:
        path, method = request.url.path, request.method
        body = json.loads(request.content) if request.content else None
        calls.append((method, path, body, request.headers.get("Authorization")))
        if path == "/user/repos":
            return httpx.Response(
                200, json=[{"full_name": "o/r", "private": True, "description": "Repo"}]
            )
        if path == "/repos/o/r/issues/7":
            return httpx.Response(200, json=ISSUE)
        if path == "/repos/o/r/issues/7/comments" and method == "GET":
            return httpx.Response(200, json=[{"user": {"login": "sam"}, "body": "Same here"}])
        if path == "/repos/o/r/issues" and method == "POST":
            return httpx.Response(201, json={"number": 8, "title": body["title"],
                                             "html_url": "https://github.com/o/r/issues/8"})  # fmt: skip
        if path == "/repos/o/r/contents/README.md":
            content = base64.b64encode(b"# Hello\n").decode()
            return httpx.Response(200, json={"encoding": "base64", "content": content})
        if path == "/repos/o/r/contents/":
            return httpx.Response(
                200, json=[{"name": "src", "type": "dir"}, {"name": "a.py", "type": "file"}]
            )
        if path == "/repos/o/missing/issues/1":
            return httpx.Response(404, json={"message": "Not Found"})
        return httpx.Response(404, json={"message": f"unhandled {path}"})

    return handle


@pytest.fixture
def tools():
    calls: list = []
    http = httpx.AsyncClient(transport=httpx.MockTransport(fake_github(calls)))
    made = {t.name: t for t in github_app.github_tools(lambda: "ghp_test", http)}
    return made, calls


def run(tool, **args):
    return asyncio.run(tool.run(args))


def test_reading(tools):
    t, calls = tools
    assert "o/r (private): Repo" in run(t["github_list_repos"])
    text = run(t["github_get_issue"], repo="o/r", number=7)
    assert "Issue o/r#7: Crash on start" in text and "[bug]" in text and "sam: Same here" in text
    assert calls[0][3] == "Bearer ghp_test"
    assert run(t["github_get_file"], repo="o/r", path="README.md") == "o/r/README.md:\n# Hello\n"
    assert "- src/" in run(t["github_get_file"], repo="https://github.com/o/r", path="")


def test_changes_are_marked_and_sent(tools):
    t, calls = tools
    assert {n for n, x in t.items() if x.mutating} == {
        "github_create_issue", "github_comment", "github_update_issue"}  # fmt: skip
    out = run(t["github_create_issue"], repo="o/r", title="New bug", labels=["bug"])
    assert out.startswith("Created o/r#8") and calls[-1][2] == {
        "title": "New bug",
        "body": "",
        "labels": ["bug"],
    }


def test_errors_are_explained(tools):
    t, _ = tools
    with pytest.raises(ToolError, match="owner/name"):
        run(t["github_get_issue"], repo="nope", number=1)
    with pytest.raises(ToolError, match="404.*can't see it"):
        run(t["github_get_issue"], repo="o/missing", number=1)
    no_token = github_app.github_tools(lambda: None, httpx.AsyncClient())[0]
    with pytest.raises(ToolError, match="No GitHub token"):
        run(no_token)


def test_settings_token_and_chat_offer(client, monkeypatch):  # noqa: F811
    from app.api import settings as settings_api

    async def fake_verify(token, http):
        if token != "ghp_good_token":
            raise ValueError("GitHub rejected this token.")
        return "alex", ["repo"]

    monkeypatch.setattr(settings_api, "verify_github_token", fake_verify)
    status = client.get("/api/settings", headers=AUTH).json()["github"]
    assert status["token_set"] is False and len(status["tools"]) == 11
    assert (
        client.put(
            "/api/settings/github", headers=AUTH, json={"token": "ghp_bad_token"}
        ).status_code
        == 400
    )
    r = client.put("/api/settings/github", headers=AUTH, json={"token": "ghp_good_token"}).json()
    assert r["token_set"] and r["username"] == "alex" and r["scopes"] == ["repo"]
    assert "ghp_good_token" not in json.dumps(client.get("/api/settings", headers=AUTH).json())

    apps = asyncio.run(client.app.state.connectors.for_chat())
    gh = next(a for a in apps if a.id == "github")
    assert "as alex" in gh.instructions and len(gh.tools) == 11
    # agent mode's git gets the same token
    assert client.app.state.user_settings.github().token == "ghp_good_token"

    client.put("/api/settings/github/enabled", headers=AUTH, json={"enabled": False})
    assert all(a.id != "github" for a in asyncio.run(client.app.state.connectors.for_chat()))
    assert client.delete("/api/settings/github", headers=AUTH).json()["token_set"] is False


def test_repo_words_load_the_github_tools():
    from app.connectors import ChatApp

    gh = ChatApp("github", "GitHub", "", [], aliases=github_app.ALIASES)
    for text in ("clone the tavern repo", "any open pull requests?", "check my repositories",
                 "what's on GitHub", "review PR 12"):  # fmt: skip
        assert gh.mentioned_in(text), text
    assert not gh.mentioned_in("add a task for the report")


def test_agent_mode_is_told_git_is_signed_in(tmp_path):
    from app.api.agent import AgentChatRequest, system_prompt
    from app.tools.workspace import Workspace

    req = AgentChatRequest(model="m", message="hi", mode="agent", workspace="w")
    signed_in = system_prompt(req, Workspace(tmp_path, github_token="t"), github="alex")
    assert "signed in as alex" in signed_in and "private repositories" in signed_in
    assert "signed in" not in system_prompt(req, Workspace(tmp_path))
