"""GitHub as a connected app: repos, issues, pull requests, files, commits and CI runs.

Built in rather than GitHub's own MCP server: that one offers ~100 tools, which would fill a
small model's context and make it pick badly. These few cover what people ask for in chat,
answer in compact text (not raw JSON), and mark everything that changes GitHub so chat asks
first. The token is the one in Settings (or AMY_GITHUB_TOKEN), shared with agent mode's git.
"""

import base64
import re
from collections.abc import Callable

import httpx

from app.tools import Tool
from app.tools.workspace import ToolError

API = "https://api.github.com"
ID = "github"
NAME = "GitHub"
REPO = re.compile(r"^[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+$")
OWNER = re.compile(r"^[A-Za-z0-9](?:[A-Za-z0-9-]{0,38})$")
MAX_TEXT = 12_000
# Words in a message that load the GitHub tools (besides "GitHub" itself).
ALIASES = ("repo", "repository", "repositories", "pull request", "pr", "commit", "ci run")

STR = {"type": "string"}
INT = {"type": "integer"}


def instructions(login: str | None) -> str:
    who = f" as {login}" if login else ""
    return (
        f"Repositories, issues, pull requests, files, commits and CI runs on GitHub{who}. "
        "Repos are written owner/name (e.g. Amy-WorkspAIce/hub)."
    )


def _obj(required: list[str], **props) -> dict:
    return {"type": "object", "properties": props, "required": required}


def _clip(text: str, limit: int = MAX_TEXT) -> str:
    text = text or ""
    return (
        text
        if len(text) <= limit
        else text[:limit] + f"\n[... {len(text) - limit:,} more characters]"
    )


def _repo(args: dict) -> str:
    repo = str(args.get("repo") or "").strip().removeprefix("https://github.com/").strip("/")
    if not REPO.match(repo):
        raise ToolError("Give the repo as owner/name, e.g. Amy-WorkspAIce/hub.")
    return repo


def _num(args: dict, key: str = "number") -> int:
    try:
        n = int(args.get(key))
    except (TypeError, ValueError):
        raise ToolError(f"'{key}' must be a number.") from None
    if n < 1:
        raise ToolError(f"'{key}' must be positive.")
    return n


def _limit(args: dict, default: int = 10, top: int = 50) -> int:
    try:
        return max(1, min(top, int(args.get("limit") or default)))
    except (TypeError, ValueError):
        return default


def _labels(items) -> str:
    names = [lbl["name"] if isinstance(lbl, dict) else str(lbl) for lbl in items or []]
    return f" [{', '.join(names)}]" if names else ""


def github_tools(token: Callable[[], str | None], client: httpx.AsyncClient) -> list[Tool]:
    """The GitHub app's tools. ``token`` is read on every call, so a new one applies at once."""

    async def gh(method: str, path: str, *, params=None, body=None, accept=None) -> httpx.Response:
        tok = token()
        if not tok:
            raise ToolError("No GitHub token: add one in Settings → Connected apps.")
        headers = {
            "Authorization": f"Bearer {tok}",
            "Accept": accept or "application/vnd.github+json",
            "X-GitHub-Api-Version": "2022-11-28",
        }
        try:
            resp = await client.request(
                method, API + path, params=params, json=body, headers=headers, timeout=30
            )
        except httpx.HTTPError as exc:
            raise ToolError(f"Couldn't reach GitHub: {exc}") from exc
        if resp.status_code >= 400:
            try:
                message = resp.json().get("message", "")
            except ValueError:
                message = resp.text[:200]
            hint = {
                401: " The token was rejected: replace it in Settings.",
                403: " The token may lack access (or a rate limit was hit).",
                404: " Not found, or the token can't see it (private repos need access).",
            }.get(resp.status_code, "")
            raise ToolError(f"GitHub {resp.status_code}: {message}.{hint}")
        return resp

    async def list_repos(args: dict) -> str:
        owner = str(args.get("owner") or "").strip()
        limit = _limit(args, 20, 100)
        params = {"per_page": limit, "sort": "updated"}
        if owner:
            if not OWNER.match(owner):
                raise ToolError("That isn't a GitHub user or organization name.")
            try:
                repos = (
                    await gh("GET", f"/orgs/{owner}/repos", params=params | {"type": "all"})
                ).json()
            except ToolError:
                repos = (await gh("GET", f"/users/{owner}/repos", params=params)).json()
        else:
            repos = (await gh("GET", "/user/repos", params=params)).json()
        if not repos:
            return "No repositories."
        return "\n".join(
            f"- {r['full_name']}{' (private)' if r.get('private') else ''}"
            f"{' (archived)' if r.get('archived') else ''}: {r.get('description') or ''}".rstrip(
                ": "
            )
            for r in repos[:limit]
        )

    async def search(args: dict) -> str:
        query = str(args.get("query") or "").strip()
        if not query:
            raise ToolError("Say what to search for.")
        kind = args.get("kind") or "issues"
        limit = _limit(args, 10, 30)
        if kind == "repos":
            items = (
                await gh("GET", "/search/repositories", params={"q": query, "per_page": limit})
            ).json()
            return (
                "\n".join(
                    f"- {r['full_name']} ({r.get('stargazers_count', 0)}★): "
                    f"{r.get('description') or ''}"
                    for r in items.get("items", [])
                )
                or "Nothing found."
            )
        q = f"{query} is:{'pr' if kind == 'pulls' else 'issue'}"
        items = (await gh("GET", "/search/issues", params={"q": q, "per_page": limit})).json()
        out = []
        for i in items.get("items", []):
            repo = i["repository_url"].split("/repos/", 1)[-1]
            out.append(
                f"- {repo}#{i['number']} [{i['state']}] {i['title']}{_labels(i.get('labels'))}"
            )
        return "\n".join(out) or "Nothing found."

    async def get_issue(args: dict) -> str:
        repo, n = _repo(args), _num(args)
        i = (await gh("GET", f"/repos/{repo}/issues/{n}")).json()
        kind = "Pull request" if i.get("pull_request") else "Issue"
        lines = [
            f"{kind} {repo}#{n}: {i['title']}",
            f"State: {i['state']} · by {i['user']['login']} · {i['comments']} comments"
            f"{_labels(i.get('labels'))}",
            f"Assignees: {', '.join(a['login'] for a in i.get('assignees') or []) or 'none'}",
            f"URL: {i['html_url']}",
            "",
            _clip(i.get("body") or "(no description)", 6000),
        ]
        if i["comments"]:
            comments = (
                await gh("GET", f"/repos/{repo}/issues/{n}/comments", params={"per_page": 100})
            ).json()[-10:]
            lines.append("\nLatest comments:")
            for c in comments:
                lines.append(f"- {c['user']['login']}: {_clip(c.get('body') or '', 1500)}")
        return "\n".join(lines)

    async def create_issue(args: dict) -> str:
        repo = _repo(args)
        title = str(args.get("title") or "").strip()
        if not title:
            raise ToolError("An issue needs a title.")
        body = {"title": title, "body": str(args.get("body") or "")}
        if args.get("labels"):
            body["labels"] = [str(x) for x in args["labels"]]
        i = (await gh("POST", f"/repos/{repo}/issues", body=body)).json()
        return f"Created {repo}#{i['number']}: {i['title']} ({i['html_url']})"

    async def comment(args: dict) -> str:
        repo, n = _repo(args), _num(args)
        text = str(args.get("body") or "").strip()
        if not text:
            raise ToolError("The comment is empty.")
        c = (await gh("POST", f"/repos/{repo}/issues/{n}/comments", body={"body": text})).json()
        return f"Commented on {repo}#{n} ({c['html_url']})"

    async def update_issue(args: dict) -> str:
        repo, n = _repo(args), _num(args)
        body = {k: args[k] for k in ("title", "body") if args.get(k) is not None}
        if args.get("state") in ("open", "closed"):
            body["state"] = args["state"]
        if args.get("labels") is not None:
            body["labels"] = [str(x) for x in args["labels"]]
        if not body:
            raise ToolError("Nothing to change: give a title, body, state or labels.")
        i = (await gh("PATCH", f"/repos/{repo}/issues/{n}", body=body)).json()
        return f"Updated {repo}#{n}: {i['title']} [{i['state']}]{_labels(i.get('labels'))}"

    async def list_pulls(args: dict) -> str:
        repo = _repo(args)
        state = args.get("state") if args.get("state") in ("open", "closed", "all") else "open"
        pulls = (
            await gh(
                "GET", f"/repos/{repo}/pulls", params={"state": state, "per_page": _limit(args)}
            )
        ).json()
        return (
            "\n".join(
                f"- #{p['number']} [{p['state']}{', draft' if p.get('draft') else ''}] "
                f"{p['title']} "
                f"({p['head']['ref']} → {p['base']['ref']}, by {p['user']['login']})"
                for p in pulls
            )
            or f"No {state} pull requests."
        )

    async def get_pull(args: dict) -> str:
        repo, n = _repo(args), _num(args)
        p = (await gh("GET", f"/repos/{repo}/pulls/{n}")).json()
        files = (await gh("GET", f"/repos/{repo}/pulls/{n}/files", params={"per_page": 100})).json()
        lines = [
            f"Pull request {repo}#{n}: {p['title']}",
            f"State: {p['state']}{' (merged)' if p.get('merged') else ''}"
            f"{' (draft)' if p.get('draft') else ''} · {p['head']['ref']} → {p['base']['ref']} · "
            f"by {p['user']['login']} · mergeable: {p.get('mergeable')}",
            f"URL: {p['html_url']}",
            "",
            _clip(p.get("body") or "(no description)", 4000),
            f"\nFiles changed ({len(files)}):",
            *(f"- {f['filename']} (+{f['additions']} -{f['deletions']})" for f in files),
        ]
        if args.get("diff"):
            diff = await gh("GET", f"/repos/{repo}/pulls/{n}", accept="application/vnd.github.diff")
            lines += ["", "Diff:", _clip(diff.text)]
        return "\n".join(lines)

    async def get_file(args: dict) -> str:
        repo = _repo(args)
        path = str(args.get("path") or "").strip().lstrip("/")
        params = {"ref": args["ref"]} if args.get("ref") else None
        data = (await gh("GET", f"/repos/{repo}/contents/{path}", params=params)).json()
        if isinstance(data, list):
            return f"{repo}/{path or ''} is a folder:\n" + "\n".join(
                f"- {e['name']}{'/' if e['type'] == 'dir' else ''}" for e in data
            )
        if data.get("encoding") != "base64":
            return f"{path}: {data.get('type')} ({data.get('size')} bytes), not shown."
        raw = base64.b64decode(data.get("content") or "")
        try:
            text = raw.decode("utf-8")
        except UnicodeDecodeError:
            return f"{path} is a binary file ({len(raw):,} bytes)."
        return f"{repo}/{path}:\n" + _clip(text)

    async def list_commits(args: dict) -> str:
        repo = _repo(args)
        params = {"per_page": _limit(args)}
        if args.get("branch"):
            params["sha"] = str(args["branch"])
        commits = (await gh("GET", f"/repos/{repo}/commits", params=params)).json()
        return (
            "\n".join(
                f"- {c['sha'][:7]} {c['commit']['message'].splitlines()[0]} "
                f"({(c.get('author') or {}).get('login') or c['commit']['author']['name']}, "
                f"{c['commit']['author']['date'][:10]})"
                for c in commits
            )
            or "No commits."
        )

    async def ci_runs(args: dict) -> str:
        repo = _repo(args)
        params = {"per_page": _limit(args, 5, 30)}
        if args.get("branch"):
            params["branch"] = str(args["branch"])
        runs = (await gh("GET", f"/repos/{repo}/actions/runs", params=params)).json()
        return (
            "\n".join(
                f"- {r['name']} on {r['head_branch']} ({r['head_sha'][:7]}): {r['status']}"
                f"{', ' + r['conclusion'] if r.get('conclusion') else ''} · "
                f"{r['created_at'][:16]} · "
                f"{r['html_url']}"
                for r in runs.get("workflow_runs", [])
            )
            or "No workflow runs."
        )

    repo = STR | {"description": "owner/name, e.g. Amy-WorkspAIce/hub"}
    number = INT | {"description": "Issue or pull request number"}
    limit = INT | {"description": "How many (default 10)"}
    p = f"{ID}_"
    return [
        Tool(p + "list_repos", "GitHub: list repositories (yours, or an org's/user's).",
             _obj([], owner=STR | {"description": "Org or user (default: yours)"}, limit=limit),
             list_repos),
        Tool(p + "search", "GitHub: search issues, pull requests or repositories "
             "(GitHub search syntax, e.g. 'repo:owner/name is:open label:bug crash').",
             _obj(["query"], query=STR, kind=STR | {"enum": ["issues", "pulls", "repos"]},
                  limit=limit), search, summary_arg="query"),
        Tool(p + "get_issue", "GitHub: an issue or pull request with its latest comments.",
             _obj(["repo", "number"], repo=repo, number=number), get_issue, summary_arg="repo"),
        Tool(p + "create_issue", "GitHub: open a new issue.",
             _obj(["repo", "title"], repo=repo, title=STR, body=STR | {"description": "Markdown"},
                  labels={"type": "array", "items": STR}),
             create_issue, mutating=True, summary_arg="title"),
        Tool(p + "comment", "GitHub: comment on an issue or pull request.",
             _obj(["repo", "number", "body"], repo=repo, number=number, body=STR),
             comment, mutating=True, summary_arg="repo"),
        Tool(p + "update_issue", "GitHub: change an issue's or pull request's title, body, "
             "labels, or open/close it.",
             _obj(["repo", "number"], repo=repo, number=number, title=STR, body=STR,
                  state=STR | {"enum": ["open", "closed"]}, labels={"type": "array", "items": STR}),
             update_issue, mutating=True, summary_arg="repo"),
        Tool(p + "list_pulls", "GitHub: list pull requests.",
             _obj(["repo"], repo=repo, state=STR | {"enum": ["open", "closed", "all"]},
                  limit=limit),
             list_pulls, summary_arg="repo"),
        Tool(p + "get_pull", "GitHub: a pull request's details and changed files (diff=true "
             "adds the diff).",
             _obj(["repo", "number"], repo=repo, number=number, diff={"type": "boolean"}),
             get_pull, summary_arg="repo"),
        Tool(p + "get_file", "GitHub: read a file (or list a folder) in a repository.",
             _obj(["repo"], repo=repo, path=STR | {"description": "File or folder; empty = root"},
                  ref=STR | {"description": "Branch, tag or commit (default branch if omitted)"}),
             get_file, summary_arg="path"),
        Tool(p + "list_commits", "GitHub: recent commits on a branch.",
             _obj(["repo"], repo=repo, branch=STR, limit=limit), list_commits, summary_arg="repo"),
        Tool(p + "ci_runs", "GitHub: recent GitHub Actions runs (CI status) for a repo or branch.",
             _obj(["repo"], repo=repo, branch=STR, limit=limit), ci_runs, summary_arg="repo"),
    ]  # fmt: skip


def agent_note(login: str | None) -> str:
    """Agent mode: tell the model git and gh are already signed in, so it doesn't guess that
    access is the problem (or ask for the token)."""
    who = f" as {login}" if login else ""
    return (
        f"GitHub: you're signed in{who}. `git clone`, `git pull` and `git push` over "
        "https://github.com/... and the `gh` CLI work as they are, private repositories "
        "included; the token is already set, so never ask for it or print it. If GitHub "
        "refuses, quote the exact error instead of guessing why."
    )
