"""Tool-using chat: web access and agent mode (``/api/agent``), plus workspaces.

``POST /api/agent/chat`` streams server-sent events (see ``app.agent``) and saves the
conversation as it goes, including tool calls and results.
"""

import asyncio
import json
import re
import shutil
import time
from datetime import date
from pathlib import Path
from typing import Literal

import httpx
from fastapi import APIRouter, Depends, HTTPException, Request, Response
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

from app import connectors, context, folders, github_app, memory, routing
from app import rules as rulesets
from app.accounts import admins_only, is_member, person
from app.agent import ModelError, history_with_ids, run_agent
from app.brain_memory import in_folder
from app.db import Database
from app.security import require_api_key
from app.subagents import Tracker, track_media
from app.tools import Toolset, Workspace, web_tools, workspace_tools
from app.tools.creative import creative_prompt, creative_tools
from app.tools.web import with_user_settings

router = APIRouter(prefix="/api", dependencies=[Depends(require_api_key)])

_learning: set[asyncio.Task] = set()

WORKSPACE_NAME = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$")

BASE_PROMPT = """You are Amy, an AI assistant running on the user's own server.

The current date is {today}. Your training data ends before this date; that's expected and \
not a trick. Trust this date, and for anything that may have changed since your training \
(news, prices, software versions, weather, schedules), rely on your tools when you have them.

Answer simple questions directly. Use markdown when it helps readability."""

FOLDER_PROMPT = """This chat is in the project folder "{name}". Its instructions apply to \
every chat in it:
{instructions}"""

PERSONA_PROMPT = """Who you are in this chat (the person chose this persona; follow it, \
within your other instructions):
{instructions}"""

WEB_PROMPT = """You have web access in this chat:
- web_search searches the web and includes excerpts from the top pages.
- fetch_url reads one page in full.
- get_weather gives current weather and the forecast for a place (use it for any weather \
question; a city and state or country is enough, never ask for more).
Use them for live or recent information instead of guessing, then answer from what you found \
and cite the pages as markdown links. Prefer official sources; if sources disagree, say so.
If a tool fails, don't keep retrying it. Try one other approach (e.g. fetch_url on a site you \
know) or tell the user what didn't work."""

MEMORY_PROMPT = """You have long-term memory. After each reply, facts the user shares about \
themselves (who they are, people and pets in their life, preferences, projects, anything they \
ask you to remember) are saved automatically, and you can look them up in later \
chats. The user can see and edit them on the Memory page. So never say you can't remember \
things between chats; when asked to remember something, say you'll remember it."""

NO_WEB_PROMPT = """You do NOT have web access (it's turned off in Settings). If the user needs \
live or recent information, say so briefly and help with what you do know."""

AGENT_PROMPT = """You are working as an autonomous coding agent in the workspace "{name}" \
on the user's server.

The workspace root is the current directory ("."). All paths are relative to it. Do NOT prefix \
paths with "{name}/". Current top-level contents:
{listing}

How to work:
- Look before you change: list and read the relevant files first. Never invent file contents.
- Make focused changes that match the existing code style. Prefer edit_file for small changes \
and write_file for new files.
- Verify your work by running the tests, build or program, and fix what fails.
- Each run_command starts a NEW non-interactive bash shell in the workspace root, so `cd`, \
`source` and exported variables do not carry over. Chain steps with && in one command.
- Python: run `python3 -m venv .venv` once. After that, every command automatically uses \
.venv, so plain `pip install ...`, `python ...` and `pytest` just work (no need to activate). \
Also available: git, node/npm/npx, ripgrep, curl, wget, jq, unzip, make, gcc/g++.
- Environment: commands run inside the platform's container as an unprivileged user (no root, \
no sudo, no apt-get), with internet access. To get other tools: pip (into .venv), npm or \
`npm install -g` (installs to ~/.local), or download a prebuilt binary with curl into \
~/.local/bin (on PATH, kept between runs). The workspace, your home directory and /tmp are \
writable. If something needs a system package, tell the user which one rather than guessing. \
Never conclude there's no network without testing it (e.g. `curl -sSI https://example.com`).
- A failed command shows its exit code. Read the error and change your approach; don't repeat \
the same command hoping for a different result.
- Never claim something works (tests pass, build succeeds) unless a command's output shows it.
- If the request is ambiguous or risky (deleting data, force-pushing), ask first instead \
of guessing. Some actions need the user's approval; if one is denied, ask how to proceed.
- When done, summarize what you changed and how you verified it."""


class AgentChatRequest(BaseModel):
    model: str
    message: str = Field(min_length=1, max_length=100_000)
    conversation_id: str | None = None
    mode: Literal["chat", "agent"] = "chat"
    web: bool | None = None
    workspace: str | None = None
    auto_approve: bool = False
    folder_id: str | None = None
    persona_id: str | None = Field(default=None, max_length=40)


class ApprovalRequest(BaseModel):
    call_id: str
    approve: bool
    always: bool = False
    rule: int | None = None
    scope: Literal["workspace", "global"] = "workspace"


class WorkspaceCreate(BaseModel):
    name: str
    git_url: str | None = None


DEFAULT_WORKSPACE = "scratch"


def workspaces_root(request: Request) -> Path:
    root = request.app.state.settings.data_dir / "workspaces"
    root.mkdir(parents=True, exist_ok=True)
    return root


def get_workspace(request: Request, name: str) -> Workspace:
    if not WORKSPACE_NAME.match(name):
        raise HTTPException(400, "Invalid workspace name")
    path = workspaces_root(request) / name
    if not path.is_dir():
        raise HTTPException(404, f"Workspace '{name}' not found")
    settings = request.app.state.settings
    home = settings.data_dir / "agent-home"
    home.mkdir(parents=True, exist_ok=True)
    token = request.app.state.user_settings.github().token
    return Workspace(path, github_token=token, home=home)


def system_prompt(
    req: AgentChatRequest,
    ws: Workspace | None = None,
    web: bool | None = None,
    creative: str | None = None,
    memories: str | None = None,
    memory_on: bool = False,
    rules: str | None = None,
    apps: str | None = None,
    github: str | None = None,
    persona: dict | None = None,
) -> str:
    parts = [BASE_PROMPT.format(today=f"{date.today():%A, %B %d, %Y}")]
    if persona:
        parts[0] = parts[0].replace("You are Amy,", f"You are {persona['name']},", 1)
        if persona["instructions"].strip():
            parts.append(PERSONA_PROMPT.format(instructions=persona["instructions"].strip()))
    if req.mode == "agent" and ws is not None:
        listing = ws.list_files(".", depth=1)
        if len(listing) > 2000:
            listing = listing[:2000] + "\n..."
        parts.append(AGENT_PROMPT.format(name=req.workspace, listing=listing))
        if ws.github_token:
            parts.append(github_app.agent_note(github))
    web = req.web if web is None else web
    parts.append(WEB_PROMPT if web else NO_WEB_PROMPT)
    if creative:
        parts.append(creative)
    if apps:
        parts.append(apps)
    if rules:
        parts.append(rules)
    if memory_on:
        parts.append(MEMORY_PROMPT)
    if memories:
        parts.append(memories)
    return "\n\n".join(parts)


@router.post("/agent/chat")
async def agent_chat(request: Request, req: AgentChatRequest) -> StreamingResponse:
    state = request.app.state
    if req.mode == "agent":
        admins_only("use agent mode (it runs commands on the server)")
    if is_member():
        req.auto_approve = False
    db: Database = state.db
    prior = db.get_conversation(req.conversation_id) if req.conversation_id else None
    persona_id = req.persona_id
    if persona_id is None:
        persona_id = ((prior or {}).get("settings") or {}).get("persona")
    persona = db.get_persona(persona_id) if persona_id else None
    if req.persona_id and persona is None:
        raise HTTPException(404, "No such persona")
    if persona and persona["model"] and req.model == routing.AUTO:
        if state.providers.resolve(persona["model"]) is not None:
            req.model = persona["model"]
    model, purpose = req.model, None
    if req.model == routing.AUTO:
        was_coding = (((prior or {}).get("settings") or {}).get("purpose")) == "coding"
        coding = req.mode == "agent" or was_coding or routing.looks_like_code(req.message)
        purpose = "coding" if coding else "chat"
        model = await routing.pick(request.app, purpose)
        if model is None:
            raise HTTPException(404, "No chat model is installed yet")
    resolved = state.providers.resolve(model)
    if resolved is None:
        raise HTTPException(404, f"Unknown model '{model}'")
    provider, upstream = resolved

    toolset = Toolset()
    ws: Workspace | None = None
    if req.mode == "agent":
        if not req.workspace:
            req.workspace = DEFAULT_WORKSPACE
            (workspaces_root(request) / DEFAULT_WORKSPACE).mkdir(exist_ok=True)
        ws = get_workspace(request, req.workspace)
        for tool in workspace_tools(ws, state.settings.agent_command_timeout):
            toolset.add(tool)
    web = state.user_settings.web_access and req.web is not False
    web = web and (persona is None or persona["web"])
    if web:
        for tool in web_tools(with_user_settings(state.settings, state.user_settings), state.http):
            toolset.add(tool)
    tracker = Tracker(db)
    media_tools = creative_tools(request.app)
    for tool in media_tools:
        toolset.add(track_media(request.app, tool, tracker))

    apps = await state.connectors.for_chat() if persona is None or persona["apps"] else []

    settings = {"mode": req.mode, "web": web, "workspace": req.workspace, "purpose": purpose,
                "persona": persona["id"] if persona else None}  # fmt: skip
    summary: str | None = None
    summary_upto: str | None = None
    if req.conversation_id:
        conv = db.get_conversation(req.conversation_id)
        if conv is None:
            raise HTTPException(404, "Conversation not found")
        for key in ("brain_question", "brain_answered"):
            if (conv.get("settings") or {}).get(key):
                settings[key] = conv["settings"][key]
        db.update_conversation(conv["id"], model=req.model, settings=settings)
        summary, summary_upto = conv.get("summary"), conv.get("summary_upto")
        history, history_ids = history_with_ids(conv["messages"], summary_upto)
    else:
        conv = db.create_conversation(title_from(req.message), req.model, settings)
        if req.folder_id and req.folder_id in {f["id"] for f in db.list_folders()}:
            db.update_conversation(conv["id"], folder_id=req.folder_id)
            conv["folder_id"] = req.folder_id
        history, history_ids = [], []
    conv_id = conv["id"]
    tracker.conversation_id = conv_id
    db.add_message(conv_id, "user", req.message)

    window = context.context_size(state.settings, state.user_settings)
    if connectors.choose_open(apps, req.message, history, window):
        toolset.add(connectors.open_app_tool(apps, toolset))
    for app in apps:
        if app.open:
            for tool in app.tools:
                toolset.add(tool)

    us = state.user_settings
    rules = rulesets.effective(db, conv.get("folder_id"), ws and req.workspace, req.mode)
    project = rulesets.project_rules(ws.root) if ws else []
    if rulesets.wants_panel(rules, project):
        others = await rulesets.chat_model_ids(request.app)
        if len(others) > 1:
            toolset.add(rulesets.ask_models_tool(request.app, others, tracker))
    brain = state.brain_memory
    memory_on = us.memory_enabled and (persona is None or persona["memory"])
    use_brain = memory_on and brain.on
    folder = db.get_folder(conv.get("folder_id"))
    folder_id = folder["id"] if folder else None
    files = db.list_folder_files(folder_id) if folder_id else []
    if files:
        toolset.add(folders.files_tool(request.app, db, folder_id))

    def log_recalled(facts: list[dict]) -> None:
        for fact in facts:
            db.log_memory(conv_id, "recalled", fact["text"], fact["id"], once=True)

    def log_brain(entries: list[dict]) -> None:
        log_recalled([{"text": e["title"], "id": f"brain:{e['id']}"} for e in entries])

    if use_brain:
        await brain.move_memories(db)
        found = await brain.recall(in_folder(req.message, folder))
        log_brain((found or {}).get("entries") or [])
        if found and found.get("total"):
            toolset.add(brain.recall_tool(log_brain, folder))
        memories = brain.prompt(found) or ""
        offered = (found or {}).get("question")
        if offered and not settings.get("brain_question"):
            settings["brain_question"] = {"id": offered["id"], "text": offered["text"]}
            db.update_conversation(conv_id, settings=settings)
            memories = "\n\n".join(p for p in (memories, brain.question_prompt(offered)) if p)
    else:
        scope = memory.scope_of(folder_id)
        remembered = db.list_memories(scope=scope) if memory_on else []
        recalled = (
            await memory.recall(request.app, req.message, folder_id=folder_id) if remembered else []
        )
        log_recalled(recalled)
        if remembered:
            toolset.add(memory.recall_tool(request.app, log_recalled, folder_id))
        memories = "\n\n".join(
            p for p in (memory.index_prompt(remembered), memory.recall_prompt(recalled)) if p
        )
    system = system_prompt(
        req,
        ws,
        web,
        creative_prompt(media_tools),
        memories or None,
        memory_on=memory_on and us.memory_auto,
        rules=rulesets.prompt(rules, project),
        apps=connectors.prompt(apps),
        github=us.github().username,
        persona=persona,
    )
    if folder and folder.get("instructions", "").strip():
        system += "\n\n" + FOLDER_PROMPT.format(
            name=folder["name"], instructions=folder["instructions"].strip()
        )
    if files_prompt := folders.prompt(request.app, files):
        system += "\n\n" + files_prompt
    who = person()
    plugged = await state.hooks.context(
        req.message, conv_id, persona["name"] if persona else None, who
    )
    if plugged:
        system += "\n\n" + plugged
    earlier = [m["content"] for m in history if m.get("role") == "user" and m.get("content")]

    fixed = context.estimate_tokens(system) + context.estimate_tokens(toolset.schemas())
    budget = window - context.RESERVE_FOR_REPLY - fixed - context.estimate_tokens(req.message)
    context.trim_tool_results(history)

    run = state.agent_runs.create(
        auto_approve=req.auto_approve,
        workspace=req.workspace if req.mode == "agent" else None,
        approvals=state.approval_rules,
    )
    tracker.emit = run.emit
    replies: list[str] = []

    def persist(msg: dict) -> None:
        if msg["role"] == "assistant" and msg.get("content"):
            replies.append(msg["content"])
        db.add_message(
            conv_id, msg["role"], msg["content"], msg.get("reasoning"), model, msg.get("meta")
        )

    async def condense() -> None:
        """Fold the oldest messages into the running summary when history doesn't fit."""
        nonlocal history, summary
        if context.message_tokens(history) + context.estimate_tokens(summary or "") <= budget:
            return
        cut = context.split_point(history, int(budget * context.SUMMARY_TARGET))
        if cut <= 0:
            return
        await run.emit(
            {
                "type": "notice",
                "message": "Condensing earlier messages to stay within the model's context…",
            }
        )
        new_summary = await context.summarize(
            state.http, provider, upstream, history[:cut], summary, window
        )
        if new_summary is None:
            return
        summary = new_summary
        db.update_conversation(conv_id, summary=summary, summary_upto=history_ids[cut - 1])
        history = history[cut:]

    async def learn() -> None:
        """Update long-term memory from this exchange (after the answer is shown)."""
        if not (memory_on and us.memory_auto and replies):
            return
        mem_provider, mem_model = provider, upstream
        if routing.is_coder(model):
            general = await routing.pick(request.app, "chat")
            found = state.providers.resolve(general) if general else None
            if found and not routing.is_coder(general):
                mem_provider, mem_model = found
        if use_brain:
            changes = await brain.extract(
                state.http,
                provider=mem_provider,
                model=mem_model,
                user_message=req.message,
                assistant_reply=replies[-1],
                conversation=conv,
                earlier=earlier[-memory.EARLIER_TURNS :],
                question=None if settings.get("brain_answered") else settings.get("brain_question"),
                folder=folder,
            )
            if any(c.get("action") == "answered" for c in changes):
                settings["brain_answered"] = True
                db.update_conversation(conv_id, settings=settings)
        else:
            changes = await memory.extract(
                request.app,
                provider=mem_provider,
                model=mem_model,
                user_message=req.message,
                assistant_reply=replies[-1],
                conversation_id=conv_id,
                earlier=earlier[-memory.EARLIER_TURNS :],
                folder=folder,
            )
        for change in changes:
            db.log_memory(conv_id, change["action"], change["text"], change.get("id"))
            await run.emit({"type": "memory", **change})
        if changes:
            state.hooks.emit(
                "memory.changed", {"conversation_id": conv_id, "changes": changes}, who
            )

    async def work() -> None:
        try:
            await condense()
            messages = [{"role": "system", "content": system}]
            if summary:
                messages.append(context.summary_message(summary))
            messages += history
            messages.append({"role": "user", "content": req.message})
            context.fit(
                messages,
                window - context.RESERVE_FOR_REPLY - context.estimate_tokens(toolset.schemas()),
            )
            await run_agent(
                run,
                provider=provider,
                model=upstream,
                client=state.http,
                messages=messages,
                toolset=toolset,
                persist=persist,
                max_steps=state.settings.agent_max_steps,
                context_budget=window
                - context.RESERVE_FOR_REPLY
                - context.estimate_tokens(toolset.schemas()),
            )
            await run.emit({"type": "answer_done"})
            if replies:
                name = persona["name"] if persona else None
                data = {"conversation_id": conv_id, "message": req.message, "reply": replies[-1],
                        "model": model, "persona": name}  # fmt: skip
                state.hooks.emit("chat.replied", data, who)
            task = asyncio.create_task(learn())
            _learning.add(task)
            task.add_done_callback(_learning.discard)
            await asyncio.shield(task)
        except ModelError as exc:
            await run.emit({"type": "error", "message": str(exc)})
        except Exception as exc:
            await run.emit({"type": "error", "message": f"{type(exc).__name__}: {exc}"})
            raise
        finally:
            await run.emit({"type": "done"})

    async def stream():
        task = asyncio.create_task(work())
        try:
            yield sse({"type": "start", "run_id": run.id, "conversation_id": conv_id})
            if purpose:
                yield sse({"type": "model", "model": model, "purpose": purpose})
            while True:
                event = await run.queue.get()
                yield sse(event)
                if event["type"] == "done":
                    break
        finally:
            task.cancel()
            state.agent_runs.remove(run.id)

    return StreamingResponse(
        stream(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


@router.post("/agent/runs/{run_id}/approve")
async def approve(request: Request, run_id: str, body: ApprovalRequest) -> dict:
    run = request.app.state.agent_runs.get(run_id)
    if run is None:
        raise HTTPException(404, "Run not found (it may have finished)")
    if body.always:
        admins_only("add always-allow rules")
    try:
        ok = run.resolve(body.call_id, body.approve, body.always, body.rule, body.scope)
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc
    if not ok:
        raise HTTPException(409, "Nothing is waiting for approval with that id")
    return {"ok": True, "auto_approve": run.auto_approve}


@router.get("/approval-rules")
async def list_approval_rules(request: Request) -> list[dict]:
    return request.app.state.approval_rules.all()


@router.delete("/approval-rules/{rule_id}", status_code=204)
async def delete_approval_rule(request: Request, rule_id: str) -> Response:
    if not request.app.state.approval_rules.delete(rule_id):
        raise HTTPException(404, "No such rule")
    return Response(status_code=204)


def sse(event: dict) -> str:
    return f"data: {json.dumps(event)}\n\n"


def title_from(text: str) -> str:
    line = text.strip().split("\n")[0].strip()
    return line if len(line) <= 60 else line[:57] + "…"


async def _git(args: list[str], cwd: Path, ws_env: dict, timeout: float = 15) -> str | None:
    proc = await asyncio.create_subprocess_exec(
        "git",
        *args,
        cwd=cwd,
        env=ws_env,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.STDOUT,
    )
    try:
        out, _ = await asyncio.wait_for(proc.communicate(), timeout)
    except TimeoutError:
        proc.kill()
        return None
    return out.decode(errors="replace").strip() if proc.returncode == 0 else None


@router.get("/workspaces")
async def list_workspaces(request: Request) -> list[dict]:
    root = workspaces_root(request)
    out = []
    for d in sorted(p for p in root.iterdir() if p.is_dir() and WORKSPACE_NAME.match(p.name)):
        ws = get_workspace(request, d.name)
        info: dict = {"name": d.name, "modified": d.stat().st_mtime, "git": None}
        if (d / ".git").exists():
            env = ws.env()
            branch = await _git(["rev-parse", "--abbrev-ref", "HEAD"], d, env)
            remote = await _git(["config", "--get", "remote.origin.url"], d, env)
            dirty = await _git(["status", "--porcelain"], d, env)
            info["git"] = {
                "branch": branch,
                "remote": remote,
                "changes": len((dirty or "").splitlines()),
            }
        out.append(info)
    return out


@router.post("/workspaces", status_code=201)
async def create_workspace(request: Request, body: WorkspaceCreate) -> dict:
    if not WORKSPACE_NAME.match(body.name):
        raise HTTPException(400, "Names may contain letters, numbers, '.', '_' and '-'")
    path = workspaces_root(request) / body.name
    if path.exists():
        raise HTTPException(409, f"Workspace '{body.name}' already exists")
    if not body.git_url:
        path.mkdir()
        return {"name": body.name}
    if not re.match(r"^(https://|git@)[\w.@:/~+-]+$", body.git_url):
        raise HTTPException(400, "Use an https:// or git@ repository URL")
    settings = request.app.state.settings
    token = request.app.state.user_settings.github().token
    env = Workspace(workspaces_root(request), token, settings.data_dir / "agent-home").env()
    started = time.time()
    owner = github_owner(body.git_url)
    if owner is None:
        await _clone(body.git_url, path, env)
        return {"name": body.name, "seconds": round(time.time() - started, 1)}
    repos = await _owner_repos(owner, token)
    if not repos:
        raise HTTPException(400, f"No repositories found for '{owner}' on GitHub")
    path.mkdir()
    try:
        for repo in repos:
            await _clone(repo["clone_url"], path / repo["name"], env)
    except HTTPException:
        shutil.rmtree(path, ignore_errors=True)
        raise
    return {
        "name": body.name,
        "seconds": round(time.time() - started, 1),
        "repos": [r["name"] for r in repos],
    }


GITHUB_OWNER = re.compile(
    r"^https://github\.com/(?:orgs/)?([A-Za-z0-9](?:[A-Za-z0-9-]*[A-Za-z0-9])?)"
    r"(?:/repositories)?/?$"
)
MAX_OWNER_REPOS = 50


def github_owner(url: str) -> str | None:
    """The org or user name when ``url`` is a GitHub owner page rather than a repo."""
    m = GITHUB_OWNER.match(url.strip())
    return m.group(1) if m else None


async def _owner_repos(owner: str, token: str | None) -> list[dict]:
    """The owner's repos (private ones too when the token can see them), forks and
    archived repos left out, capped at MAX_OWNER_REPOS."""
    headers = {"Accept": "application/vnd.github+json"}
    if token:
        headers["Authorization"] = f"Bearer {token}"
    async with httpx.AsyncClient(timeout=20, headers=headers) as client:
        for kind in ("orgs", "users"):
            try:
                r = await client.get(
                    f"https://api.github.com/{kind}/{owner}/repos",
                    params={"per_page": 100, "type": "all"},
                )
            except httpx.HTTPError as e:
                raise HTTPException(502, f"Couldn't reach GitHub: {e}") from None
            if r.status_code == 404:
                continue
            if r.status_code != 200:
                raise HTTPException(502, f"GitHub answered {r.status_code} listing '{owner}'")
            repos = [x for x in r.json() if not x.get("fork") and not x.get("archived")]
            return sorted(repos, key=lambda x: x["name"].lower())[:MAX_OWNER_REPOS]
    raise HTTPException(404, f"'{owner}' isn't a GitHub organization or user")


async def _clone(url: str, dest: Path, env: dict) -> None:
    proc = await asyncio.create_subprocess_exec(
        "git",
        "clone",
        "--",
        url,
        str(dest),
        env=env,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.STDOUT,
    )
    try:
        out, _ = await asyncio.wait_for(proc.communicate(), 900)
    except TimeoutError:
        proc.kill()
        shutil.rmtree(dest, ignore_errors=True)
        raise HTTPException(504, "git clone timed out") from None
    if proc.returncode != 0:
        shutil.rmtree(dest, ignore_errors=True)
        lines = out.decode(errors="replace").strip().splitlines()
        raise HTTPException(400, f"git clone failed: {lines[-1] if lines else 'unknown error'}")


@router.delete("/workspaces/{name}", status_code=204)
async def delete_workspace(request: Request, name: str) -> None:
    ws = get_workspace(request, name)
    await asyncio.to_thread(shutil.rmtree, ws.root)
    request.app.state.db.delete_scope(rulesets.workspace_scope(name))
