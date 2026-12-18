"""Connectors: the suite's apps (and any MCP server) whose tools Amy can use in chat.

A connector is an MCP endpoint with an API key. The hub registers each app it installs that
serves one (``PUT /api/connectors/{id}``); people can add others in Settings. Each chat loads
the tools of every enabled connector (cached briefly), named ``<connector>_<tool>`` so two apps
can't clash, and calling one forwards the call to the app.
"""

import asyncio
import json
import logging
import re
import time
from dataclasses import dataclass, field

import httpx

from app import github_app
from app.accounts import is_member
from app.mcp_client import McpClient, McpError, result_text
from app.tools import Tool
from app.tools.workspace import ToolError

log = logging.getLogger(__name__)

CACHE_SECONDS = 60
LIST_TIMEOUT = 8
CALL_TIMEOUT = 120
APP_TOOL_SHARE = 0.25
CHARS_PER_TOKEN = 3.0
ID = re.compile(r"^[a-z0-9][a-z0-9-]{0,29}$")
_UNSAFE = re.compile(r"[^a-zA-Z0-9_-]")


@dataclass
class Status:
    """What a connector offered the last time it was asked."""

    checked: float = 0.0
    name: str = ""
    instructions: str = ""
    tools: list[dict] = field(default_factory=list)
    error: str | None = None


class Connectors:
    def __init__(self, state):
        self.state = state
        self.status: dict[str, Status] = {}

    @property
    def db(self):
        return self.state.db

    @property
    def http(self) -> httpx.AsyncClient:
        return self.state.http

    def client(self, connector: dict, timeout: float = CALL_TIMEOUT) -> McpClient:
        return McpClient(connector["url"], connector.get("api_key"), self.http, timeout)

    async def as_person(self, connector: dict) -> McpClient:
        """A client that calls the app as the person Amy is helping (the suite's apps), so
        the app applies their own access; the connector's key otherwise."""
        accounts = getattr(self.state, "accounts", None)
        if accounts is None or connector.get("source") != "hub":
            return self.client(connector)
        token = await accounts.token_for(connector["id"])
        if token is None:
            return self.client(connector)
        return McpClient(connector["url"], token, self.http, CALL_TIMEOUT)

    async def refresh(self, connector: dict, force: bool = False) -> Status:
        """The connector's tools, from the cache unless it's stale (or ``force``)."""
        cid = connector["id"]
        status = self.status.get(cid)
        if status and not force and time.time() - status.checked < CACHE_SECONDS:
            return status
        try:
            info = await asyncio.wait_for(
                self.client(connector, LIST_TIMEOUT).describe(), LIST_TIMEOUT * 2
            )
            status = Status(time.time(), info["name"], info["instructions"], info["tools"])
        except (McpError, TimeoutError) as exc:
            log.info("Connector %s unavailable: %s", cid, exc or "timed out")
            status = Status(time.time(), error=str(exc) or "Timed out")
        self.status[cid] = status
        return status

    def forget(self, cid: str) -> None:
        self.status.pop(cid, None)

    async def for_chat(self) -> list["ChatApp"]:
        """Every enabled connector that answered, with its tools (all closed; see choose_open)."""
        member = is_member()
        enabled = [
            c for c in self.db.list_connectors()
            if c["enabled"] and (not member or c.get("source") == "hub")
        ]  # fmt: skip
        statuses = await asyncio.gather(*(self.refresh(c) for c in enabled))
        apps = [
            ChatApp(
                connector["id"],
                connector["name"],
                status.instructions,
                [self.wrap(connector, t) for t in status.tools],
            )
            for connector, status in zip(enabled, statuses, strict=True)
            if not status.error
        ]
        us = getattr(self.state, "user_settings", None)
        auth = us.github() if us else None
        if (
            not member
            and auth
            and auth.token
            and us.github_enabled
            and github_app.ID not in {a.id for a in apps}
        ):
            tools = github_app.github_tools(lambda: us.github().token, self.http)
            apps.append(
                ChatApp(
                    github_app.ID,
                    github_app.NAME,
                    github_app.instructions(auth.username),
                    tools,
                    aliases=github_app.ALIASES,
                )
            )
        return apps

    def wrap(self, connector: dict, spec: dict) -> Tool:
        """An app's MCP tool as a chat tool."""
        remote = spec["name"]
        name = _UNSAFE.sub("_", f"{connector['id']}_{remote}")[:64]
        about = spec.get("description") or spec.get("title") or remote
        hints = spec.get("annotations") or {}
        mutating = not hints.get("readOnlyHint", False) and hints.get("destructiveHint", True)
        schema = spec.get("inputSchema") or {"type": "object", "properties": {}}

        async def run(args: dict) -> str:
            try:
                result = await (await self.as_person(connector)).call_tool(remote, args)
            except PermissionError as exc:
                raise ToolError(str(exc)) from exc
            except McpError as exc:
                raise ToolError(f"{connector['name']}: {exc}") from exc
            text = result_text(result)
            if result.get("isError"):
                raise ToolError(text)
            return text

        return Tool(
            name,
            f"{connector['name']}: {about}",
            schema,
            run,
            mutating=bool(mutating),
            summary_arg=_summary_arg(schema),
            destructive=bool(mutating),
        )


def _summary_arg(schema: dict) -> str | None:
    """The argument that best says what a call is about: the first required string."""
    props = schema.get("properties") or {}
    strings = [k for k, v in props.items() if isinstance(v, dict) and v.get("type") == "string"]
    required = [k for k in schema.get("required") or [] if k in strings]
    return (required or strings or [None])[0]


@dataclass
class ChatApp:
    """A connected app in one chat: its tools, and whether they're loaded (open)."""

    id: str
    name: str
    instructions: str
    tools: list[Tool]
    open: bool = False
    aliases: tuple[str, ...] = ()

    @property
    def prefix(self) -> str:
        return _UNSAFE.sub("_", f"{self.id}_")

    def tokens(self) -> int:
        return int(len(json.dumps([t.schema() for t in self.tools])) / CHARS_PER_TOKEN) + 1

    def mentioned_in(self, text: str) -> bool:
        """Whether a message names the app ("Tasks", "my tasks", "the docs")."""
        stems = {self.id.lower(), self.name.lower()}
        stems |= {w[:-1] for w in stems if w.endswith("s") and len(w) > 3}
        stems |= {a.lower() for a in self.aliases}
        text = text.lower()
        return any(re.search(rf"\b{re.escape(w)}s?\b", text) for w in stems if w)


def choose_open(apps: list[ChatApp], message: str, history: list[dict], window: int) -> bool:
    """Decide which apps' tools to send. If all of them fit comfortably (APP_TOOL_SHARE of the
    window), all are open. Otherwise only apps the message names or the recent conversation
    used are; the model opens others with ``open_app``. Returns True if any app is closed.

    Each app's tools can take thousands of tokens (Tasks: ~6k), so with several apps
    connected they'd fill a small model's whole context before the conversation starts."""
    if sum(a.tokens() for a in apps) <= window * APP_TOOL_SHARE:
        for a in apps:
            a.open = True
        return False
    used = _recently_used(history)
    for a in apps:
        a.open = (
            a.mentioned_in(message) or a.id in used or any(n.startswith(a.prefix) for n in used)
        )
    return not all(a.open for a in apps)


def _recently_used(history: list[dict], last: int = 12) -> set[str]:
    """Tool names (and apps passed to open_app) in the recent conversation."""
    names: set[str] = set()
    for m in history[-last:]:
        for call in m.get("tool_calls") or []:
            fn = call.get("function") or {}
            names.add(fn.get("name") or "")
            if fn.get("name") == "open_app":
                try:
                    names.add(str(json.loads(fn.get("arguments") or "{}").get("app", "")).lower())
                except (ValueError, AttributeError):
                    pass
    return names


def open_app_tool(apps: list[ChatApp], toolset) -> Tool:
    """A tool that loads a closed app's tools into the running chat."""
    by_key = {a.id.lower(): a for a in apps} | {a.name.lower(): a for a in apps}

    async def run(args: dict) -> str:
        app = by_key.get(str(args.get("app") or "").strip().lower())
        if app is None:
            raise ToolError(f"No connected app called that. Apps: {', '.join(a.id for a in apps)}")
        if not app.open:
            for tool in app.tools:
                toolset.add(tool)
            app.open = True
        names = ", ".join(t.name for t in app.tools)
        return f"{app.name} is open. You can now use its tools: {names}."

    ids = [a.id for a in apps]
    return Tool(
        "open_app",
        "Load a connected app's tools so you can use it (its tools aren't loaded until you "
        "do). Open the app first whenever the user asks about something in it.",
        {
            "type": "object",
            "properties": {"app": {"type": "string", "enum": ids, "description": "App id"}},
            "required": ["app"],
        },
        run,
    )


def prompt(apps: list[ChatApp]) -> str | None:
    """The system prompt's note on connected apps."""
    if not apps:
        return None
    lines = [
        "Connected apps: you can read and change the user's things in these apps with their "
        "tools (named after the app). Use them whenever the user refers to their documents, "
        "sheets, slides or other content in them, instead of guessing or asking them to paste it."
    ]
    if not all(a.open for a in apps):
        lines.append(
            "Apps marked (closed) have their tools unloaded to save room: call "
            "open_app(app=<id>) first, then use its tools."
        )
    for a in apps:
        state = "" if a.open else f" (closed: open_app(app='{a.id}'))"
        about = a.instructions.strip()
        if not a.open:
            about = about.split("\n")[0][:200]
        lines.append(f"- {a.name}{state}" + (f": {about}" if about else ""))
    return "\n".join(lines)
