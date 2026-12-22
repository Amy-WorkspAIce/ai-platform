"""``amy_tools: true`` on ``/v1/chat/completions``: the model may use the platform's connected
apps (Docs, Sheets, Slides, Tasks, GitHub...), run here, under the same approval rules as
chat. Nobody can approve an action over plain ``/v1``, so a change runs only when an "always
allow" rule covers it; otherwise the model is told it wasn't done and why."""

import json
import logging
import time
import uuid

import httpx
from fastapi import HTTPException

from app import connectors, context
from app.providers.base import Provider
from app.tools import Toolset
from app.tools.web import WebError
from app.tools.workspace import ToolError

log = logging.getLogger(__name__)

MAX_STEPS = 10
NEEDS_APPROVAL = (
    "Not done: this action changes something and needs the user's approval, which can't be "
    "given over the API. Tell the user what you would do; an admin can allow it without asking "
    "with an 'always allow' rule in the AI Platform (Settings > Approval rules)."
)


async def run(app, provider: Provider, payload: dict) -> dict:
    """Answer a chat request, running connected-app tools in between. Returns an OpenAI
    ``chat.completion`` with an extra ``amy_tool_calls`` list saying what ran."""
    if payload.get("tools"):
        raise HTTPException(
            400, "amy_tools can't be combined with your own tools: send one or the other."
        )
    state = app.state
    apps = await state.connectors.for_chat()
    if not apps:
        raise HTTPException(409, "No connected apps are on (Settings > Connected apps).")
    messages = [dict(m) for m in payload.get("messages") or []]
    last = next((m for m in reversed(messages) if m.get("role") == "user"), {})
    text = last.get("content") if isinstance(last.get("content"), str) else ""
    toolset = Toolset()
    window = context.context_size(state.settings, state.user_settings)
    if connectors.choose_open(apps, text or "", [], window):
        toolset.add(connectors.open_app_tool(apps, toolset))
    for a in apps:
        if a.open:
            for tool in a.tools:
                toolset.add(tool)
    about = connectors.prompt(apps)
    if about:
        messages.insert(0, {"role": "system", "content": about})
    body = {k: v for k, v in payload.items() if k not in ("stream", "stream_options")}
    client: httpx.AsyncClient = state.http
    ran: list[dict] = []
    for _ in range(MAX_STEPS):
        body["messages"] = messages
        body["tools"] = toolset.schemas()
        reply = await _complete(provider, client, body)
        message = reply["choices"][0]["message"]
        calls = message.get("tool_calls") or []
        if not calls:
            reply["amy_tool_calls"] = ran
            return reply
        messages.append(
            {"role": "assistant", "content": message.get("content") or "", "tool_calls": calls}
        )
        for call in calls:
            call.setdefault("id", f"call_{uuid.uuid4().hex[:12]}")
            outcome = await _run_tool(state, toolset, call)
            ran.append(outcome["record"])
            messages.append(
                {"role": "tool", "tool_call_id": call["id"], "name": outcome["record"]["name"],
                 "content": outcome["content"]}
            )  # fmt: skip
    raise HTTPException(502, f"Stopped after {MAX_STEPS} rounds of tool calls without an answer.")


async def _complete(provider: Provider, client: httpx.AsyncClient, body: dict) -> dict:
    try:
        resp = await provider.open_chat(client, {**body, "stream": False})
    except httpx.HTTPError as exc:
        raise HTTPException(502, f"Provider '{provider.name}' unreachable: {exc}") from exc
    try:
        await resp.aread()
        data = resp.json()
    finally:
        await resp.aclose()
    if resp.status_code >= 400 or "choices" not in data:
        err = data.get("error") if isinstance(data, dict) else None
        msg = err.get("message") if isinstance(err, dict) else err
        raise HTTPException(resp.status_code if resp.status_code >= 400 else 502, msg or data)
    return data


async def _run_tool(state, toolset: Toolset, call: dict) -> dict:
    fn = call.get("function") or {}
    name = fn.get("name") or ""
    tool = toolset.tools.get(name)
    record: dict = {"name": name, "ok": False}
    if tool is None:
        return {"record": record, "content": f"Unknown tool '{name}'."}
    raw = fn.get("arguments")
    try:
        args = json.loads(raw) if isinstance(raw, str) else (raw or {})
        if not isinstance(args, dict):
            raise ValueError("arguments must be an object")
    except ValueError as exc:
        return {"record": record, "content": f"Invalid JSON arguments: {exc}."}
    if tool.mutating:
        allowed = state.approval_rules.allowed_by(name, args, None, tool.destructive)
        if not allowed:
            record["refused"] = "needs approval"
            return {"record": record, "content": NEEDS_APPROVAL}
        record["allowed_by"] = allowed
    started = time.time()
    try:
        output = await tool.run(args)
        if isinstance(output, dict):
            output = output.get("content", "")
        record["ok"] = True
    except KeyError as exc:
        output = f"Error: missing required argument {exc}."
    except (ToolError, WebError, TypeError, ValueError, OSError, httpx.HTTPError) as exc:
        output = f"Error: {exc}"
    log.info("/v1 tool %s ok=%s %.1fs", name, record["ok"], time.time() - started)
    return {"record": record, "content": str(output)}


def as_stream(reply: dict) -> list[str]:
    """A finished reply as OpenAI stream lines, for clients that asked to stream."""
    base = {k: reply.get(k) for k in ("id", "created", "model")}
    base["object"] = "chat.completion.chunk"
    message = reply["choices"][0]["message"]
    finish = reply["choices"][0].get("finish_reason") or "stop"
    first = {"role": "assistant", "content": message.get("content") or ""}
    lines = [
        {**base, "choices": [{"index": 0, "delta": first, "finish_reason": None}],
         "amy_tool_calls": reply.get("amy_tool_calls", [])},
        {**base, "choices": [{"index": 0, "delta": {}, "finish_reason": finish}]},
    ]  # fmt: skip
    if reply.get("usage"):
        lines.append({**base, "choices": [], "usage": reply["usage"]})
    return [f"data: {json.dumps(x)}\n\n" for x in lines] + ["data: [DONE]\n\n"]
