"""The agent loop: stream a model turn, run the tools it calls, repeat.

Used both for chat with web access (web tools only) and agent mode (workspace tools,
optionally web). Tool calls use the OpenAI function-calling format, which Ollama and most
OpenAI-compatible servers support.

Events are pushed to an asyncio queue and streamed to the browser as server-sent events:

    {"type": "start", "run_id", "conversation_id"}
    {"type": "text" | "reasoning", "delta"}
    {"type": "tool_call", "id", "name", "arguments", "summary", "needs_approval"}
    {"type": "tool_result", "id", "ok", "output", "attachments"?}
    {"type": "stats", "model", "ttft_ms", "duration_ms", ...}  (after each model turn)
    {"type": "error", "message"}
    {"type": "done"}
"""

import asyncio
import json
import logging
import re
import time
import uuid
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field

import httpx

from app.approvals import COMMAND_TOOLS, ApprovalRules, Offer, risks
from app.context import estimate_tokens, fit
from app.providers import Provider
from app.tools import Toolset
from app.tools.web import WebError
from app.tools.workspace import ToolError, clip

log = logging.getLogger(__name__)

APPROVAL_TIMEOUT = 30 * 60
REPEAT_WARN = 2
REPEAT_STOP = 4
UI_OUTPUT_CHARS = 6000

Emit = Callable[[dict], Awaitable[None]]
Persist = Callable[[dict], None]


@dataclass
class AgentRun:
    id: str = field(default_factory=lambda: uuid.uuid4().hex)
    auto_approve: bool = False
    queue: asyncio.Queue = field(default_factory=asyncio.Queue)
    _pending: dict[str, asyncio.Future] = field(default_factory=dict)
    # "Always allow" rules: where the run works, the saved rules, and what each waiting call
    # was offered (approving with a rule picks one of these, so the client can't invent one).
    workspace: str | None = None
    approvals: ApprovalRules | None = None
    offers: dict[str, list[Offer]] = field(default_factory=dict)

    async def emit(self, event: dict) -> None:
        await self.queue.put(event)

    async def approval(self, call_id: str) -> bool:
        if self.auto_approve:
            return True
        fut: asyncio.Future = asyncio.get_running_loop().create_future()
        self._pending[call_id] = fut
        try:
            return await asyncio.wait_for(fut, timeout=APPROVAL_TIMEOUT)
        except TimeoutError:
            return False
        finally:
            self._pending.pop(call_id, None)

    def resolve(
        self,
        call_id: str,
        approve: bool,
        always: bool = False,
        rule: int | None = None,
        scope: str = "workspace",
    ) -> bool:
        fut = self._pending.get(call_id)
        if fut is None or fut.done():
            return False
        if approve and rule is not None:
            offers = self.offers.get(call_id) or []
            if self.approvals is None or not 0 <= rule < len(offers):
                raise ValueError("That rule wasn't offered for this action.")
            offer = offers[rule]
            if scope == "workspace" or offer.workspace_only:
                if not self.workspace:
                    raise ValueError("This chat has no workspace; choose 'everywhere'.")
                where = f"workspace:{self.workspace}"
            else:
                where = "global"
            self.approvals.add(offer, where)
        if always and approve:
            self.auto_approve = True
        self.offers.pop(call_id, None)
        fut.set_result(approve)
        return True


class RunRegistry:
    def __init__(self) -> None:
        self.runs: dict[str, AgentRun] = {}

    def create(
        self,
        auto_approve: bool,
        workspace: str | None = None,
        approvals: ApprovalRules | None = None,
    ) -> AgentRun:
        run = AgentRun(auto_approve=auto_approve, workspace=workspace, approvals=approvals)
        self.runs[run.id] = run
        return run

    def get(self, run_id: str) -> AgentRun | None:
        return self.runs.get(run_id)

    def remove(self, run_id: str) -> None:
        self.runs.pop(run_id, None)


class ModelError(Exception):
    pass


class ToolsUnsupported(ModelError):
    """The model rejected a request because it can't call tools."""


SAY_IT = (
    "[Note from the chat app, not the user: your last turn was only thinking, and the user "
    "can't see your thinking. Write your reply to the user now, in plain text, including "
    "any question you need them to answer.]"
)


def visible(content: str) -> str:
    """What the user sees of a reply: the content without <think> blocks."""
    text = re.sub(r"<think>.*?(</think>|$)", "", content or "", flags=re.S)
    return text.strip()


async def run_agent(
    run: AgentRun,
    *,
    provider: Provider,
    model: str,
    client: httpx.AsyncClient,
    messages: list[dict],
    toolset: Toolset,
    persist: Persist,
    max_steps: int = 40,
    context_budget: int | None = None,
) -> None:
    """Run until the model answers without calling tools (or max_steps is reached)."""
    failures: dict[tuple[str, str], int] = {}  # identical failing calls, to break loops
    nudged = False
    for _step in range(max_steps):
        if context_budget:
            # Tool results pile up between steps; trim old ones if we're near the limit.
            fit(messages, context_budget)
        try:
            content, reasoning, calls, stats = await _stream_turn(
                run, provider, model, client, messages, toolset
            )
        except ToolsUnsupported:
            if not toolset:
                raise
            # Plain chat still works; just without web search or media creation.
            toolset = Toolset()
            await run.emit(
                {
                    "type": "notice",
                    "message": "This model can't use tools, so web search and image/video "
                    "creation are off. Pick a model tagged 'Tools' for those.",
                }
            )
            continue
        assistant: dict = {"role": "assistant", "content": content}
        if calls:
            assistant["tool_calls"] = [
                {
                    "id": c["id"],
                    "type": "function",
                    "function": {"name": c["name"], "arguments": c["arguments"]},
                }
                for c in calls
            ]
        messages.append(assistant)
        await run.emit({"type": "stats", **stats})
        meta: dict = {"stats": stats}
        if calls:
            meta["tool_calls"] = assistant["tool_calls"]
        persist(
            {"role": "assistant", "content": content, "reasoning": reasoning or None, "meta": meta}
        )
        if not calls:
            if visible(content) or (not reasoning and not content):
                return
            # Only thinking, no reply: small models sometimes put their whole answer (and
            # the question they meant to ask) in the thought process, which the user doesn't
            # see. Ask once for the reply itself; the nudge isn't saved to the chat.
            if not nudged:
                nudged = True
                messages.append({"role": "user", "content": SAY_IT})
                continue
            await run.emit(
                {
                    "type": "notice",
                    "message": "Amy only thought about this and didn't write a reply. Open "
                    "Thought process to read it, or Resend.",
                }
            )
            return
        for call in calls:
            result = await _run_tool(run, toolset, call)
            if not result["ok"]:
                key = (call["name"], call["arguments"])
                failures[key] = failures.get(key, 0) + 1
                if failures[key] >= REPEAT_STOP:
                    await run.emit(
                        {
                            "type": "error",
                            "message": "Stopped: the agent kept repeating a failing action. "
                            "Try rephrasing the task or giving it a hint.",
                        }
                    )
                    return
                if failures[key] >= REPEAT_WARN:
                    result["content"] += (
                        f"\n\n[This exact call has now failed {failures[key]} times. Do not "
                        "repeat it: try a different approach, or explain the problem to the user.]"
                    )
            messages.append(
                {"role": "tool", "tool_call_id": call["id"], "content": result["content"]}
            )
            meta = {"tool_call_id": call["id"], "name": call["name"], "ok": result["ok"]}
            if result.get("attachments"):
                meta["attachments"] = result["attachments"]
            persist({"role": "tool", "content": result["content"], "meta": meta})
    await run.emit(
        {
            "type": "error",
            "message": f"Stopped after {max_steps} steps. Say 'continue' to keep going.",
        }
    )


# Servers that turn down stream_options (rare), so it isn't sent to them again.
_NO_USAGE: set[str] = set()


async def _stream_turn(
    run: AgentRun,
    provider: Provider,
    model: str,
    client: httpx.AsyncClient,
    messages: list[dict],
    toolset: Toolset,
) -> tuple[str, str, list[dict], dict]:
    """One model call, streamed. Returns (content, reasoning, tool calls, stats)."""
    payload: dict = {"model": model, "messages": messages, "stream": True}
    server = provider.url("chat/completions")
    if server not in _NO_USAGE:
        payload["stream_options"] = {"include_usage": True}  # token counts in the last chunk
    if toolset:
        payload["tools"] = toolset.schemas()
    content, reasoning = "", ""
    calls: dict[int, dict] = {}
    usage: dict = {}
    started = time.monotonic()
    first = first_text = first_thought = None
    req = client.build_request("POST", server, json=payload, headers=provider.headers())
    try:
        resp = await client.send(req, stream=True)
    except httpx.HTTPError as exc:
        raise ModelError(f"Model server unreachable: {exc}") from exc
    try:
        if resp.status_code >= 400:
            await resp.aread()
            message = _error_message(resp)
            if "stream_options" in message and "stream_options" in payload:
                _NO_USAGE.add(server)
                await resp.aclose()
                return await _stream_turn(run, provider, model, client, messages, toolset)
            if "can't use tools" in message:
                raise ToolsUnsupported(message)
            if "context length" in message.lower() or "context window" in message.lower():
                message = (
                    "This chat doesn't fit in the model's context window (its instructions, "
                    "tools and messages together are too long). Choose a longer Context length "
                    "in Settings, start a new chat, or turn off connected apps you don't need. "
                    f"(The model server said: {message})"
                )
            raise ModelError(message)
        async for line in resp.aiter_lines():
            if not line.startswith("data:"):
                continue
            data = line[5:].strip()
            if not data or data == "[DONE]":
                continue
            chunk = json.loads(data)
            if chunk.get("usage"):
                usage = chunk["usage"]
            choice = (chunk.get("choices") or [{}])[0]
            delta = choice.get("delta") or {}
            said = ("content", "tool_calls", "reasoning", "reasoning_content")
            if first is None and any(delta.get(k) for k in said):
                first = time.monotonic()
            if delta.get("content"):
                if first_text is None:
                    first_text = time.monotonic()
                content += delta["content"]
                await run.emit({"type": "text", "delta": delta["content"]})
            think = delta.get("reasoning") or delta.get("reasoning_content")
            if think:
                if first_thought is None:
                    first_thought = time.monotonic()
                reasoning += think
                await run.emit({"type": "reasoning", "delta": think})
            for tc in delta.get("tool_calls") or []:
                entry = calls.setdefault(
                    tc.get("index", len(calls)), {"id": "", "name": "", "arguments": ""}
                )
                entry["id"] = tc.get("id") or entry["id"]
                fn = tc.get("function") or {}
                if fn.get("name") and not entry["name"]:
                    entry["name"] = fn["name"]
                args = fn.get("arguments")
                if isinstance(args, dict):  # some servers send parsed objects
                    args = json.dumps(args)
                entry["arguments"] += args or ""
    finally:
        await resp.aclose()
    ordered = [calls[i] for i in sorted(calls)]
    for n, c in enumerate(ordered):
        c["id"] = c["id"] or f"call_{uuid.uuid4().hex[:12]}_{n}"
    ended = time.monotonic()
    written = content + reasoning + "".join(c["arguments"] for c in ordered)
    stats = _stats(
        model, (started, first, first_text, first_thought, ended), usage, written, messages
    )
    stats["tool_calls"] = len(ordered)
    return content, reasoning, ordered, stats


def _stats(model: str, times: tuple, usage: dict, written: str, messages: list) -> dict:
    """Quick details of one reply: speed, size and time to first token. Token counts come
    from the server when it reports them, else they're estimated (and marked so)."""
    started, first, first_text, first_thought, ended = times
    out_tokens = usage.get("completion_tokens")
    in_tokens = usage.get("prompt_tokens")
    estimated = out_tokens is None
    if out_tokens is None:
        out_tokens = estimate_tokens(written) if written else 0
    if in_tokens is None:
        in_tokens = estimate_tokens(messages)
    generating = ended - (first or started)
    ms = lambda a, b: round((b - a) * 1000) if a is not None and b is not None else None  # noqa: E731
    return {
        "model": model,
        "ttft_ms": ms(started, first),
        "duration_ms": ms(started, ended),
        "thinking_ms": ms(first_thought, first_text or ended) if first_thought else None,
        "output_tokens": out_tokens,
        "input_tokens": in_tokens,
        "tokens_per_sec": round(out_tokens / generating, 1)
        if generating > 0.05 and out_tokens
        else None,
        "estimated": estimated,
    }


def _error_message(resp: httpx.Response) -> str:
    try:
        body = resp.json()
        err = body.get("error")
        msg = err.get("message") if isinstance(err, dict) else err or body.get("detail")
    except ValueError:
        msg = resp.text
    msg = str(msg or f"HTTP {resp.status_code}")
    if "does not support tools" in msg:
        return (
            "This model can't use tools (web access, agent mode). Pick a model tagged "
            "'Tools' on the Models page, e.g. Qwen 3, gpt-oss or Qwen3-Coder."
        )
    return msg


async def _run_tool(run: AgentRun, toolset: Toolset, call: dict) -> dict:
    tool = toolset.tools.get(call["name"])
    try:
        args = json.loads(call["arguments"] or "{}")
        if not isinstance(args, dict):
            raise ValueError("arguments must be an object")
    except ValueError as exc:
        args = None
        error = f"Invalid JSON arguments: {exc}. Call the tool again with valid JSON."
    needs_approval = bool(tool and tool.mutating and not run.auto_approve)
    allowed_by: str | None = None
    offers: list[Offer] = []
    warnings: list[str] = []
    if needs_approval and tool and args is not None and run.approvals is not None:
        allowed_by = run.approvals.allowed_by(call["name"], args, run.workspace, tool.destructive)
        if allowed_by:
            needs_approval = False
        else:
            title = call["name"].replace("_", " ")
            offers = run.approvals.offers(call["name"], args, tool.destructive, title)
            run.offers[call["id"]] = offers
            if call["name"] in COMMAND_TOOLS:
                warnings = risks(str(args.get("command", "")))
    await run.emit(
        {
            "type": "tool_call",
            "id": call["id"],
            "name": call["name"],
            "arguments": args if args is not None else call["arguments"],
            "summary": str((args or {}).get(tool.summary_arg, ""))
            if tool and tool.summary_arg
            else "",
            "needs_approval": needs_approval and args is not None,
            # Approval card: rules it can offer, why some pieces can't be ruled, where it runs.
            "offers": [o.public() for o in offers],
            "risks": warnings,
            "workspace": run.workspace,
            "allowed_by": allowed_by,
        }
    )
    if tool is None:
        return await _result(run, call, False, f"Unknown tool '{call['name']}'.")
    if args is None:
        return await _result(run, call, False, error)
    if needs_approval and not await run.approval(call["id"]):
        return await _result(
            run, call, False, "The user denied this action. Ask how they'd like to proceed."
        )
    started = time.time()
    attachments: list[dict] = []
    try:
        output = await tool.run(args)
        if isinstance(output, dict):  # text for the model + media for the user
            attachments = output.get("attachments") or []
            output = output["content"]
        ok = True
    except KeyError as exc:
        output, ok = f"Error: missing required argument {exc}. Call the tool again with it.", False
    except (ToolError, WebError, TypeError, ValueError, OSError) as exc:
        output, ok = f"Error: {exc}", False
    log.info("tool %s ok=%s %.1fs", call["name"], ok, time.time() - started)
    return await _result(run, call, ok, output, attachments)


async def _result(
    run: AgentRun, call: dict, ok: bool, content: str, attachments: list[dict] | None = None
) -> dict:
    event = {
        "type": "tool_result",
        "id": call["id"],
        "ok": ok,
        "output": clip(content, UI_OUTPUT_CHARS),
    }
    if attachments:
        event["attachments"] = attachments
    await run.emit(event)
    return {"ok": ok, "content": content, "attachments": attachments or []}


def history_with_ids(
    stored: list[dict], after_id: str | None = None
) -> tuple[list[dict], list[str]]:
    """Like history_to_messages, starting after ``after_id`` (the summarized part), and also
    returning the stored message id behind each rebuilt message."""
    if after_id:
        idx = next((i for i, m in enumerate(stored) if m["id"] == after_id), None)
        if idx is not None:
            stored = stored[idx + 1 :]
    out: list[dict] = []
    ids: list[str] = []
    for m in stored:
        meta = m.get("meta") or {}
        if m["role"] == "tool":
            if out and (out[-1].get("tool_calls") or out[-1].get("role") == "tool"):
                out.append(
                    {
                        "role": "tool",
                        "tool_call_id": meta.get("tool_call_id", ""),
                        "content": m["content"],
                    }
                )
                ids.append(m["id"])
            continue
        msg: dict = {"role": m["role"], "content": m["content"]}
        if meta.get("tool_calls"):
            msg["tool_calls"] = meta["tool_calls"]
        out.append(msg)
        ids.append(m["id"])
    # A leading tool result without its call would be rejected by the model server.
    while out and out[0]["role"] == "tool":
        out.pop(0)
        ids.pop(0)
    return out, ids


def history_to_messages(stored: list[dict]) -> list[dict]:
    """Rebuild OpenAI-format messages (including tool calls) from saved messages."""
    out: list[dict] = []
    for m in stored:
        meta = m.get("meta") or {}
        if m["role"] == "tool":
            if out and out[-1].get("tool_calls"):
                out.append(
                    {
                        "role": "tool",
                        "tool_call_id": meta.get("tool_call_id", ""),
                        "content": m["content"],
                    }
                )
            continue
        msg: dict = {"role": m["role"], "content": m["content"]}
        if meta.get("tool_calls"):
            msg["tool_calls"] = meta["tool_calls"]
        out.append(msg)
    return out
