"""Plugin hooks (AMY-23): let other services react to what happens in the AI Platform, or add to
what Amy knows before she answers, without changing its code. Admins set them up (they see
chat content); see docs/plugins.md.

- **Event hooks** get a signed POST when something happens (``EVENTS``): a reply finished,
  memory changed, a picture, video or audio was made. Up to 3 tries.
- **Context hooks** get a signed POST with the message before each reply and may answer
  ``{"context": "..."}``; the text goes into Amy's instructions for that reply. They have
  ``CONTEXT_TIMEOUT`` seconds; a slow or failing hook is skipped.

Both are signed like Tasks' webhooks: ``X-Amy-Signature: sha256=<hex>``, the HMAC-SHA256 of
``"<X-Amy-Timestamp>.<body>"`` with the hook's secret. A hook covers the admins' chats unless
``everyone`` is on, which sends it members' chats too.
"""

import asyncio
import hashlib
import hmac
import json
import logging
import secrets
import time

import httpx

from app.db import Database, new_id

log = logging.getLogger(__name__)

EVENTS = {
    "chat.replied": "Amy finished a reply: the message, the reply, the chat and the model",
    "memory.changed": "Memory learned, updated or forgot something in a chat",
    "media.created": "A picture, video or audio was made",
}
KINDS = ("events", "context")
CONTEXT_TIMEOUT = 3.0
EVENT_TIMEOUT = 10.0
RETRIES = (5.0, 30.0)
MAX_CONTEXT = 4000

SCHEMA = """
CREATE TABLE IF NOT EXISTS hooks (
    id TEXT PRIMARY KEY,
    name TEXT NOT NULL,
    url TEXT NOT NULL,
    secret TEXT NOT NULL,
    kind TEXT NOT NULL,
    events TEXT NOT NULL DEFAULT '[]',
    everyone INTEGER NOT NULL DEFAULT 0,
    enabled INTEGER NOT NULL DEFAULT 1,
    created_at REAL NOT NULL,
    last_at REAL,
    last_status INTEGER,
    last_error TEXT
);
"""


def sign(secret: str, timestamp: str, body: bytes) -> str:
    mac = hmac.new(secret.encode(), timestamp.encode() + b"." + body, hashlib.sha256)
    return "sha256=" + mac.hexdigest()


def _row(r) -> dict:
    d = dict(r)
    return d | {"events": json.loads(d["events"]), "everyone": bool(d["everyone"]),
                "enabled": bool(d["enabled"])}  # fmt: skip


class Hooks:
    def __init__(self, db: Database, http):
        self.db = db
        self.http = http
        self._tasks: set[asyncio.Task] = set()
        with db.connect() as conn:
            conn.executescript(SCHEMA)

    def all(self) -> list[dict]:
        with self.db.connect() as conn:
            return [_row(r) for r in conn.execute("SELECT * FROM hooks ORDER BY created_at")]

    def get(self, hook_id: str) -> dict | None:
        with self.db.connect() as conn:
            r = conn.execute("SELECT * FROM hooks WHERE id = ?", (hook_id,)).fetchone()
        return _row(r) if r else None

    def add(self, name: str, url: str, kind: str, events: list[str], everyone: bool) -> dict:
        row = {"id": new_id(), "name": name, "url": url, "secret": "whsec_" + secrets.token_hex(24),
               "kind": kind, "events": json.dumps(events), "everyone": int(everyone), "enabled": 1,
               "created_at": time.time()}  # fmt: skip
        with self.db.connect() as conn:
            cols, marks = ", ".join(row), ", ".join(f":{k}" for k in row)
            conn.execute(f"INSERT INTO hooks ({cols}) VALUES ({marks})", row)  # noqa: S608
        return self.get(row["id"])

    def update(self, hook_id: str, fields: dict) -> dict | None:
        changes = {k: v for k, v in fields.items() if k in ("name", "url", "kind")}
        if "events" in fields:
            changes["events"] = json.dumps(fields["events"])
        for k in ("everyone", "enabled"):
            if k in fields:
                changes[k] = int(bool(fields[k]))
        if fields.get("new_secret"):
            changes["secret"] = "whsec_" + secrets.token_hex(24)
        if changes:
            sets = ", ".join(f"{k} = :{k}" for k in changes)
            with self.db.connect() as conn:
                conn.execute(f"UPDATE hooks SET {sets} WHERE id = :id", changes | {"id": hook_id})  # noqa: S608
        return self.get(hook_id)

    def delete(self, hook_id: str) -> bool:
        with self.db.connect() as conn:
            return conn.execute("DELETE FROM hooks WHERE id = ?", (hook_id,)).rowcount > 0

    def _record(self, hook_id: str, status: int | None, error: str | None) -> None:
        with self.db.connect() as conn:
            conn.execute(
                "UPDATE hooks SET last_at = ?, last_status = ?, last_error = ? WHERE id = ?",
                (time.time(), status, error, hook_id),
            )

    def _for(self, kind: str, person, event: str | None = None) -> list[dict]:
        admin = person is None or person.admin
        return [
            h
            for h in self.all()
            if h["enabled"]
            and h["kind"] == kind
            and (admin or h["everyone"])
            and (event is None or event in h["events"])
        ]

    async def _post(self, hook: dict, payload: dict, timeout: float) -> httpx.Response:
        body = json.dumps(payload).encode()
        stamp = str(int(time.time()))
        headers = {
            "Content-Type": "application/json",
            "User-Agent": "Amy-WorkspAIce-AI-Platform",
            "X-Amy-Event": payload["type"],
            "X-Amy-Delivery": payload["id"],
            "X-Amy-Timestamp": stamp,
            "X-Amy-Signature": sign(hook["secret"], stamp, body),
        }
        return await self.http().post(hook["url"], content=body, headers=headers, timeout=timeout)

    async def deliver(
        self, hook: dict, payload: dict, retries=RETRIES
    ) -> tuple[int | None, str | None]:
        """Send one event, trying again after each of ``retries`` seconds. (status, error)."""
        status, error = None, None
        for wait in (0.0, *retries):
            if wait:
                await asyncio.sleep(wait)
            try:
                resp = await self._post(hook, payload, EVENT_TIMEOUT)
                status = resp.status_code
                error = None if status < 300 else f"Answered {status}: {resp.text[:200]}"
            except httpx.HTTPError as exc:
                status, error = None, f"Couldn't reach it ({exc.__class__.__name__})"
            if error is None:
                break
        self._record(hook["id"], status, error)
        if error:
            log.warning("Hook %s gave up on %s: %s", hook["name"], payload["type"], error)
        return status, error

    def emit(self, event: str, data: dict, person=None) -> None:
        """Tell every event hook that wants ``event``, in the background."""
        payload = {"id": new_id(), "type": event, "at": time.time(),
                   "person": person.username if person else None, "data": data}  # fmt: skip
        for hook in self._for("events", person, event):
            task = asyncio.create_task(self.deliver(hook, payload))
            self._tasks.add(task)
            task.add_done_callback(self._tasks.discard)

    async def context(
        self, message: str, conversation_id: str, persona: str | None, person=None
    ) -> str | None:
        """What context hooks add before a reply, as one block for the system prompt."""
        hooks = self._for("context", person)
        if not hooks:
            return None
        payload = {"id": new_id(), "type": "context", "at": time.time(),
                   "person": person.username if person else None,
                   "data": {"conversation_id": conversation_id, "message": message[:20000],
                            "persona": persona}}  # fmt: skip

        async def ask(hook: dict) -> str | None:
            try:
                resp = await self._post(hook, payload, CONTEXT_TIMEOUT)
                if resp.status_code >= 300:
                    self._record(hook["id"], resp.status_code, f"Answered {resp.status_code}")
                    return None
                text = str((resp.json() or {}).get("context") or "").strip()
                self._record(hook["id"], resp.status_code, None)
            except (httpx.HTTPError, ValueError, AttributeError) as exc:
                self._record(hook["id"], None, f"No usable answer ({exc.__class__.__name__})")
                return None
            return f"From {hook['name']}:\n{text[:MAX_CONTEXT]}" if text else None

        found = [t for t in await asyncio.gather(*(ask(h) for h in hooks)) if t]
        if not found:
            return None
        return "Added by plugins for this message (use it where it helps):\n\n" + "\n\n".join(found)

    async def test(self, hook_id: str) -> tuple[int | None, str | None]:
        hook = self.get(hook_id)
        payload = {"id": new_id(), "type": "ping", "at": time.time(), "person": None,
                   "data": {"hook": hook["name"]}}  # fmt: skip
        return await self.deliver(hook, payload, retries=())
