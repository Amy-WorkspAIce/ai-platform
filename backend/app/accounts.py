"""Per-person accounts through the hub (AMY-140).

People open the AI Platform from Home or the hub and get a session here, like the other apps.
Each person has their own chats, folders, memories and generated media (``Database.who``).
Admins manage the platform: models, settings, keys, connectors, voices, rules, workspaces and
agent mode. Members chat, with web search, memory and the connected apps' tools.

When Amy uses a connected app's tools for someone, she calls that app as them: the hub gives
the AI Platform a 5-minute access token for the person and app (``acts_for_people`` in the
manifest), so each app applies that person's own access.
"""

import fnmatch
import time
from collections.abc import Callable

import httpx
from amy_common.identity import Actor, current
from amy_common.people import People
from fastapi import HTTPException, Request

MEMBER_ROUTES = [
    ("GET", "/api/system"),
    ("GET", "/api/hardware"),
    ("GET", "/api/catalog*"),
    ("GET", "/api/models/installed"),
    ("GET", "/api/models/pulls"),
    ("GET", "/api/settings"),
    ("GET", "/api/connectors"),
    ("*", "/api/conversations*"),
    ("*", "/api/folders*"),
    ("GET", "/api/memory"),
    ("POST", "/api/memory"),
    ("DELETE", "/api/memory"),
    ("PATCH", "/api/memory/*"),
    ("DELETE", "/api/memory/*"),
    ("*", "/api/personas*"),
    ("POST", "/api/agent/chat"),
    ("POST", "/api/agent/runs/*/approve"),
    ("GET", "/api/images*"),
    ("DELETE", "/api/images/*"),
    ("POST", "/api/images/upload"),
    ("GET", "/api/videos*"),
    ("DELETE", "/api/videos/*"),
    ("GET", "/api/audio*"),
    ("DELETE", "/api/audio/*"),
    ("GET", "/api/voices"),
    ("GET", "/api/voices/*/sample"),
    ("*", "/v1/*"),
]


def member_may(method: str, path: str) -> bool:
    return any(
        (m == "*" or m == method) and fnmatch.fnmatchcase(path, pattern)
        for m, pattern in MEMBER_ROUTES
    )


def person() -> Actor | None:
    """The person this request is for, or None for the app's key and service accounts."""
    a = current()
    return None if a.service or a.bot else a


def is_member() -> bool:
    p = person()
    return p is not None and not p.admin


def admins_only(what: str) -> None:
    if is_member():
        raise HTTPException(403, f"Only admins can {what}.")


class Accounts:
    def __init__(self, people: People, hub_url: str | None, api_key: str,
                 http: Callable[[], httpx.AsyncClient]):  # fmt: skip
        self.people = people
        self.hub_url = (hub_url or "").rstrip("/")
        self.api_key = api_key
        self.http = http
        self._tokens: dict[tuple[str, str], tuple[str, float]] = {}

    @property
    def on(self) -> bool:
        return bool(self.people.identity.secret)

    def owner_key(self) -> tuple[str, bool]:
        """Whose data this request sees: '' for the install's owner (and the app's key), else
        the person's account name; and whether it's the app's key."""
        p = person()
        if p is None:
            return "", True
        owner = self.people.identity.owner()
        return ("" if owner and owner.lower() == p.username.lower() else p.username), False

    def check(self, request: Request) -> None:
        """Members only reach the routes in MEMBER_ROUTES."""
        p = person()
        if p is None or p.admin:
            return
        if not member_may(request.method, request.url.path):
            raise HTTPException(403, "Only admins can do that here. Ask an admin.")

    async def token_for(self, app_id: str) -> str | None:
        """A token to call another app as this request's person, or None to use the app's key
        (no person). Admins fall back to the key if the hub can't give one; members never do,
        since the key can see everything in the app."""
        p = person()
        if p is None:
            return None
        key = (p.username.lower(), app_id)
        cached = self._tokens.get(key)
        if cached and cached[1] > time.time():
            return cached[0]
        token = await self._ask_hub(p.username, app_id)
        if token is None:
            if p.admin:
                return None
            raise PermissionError(
                "Amy can't use that app for you right now: the Admin Dashboard didn't give a "
                "sign-in for you. Ask an admin to update the AI Platform and the Admin Dashboard."
            )
        self._tokens[key] = (token, time.time() + 240)
        return token

    async def _ask_hub(self, username: str, app_id: str) -> str | None:
        if not self.hub_url:
            return None
        try:
            resp = await self.http().post(
                f"{self.hub_url}/api/people/tokens",
                headers={"Authorization": f"Bearer {self.api_key}"},
                json={"username": username, "app_id": app_id},
                timeout=10,
            )
        except httpx.HTTPError:
            return None
        return resp.json().get("access") if resp.status_code == 200 else None
