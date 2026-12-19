"""Plugin hooks API (``/api/hooks``, AMY-23): admins add the services that hear about what
happens here (event hooks) or add to Amy's context before a reply (context hooks).
See app/hooks.py and docs/plugins.md."""

from typing import Literal

from fastapi import APIRouter, Depends, HTTPException, Request, Response
from pydantic import BaseModel, Field, HttpUrl

from app.accounts import admins_only
from app.hooks import EVENTS, Hooks
from app.security import require_api_key

router = APIRouter(prefix="/api/hooks", dependencies=[Depends(require_api_key)])


class HookIn(BaseModel):
    name: str = Field(min_length=1, max_length=60)
    url: HttpUrl
    kind: Literal["events", "context"] = "events"
    events: list[str] = Field(default_factory=list)
    everyone: bool = False


class HookPatch(BaseModel):
    name: str | None = Field(default=None, min_length=1, max_length=60)
    url: HttpUrl | None = None
    kind: Literal["events", "context"] | None = None
    events: list[str] | None = None
    everyone: bool | None = None
    enabled: bool | None = None
    new_secret: bool = False


def _hooks(request: Request) -> Hooks:
    admins_only("manage plugin hooks (they see chat content)")
    return request.app.state.hooks


def _check_events(events: list[str] | None) -> None:
    unknown = [e for e in events or [] if e not in EVENTS]
    if unknown:
        raise HTTPException(
            400, f"Unknown events: {', '.join(unknown)}. Known: {', '.join(EVENTS)}"
        )


@router.get("")
async def list_hooks(request: Request) -> dict:
    return {"hooks": _hooks(request).all(), "events": EVENTS}


@router.post("", status_code=201)
async def add_hook(request: Request, body: HookIn) -> dict:
    hooks = _hooks(request)
    _check_events(body.events)
    if body.kind == "events" and not body.events:
        raise HTTPException(400, "Pick at least one event for an event hook.")
    return hooks.add(body.name, str(body.url), body.kind, body.events, body.everyone)


@router.patch("/{hook_id}")
async def update_hook(request: Request, hook_id: str, body: HookPatch) -> dict:
    hooks = _hooks(request)
    _check_events(body.events)
    fields = body.model_dump(exclude_none=True)
    if "url" in fields:
        fields["url"] = str(fields["url"])
    hook = hooks.update(hook_id, fields) if hooks.get(hook_id) else None
    if hook is None:
        raise HTTPException(404, "No such hook")
    return hook


@router.delete("/{hook_id}", status_code=204)
async def delete_hook(request: Request, hook_id: str) -> Response:
    if not _hooks(request).delete(hook_id):
        raise HTTPException(404, "No such hook")
    return Response(status_code=204)


@router.post("/{hook_id}/test")
async def test_hook(request: Request, hook_id: str) -> dict:
    hooks = _hooks(request)
    if hooks.get(hook_id) is None:
        raise HTTPException(404, "No such hook")
    status, error = await hooks.test(hook_id)
    return {"ok": error is None, "status": status, "error": error}
