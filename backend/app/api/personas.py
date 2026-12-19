"""Personas API (``/api/personas``, AMY-23): saved assistants to pick per chat, each with a
name, instructions, and optionally its own model and voice and which tools it uses. Everyone
keeps their own; admins can share one with everyone."""

from fastapi import APIRouter, Depends, HTTPException, Request, Response
from pydantic import BaseModel, Field

from app.accounts import is_member
from app.db import Database
from app.security import require_api_key

router = APIRouter(prefix="/api/personas", dependencies=[Depends(require_api_key)])


class PersonaIn(BaseModel):
    name: str = Field(min_length=1, max_length=60)
    emoji: str = Field(default="", max_length=8)
    instructions: str = Field(default="", max_length=8000)
    model: str | None = Field(default=None, max_length=200)
    voice: str | None = Field(default=None, max_length=100)
    memory: bool = True
    apps: bool = True
    web: bool = True
    shared: bool = False


class PersonaPatch(BaseModel):
    name: str | None = Field(default=None, min_length=1, max_length=60)
    emoji: str | None = Field(default=None, max_length=8)
    instructions: str | None = Field(default=None, max_length=8000)
    model: str | None = Field(default=None, max_length=200)
    voice: str | None = Field(default=None, max_length=100)
    memory: bool | None = None
    apps: bool | None = None
    web: bool | None = None
    shared: bool | None = None


def _db(request: Request) -> Database:
    return request.app.state.db


def public(p: dict, db: Database) -> dict:
    out = {k: v for k, v in p.items() if k != "owner"}
    return out | {"mine": p["owner"] == db.me()}


def _editable(db: Database, persona_id: str) -> dict:
    p = db.get_persona(persona_id)
    if p is None:
        raise HTTPException(404, "No such persona")
    if p["owner"] != db.me() or (p["shared"] and is_member()):
        raise HTTPException(403, "Only its maker (or an admin, for shared ones) can change it.")
    return p


@router.get("")
async def list_personas(request: Request) -> list[dict]:
    db = _db(request)
    return [public(p, db) for p in db.list_personas()]


@router.post("", status_code=201)
async def add_persona(request: Request, body: PersonaIn) -> dict:
    if body.shared and is_member():
        raise HTTPException(403, "Only admins can share a persona with everyone.")
    db = _db(request)
    fields = body.model_dump()
    fields["model"] = fields["model"] or None
    fields["voice"] = fields["voice"] or None
    return public(db.add_persona(fields), db)


@router.patch("/{persona_id}")
async def change_persona(request: Request, persona_id: str, body: PersonaPatch) -> dict:
    db = _db(request)
    _editable(db, persona_id)
    fields = body.model_dump(exclude_unset=True)
    if fields.get("shared") and is_member():
        raise HTTPException(403, "Only admins can share a persona with everyone.")
    for key in ("model", "voice"):
        if key in fields:
            fields[key] = fields[key] or None
    return public(db.update_persona(persona_id, fields), db)


@router.delete("/{persona_id}", status_code=204)
async def delete_persona(request: Request, persona_id: str) -> Response:
    db = _db(request)
    _editable(db, persona_id)
    db.delete_persona(persona_id)
    return Response(status_code=204)
