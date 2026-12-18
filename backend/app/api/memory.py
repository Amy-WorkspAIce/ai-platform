"""Long-term memory API (``/api/memory``): view, search, edit, add and forget facts."""

from fastapi import APIRouter, Depends, HTTPException, Request
from pydantic import BaseModel, Field

from app import memory
from app.brain_memory import KINDS
from app.security import require_api_key

router = APIRouter(prefix="/api/memory", dependencies=[Depends(require_api_key)])


class FactBody(BaseModel):
    text: str = Field(min_length=3, max_length=300)
    category: str = "general"


class FactUpdate(BaseModel):
    text: str | None = Field(default=None, min_length=3, max_length=300)
    category: str | None = None


class MemorySettings(BaseModel):
    enabled: bool | None = None
    auto: bool | None = None


def public(fact: dict) -> dict:
    return {k: v for k, v in fact.items() if k not in ("embedding", "embedding_model", "user_id")}


def _brain(request: Request):
    brain = request.app.state.brain_memory
    return brain if brain.on else None


def _as_fact(e: dict) -> dict:
    text = f"{e['title']}: {e['details']}" if e.get("details") else e["title"]
    at = e.get("updated_at") or 0
    return {"id": f"brain:{e['id']}", "text": text, "category": e["kind"], "created_at": at,
            "updated_at": at, "source_conversation_id": None}  # fmt: skip


async def _brain_learn(request: Request, found: dict) -> list[dict]:
    changes = await request.app.state.brain_memory.learn(
        found, {"app": "ai-platform", "label": "Memory page"}
    )
    if changes and changes[0]["action"] == "failed":
        raise HTTPException(502, changes[0]["text"])
    return changes


def _brain_id(fact_id: str) -> str | None:
    return fact_id.removeprefix("brain:") if fact_id.startswith("brain:") else None


@router.get("")
async def list_facts(request: Request, q: str | None = None) -> dict:
    us = request.app.state.user_settings
    brain = _brain(request)
    if brain is not None:
        db = request.app.state.db
        await brain.move_memories(db)
        found = await brain.recall(q or "", limit=30)
        if found is None:
            raise HTTPException(502, "Brain can't be reached right now.")
        return {
            "facts": [_as_fact(e) for e in found["entries"] if e.get("whose") == "yours"],
            "enabled": us.memory_enabled,
            "auto": us.memory_auto,
            "embedding_model": None,
            "categories": list(KINDS),
            "brain": {"total": found["total"], "kinds": found["kinds"], "moved": db.memory_moved()},
        }
    facts = await memory.search(request.app, q) if q else request.app.state.db.list_memories()
    return {
        "facts": [public(f) for f in facts],
        "enabled": us.memory_enabled,
        "auto": us.memory_auto,
        "embedding_model": await memory.embedding_model(request.app),
        "categories": list(memory.CATEGORIES),
    }


@router.post("", status_code=201)
async def add_fact(request: Request, body: FactBody) -> dict:
    text = memory.clean_fact(body.text)
    if not text:
        raise HTTPException(400, "That looks like sensitive information; it won't be stored.")
    if _brain(request) is not None:
        title = text if len(text) <= 80 else text[:79].rsplit(" ", 1)[0] + "…"
        kind = body.category if body.category in KINDS else "fact"
        details = text if title != text else ""
        changes = await _brain_learn(
            request, {"add": [{"title": title, "kind": kind, "details": details}]}
        )
        e = {"id": changes[0]["id"].removeprefix("brain:"), "title": title, "kind": kind,
             "details": details} if changes else None  # fmt: skip
        if e is None:
            raise HTTPException(400, "Brain didn't keep that.")
        return _as_fact(e)
    category = body.category if body.category in memory.CATEGORIES else "general"
    return public(request.app.state.db.add_memory(text, category))


@router.patch("/{fact_id}")
async def update_fact(request: Request, fact_id: str, body: FactUpdate) -> dict:
    if (entry_id := _brain_id(fact_id)) is not None:
        if body.text is None:
            raise HTTPException(400, "Change the text; kinds are changed in Brain.")
        text = memory.clean_fact(body.text)
        if not text:
            raise HTTPException(400, "That looks like sensitive information; it won't be stored.")
        changes = await _brain_learn(request, {"update": [{"id": entry_id, "details": text}]})
        if not changes:
            raise HTTPException(404, "Fact not found")
        return {"id": fact_id, "text": changes[0]["text"], "category": body.category or "fact",
                "created_at": 0, "updated_at": 0, "source_conversation_id": None}  # fmt: skip
    fields: dict = {}
    if body.text is not None:
        text = memory.clean_fact(body.text)
        if not text:
            raise HTTPException(400, "That looks like sensitive information; it won't be stored.")
        fields.update(text=text, embedding=None, embedding_model=None)
    if body.category is not None:
        fields["category"] = body.category if body.category in memory.CATEGORIES else "general"
    fact = request.app.state.db.update_memory(fact_id, **fields)
    if fact is None:
        raise HTTPException(404, "Fact not found")
    return public(fact)


@router.delete("/{fact_id}", status_code=204)
async def delete_fact(request: Request, fact_id: str) -> None:
    if (entry_id := _brain_id(fact_id)) is not None:
        if not await _brain_learn(request, {"forget": [entry_id]}):
            raise HTTPException(404, "Fact not found")
        return
    if not request.app.state.db.delete_memory(fact_id):
        raise HTTPException(404, "Fact not found")


@router.delete("")
async def forget_everything(request: Request, confirm: bool = False) -> dict:
    if not confirm:
        raise HTTPException(400, "Pass confirm=true to delete every fact.")
    if _brain(request) is not None:
        raise HTTPException(400, "Memory lives in Brain now: forget things there.")
    return {"deleted": request.app.state.db.delete_all_memories()}


@router.put("/settings")
async def memory_settings(request: Request, body: MemorySettings) -> dict:
    us = request.app.state.user_settings
    us.set_memory(body.enabled, body.auto)
    return {"enabled": us.memory_enabled, "auto": us.memory_auto}
