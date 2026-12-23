"""Saved chat conversations (``/api/conversations``)."""

from typing import Literal

from fastapi import APIRouter, Depends, File, HTTPException, Query, Request, UploadFile
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from app import folders as folderlib
from app.api.media import read_limited
from app.api.memory import as_fact
from app.api.memory import public as public_fact
from app.db import Database
from app.security import require_api_key

router = APIRouter(prefix="/api/conversations", dependencies=[Depends(require_api_key)])


def get_db(request: Request) -> Database:
    return request.app.state.db


class ConversationCreate(BaseModel):
    title: str = Field(default="New chat", max_length=200)
    model: str | None = None
    folder_id: str | None = None


class ConversationUpdate(BaseModel):
    title: str | None = Field(default=None, max_length=200)
    model: str | None = None
    folder_id: str | None = None
    pinned: bool | None = None
    archived: bool | None = None


class MessageCreate(BaseModel):
    role: Literal["system", "user", "assistant", "tool"]
    content: str
    reasoning: str | None = None
    model: str | None = None
    meta: dict | None = None


@router.get("")
def list_conversations(archived: bool = False, db: Database = Depends(get_db)) -> list[dict]:
    """Your chats, pinned first; ``?archived=true`` lists the archived ones."""
    return db.list_conversations(archived=archived)


@router.get("/search")
def search_conversations(
    q: str = Query(min_length=1, max_length=200), db: Database = Depends(get_db)
) -> list[dict]:
    """Chats whose title or messages contain every word, each with a ``match`` snippet."""
    return db.search_conversations(q)


@router.post("", status_code=201)
def create_conversation(body: ConversationCreate, db: Database = Depends(get_db)) -> dict:
    conv = db.create_conversation(body.title.strip() or "New chat", body.model)
    if body.folder_id:
        conv = db.update_conversation(conv["id"], folder_id=body.folder_id) or conv
    return conv


@router.get("/{conv_id}")
def get_conversation(conv_id: str, db: Database = Depends(get_db)) -> dict:
    conv = db.get_conversation(conv_id)
    if conv is None:
        raise HTTPException(404, "Conversation not found")
    return conv


@router.get("/{conv_id}/details")
def conversation_details(conv_id: str, db: Database = Depends(get_db)) -> dict:
    """The chat's Details panel: what memory did here, and the sub-agents it used."""
    if db.get_conversation(conv_id) is None:
        raise HTTPException(404, "Conversation not found")
    return {"memories": db.memory_log(conv_id), "subagents": db.list_subagents(conv_id)}


@router.patch("/{conv_id}")
def update_conversation(
    conv_id: str, body: ConversationUpdate, db: Database = Depends(get_db)
) -> dict:
    if body.folder_id and body.folder_id not in {f["id"] for f in db.list_folders()}:
        raise HTTPException(404, "Folder not found")
    if not db.mark_conversation(conv_id, pinned=body.pinned, archived=body.archived):
        raise HTTPException(404, "Conversation not found")
    conv = db.update_conversation(
        conv_id, title=body.title, model=body.model, folder_id=body.folder_id
    )
    if conv is None:
        raise HTTPException(404, "Conversation not found")
    return conv


@router.delete("/{conv_id}", status_code=204)
def delete_conversation(conv_id: str, db: Database = Depends(get_db)) -> None:
    if not db.delete_conversation(conv_id):
        raise HTTPException(404, "Conversation not found")


@router.post("/{conv_id}/messages", status_code=201)
def add_message(conv_id: str, body: MessageCreate, db: Database = Depends(get_db)) -> dict:
    msg = db.add_message(conv_id, body.role, body.content, body.reasoning, body.model, body.meta)
    if msg is None:
        raise HTTPException(404, "Conversation not found")
    return msg


class TurnRef(BaseModel):
    user_index: int = Field(ge=0)


@router.post("/{conv_id}/rewind")
def rewind(conv_id: str, body: TurnRef, db: Database = Depends(get_db)) -> dict:
    """Remove a user message and everything after it (to send it again: Resend). Returns
    the removed message's text."""
    if db.get_conversation(conv_id) is None:
        raise HTTPException(404, "Conversation not found")
    removed = db.rewind(conv_id, body.user_index)
    if removed is None:
        raise HTTPException(404, "No such message in this chat")
    return {"message": removed["content"]}


@router.post("/{conv_id}/fork", status_code=201)
def fork(conv_id: str, body: TurnRef, db: Database = Depends(get_db)) -> dict:
    """A new chat with this one up to (and including the replies to) a user message."""
    if db.get_conversation(conv_id) is None:
        raise HTTPException(404, "Conversation not found")
    conv = db.fork(conv_id, body.user_index)
    if conv is None:
        raise HTTPException(404, "No such message in this chat")
    return conv


folders = APIRouter(prefix="/api/folders", dependencies=[Depends(require_api_key)])


class FolderCreate(BaseModel):
    name: str = Field(min_length=1, max_length=80)


class FolderUpdate(BaseModel):
    name: str | None = Field(default=None, min_length=1, max_length=80)
    instructions: str | None = Field(default=None, max_length=8000)
    collapsed: bool | None = None
    position: int | None = None


@folders.get("")
def list_folders(db: Database = Depends(get_db)) -> list[dict]:
    return db.list_folders()


@folders.post("", status_code=201)
def create_folder(body: FolderCreate, db: Database = Depends(get_db)) -> dict:
    return db.create_folder(body.name.strip())


@folders.patch("/{folder_id}")
def update_folder(folder_id: str, body: FolderUpdate, db: Database = Depends(get_db)) -> dict:
    folder = db.update_folder(
        folder_id,
        name=body.name,
        collapsed=body.collapsed,
        position=body.position,
        instructions=body.instructions,
    )
    if folder is None:
        raise HTTPException(404, "Folder not found")
    return folder


@folders.delete("/{folder_id}", status_code=204)
def delete_folder(request: Request, folder_id: str, db: Database = Depends(get_db)) -> None:
    """Delete a folder. Its chats are kept, just no longer in a folder, and so are the facts
    learned in it (as general memory). Its files are deleted."""
    if not db.delete_folder(folder_id):
        raise HTTPException(404, "Folder not found")
    folderlib.remove_all(request.app, folder_id)


def _folder(db: Database, folder_id: str) -> dict:
    folder = db.get_folder(folder_id)
    if folder is None:
        raise HTTPException(404, "Folder not found")
    return folder


@folders.get("/{folder_id}/files")
def list_folder_files(folder_id: str, db: Database = Depends(get_db)) -> list[dict]:
    """Files every chat in the folder can read."""
    _folder(db, folder_id)
    return [folderlib.public(f) for f in db.list_folder_files(folder_id)]


@folders.post("/{folder_id}/files", status_code=201)
async def add_folder_file(
    request: Request,
    folder_id: str,
    file: UploadFile = File(...),  # noqa: B008
    db: Database = Depends(get_db),
) -> dict:
    """Attach a text, markdown, code, PDF or image file to a folder."""
    _folder(db, folder_id)
    data = await read_limited(file, folderlib.MAX_FILE_BYTES)
    try:
        return folderlib.save(
            request.app, db, folder_id, file.filename or "file", file.content_type, data
        )
    except folderlib.FolderFileError as exc:
        raise HTTPException(exc.status, str(exc)) from exc


@folders.get("/{folder_id}/files/{file_id}")
def get_folder_file(
    request: Request, folder_id: str, file_id: str, db: Database = Depends(get_db)
) -> FileResponse:
    row = next((f for f in db.list_folder_files(folder_id) if f["id"] == file_id), None)
    path = folderlib.original(request.app, row) if row else None
    if path is None:
        raise HTTPException(404, "File not found")
    return FileResponse(path, media_type=row["mime"], filename=row["name"])


@folders.delete("/{folder_id}/files/{file_id}", status_code=204)
def delete_folder_file(
    request: Request, folder_id: str, file_id: str, db: Database = Depends(get_db)
) -> None:
    if not folderlib.remove(request.app, db, folder_id, file_id):
        raise HTTPException(404, "File not found")


@folders.get("/{folder_id}/memory")
async def folder_memory(request: Request, folder_id: str, db: Database = Depends(get_db)) -> dict:
    """What was learned in this folder's chats about its project. Forget one with
    ``DELETE /api/memory/{id}``."""
    folder = _folder(db, folder_id)
    brain = request.app.state.brain_memory
    if brain.on:
        found = await brain.recall(folder["name"], limit=30)
        if found is None:
            raise HTTPException(502, "Brain can't be reached right now.")
        entries = [e for e in found.get("entries") or [] if e.get("whose") == "yours"]
        return {"brain": True, "facts": [as_fact(e) for e in entries]}
    facts = [f for f in db.list_memories(scope=folder_id) if f.get("folder_id") == folder_id]
    return {"brain": False, "facts": [public_fact(f) for f in facts]}
