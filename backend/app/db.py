"""SQLite storage for conversations, messages and generated images.

Plain ``sqlite3``: one small file in the data directory, no server, no ORM. Each call opens
a short-lived connection, which is safe across FastAPI's worker threads.
"""

import json
import sqlite3
import time
import uuid
from collections.abc import Callable
from contextlib import contextmanager
from pathlib import Path

SCHEMA = """
CREATE TABLE IF NOT EXISTS conversations (
    id TEXT PRIMARY KEY,
    title TEXT NOT NULL,
    model TEXT,
    created_at REAL NOT NULL,
    updated_at REAL NOT NULL
);
CREATE TABLE IF NOT EXISTS messages (
    id TEXT PRIMARY KEY,
    conversation_id TEXT NOT NULL REFERENCES conversations(id) ON DELETE CASCADE,
    role TEXT NOT NULL,
    content TEXT NOT NULL,
    reasoning TEXT,
    model TEXT,
    created_at REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS messages_by_conversation ON messages(conversation_id, created_at);
CREATE TABLE IF NOT EXISTS folders (
    id TEXT PRIMARY KEY,
    name TEXT NOT NULL,
    position INTEGER NOT NULL DEFAULT 0,
    collapsed INTEGER NOT NULL DEFAULT 0,
    created_at REAL NOT NULL
);
CREATE TABLE IF NOT EXISTS memories (
    id TEXT PRIMARY KEY,
    user_id TEXT NOT NULL DEFAULT 'default',
    text TEXT NOT NULL,
    category TEXT NOT NULL DEFAULT 'general',
    source_conversation_id TEXT,
    created_at REAL NOT NULL,
    updated_at REAL NOT NULL,
    last_used_at REAL,
    embedding BLOB,
    embedding_model TEXT
);
CREATE INDEX IF NOT EXISTS memories_by_user ON memories(user_id, updated_at);
CREATE TABLE IF NOT EXISTS folder_files (
    id TEXT PRIMARY KEY,
    folder_id TEXT NOT NULL,
    owner TEXT NOT NULL DEFAULT '',
    name TEXT NOT NULL,
    mime TEXT NOT NULL,
    size INTEGER NOT NULL,
    chars INTEGER NOT NULL DEFAULT 0,
    pages INTEGER NOT NULL DEFAULT 0,
    image_id TEXT,
    created_at REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS folder_files_by_folder ON folder_files(folder_id, created_at);
CREATE TABLE IF NOT EXISTS audio (
    id TEXT PRIMARY KEY,
    model TEXT NOT NULL,
    text TEXT NOT NULL,
    params TEXT NOT NULL,
    created_at REAL NOT NULL
);
CREATE TABLE IF NOT EXISTS videos (
    id TEXT PRIMARY KEY,
    model TEXT NOT NULL,
    prompt TEXT NOT NULL,
    params TEXT NOT NULL,
    created_at REAL NOT NULL
);
CREATE TABLE IF NOT EXISTS images (
    id TEXT PRIMARY KEY,
    model TEXT NOT NULL,
    prompt TEXT NOT NULL,
    params TEXT NOT NULL,
    created_at REAL NOT NULL
);
CREATE TABLE IF NOT EXISTS voices (
    id TEXT PRIMARY KEY,
    name TEXT NOT NULL,
    kind TEXT NOT NULL,
    description TEXT,
    transcript TEXT,
    seconds REAL,
    created_at REAL NOT NULL
);
CREATE TABLE IF NOT EXISTS rules (
    id TEXT PRIMARY KEY,
    name TEXT NOT NULL,
    text TEXT NOT NULL,
    scope TEXT NOT NULL DEFAULT 'global',
    applies TEXT NOT NULL DEFAULT 'always',
    enabled INTEGER NOT NULL DEFAULT 1,
    created_at REAL NOT NULL,
    updated_at REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS rules_scope ON rules(scope);


CREATE TABLE IF NOT EXISTS personas (
    id TEXT PRIMARY KEY,
    owner TEXT NOT NULL DEFAULT '',
    shared INTEGER NOT NULL DEFAULT 0,
    name TEXT NOT NULL,
    emoji TEXT NOT NULL DEFAULT '',
    instructions TEXT NOT NULL DEFAULT '',
    model TEXT,
    voice TEXT,
    memory INTEGER NOT NULL DEFAULT 1,
    apps INTEGER NOT NULL DEFAULT 1,
    web INTEGER NOT NULL DEFAULT 1,
    created_at REAL NOT NULL,
    updated_at REAL NOT NULL
);
CREATE TABLE IF NOT EXISTS memory_moves (
    user_id TEXT PRIMARY KEY,
    moved INTEGER NOT NULL,
    moved_at REAL NOT NULL
);
CREATE TABLE IF NOT EXISTS memory_log (
    id TEXT PRIMARY KEY,
    conversation_id TEXT NOT NULL REFERENCES conversations(id) ON DELETE CASCADE,
    action TEXT NOT NULL,
    text TEXT NOT NULL,
    memory_id TEXT,
    created_at REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS memory_log_by_conversation ON memory_log(conversation_id, created_at);

CREATE TABLE IF NOT EXISTS subagents (
    id TEXT PRIMARY KEY,
    conversation_id TEXT NOT NULL REFERENCES conversations(id) ON DELETE CASCADE,
    kind TEXT NOT NULL,
    model TEXT NOT NULL,
    task TEXT NOT NULL,
    status TEXT NOT NULL,
    result TEXT,
    started_at REAL NOT NULL,
    finished_at REAL
);
CREATE INDEX IF NOT EXISTS subagents_by_conversation ON subagents(conversation_id, started_at);


CREATE TABLE IF NOT EXISTS connectors (
    id TEXT PRIMARY KEY,
    name TEXT NOT NULL,
    url TEXT NOT NULL,
    api_key TEXT,
    enabled INTEGER NOT NULL DEFAULT 1,
    source TEXT NOT NULL DEFAULT 'user',
    created_at REAL NOT NULL
);

CREATE TABLE IF NOT EXISTS approval_rules (
    id TEXT PRIMARY KEY,
    kind TEXT NOT NULL,
    tool TEXT NOT NULL,
    program TEXT,
    subcommand TEXT,
    path_prefix TEXT,
    scope TEXT NOT NULL DEFAULT 'global',
    created_at REAL NOT NULL
);
CREATE TABLE IF NOT EXISTS rule_exclusions (
    scope TEXT NOT NULL,
    rule_id TEXT NOT NULL REFERENCES rules(id) ON DELETE CASCADE,
    PRIMARY KEY (scope, rule_id)
);
"""


def new_id() -> str:
    return uuid.uuid4().hex


MIGRATIONS = [
    ("messages", "meta", "TEXT"),
    ("conversations", "settings", "TEXT"),
    ("conversations", "folder_id", "TEXT"),
    ("conversations", "summary", "TEXT"),
    ("conversations", "summary_upto", "TEXT"),
    ("voices", "source", "TEXT"),
    ("voices", "credit", "TEXT"),
    ("conversations", "owner", "TEXT NOT NULL DEFAULT ''"),
    ("folders", "owner", "TEXT NOT NULL DEFAULT ''"),
    ("images", "owner", "TEXT NOT NULL DEFAULT ''"),
    ("videos", "owner", "TEXT NOT NULL DEFAULT ''"),
    ("audio", "owner", "TEXT NOT NULL DEFAULT ''"),
    ("conversations", "pinned", "INTEGER NOT NULL DEFAULT 0"),
    ("conversations", "archived_at", "REAL"),
    ("folders", "instructions", "TEXT NOT NULL DEFAULT ''"),
    ("memories", "folder_id", "TEXT"),
]


def nobody() -> tuple[str, bool]:
    return "", True


class Database:
    """Chats, folders, media and memories belong to a person: ``owner`` is their account name,
    or '' for the install's owner (and everything from before accounts). ``who`` says whose
    request this is and whether it's the app's key, which may open any file by id."""

    def __init__(self, path: Path, who: Callable[[], tuple[str, bool]] = nobody):
        self.path = path
        self.who = who
        path.parent.mkdir(parents=True, exist_ok=True)
        with self.connect() as db:
            db.execute("PRAGMA journal_mode=WAL")
            db.executescript(SCHEMA)
            for table, column, definition in MIGRATIONS:
                cols = {r["name"] for r in db.execute(f"PRAGMA table_info({table})")}
                if column not in cols:
                    db.execute(f"ALTER TABLE {table} ADD COLUMN {column} {definition}")
            db.execute(
                "UPDATE subagents SET status = 'stopped', result = 'Stopped when Amy restarted', "
                "finished_at = started_at WHERE status = 'running'"
            )

    @contextmanager
    def connect(self):
        conn = sqlite3.connect(self.path, timeout=10)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys=ON")
        try:
            with conn:
                yield conn
        finally:
            conn.close()

    def me(self) -> str:
        return self.who()[0]

    def memory_user(self) -> str:
        return self.me() or "default"

    def owns(self, table: str, item_id: str) -> bool:
        """The item belongs to this request's person (the app's key may open anything)."""
        owner, key = self.who()
        with self.connect() as db:
            row = db.execute(f"SELECT owner FROM {table} WHERE id = ?", (item_id,)).fetchone()  # noqa: S608
        return row is not None and (key or row["owner"] == owner)

    def list_conversations(self, limit: int = 200, archived: bool = False) -> list[dict]:
        """Your chats, pinned ones first; ``archived`` lists the archived ones instead."""
        where = "archived_at IS NOT NULL" if archived else "archived_at IS NULL"
        with self.connect() as db:
            rows = db.execute(
                f"SELECT * FROM conversations WHERE owner = ? AND {where} "  # noqa: S608
                "ORDER BY pinned DESC, updated_at DESC LIMIT ?",
                (self.me(), limit),
            ).fetchall()
        return [_conv(r) for r in rows]

    def mark_conversation(
        self, conv_id: str, pinned: bool | None = None, archived: bool | None = None
    ) -> bool:
        """Pin or archive a chat without moving it up the list (updated_at stays)."""
        fields: dict = {}
        if pinned is not None:
            fields["pinned"] = int(pinned)
        if archived is not None:
            fields["archived_at"] = time.time() if archived else None
            if archived:
                fields["pinned"] = 0
        if not fields:
            return self.get_conversation(conv_id) is not None
        sets = ", ".join(f"{k} = :{k}" for k in fields)
        with self.connect() as db:
            return (
                db.execute(
                    f"UPDATE conversations SET {sets} WHERE id = :id AND owner = :owner",  # noqa: S608
                    fields | {"id": conv_id, "owner": self.me()},
                ).rowcount
                > 0
            )

    def search_conversations(self, query: str, limit: int = 50) -> list[dict]:
        """Your chats whose title or messages contain every word of ``query``, newest first,
        each with a short ``match`` snippet from the best message (archived ones included)."""
        words = [w for w in query.lower().split() if w][:8]
        if not words:
            return []
        like = [f"%{w.replace('%', '').replace('_', '')}%" for w in words]
        title_hit = " AND ".join("LOWER(c.title) LIKE ?" for _ in like)
        msg_hit = " AND ".join("LOWER(m.content) LIKE ?" for _ in like)
        with self.connect() as db:
            rows = db.execute(
                f"SELECT c.* FROM conversations c WHERE c.owner = ? AND (({title_hit}) OR "  # noqa: S608
                f"EXISTS (SELECT 1 FROM messages m WHERE m.conversation_id = c.id AND "
                f"m.role IN ('user', 'assistant') AND {msg_hit})) "
                "ORDER BY c.updated_at DESC LIMIT ?",
                (self.me(), *like, *like, limit),
            ).fetchall()
            found = []
            for r in rows:
                msg = db.execute(
                    f"SELECT content FROM messages m WHERE conversation_id = ? AND "  # noqa: S608
                    f"role IN ('user', 'assistant') AND {msg_hit} ORDER BY created_at DESC LIMIT 1",
                    (r["id"], *like),
                ).fetchone()
                found.append(_conv(r) | {"match": _snippet(msg["content"], words) if msg else None})
        return found

    def create_conversation(
        self, title: str, model: str | None, settings: dict | None = None
    ) -> dict:
        now = time.time()
        conv = {
            "id": new_id(),
            "title": title,
            "model": model,
            "created_at": now,
            "updated_at": now,
            "settings": json.dumps(settings or {}),
            "owner": self.me(),
        }
        with self.connect() as db:
            db.execute(
                "INSERT INTO conversations (id, title, model, created_at, updated_at, settings, "
                "owner) VALUES (:id, :title, :model, :created_at, :updated_at, :settings, :owner)",
                conv,
            )
        return conv | {"settings": settings or {}}

    def get_conversation(self, conv_id: str) -> dict | None:
        with self.connect() as db:
            row = db.execute(
                "SELECT * FROM conversations WHERE id = ? AND owner = ?", (conv_id, self.me())
            ).fetchone()
            if row is None:
                return None
            messages = db.execute(
                "SELECT * FROM messages WHERE conversation_id = ? ORDER BY created_at, rowid",
                (conv_id,),
            ).fetchall()
        return _conv(row) | {"messages": [_msg(m) for m in messages]}

    def update_conversation(self, conv_id: str, **fields) -> dict | None:
        allowed = {
            k: v
            for k, v in fields.items()
            if k in ("title", "model", "settings", "folder_id", "summary", "summary_upto")
            and v is not None
        }
        if allowed.get("folder_id") == "":
            allowed["folder_id"] = None
        if "settings" in allowed:
            allowed["settings"] = json.dumps(allowed["settings"])
        if allowed:
            sets = ", ".join(f"{k} = :{k}" for k in allowed)
            with self.connect() as db:
                db.execute(
                    f"UPDATE conversations SET {sets}, updated_at = :now "  # noqa: S608
                    "WHERE id = :id AND owner = :owner",
                    allowed | {"id": conv_id, "now": time.time(), "owner": self.me()},
                )
        return self.get_conversation(conv_id)

    def delete_conversation(self, conv_id: str) -> bool:
        with self.connect() as db:
            return (
                db.execute(
                    "DELETE FROM conversations WHERE id = ? AND owner = ?", (conv_id, self.me())
                ).rowcount
                > 0
            )

    def add_message(
        self,
        conv_id: str,
        role: str,
        content: str,
        reasoning: str | None = None,
        model: str | None = None,
        meta: dict | None = None,
    ) -> dict | None:
        now = time.time()
        msg = {
            "id": new_id(),
            "conversation_id": conv_id,
            "role": role,
            "content": content,
            "reasoning": reasoning or None,
            "model": model,
            "created_at": now,
            "meta": json.dumps(meta) if meta else None,
        }
        with self.connect() as db:
            if not db.execute(
                "SELECT 1 FROM conversations WHERE id = ? AND owner = ?", (conv_id, self.me())
            ).fetchone():
                return None
            db.execute(
                "INSERT INTO messages (id, conversation_id, role, content, reasoning, model, "
                "created_at, meta) VALUES (:id, :conversation_id, :role, :content, :reasoning, "
                ":model, :created_at, :meta)",
                msg,
            )
            db.execute("UPDATE conversations SET updated_at = ? WHERE id = ?", (now, conv_id))
        return msg | {"meta": meta}

    def _turn_rows(self, db, conv_id: str) -> tuple[list[sqlite3.Row], list[int]]:
        """A chat's messages in order, and the positions of its user messages."""
        rows = db.execute(
            "SELECT * FROM messages WHERE conversation_id = ? ORDER BY created_at, rowid",
            (conv_id,),
        ).fetchall()
        return rows, [i for i, r in enumerate(rows) if r["role"] == "user"]

    def rewind(self, conv_id: str, user_index: int) -> dict | None:
        """Delete the chat's ``user_index``-th user message (from 0) and everything after it,
        e.g. to send it again. Returns the deleted user message, or None if there's no such
        message. A summary that covered deleted messages is dropped (it's rebuilt if needed)."""
        with self.connect() as db:
            rows, users = self._turn_rows(db, conv_id)
            if not 0 <= user_index < len(users):
                return None
            gone = rows[users[user_index] :]
            ids = [r["id"] for r in gone]
            db.executemany("DELETE FROM messages WHERE id = ?", [(i,) for i in ids])
            conv = db.execute(
                "SELECT summary_upto FROM conversations WHERE id = ?", (conv_id,)
            ).fetchone()
            if conv and conv["summary_upto"] in ids:
                db.execute(
                    "UPDATE conversations SET summary = NULL, summary_upto = NULL WHERE id = ?",
                    (conv_id,),
                )
            db.execute(
                "UPDATE conversations SET updated_at = ? WHERE id = ?", (time.time(), conv_id)
            )
        return _msg(gone[0])

    def fork(self, conv_id: str, user_index: int) -> dict | None:
        """A new chat with this one's messages up to the end of the ``user_index``-th user
        message's turn (its replies and tool steps included), in the same folder, with the
        same model and settings. Returns the new conversation, or None."""
        with self.connect() as db:
            src = db.execute(
                "SELECT * FROM conversations WHERE id = ? AND owner = ?", (conv_id, self.me())
            ).fetchone()
            rows, users = self._turn_rows(db, conv_id) if src else ([], [])
            if not 0 <= user_index < len(users):
                return None
            end = users[user_index + 1] if user_index + 1 < len(users) else len(rows)
            copied = rows[:end]
            now = time.time()
            new = new_id()
            title = src["title"] if len(src["title"]) <= 190 else src["title"][:190]
            db.execute(
                "INSERT INTO conversations (id, title, model, created_at, updated_at, settings, "
                "folder_id, owner) VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    new,
                    f"{title} (copy)",
                    src["model"],
                    now,
                    now,
                    src["settings"],
                    src["folder_id"],
                    src["owner"],
                ),  # fmt: skip
            )
            mapping: dict[str, str] = {}
            for r in copied:
                mapping[r["id"]] = new_id()
                db.execute(
                    "INSERT INTO messages (id, conversation_id, role, content, reasoning, model, "
                    "created_at, meta) VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                    (mapping[r["id"]], new, r["role"], r["content"], r["reasoning"], r["model"],
                     r["created_at"], r["meta"]),
                )  # fmt: skip
            if src["summary_upto"] in mapping:
                db.execute(
                    "UPDATE conversations SET summary = ?, summary_upto = ? WHERE id = ?",
                    (src["summary"], mapping[src["summary_upto"]], new),
                )
        return self.get_conversation(new)

    def add_image(self, image_id: str, model: str, prompt: str, params: dict) -> dict:
        row = {
            "id": image_id,
            "model": model,
            "prompt": prompt,
            "params": json.dumps(params),
            "created_at": time.time(),
            "owner": self.me(),
        }
        with self.connect() as db:
            db.execute(
                "INSERT INTO images (id, model, prompt, params, created_at, owner) "
                "VALUES (:id, :model, :prompt, :params, :created_at, :owner)",
                row,
            )
        return row | {"params": params}

    def list_images(self, limit: int = 200) -> list[dict]:
        with self.connect() as db:
            rows = db.execute(
                "SELECT * FROM images WHERE owner = ? ORDER BY created_at DESC LIMIT ?",
                (self.me(), limit),
            ).fetchall()
        return [dict(r) | {"params": json.loads(r["params"])} for r in rows]

    def delete_image(self, image_id: str) -> bool:
        with self.connect() as db:
            gone = db.execute(
                "DELETE FROM images WHERE id = ? AND owner = ?", (image_id, self.me())
            )
            return gone.rowcount > 0

    def add_video(self, video_id: str, model: str, prompt: str, params: dict) -> dict:
        row = {
            "id": video_id,
            "model": model,
            "prompt": prompt,
            "params": json.dumps(params),
            "created_at": time.time(),
            "owner": self.me(),
        }
        with self.connect() as db:
            db.execute(
                "INSERT INTO videos (id, model, prompt, params, created_at, owner) "
                "VALUES (:id, :model, :prompt, :params, :created_at, :owner)",
                row,
            )
        return row | {"params": params}

    def list_videos(self, limit: int = 200) -> list[dict]:
        with self.connect() as db:
            rows = db.execute(
                "SELECT * FROM videos WHERE owner = ? ORDER BY created_at DESC LIMIT ?",
                (self.me(), limit),
            ).fetchall()
        return [dict(r) | {"params": json.loads(r["params"])} for r in rows]

    def delete_video(self, video_id: str) -> bool:
        with self.connect() as db:
            gone = db.execute(
                "DELETE FROM videos WHERE id = ? AND owner = ?", (video_id, self.me())
            )
            return gone.rowcount > 0

    def add_audio(self, audio_id: str, model: str, text: str, params: dict) -> dict:
        row = {
            "id": audio_id,
            "model": model,
            "text": text,
            "params": json.dumps(params),
            "created_at": time.time(),
            "owner": self.me(),
        }
        with self.connect() as db:
            db.execute(
                "INSERT INTO audio (id, model, text, params, created_at, owner) "
                "VALUES (:id, :model, :text, :params, :created_at, :owner)",
                row,
            )
        return row | {"params": params}

    def list_audio(self, limit: int = 200) -> list[dict]:
        with self.connect() as db:
            rows = db.execute(
                "SELECT * FROM audio WHERE owner = ? ORDER BY created_at DESC LIMIT ?",
                (self.me(), limit),
            ).fetchall()
        return [dict(r) | {"params": json.loads(r["params"])} for r in rows]

    def delete_audio(self, audio_id: str) -> bool:
        with self.connect() as db:
            gone = db.execute("DELETE FROM audio WHERE id = ? AND owner = ?", (audio_id, self.me()))
            return gone.rowcount > 0

    def add_voice(
        self,
        name: str,
        kind: str,
        description: str | None = None,
        transcript: str | None = None,
        seconds: float | None = None,
        voice_id: str | None = None,
        source: str | None = None,
        credit: str | None = None,
    ) -> dict:
        row = {
            "id": voice_id or new_id(),
            "name": name,
            "kind": kind,
            "description": description,
            "transcript": transcript,
            "seconds": seconds,
            "created_at": time.time(),
            "source": source,
            "credit": credit,
        }
        with self.connect() as db:
            db.execute(
                "INSERT INTO voices (id, name, kind, description, transcript, seconds, "
                "created_at, source, credit) VALUES (:id, :name, :kind, :description, "
                ":transcript, :seconds, :created_at, :source, :credit)",
                row,
            )
        return row

    def list_voices(self) -> list[dict]:
        with self.connect() as db:
            rows = db.execute("SELECT * FROM voices ORDER BY created_at").fetchall()
        return [dict(r) for r in rows]

    def get_voice(self, voice_id: str) -> dict | None:
        with self.connect() as db:
            row = db.execute("SELECT * FROM voices WHERE id = ?", (voice_id,)).fetchone()
        return dict(row) if row else None

    def update_voice(self, voice_id: str, **fields) -> dict | None:
        fields = {k: v for k, v in fields.items() if k in ("name", "description", "transcript")}
        if fields:
            sets = ", ".join(f"{k} = :{k}" for k in fields)
            with self.connect() as db:
                db.execute(f"UPDATE voices SET {sets} WHERE id = :id", fields | {"id": voice_id})  # noqa: S608
        return self.get_voice(voice_id)

    def delete_voice(self, voice_id: str) -> bool:
        with self.connect() as db:
            return db.execute("DELETE FROM voices WHERE id = ?", (voice_id,)).rowcount > 0

    def list_folders(self) -> list[dict]:
        with self.connect() as db:
            rows = db.execute(
                "SELECT * FROM folders WHERE owner = ? ORDER BY position, created_at", (self.me(),)
            ).fetchall()
        return [dict(r) | {"collapsed": bool(r["collapsed"])} for r in rows]

    def create_folder(self, name: str) -> dict:
        with self.connect() as db:
            pos = db.execute(
                "SELECT COALESCE(MAX(position), -1) + 1 FROM folders WHERE owner = ?", (self.me(),)
            ).fetchone()[0]
            row = {
                "id": new_id(),
                "name": name,
                "position": pos,
                "collapsed": 0,
                "created_at": time.time(),
                "owner": self.me(),
            }
            db.execute(
                "INSERT INTO folders (id, name, position, collapsed, created_at, owner) "
                "VALUES (:id, :name, :position, :collapsed, :created_at, :owner)",
                row,
            )
        return {k: v for k, v in row.items() if k != "owner"} | {"collapsed": False}

    def update_folder(self, folder_id: str, **fields) -> dict | None:
        allowed = {
            k: v
            for k, v in fields.items()
            if k in ("name", "position", "collapsed", "instructions") and v is not None
        }
        if "collapsed" in allowed:
            allowed["collapsed"] = int(bool(allowed["collapsed"]))
        with self.connect() as db:
            row = db.execute(
                "SELECT * FROM folders WHERE id = ? AND owner = ?", (folder_id, self.me())
            ).fetchone()
            if row is None:
                return None
            if allowed:
                sets = ", ".join(f"{k} = :{k}" for k in allowed)
                db.execute(f"UPDATE folders SET {sets} WHERE id = :id", allowed | {"id": folder_id})  # noqa: S608
            row = db.execute("SELECT * FROM folders WHERE id = ?", (folder_id,)).fetchone()
        return dict(row) | {"collapsed": bool(row["collapsed"])} if row else None

    def get_folder(self, folder_id: str | None) -> dict | None:
        """One of this person's folders."""
        if not folder_id:
            return None
        with self.connect() as db:
            row = db.execute(
                "SELECT * FROM folders WHERE id = ? AND owner = ?", (folder_id, self.me())
            ).fetchone()
        return dict(row) | {"collapsed": bool(row["collapsed"])} if row else None

    def delete_folder(self, folder_id: str) -> bool:
        """Delete a folder; its chats are kept (unfiled), and so are the facts learned in it
        (they become general memory). Its files go: the caller removes them from disk."""
        with self.connect() as db:
            if not db.execute(
                "SELECT 1 FROM folders WHERE id = ? AND owner = ?", (folder_id, self.me())
            ).fetchone():
                return False
            db.execute(
                "UPDATE conversations SET folder_id = NULL WHERE folder_id = ?", (folder_id,)
            )
            db.execute("UPDATE memories SET folder_id = NULL WHERE folder_id = ?", (folder_id,))
            db.execute("DELETE FROM folder_files WHERE folder_id = ?", (folder_id,))
            deleted = db.execute("DELETE FROM folders WHERE id = ?", (folder_id,)).rowcount > 0
        self.delete_scope(f"folder:{folder_id}")
        return deleted

    def list_folder_files(self, folder_id: str) -> list[dict]:
        with self.connect() as db:
            rows = db.execute(
                "SELECT f.* FROM folder_files f JOIN folders d ON d.id = f.folder_id "
                "WHERE f.folder_id = ? AND d.owner = ? ORDER BY f.created_at",
                (folder_id, self.me()),
            ).fetchall()
        return [dict(r) for r in rows]

    def add_folder_file(self, folder_id: str, **fields) -> dict:
        row = {
            "id": fields.get("id") or new_id(),
            "folder_id": folder_id,
            "owner": self.me(),
            "name": fields["name"],
            "mime": fields["mime"],
            "size": int(fields["size"]),
            "chars": int(fields.get("chars") or 0),
            "pages": int(fields.get("pages") or 0),
            "image_id": fields.get("image_id"),
            "created_at": time.time(),
        }
        with self.connect() as db:
            cols, marks = ", ".join(row), ", ".join(f":{k}" for k in row)
            db.execute(f"INSERT INTO folder_files ({cols}) VALUES ({marks})", row)  # noqa: S608
        return row

    def delete_folder_file(self, folder_id: str, file_id: str) -> dict | None:
        found = next((f for f in self.list_folder_files(folder_id) if f["id"] == file_id), None)
        if found:
            with self.connect() as db:
                db.execute("DELETE FROM folder_files WHERE id = ?", (file_id,))
        return found

    def log_memory(
        self,
        conv_id: str,
        action: str,
        text: str,
        memory_id: str | None = None,
        once: bool = False,
    ) -> None:
        """Note what memory did in a chat. ``once``: skip if this fact already has this action."""
        with self.connect() as db:
            if (
                once
                and db.execute(
                    "SELECT 1 FROM memory_log WHERE conversation_id = ? AND action = ? "
                    "AND memory_id = ?",
                    (conv_id, action, memory_id),
                ).fetchone()
            ):
                return
            db.execute(
                "INSERT INTO memory_log VALUES (?, ?, ?, ?, ?, ?)",
                (new_id(), conv_id, action, text, memory_id, time.time()),
            )

    def memory_log(self, conv_id: str) -> list[dict]:
        """A chat's memory log, oldest first, with each fact's current text (``exists``: the
        fact is still remembered)."""
        with self.connect() as db:
            rows = db.execute(
                "SELECT l.id, l.action, l.memory_id, l.created_at, "
                "COALESCE(m.text, l.text) AS text, "
                "(m.id IS NOT NULL OR l.memory_id LIKE 'brain:%') AS exists_ FROM memory_log l "
                "LEFT JOIN memories m ON m.id = l.memory_id "
                "WHERE l.conversation_id = ? ORDER BY l.created_at",
                (conv_id,),
            ).fetchall()
        return [
            {**{k: r[k] for k in r.keys() if k != "exists_"}, "exists": bool(r["exists_"])}
            for r in rows
        ]

    def add_subagent(self, conv_id: str, kind: str, model: str, task: str) -> dict:
        row = {
            "id": new_id(),
            "conversation_id": conv_id,
            "kind": kind,
            "model": model,
            "task": task,
            "status": "running",
            "result": None,
            "started_at": time.time(),
            "finished_at": None,
        }
        with self.connect() as db:
            db.execute(
                "INSERT INTO subagents VALUES (:id, :conversation_id, :kind, :model, :task, "
                ":status, :result, :started_at, :finished_at)",
                row,
            )
        return row

    def finish_subagent(self, subagent_id: str, status: str, result: str) -> dict:
        with self.connect() as db:
            db.execute(
                "UPDATE subagents SET status = ?, result = ?, finished_at = ? WHERE id = ?",
                (status, result, time.time(), subagent_id),
            )
            row = db.execute("SELECT * FROM subagents WHERE id = ?", (subagent_id,)).fetchone()
        return dict(row)

    def list_subagents(self, conv_id: str) -> list[dict]:
        with self.connect() as db:
            rows = db.execute(
                "SELECT * FROM subagents WHERE conversation_id = ? ORDER BY started_at",
                (conv_id,),
            ).fetchall()
        return [dict(r) for r in rows]

    def list_memories(self, user_id: str | None = None, scope: str = "all") -> list[dict]:
        """This person's facts. ``scope``: "all"; "general" (learned outside any folder); or a
        folder id: that folder's facts first, then the general ones."""
        where, args = "user_id = ?", [user_id or self.memory_user()]
        order = "updated_at DESC"
        if scope == "general":
            where += " AND folder_id IS NULL"
        elif scope != "all":
            where += " AND (folder_id IS NULL OR folder_id = ?)"
            args.append(scope)
            order = "folder_id IS NULL, updated_at DESC"
        with self.connect() as db:
            rows = db.execute(
                f"SELECT * FROM memories WHERE {where} ORDER BY {order}",  # noqa: S608
                args,
            ).fetchall()
        return [dict(r) for r in rows]

    def add_memory(
        self,
        text: str,
        category: str = "general",
        source: str | None = None,
        embedding: bytes | None = None,
        embedding_model: str | None = None,
        user_id: str | None = None,
        folder_id: str | None = None,
    ) -> dict:
        now = time.time()
        row = {
            "id": new_id(),
            "user_id": user_id or self.memory_user(),
            "text": text,
            "category": category,
            "source_conversation_id": source,
            "created_at": now,
            "updated_at": now,
            "last_used_at": None,
            "embedding": embedding,
            "embedding_model": embedding_model,
            "folder_id": folder_id,
        }
        with self.connect() as db:
            cols, marks = ", ".join(row), ", ".join(f":{k}" for k in row)
            db.execute(f"INSERT INTO memories ({cols}) VALUES ({marks})", row)  # noqa: S608
        return row

    def update_memory(self, memory_id: str, **fields) -> dict | None:
        allowed = {
            k: v
            for k, v in fields.items()
            if k in ("text", "category", "embedding", "embedding_model", "last_used_at")
        }
        if "text" in allowed or "category" in allowed:
            allowed["updated_at"] = time.time()
        with self.connect() as db:
            if allowed:
                sets = ", ".join(f"{k} = :{k}" for k in allowed)
                query = f"UPDATE memories SET {sets} WHERE id = :id AND user_id = :who"  # noqa: S608
                db.execute(query, allowed | {"id": memory_id, "who": self.memory_user()})
            row = db.execute(
                "SELECT * FROM memories WHERE id = ? AND user_id = ?",
                (memory_id, self.memory_user()),
            ).fetchone()
        return dict(row) if row else None

    def touch_memories(self, ids: list[str]) -> None:
        if not ids:
            return
        with self.connect() as db:
            db.executemany(
                "UPDATE memories SET last_used_at = ? WHERE id = ?", [(time.time(), i) for i in ids]
            )

    def delete_memory(self, memory_id: str) -> bool:
        with self.connect() as db:
            gone = db.execute(
                "DELETE FROM memories WHERE id = ? AND user_id = ?",
                (memory_id, self.memory_user()),
            )
            return gone.rowcount > 0

    def list_personas(self) -> list[dict]:
        """Your own personas and the ones shared with everyone, by name."""
        with self.connect() as db:
            rows = db.execute(
                "SELECT * FROM personas WHERE owner = ? OR shared = 1 ORDER BY name COLLATE NOCASE",
                (self.me(),),
            ).fetchall()
        return [_persona(r) for r in rows]

    def get_persona(self, persona_id: str) -> dict | None:
        """A persona you may use: your own or a shared one."""
        with self.connect() as db:
            row = db.execute(
                "SELECT * FROM personas WHERE id = ? AND (owner = ? OR shared = 1)",
                (persona_id, self.me()),
            ).fetchone()
        return _persona(row) if row else None

    def add_persona(self, fields: dict) -> dict:
        now = time.time()
        row = {"id": new_id(), "owner": self.me(), "shared": 0, "name": "", "emoji": "",
               "instructions": "", "model": None, "voice": None, "memory": 1, "apps": 1, "web": 1,
               "created_at": now, "updated_at": now} | _persona_columns(fields)  # fmt: skip
        with self.connect() as db:
            cols, marks = ", ".join(row), ", ".join(f":{k}" for k in row)
            db.execute(f"INSERT INTO personas ({cols}) VALUES ({marks})", row)  # noqa: S608
        return self.get_persona(row["id"])

    def update_persona(self, persona_id: str, fields: dict) -> dict | None:
        changes = _persona_columns(fields) | {"updated_at": time.time()}
        sets = ", ".join(f"{k} = :{k}" for k in changes)
        with self.connect() as db:
            db.execute(f"UPDATE personas SET {sets} WHERE id = :id", changes | {"id": persona_id})  # noqa: S608
        return self.get_persona(persona_id)

    def delete_persona(self, persona_id: str) -> None:
        with self.connect() as db:
            db.execute("DELETE FROM personas WHERE id = ?", (persona_id,))

    def memory_moved(self, user_id: str | None = None) -> dict | None:
        """When this person's memories were moved into Brain, and how many."""
        with self.connect() as db:
            row = db.execute(
                "SELECT moved, moved_at FROM memory_moves WHERE user_id = ?",
                (user_id or self.memory_user(),),
            ).fetchone()
        return dict(row) if row else None

    def mark_memory_moved(self, moved: int, user_id: str | None = None) -> None:
        with self.connect() as db:
            db.execute(
                "INSERT OR REPLACE INTO memory_moves (user_id, moved, moved_at) VALUES (?, ?, ?)",
                (user_id or self.memory_user(), moved, time.time()),
            )

    def delete_all_memories(self, user_id: str | None = None) -> int:
        with self.connect() as db:
            who = user_id or self.memory_user()
            return db.execute("DELETE FROM memories WHERE user_id = ?", (who,)).rowcount

    def list_connectors(self) -> list[dict]:
        with self.connect() as db:
            rows = db.execute("SELECT * FROM connectors ORDER BY created_at").fetchall()
        return [_connector(r) for r in rows]

    def get_connector(self, connector_id: str) -> dict | None:
        with self.connect() as db:
            row = db.execute("SELECT * FROM connectors WHERE id = ?", (connector_id,)).fetchone()
        return _connector(row) if row else None

    def put_connector(self, connector_id: str, **fields) -> dict:
        """Add a connector, or change the given fields of an existing one."""
        allowed = {"name", "url", "api_key", "enabled", "source"}
        fields = {k: v for k, v in fields.items() if k in allowed}
        if "enabled" in fields:
            fields["enabled"] = int(bool(fields["enabled"]))
        with self.connect() as db:
            exists = db.execute("SELECT 1 FROM connectors WHERE id = ?", (connector_id,)).fetchone()
            if exists:
                if fields:
                    sets = ", ".join(f"{k} = ?" for k in fields)
                    sql = f"UPDATE connectors SET {sets} WHERE id = ?"  # noqa: S608
                    db.execute(sql, (*fields.values(), connector_id))
            else:
                row = {"name": connector_id, "url": "", "api_key": None, "enabled": 1,
                       "source": "user"} | fields  # fmt: skip
                db.execute(
                    "INSERT INTO connectors (id, name, url, api_key, enabled, source, created_at) "
                    "VALUES (?, ?, ?, ?, ?, ?, ?)",
                    (connector_id, row["name"], row["url"], row["api_key"], row["enabled"],
                     row["source"], time.time()),
                )  # fmt: skip
        return self.get_connector(connector_id)  # type: ignore[return-value]

    def delete_connector(self, connector_id: str) -> bool:
        with self.connect() as db:
            return db.execute("DELETE FROM connectors WHERE id = ?", (connector_id,)).rowcount > 0

    def list_rules(self, scopes: list[str] | None = None) -> list[dict]:
        with self.connect() as db:
            if scopes is None:
                rows = db.execute("SELECT * FROM rules ORDER BY created_at").fetchall()
            else:
                marks = ",".join("?" * len(scopes))
                query = f"SELECT * FROM rules WHERE scope IN ({marks}) ORDER BY created_at"  # noqa: S608
                rows = db.execute(query, scopes).fetchall()
        return [_rule(r) for r in rows]

    def get_rule(self, rule_id: str) -> dict | None:
        with self.connect() as db:
            row = db.execute("SELECT * FROM rules WHERE id = ?", (rule_id,)).fetchone()
        return _rule(row) if row else None

    def add_rule(self, name: str, text: str, scope: str, applies: str) -> dict:
        now = time.time()
        row = {
            "id": new_id(),
            "name": name,
            "text": text,
            "scope": scope,
            "applies": applies,
            "enabled": 1,
            "created_at": now,
            "updated_at": now,
        }
        with self.connect() as db:
            db.execute(
                "INSERT INTO rules (id, name, text, scope, applies, enabled, created_at, "
                "updated_at) VALUES (:id, :name, :text, :scope, :applies, :enabled, "
                ":created_at, :updated_at)",
                row,
            )
        return _rule(row)

    def update_rule(self, rule_id: str, **fields) -> dict | None:
        allowed = {k: v for k, v in fields.items() if k in ("name", "text", "applies", "enabled")}
        if allowed:
            if "enabled" in allowed:
                allowed["enabled"] = int(bool(allowed["enabled"]))
            sets = ", ".join(f"{k} = :{k}" for k in allowed)
            with self.connect() as db:
                query = f"UPDATE rules SET {sets}, updated_at = :now WHERE id = :id"  # noqa: S608
                db.execute(query, allowed | {"id": rule_id, "now": time.time()})
        return self.get_rule(rule_id)

    def delete_rule(self, rule_id: str) -> bool:
        with self.connect() as db:
            return db.execute("DELETE FROM rules WHERE id = ?", (rule_id,)).rowcount > 0

    def delete_scope(self, scope: str) -> None:
        """A folder or workspace is gone: so are its rules and its exclusions."""
        with self.connect() as db:
            db.execute("DELETE FROM rules WHERE scope = ?", (scope,))
            db.execute("DELETE FROM rule_exclusions WHERE scope = ?", (scope,))

    def rule_exclusions(self, scopes: list[str]) -> set[str]:
        if not scopes:
            return set()
        marks = ",".join("?" * len(scopes))
        with self.connect() as db:
            query = f"SELECT rule_id FROM rule_exclusions WHERE scope IN ({marks})"  # noqa: S608
            rows = db.execute(query, scopes).fetchall()
        return {r["rule_id"] for r in rows}

    def set_rule_excluded(self, scope: str, rule_id: str, excluded: bool) -> None:
        with self.connect() as db:
            if excluded:
                db.execute(
                    "INSERT OR IGNORE INTO rule_exclusions (scope, rule_id) VALUES (?, ?)",
                    (scope, rule_id),
                )
            else:
                db.execute(
                    "DELETE FROM rule_exclusions WHERE scope = ? AND rule_id = ?",
                    (scope, rule_id),
                )


def _connector(row) -> dict:
    d = dict(row)
    return d | {"enabled": bool(d["enabled"])}


def _rule(row) -> dict:
    d = dict(row)
    return d | {"enabled": bool(d["enabled"])}


def _conv(row: sqlite3.Row) -> dict:
    d = dict(row)
    d["settings"] = json.loads(d.get("settings") or "{}")
    d["pinned"] = bool(d.get("pinned"))
    return d


def _snippet(text: str, words: list[str], width: int = 120) -> str:
    """About ``width`` characters of ``text`` around the first of ``words`` it contains."""
    flat = " ".join(text.split())
    at = min((i for w in words if (i := flat.lower().find(w)) >= 0), default=0)
    start = max(0, at - width // 3)
    cut = flat[start : start + width]
    return ("…" if start else "") + cut + ("…" if start + width < len(flat) else "")


def _msg(row: sqlite3.Row) -> dict:
    d = dict(row)
    d["meta"] = json.loads(d["meta"]) if d.get("meta") else None
    return d


PERSONA_FLAGS = ("shared", "memory", "apps", "web")
PERSONA_TEXT = ("name", "emoji", "instructions", "model", "voice")


def _persona_columns(fields: dict) -> dict:
    out = {k: fields[k] for k in PERSONA_TEXT if k in fields}
    out |= {k: int(bool(fields[k])) for k in PERSONA_FLAGS if k in fields}
    return out


def _persona(row) -> dict:
    d = dict(row)
    return d | {k: bool(d[k]) for k in PERSONA_FLAGS}
