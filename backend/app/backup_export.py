"""The AI Platform's backup and export (AMY-63).

Backups leave out what can be downloaded again (models, speech engines, caches): restoring
brings back chats, memories, settings, keys and workspaces, and models are pulled again.
The export has each chat as Markdown and every table as JSON (no keys or secrets).
"""

import datetime as dt

from amy_common.backup import safe_name, sqlite_export

EXCLUDE = ["models", "engines", "cache", "ollama", "agent-home/.cache"]


def exporter(db):
    def files():
        with db.connect() as conn:
            convs = conn.execute("SELECT id, title, model, created_at FROM conversations "
                                 "ORDER BY created_at").fetchall()  # fmt: skip
            for c in convs:
                msgs = conn.execute(
                    "SELECT role, content, model, created_at FROM messages "
                    "WHERE conversation_id = ? ORDER BY created_at",
                    (c["id"],),
                ).fetchall()
                when = dt.datetime.fromtimestamp(c["created_at"]).strftime("%Y-%m-%d")
                lines = [
                    f"# {c['title']}",
                    "",
                    f"{when}" + (f", {c['model']}" if c["model"] else ""),
                ]
                for m in msgs:
                    who = "You" if m["role"] == "user" else (m["model"] or m["role"]).strip()
                    lines += ["", f"**{who}:**", "", m["content"]]
                yield f"chats/{when} {safe_name(c['title'], 'chat')}.md", "\n".join(lines) + "\n"
        yield from sqlite_export(db.path)

    return files
