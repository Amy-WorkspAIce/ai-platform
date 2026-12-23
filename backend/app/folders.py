"""Project folders share files and memory (AMY-158).

A folder already has instructions every chat in it follows. It also holds:

- **Files** (text, markdown, code, PDF, images) under ``/data/folders/<id>/``. Small text files
  go straight into the prompt of every chat in the folder; larger ones are listed there and read
  with the ``folder_files`` tool, a page or a stretch at a time, so they don't crowd out the
  conversation. Images also go into the Library, so Amy's image tools can work on them.
- **Memory**: facts learned in a folder's chats that are only about that project stay with the
  folder. They're recalled in its chats, first, and not in others. Facts about the person in
  general (who they are, their preferences) still go to their general memory. With Brain, the
  folder is a project entry: what's learned about the project is linked to it.
"""

import io
import re
import shutil
from pathlib import Path

from app import studio
from app.tools import Tool

MAX_FILE_BYTES = 20 * 1024 * 1024
MAX_FILES = 50
INLINE_FILE_CHARS = 4000
INLINE_TOTAL_CHARS = 12000
READ_CHARS = 12000
TEXT_EXTS = {
    ".txt", ".md", ".markdown", ".csv", ".tsv", ".json", ".yaml", ".yml", ".toml", ".ini",
    ".xml", ".html", ".htm", ".css", ".js", ".jsx", ".ts", ".tsx", ".py", ".rs", ".go", ".java",
    ".c", ".h", ".cpp", ".hpp", ".cs", ".rb", ".php", ".sh", ".ps1", ".sql", ".log", ".rst",
}  # fmt: skip
IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".webp", ".gif"}

FILES_PROMPT = """Files in this project folder (the person attached them; use them when they \
help):"""
LISTED_PROMPT = """Read these with the folder_files tool when you need them:"""
MEMORY_NOTE = """Facts marked (this project) were learned in this folder's chats."""


class FolderFileError(ValueError):
    def __init__(self, message: str, status: int = 400):
        super().__init__(message)
        self.status = status


def folder_dir(app, folder_id: str) -> Path:
    if not folder_id.isalnum():
        raise FolderFileError("Unknown folder", 404)
    return studio.data_dir(app, "folders") / folder_id


def safe_name(name: str) -> str:
    base = Path(name.replace("\\", "/")).name.strip() or "file"
    return re.sub(r"[^\w.\- ()]+", "_", base)[:120]


def kind_of(name: str, mime: str | None) -> str:
    ext = Path(name).suffix.lower()
    mime = (mime or "").lower()
    if ext == ".pdf" or mime == "application/pdf":
        return "pdf"
    if ext in IMAGE_EXTS or mime.startswith("image/"):
        return "image"
    if ext in TEXT_EXTS or mime.startswith("text/") or mime in ("application/json",):
        return "text"
    return "other"


def _pdf_pages(data: bytes) -> list[str]:
    from pypdf import PdfReader

    try:
        reader = PdfReader(io.BytesIO(data))
        return [(page.extract_text() or "").strip() for page in reader.pages[:500]]
    except Exception as exc:
        raise FolderFileError(f"Couldn't read that PDF ({exc})") from exc


def save(app, db, folder_id: str, name: str, mime: str | None, data: bytes) -> dict:
    """Store an uploaded file in a folder and keep its text for reading."""
    if db.get_folder(folder_id) is None:
        raise FolderFileError("Folder not found", 404)
    if len(db.list_folder_files(folder_id)) >= MAX_FILES:
        raise FolderFileError(f"A folder holds up to {MAX_FILES} files", 409)
    name = safe_name(name)
    kind = kind_of(name, mime)
    fields: dict = {"name": name, "size": len(data)}
    text: str | None = None
    if kind == "text":
        text = data.decode("utf-8", errors="replace")
        fields["mime"] = mime if (mime or "").startswith("text/") else "text/plain"
    elif kind == "pdf":
        pages = _pdf_pages(data)
        text = "\f".join(pages)
        fields |= {"mime": "application/pdf", "pages": len(pages)}
        if not text.replace("\f", "").strip():
            text = ""
    elif kind == "image":
        try:
            fields["image_id"] = studio.save_upload(app, data, name, mime)
        except studio.StudioError as exc:
            raise FolderFileError(str(exc), exc.status) from exc
        fields["mime"] = mime or "image/png"
    else:
        raise FolderFileError(
            "Folders take text, markdown, code, PDF and image files. Save other documents as "
            "PDF or text first.",
            415,
        )
    if text is not None:
        fields["chars"] = len(text.replace("\f", ""))
    row = db.add_folder_file(folder_id, **fields)
    d = folder_dir(app, folder_id)
    d.mkdir(parents=True, exist_ok=True)
    (d / f"{row['id']}{Path(name).suffix.lower()}").write_bytes(data)
    if text is not None:
        (d / f"{row['id']}.txt").write_text(text, encoding="utf-8")
    return public(row)


def public(row: dict) -> dict:
    return {k: v for k, v in row.items() if k != "owner"}


def original(app, row: dict) -> Path | None:
    p = folder_dir(app, row["folder_id"]) / f"{row['id']}{Path(row['name']).suffix.lower()}"
    return p if p.exists() else None


def text_of(app, row: dict) -> str | None:
    p = folder_dir(app, row["folder_id"]) / f"{row['id']}.txt"
    return p.read_text(encoding="utf-8") if p.exists() else None


def remove(app, db, folder_id: str, file_id: str) -> bool:
    row = db.delete_folder_file(folder_id, file_id)
    if row is None:
        return False
    d = folder_dir(app, folder_id)
    for p in d.glob(f"{file_id}*"):
        p.unlink(missing_ok=True)
    return True


def remove_all(app, folder_id: str) -> None:
    shutil.rmtree(folder_dir(app, folder_id), ignore_errors=True)


def describe(row: dict) -> str:
    size = (
        f"{row['size'] / 1024:.0f} KB"
        if row["size"] < 1024 * 1024
        else (f"{row['size'] / 1024 / 1024:.1f} MB")
    )
    if row.get("image_id"):
        return f"{row['name']} (image, {size})"
    if row.get("pages"):
        return f"{row['name']} (PDF, {row['pages']} pages, {size})"
    return f"{row['name']} ({row['chars']} characters)"


def prompt(app, files: list[dict]) -> str | None:
    """Small text files in full, the rest by name, within a total budget."""
    if not files:
        return None
    inline, listed, used = [], [], 0
    for row in files:
        text = None if row.get("image_id") else text_of(app, row)
        if text and len(text) <= INLINE_FILE_CHARS and used + len(text) <= INLINE_TOTAL_CHARS:
            used += len(text)
            inline.append(f'<file name="{row["name"]}">\n{text.strip()}\n</file>')
        else:
            listed.append(f"- {describe(row)}")
    parts = [FILES_PROMPT]
    parts += inline
    if listed:
        parts.append(LISTED_PROMPT + "\n" + "\n".join(listed))
    return "\n\n".join(parts)


def _pages(spec: str, count: int) -> list[int]:
    out: list[int] = []
    for part in (spec or "").replace(" ", "").split(","):
        if not part:
            continue
        a, _, b = part.partition("-")
        try:
            lo, hi = int(a), int(b or a)
        except ValueError:
            raise FolderFileError(f"'{spec}' isn't a page range like 3 or 2-5") from None
        out += range(max(lo, 1), min(hi, count) + 1)
    return out[:30]


def read(app, row: dict, pages: str | None = None, start: int = 0) -> dict:
    """A file's text for the model: a page range of a PDF, or a stretch of a text file."""
    if row.get("image_id"):
        return {
            "text": f"{row['name']} is an image. It's shown to the person below; to change it, "
            f"use the image tools with image id {row['image_id']}.",
            "attachments": [{"type": "image", "id": row["image_id"]}],
        }
    text = text_of(app, row)
    if text is None:
        raise FolderFileError(f"{row['name']} can't be read")
    if not text.replace("\f", "").strip():
        return {"text": f"{row['name']} has no text to read (a scanned PDF?)."}
    if row.get("pages"):
        all_pages = text.split("\f")
        wanted = _pages(pages, len(all_pages)) if pages else list(range(1, len(all_pages) + 1))
        chunks, used = [], 0
        for n in wanted:
            page = all_pages[n - 1]
            if used + len(page) > READ_CHARS and chunks:
                chunks.append(f"[Stopped before page {n}: ask for pages {n}- to read on.]")
                break
            chunks.append(f"[Page {n} of {len(all_pages)}]\n{page[:READ_CHARS]}")
            used += len(page)
        return {"text": "\n\n".join(chunks)}
    start = max(int(start or 0), 0)
    part = text[start : start + READ_CHARS]
    more = start + READ_CHARS < len(text)
    note = f"\n\n[Characters {start}-{start + len(part)} of {len(text)}." + (
        f" Read on with start={start + READ_CHARS}.]" if more else "]"
    )
    return {"text": part + note}


def files_tool(app, db, folder_id: str) -> Tool:
    async def run(args: dict) -> str | dict:
        files = db.list_folder_files(folder_id)
        name = str(args.get("name") or "").strip()
        if not name:
            if not files:
                return "This folder has no files."
            return "\n".join(f"- {describe(f)}" for f in files)
        lowered = name.lower()
        row = next((f for f in files if f["name"].lower() == lowered), None) or next(
            (f for f in files if lowered in f["name"].lower()), None
        )
        if row is None:
            return f"No file called {name} in this folder. Files: " + ", ".join(
                f["name"] for f in files
            )
        try:
            out = read(app, row, args.get("pages"), args.get("start") or 0)
        except FolderFileError as exc:
            return str(exc)
        if out.get("attachments"):
            return {"content": out["text"], "attachments": out["attachments"]}
        return out["text"]

    return Tool(
        "folder_files",
        "Read the files attached to this chat's project folder. Leave name empty to list them; "
        "give a name to read one. For a PDF, 'pages' picks pages (e.g. '3' or '2-5'); for a "
        "long text file, 'start' reads on from that character.",
        {
            "type": "object",
            "properties": {
                "name": {"type": "string", "description": "File name (empty to list)"},
                "pages": {"type": "string", "description": "PDF pages, e.g. '1-3'"},
                "start": {"type": "integer", "description": "Character to start from"},
            },
        },
        run,
        summary_arg="name",
    )
