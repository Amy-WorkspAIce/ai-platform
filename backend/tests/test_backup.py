"""Backup and export (AMY-63): models and caches stay out; chats export as Markdown."""

import io
import tarfile
import zipfile

from fastapi.testclient import TestClient

from app.config import Settings
from app.main import create_app

AUTH = {"Authorization": "Bearer test-key"}


def test_backup_and_export(tmp_path):
    (tmp_path / "models").mkdir()
    (tmp_path / "models" / "big.gguf").write_bytes(b"0" * 100)
    settings = Settings(data_dir=tmp_path, api_key="test-key", ollama_url="", static_dir=tmp_path)
    with TestClient(create_app(settings)) as c:
        db = c.app.state.db
        conv = db.create_conversation("Trip: Lisbon", "llama3")
        db.add_message(conv["id"], "user", "Where should I eat?")
        db.add_message(conv["id"], "assistant", "Try the market.")
        for path in ("/api/backup", "/api/export"):
            assert c.get(path).status_code == 401

        r = c.get("/api/backup", headers=AUTH)
        assert r.status_code == 200, r.text
        names = tarfile.open(fileobj=io.BytesIO(r.content)).getnames()
        assert "data/amy.db" in names and not any("big.gguf" in n for n in names)

        z = zipfile.ZipFile(io.BytesIO(c.get("/api/export", headers=AUTH).content))
        chats = [n for n in z.namelist() if n.startswith("chats/")]
        assert len(chats) == 1 and chats[0].endswith("Trip- Lisbon.md")
        text = z.read(chats[0]).decode()
        assert "**You:**" in text and "Try the market." in text
        assert "database/conversations.json" in z.namelist()
        assert not any(n.startswith("secrets") for n in z.namelist())
