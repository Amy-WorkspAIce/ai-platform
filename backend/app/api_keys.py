"""Extra API keys: named, revocable, optionally limited to the OpenAI-compatible API.

The main key (``AMY_API_KEY`` or ``secrets/api_key``) stays as it is: the hub hands it to the
other apps. Extra keys are for everything else (a coding tool, Open WebUI, a script), each
with its own name so it can be revoked without breaking the rest. Only a SHA-256 hash is kept;
the key itself is shown once, when it's made.

Scopes: ``full`` (everything, like the main key) or ``openai`` (only ``/v1``: models and chat
completions, so a tool can use the models but not change settings, install models or read
chats).
"""

import hashlib
import json
import os
import secrets
import threading
import time
import uuid
from pathlib import Path

SCOPES = ("full", "openai")
PREFIX = "amy-k-"
TOUCH_EVERY = 60  # seconds between "last used" writes for one key


def _hash(key: str) -> str:
    return hashlib.sha256(key.encode()).hexdigest()


class ApiKeys:
    def __init__(self, data_dir: Path):
        self.path = data_dir / "secrets" / "api_keys.json"
        self._lock = threading.Lock()
        self._cache: dict | None = None

    def _read(self) -> dict:
        if self._cache is None:
            try:
                self._cache = json.loads(self.path.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                self._cache = {}
        return self._cache

    def _write(self, data: dict) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(".tmp")
        fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2)
        os.replace(tmp, self.path)
        self._cache = data

    @staticmethod
    def _public(record: dict) -> dict:
        return {k: v for k, v in record.items() if k != "hash"}

    def all(self) -> list[dict]:
        return sorted(
            (self._public(r) for r in self._read().values()), key=lambda r: r["created_at"]
        )

    def create(self, name: str, scope: str) -> tuple[str, dict]:
        name = " ".join(name.split())
        if not name or len(name) > 60:
            raise ValueError("Give the key a name (up to 60 characters).")
        if scope not in SCOPES:
            raise ValueError(f"Scope must be one of: {', '.join(SCOPES)}.")
        key = PREFIX + secrets.token_urlsafe(32)
        record = {
            "id": uuid.uuid4().hex,
            "name": name,
            "scope": scope,
            "hint": key[: len(PREFIX) + 4] + "…" + key[-4:],
            "hash": _hash(key),
            "created_at": time.time(),
            "last_used_at": None,
        }
        with self._lock:
            data = dict(self._read())
            data[record["id"]] = record
            self._write(data)
        return key, self._public(record)

    def revoke(self, key_id: str) -> bool:
        with self._lock:
            data = dict(self._read())
            if data.pop(key_id, None) is None:
                return False
            self._write(data)
        return True

    def check(self, key: str) -> dict | None:
        """The key's record if it's one of ours, noting when it was used."""
        if not key.startswith(PREFIX):
            return None
        digest = _hash(key)
        found = next(
            (r for r in self._read().values() if secrets.compare_digest(r["hash"], digest)), None
        )
        if found is not None and (time.time() - (found["last_used_at"] or 0)) > TOUCH_EVERY:
            with self._lock:
                data = dict(self._read())
                if found["id"] in data:
                    data[found["id"]] = {**data[found["id"]], "last_used_at": time.time()}
                    self._write(data)
        return found
