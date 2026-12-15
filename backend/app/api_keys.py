"""Extra API keys: named, revocable, optionally limited to the OpenAI-compatible API.

The main key (``AMY_API_KEY`` or ``secrets/api_key``) stays as it is: the hub hands it to the
other apps. Extra keys are for everything else (a coding tool, Open WebUI, a script), each
with its own name so it can be revoked without breaking the rest. Only a SHA-256 hash is kept;
the key itself is shown once, when it's made.

Scopes: ``full`` (everything, like the main key) or ``openai`` (only ``/v1``: models and chat
completions, so a tool can use the models but not change settings, install models or read
chats). Hub service accounts, pushed by the hub, are ``read`` (status, models, providers,
connectors) or ``read-chats`` (also conversations and memory): GET only. Since 0.21 they are
``hub`` with a list of ``scopes`` (app.scopes) instead; older ones are read as their scopes.
"""

import hashlib
import json
import os
import re
import secrets
import threading
import time
import uuid
from pathlib import Path

SCOPES = ("full", "openai")
PREFIX = "amy-k-"
# Hub service accounts (bots and scripts managed in the hub) use the hub's key format. The hub
# pushes each one here with only its key's hash; they can only read (see app.scopes).
HUB_PREFIX = "amy_"
HUB_SCOPES = ("hub", "read", "read-chats")
HEX64 = re.compile(r"^[0-9a-f]{64}$")
ACCOUNT_ID = re.compile(r"^[A-Za-z0-9_-]{1,40}$")


def hub_scopes(record: dict) -> list[str]:
    """A hub service account's scopes (older records: what "read"/"read-chats" allowed)."""
    from app.scopes import OLD_HUB

    if "scopes" in record:
        return list(record["scopes"])
    return list(OLD_HUB.get(record.get("scope"), []))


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
            if (data.get(key_id) or {}).get("source") == "hub":
                raise ValueError("That's a hub service account: remove it in the hub.")
            if data.pop(key_id, None) is None:
                return False
            self._write(data)
        return True

    def put_hub(self, account_id: str, name: str, key_hash: str, grants: dict) -> dict:
        """Add or update a hub service account. ``grants``: ``{"scopes": [...]}`` (see
        app.scopes); older hubs send ``{}`` (read) or ``{"chats": true}`` (read with chats)."""
        if not ACCOUNT_ID.match(account_id or ""):
            raise ValueError("Bad account id.")
        if not HEX64.match(key_hash or ""):
            raise ValueError("key_hash must be a SHA-256 hex digest.")
        name = " ".join(str(name or "").split())[:60] or account_id
        from app.scopes import OLD_HUB, SCOPES

        grants = grants or {}
        if "scopes" in grants:
            scopes, unknown = SCOPES.known([str(s) for s in grants.get("scopes") or []])
        else:
            scopes, unknown = OLD_HUB["read-chats" if grants.get("chats") else "read"], []
        rid = "hub-" + account_id
        with self._lock:
            data = dict(self._read())
            old = data.get(rid) or {}
            data[rid] = {
                "id": rid,
                "name": name,
                "scope": "hub",
                "scopes": sorted(set(scopes)),
                "hint": "hub service account",
                "hash": key_hash,
                "source": "hub",
                "created_at": old.get("created_at") or time.time(),
                "last_used_at": old.get("last_used_at"),
            }
            self._write(data)
        return {**self._public(data[rid]), "unknown": unknown}

    def remove_hub(self, account_id: str) -> bool:
        with self._lock:
            data = dict(self._read())
            if data.pop("hub-" + account_id, None) is None:
                return False
            self._write(data)
        return True

    def check(self, key: str) -> dict | None:
        """The key's record if it's one of ours, noting when it was used."""
        if not key.startswith((PREFIX, HUB_PREFIX)):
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
