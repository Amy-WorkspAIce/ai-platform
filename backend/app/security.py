"""API key authentication.

On first start, if no ``AMY_API_KEY`` is configured, a key is generated, stored in
``<data_dir>/secrets/api_key`` and printed once to the logs. Every request to ``/api``
or ``/v1`` must send it as ``Authorization: Bearer <key>``.
"""

import hmac
import logging
import os
import secrets
from pathlib import Path

from amy_common.identity import SERVICE, use
from fastapi import Depends, HTTPException, Request, status
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer

from app.api_keys import HUB_SCOPES, hub_scopes
from app.config import Settings

log = logging.getLogger(__name__)

_bearer = HTTPBearer(auto_error=False)


def load_or_create_api_key(settings: Settings) -> str:
    if settings.api_key:
        return settings.api_key

    key_file = settings.data_dir / "secrets" / "api_key"
    if key_file.exists():
        return key_file.read_text(encoding="utf-8").strip()

    key = "amy-" + secrets.token_urlsafe(32)
    _write_private(key_file, key)
    log.warning(
        "\n\n  No AMY_API_KEY set. Generated one and saved it to %s\n"
        "  Your API key (shown once): %s\n",
        key_file,
        key,
    )
    return key


def _write_private(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "w", encoding="utf-8") as f:
        f.write(content)


async def require_api_key(
    request: Request,
    credentials: HTTPAuthorizationCredentials | None = Depends(_bearer),
) -> None:
    """The main key, or an extra key from Settings > API keys. Keys limited to the
    OpenAI-compatible API only reach ``/v1``; hub service accounts only read."""
    unauthorized = HTTPException(
        status_code=status.HTTP_401_UNAUTHORIZED,
        detail="Missing or invalid API key",
        headers={"WWW-Authenticate": "Bearer"},
    )
    use(SERVICE)
    if credentials is None:
        raise unauthorized
    given = credentials.credentials
    expected: str = request.app.state.api_key
    if hmac.compare_digest(given.encode(), expected.encode()):
        request.state.api_key_name = "main"
        return
    accounts = getattr(request.app.state, "accounts", None)
    someone = accounts.people.actor(given) if accounts is not None else None
    if someone is not None:
        request.state.api_key_name = someone.username
        request.state.actor = someone
        use(someone)
        accounts.check(request)
        return
    keys = getattr(request.app.state, "api_keys", None)
    record = keys.check(given) if keys is not None else None
    if record is None:
        raise unauthorized
    if record["scope"] == "openai" and not request.url.path.startswith("/v1/"):
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail=f"The key '{record['name']}' can only use the OpenAI-compatible API (/v1).",
        )
    request.state.api_key_name = record["name"]
    if record["scope"] in HUB_SCOPES:
        from app.scopes import SCOPES

        request.state.scopes = frozenset(hub_scopes(record))
        SCOPES.check(request)
