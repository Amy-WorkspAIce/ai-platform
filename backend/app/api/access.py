"""Settings > API keys and Settings > Providers."""

from typing import Literal

import httpx
from fastapi import APIRouter, Depends, HTTPException, Request, Response
from pydantic import BaseModel, Field

from app.providers import Provider, ProviderError, clean_url
from app.security import require_api_key

keys = APIRouter(prefix="/api/keys", dependencies=[Depends(require_api_key)])
providers = APIRouter(prefix="/api/providers", dependencies=[Depends(require_api_key)])


# ---------------------------------------------------------------- API keys


class NewKey(BaseModel):
    name: str = Field(min_length=1, max_length=60)
    scope: Literal["full", "openai"] = "openai"


@keys.get("")
async def list_keys(request: Request) -> dict:
    s = request.app.state.settings
    return {
        "main": {"source": "env" if s.api_key else "file"},
        "keys": request.app.state.api_keys.all(),
        "you": getattr(request.state, "api_key_name", None),
    }


@keys.post("", status_code=201)
async def create_key(request: Request, body: NewKey) -> dict:
    try:
        key, record = request.app.state.api_keys.create(body.name, body.scope)
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc
    return {"key": key, "record": record}


@keys.delete("/{key_id}", status_code=204)
async def revoke_key(request: Request, key_id: str) -> Response:
    try:
        gone = request.app.state.api_keys.revoke(key_id)
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc
    if not gone:
        raise HTTPException(404, "No such key")
    return Response(status_code=204)


# ---------------------------------------------------------------- hub service accounts

hub_accounts = APIRouter(
    prefix="/api/service-accounts/hub", dependencies=[Depends(require_api_key)]
)


class HubAccount(BaseModel):
    name: str = Field(max_length=60)
    key_hash: str = Field(pattern=r"^[0-9a-f]{64}$")
    grants: dict = {}


def _hub_only(request: Request) -> None:
    if getattr(request.state, "api_key_name", None) != "main":
        raise HTTPException(403, "Only the hub (with this app's main key) manages these.")


@hub_accounts.put("/{account_id}")
async def put_hub_account(request: Request, account_id: str, body: HubAccount) -> dict:
    """The hub adds or updates a service account: read-only; ``{"chats": true}`` also lets it
    read conversations and memory."""
    _hub_only(request)
    try:
        record = request.app.state.api_keys.put_hub(account_id, body.name, body.key_hash,
                                                    body.grants)  # fmt: skip
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc
    return {"ok": True, "notes": [f"The AI Platform has no scope {s}" for s in record["unknown"]]}


me = APIRouter(dependencies=[Depends(require_api_key)])


@me.get("/api/scopes")
async def scopes() -> list[dict]:
    """Everything a hub service account can be given (also in the app's manifest)."""
    from app.scopes import SCOPES

    return SCOPES.manifest()


@me.get("/api/service-accounts/me")
async def service_account_me(request: Request) -> dict:
    """Who this key is and what it may do (``scopes`` null: not limited by scopes)."""
    scopes = getattr(request.state, "scopes", None)
    return {"username": getattr(request.state, "api_key_name", None), "app": "ai-platform",
            "scopes": sorted(scopes) if scopes is not None else None}  # fmt: skip


@hub_accounts.delete("/{account_id}", status_code=204)
async def remove_hub_account(request: Request, account_id: str) -> Response:
    _hub_only(request)
    request.app.state.api_keys.remove_hub(account_id)
    return Response(status_code=204)


# ---------------------------------------------------------------- providers


class NewProvider(BaseModel):
    name: str = Field(min_length=1, max_length=32)
    base_url: str = Field(min_length=1, max_length=500)
    api_key: str | None = Field(default=None, max_length=500)
    skip_test: bool = False


class ProviderPatch(BaseModel):
    base_url: str | None = Field(default=None, max_length=500)
    api_key: str | None = Field(default=None, max_length=500)
    clear_key: bool = False
    enabled: bool | None = None


async def probe(client: httpx.AsyncClient | None, provider: Provider) -> dict:
    """Ask the provider for its models: does the address and key work?"""
    try:
        if client is None:  # outside the app's lifespan (tests)
            async with httpx.AsyncClient() as own:
                return await probe(own, provider)
        resp = await client.get(provider.url("models"), headers=provider.headers(), timeout=10)
    except httpx.HTTPError as exc:
        return {"ok": False, "error": f"Can't reach {provider.base_url}: {exc}"}
    if resp.status_code in (401, 403):
        return {"ok": False, "error": "The provider refused the API key."}
    if resp.status_code >= 400:
        return {"ok": False, "error": f"The provider answered {resp.status_code} to /models."}
    try:
        models = [m["id"] for m in resp.json().get("data") or []]
    except (ValueError, KeyError, TypeError, AttributeError):
        return {"ok": False, "error": "That address doesn't answer like an OpenAI-compatible API."}
    return {"ok": True, "models": len(models), "sample": models[:8]}


@providers.get("")
async def list_providers(request: Request) -> list[dict]:
    return request.app.state.providers.describe()


@providers.post("", status_code=201)
async def add_provider(request: Request, body: NewProvider) -> dict:
    state = request.app.state
    try:
        url = clean_url(body.base_url)
    except ProviderError as exc:
        raise HTTPException(400, str(exc)) from exc
    test = None
    if not body.skip_test:
        test = await probe(
            getattr(state, "http", None), Provider(body.name, url, body.api_key or None)
        )
        if not test["ok"]:
            raise HTTPException(400, test["error"] + " (Save anyway to add it without checking.)")
    try:
        state.providers.add(body.name, url, body.api_key)
    except ProviderError as exc:
        raise HTTPException(400, str(exc)) from exc
    return {"providers": state.providers.describe(), "test": test}


@providers.patch("/{name}")
async def update_provider(request: Request, name: str, body: ProviderPatch) -> list[dict]:
    try:
        request.app.state.providers.update(
            name, body.base_url, body.api_key, body.clear_key, body.enabled
        )
    except KeyError:
        raise HTTPException(404, "No such provider") from None
    except ProviderError as exc:
        raise HTTPException(400, str(exc)) from exc
    return request.app.state.providers.describe()


@providers.delete("/{name}", status_code=204)
async def remove_provider(request: Request, name: str) -> Response:
    try:
        request.app.state.providers.remove(name)
    except KeyError:
        raise HTTPException(404, "No such provider") from None
    except ProviderError as exc:
        raise HTTPException(400, str(exc)) from exc
    return Response(status_code=204)


@providers.post("/{name}/test")
async def test_provider(request: Request, name: str) -> dict:
    provider = request.app.state.providers.get(name)
    if provider is None:
        saved = request.app.state.providers.saved(name)
        if saved is None:
            raise HTTPException(404, "No such provider (or it's turned off)")
        provider = Provider(saved["name"], saved["base_url"], saved.get("api_key") or None)
    return await probe(getattr(request.app.state, "http", None), provider)
