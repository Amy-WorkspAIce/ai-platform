"""Settings page API (``/api/settings``)."""

import re

import httpx
from fastapi import APIRouter, Depends, HTTPException, Request
from pydantic import BaseModel, Field

from app import __version__, context, routing
from app.delegation import CAPABILITIES, installed_for
from app.github_app import github_tools
from app.security import require_api_key
from app.tools.web import WebError, provider_chain, search_detail, with_user_settings
from app.user_settings import UserSettings, verify_github_token, verify_hf_token

router = APIRouter(prefix="/api/settings", dependencies=[Depends(require_api_key)])


class TokenBody(BaseModel):
    token: str = Field(min_length=8, max_length=500)


class ModelDefaultBody(BaseModel):
    capability: str
    model: str | None = None


class WebBody(BaseModel):
    enabled: bool


class SearchBody(BaseModel):
    searxng_url: str | None = Field(default=None, max_length=500)


class SearchTestBody(BaseModel):
    query: str = Field(default="weather forecast", min_length=1, max_length=200)


CONTEXT_CHOICES = (8192, 16384, 32768, 65536, 131072, 262144)


class ContextBody(BaseModel):
    tokens: int | None = None


class VoiceBody(BaseModel):
    voice: str | None = Field(default=None, max_length=100)


def store(request: Request) -> UserSettings:
    return request.app.state.user_settings


def github_status(us: UserSettings) -> dict:
    gh = us.github()
    tools = github_tools(lambda: None, None)
    return {
        "token_set": bool(gh.token),
        "username": gh.username,
        "scopes": gh.scopes,
        "source": gh.source,
        "enabled": us.github_enabled,
        "tools": [
            {"name": t.name, "description": t.description, "changes": t.mutating} for t in tools
        ],
    }


class EnabledBody(BaseModel):
    enabled: bool


def huggingface_status(us: UserSettings) -> dict:
    hf = us.huggingface()
    return {"token_set": bool(hf.token), "username": hf.username, "source": hf.source}


@router.get("")
async def get_settings(request: Request) -> dict:
    return {
        "version": __version__,
        "huggingface": huggingface_status(store(request)),
        "github": github_status(store(request)),
        "search": search_info(request),
        "web_access": store(request).web_access,
        "voice": store(request).voice,
        "models": await model_choices(request),
        "context": await context_info(request),
    }


async def context_info(request: Request) -> dict:
    """The context window chats use, who sets it, and what the installed models allow."""
    s, us = request.app.state.settings, store(request)
    limits: dict[str, int] = {}
    admin = request.app.state.ollama_admin
    if admin is not None:
        try:
            installed = [m["name"] for m in await admin.installed()][:12]
        except Exception:  # noqa: BLE001
            installed = []
        for name in installed:
            limit = await admin.context_limit(name)
            if limit:
                limits[name] = limit
    return {
        "tokens": context.context_size(s, us),
        "chosen": us.context_length,
        "default": context.context_size(s),
        "choices": list(CONTEXT_CHOICES),
        "bundled_ollama": s.bundled_ollama,
        "ollama": request.app.state.ollama_admin is not None,
        "model_limits": limits,
    }


@router.put("/context")
async def set_context(request: Request, body: ContextBody) -> dict:
    """Choose the context window. Ollama gets it with every message, so it applies to the
    next one (a loaded model reloads once); other providers only get chats planned for it."""
    if body.tokens is not None and body.tokens not in CONTEXT_CHOICES:
        raise HTTPException(400, f"Pick one of {', '.join(map(str, CONTEXT_CHOICES))}")
    store(request).set_context_length(body.tokens)
    return await context_info(request)


async def model_choices(request: Request) -> dict:
    defaults = store(request).model_defaults()
    out = await routing.choices(request.app)
    for cap in CAPABILITIES:
        installed = installed_for(request.app, cap)
        out[cap] = {
            "pinned": defaults.get(cap),
            "best": installed[0]["id"] if installed else None,
            "installed": [{"id": m["id"], "name": m["name"], "fit": m["fit"]} for m in installed],
        }
    return out


@router.put("/models")
async def set_model_default(request: Request, body: ModelDefaultBody) -> dict:
    if body.capability in routing.PURPOSES:
        available = {m["id"] for m in await routing.chat_models(request.app)}
    elif body.capability in CAPABILITIES:
        available = {m["id"] for m in installed_for(request.app, body.capability)}
    else:
        raise HTTPException(400, f"Unknown capability '{body.capability}'")
    if body.model and body.model not in available:
        raise HTTPException(400, f"'{body.model}' isn't an installed {body.capability} model")
    store(request).set_model_default(body.capability, body.model)
    return await model_choices(request)


@router.put("/web")
async def set_web_access(request: Request, body: WebBody) -> dict:
    store(request).set_web_access(body.enabled)
    return {"web_access": body.enabled}


def search_info(request: Request) -> dict:
    s, us = request.app.state.settings, store(request)
    return {
        "providers": provider_chain(with_user_settings(s, us)),
        "bundled_searxng": s.bundled_searxng,
        "searxng_url": us.searxng_url,
        "env_searxng_url": s.searxng_url,
    }


@router.put("/search")
async def set_search(request: Request, body: SearchBody) -> dict:
    """Use your own SearXNG (its JSON API) for web search; empty goes back to the default."""
    url = (body.searxng_url or "").strip().rstrip("/")
    if url and not re.match(r"^https?://[^\s/]+", url):
        raise HTTPException(400, "Give SearXNG's address, like http://192.168.1.20:8888")
    store(request).set_searxng_url(url or None)
    return search_info(request)


@router.post("/search/test")
async def test_search(request: Request, body: SearchTestBody) -> dict:
    """Run one search the way chats do and say which provider answered."""
    s = with_user_settings(request.app.state.settings, store(request))
    try:
        provider, results, skipped = await search_detail(body.query, s, request.app.state.http, 5)
    except (WebError, httpx.HTTPError) as exc:
        details = getattr(exc, "details", None)
        error = "Every provider failed: " + "; ".join(details) if details else str(exc)
        return {"ok": False, "error": error, "results": []}
    return {
        "ok": True,
        "provider": provider,
        "skipped": skipped,
        "results": [{"title": r.title, "url": r.url} for r in results],
    }


@router.put("/voice")
async def set_voice(request: Request, body: VoiceBody) -> dict:
    store(request).set_voice(body.voice)
    return {"voice": store(request).voice}


@router.put("/huggingface")
async def set_hf_token(request: Request, body: TokenBody) -> dict:
    us = store(request)
    if us.huggingface().source == "env":
        raise HTTPException(409, "The token is set by AMY_HF_TOKEN in the container config.")
    token = body.token.strip()
    try:
        username = await verify_hf_token(token, request.app.state.http)
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc
    us.save_hf_token(token, username)
    return huggingface_status(us)


@router.delete("/huggingface")
async def clear_hf_token(request: Request) -> dict:
    us = store(request)
    if us.huggingface().source == "env":
        raise HTTPException(409, "The token is set by AMY_HF_TOKEN in the container config.")
    us.clear_hf_token()
    return huggingface_status(us)


@router.put("/github")
async def set_github_token(request: Request, body: TokenBody) -> dict:
    """The GitHub token for the GitHub connected app and agent mode's git (checked first)."""
    us = store(request)
    if us.github().source == "env":
        raise HTTPException(409, "The token is set by AMY_GITHUB_TOKEN in the container config.")
    token = body.token.strip()
    try:
        username, scopes = await verify_github_token(token, request.app.state.http)
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc
    us.save_github_token(token, username, scopes)
    return github_status(us)


@router.delete("/github")
async def clear_github_token(request: Request) -> dict:
    us = store(request)
    if us.github().source == "env":
        raise HTTPException(409, "The token is set by AMY_GITHUB_TOKEN in the container config.")
    us.clear_github_token()
    return github_status(us)


@router.put("/github/enabled")
async def set_github_enabled(request: Request, body: EnabledBody) -> dict:
    """Offer (or stop offering) the GitHub app's tools in chat; the token stays."""
    store(request).set_github_enabled(body.enabled)
    return github_status(store(request))
