"""Settings page API (``/api/settings``)."""

from fastapi import APIRouter, Depends, HTTPException, Request
from pydantic import BaseModel, Field

from app import __version__, context, routing
from app.delegation import CAPABILITIES, installed_for
from app.github_app import github_tools
from app.ollama_admin import restart_bundled
from app.security import require_api_key
from app.tools.web import provider_chain
from app.user_settings import UserSettings, verify_github_token, verify_hf_token

router = APIRouter(prefix="/api/settings", dependencies=[Depends(require_api_key)])


class TokenBody(BaseModel):
    token: str = Field(min_length=8, max_length=500)


class ModelDefaultBody(BaseModel):
    capability: str
    model: str | None = None  # None = best installed


class WebBody(BaseModel):
    enabled: bool


# Context lengths offered on the Settings page (tokens).
CONTEXT_CHOICES = (8192, 16384, 32768, 65536, 131072, 262144)


class ContextBody(BaseModel):
    tokens: int | None = None  # None: the server's default


class VoiceBody(BaseModel):
    voice: str | None = Field(default=None, max_length=100)


def store(request: Request) -> UserSettings:
    return request.app.state.user_settings


def github_status(us: UserSettings) -> dict:
    gh = us.github()
    tools = github_tools(lambda: None, None)  # just their names and descriptions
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
    s = request.app.state.settings
    return {
        "version": __version__,
        "huggingface": huggingface_status(store(request)),
        "github": github_status(store(request)),
        "search": {"providers": provider_chain(s), "bundled_searxng": s.bundled_searxng},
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
        except Exception:  # noqa: BLE001 - the server may be starting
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
        "model_limits": limits,
    }


@router.put("/context")
async def set_context(request: Request, body: ContextBody) -> dict:
    """Choose the context window. With the bundled Ollama it restarts to apply it (loaded
    models reload on the next message); another server needs OLLAMA_CONTEXT_LENGTH there."""
    if body.tokens is not None and body.tokens not in CONTEXT_CHOICES:
        raise HTTPException(400, f"Pick one of {', '.join(map(str, CONTEXT_CHOICES))}")
    s = request.app.state.settings
    store(request).set_context_length(body.tokens)
    restarted = await restart_bundled(s.data_dir, body.tokens) if s.bundled_ollama else False
    return await context_info(request) | {"restarted": restarted}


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
