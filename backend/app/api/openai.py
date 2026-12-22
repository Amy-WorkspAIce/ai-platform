"""OpenAI-compatible API (``/v1``).

Any OpenAI client library can point at ``http://<host>:8484/v1`` with an Amy API key.
This is the contract other Amy WorkspAIce apps (and third parties) use for AI features.
"""

import asyncio
import time

import httpx
from fastapi import APIRouter, Depends, HTTPException, Request
from fastapi.responses import JSONResponse, StreamingResponse
from pydantic import BaseModel, Field
from starlette.background import BackgroundTask

from app import catalog, memory, v1_tools
from app.providers.base import OllamaProvider
from app.security import require_api_key

router = APIRouter(prefix="/v1", dependencies=[Depends(require_api_key)])


@router.get("/models")
async def list_models(request: Request) -> dict:
    registry = request.app.state.providers
    client: httpx.AsyncClient = request.app.state.http
    providers = registry.all()
    results = await asyncio.gather(*(p.list_models(client) for p in providers))
    caps = await asyncio.gather(
        *(p.capabilities(client) for p in providers if isinstance(p, OllamaProvider))
    )
    known = {name: c for found in caps for name, c in found.items()}
    embedders = memory.embedding_model_names()
    now = int(time.time())
    data = [
        {
            "id": f"{p.name}/{m}",
            "object": "model",
            "created": now,
            "owned_by": p.name,
            "capability": model_capability(p, m, known, embedders),
            "tools": tools_flag(p, m, known),
        }
        for p, models in zip(providers, results, strict=True)
        for m in models
    ]
    engines = request.app.state.engines
    for engine, tag, v in sorted(engines.installed_models(), key=lambda m: m[1].lower()):
        cfg = v.get("engine_config") or {}
        found = catalog.find_variant(tag)
        name = f"{found[0]['name']} {v.get('params', '')}".strip() if found else tag.split("/")[-1]
        data.append(
            {
                "id": f"{engine}/{tag}",
                "object": "model",
                "created": now,
                "owned_by": engine,
                "capability": cfg.get("task") or ("image" if engine == "image" else "speech"),
                "name": name,
                **image_options(cfg),
            }
        )
    return {"object": "list", "data": data}


def model_capability(p, model: str, known: dict, embedders: set[str]) -> str:
    caps = known.get(model)
    if caps:
        return "embedding" if "embedding" in caps and "completion" not in caps else "chat"
    base = model.split(":")[0]
    if p.kind == "ollama" and (
        model in embedders or any(e.split(":")[0] == base for e in embedders) or "embed" in base
    ):
        return "embedding"
    return "chat"


def tools_flag(p, model: str, known: dict) -> bool | None:
    caps = known.get(model)
    return ("tools" in caps) if caps else supports_tools(p.kind, model)


class EmbeddingsIn(BaseModel):
    model: str = Field(default="auto", max_length=200)
    input: str | list[str] = Field(max_length=256)
    dimensions: int | None = Field(default=None, ge=1, le=8192)


@router.post("/embeddings")
async def embeddings(request: Request, body: EmbeddingsIn) -> dict:
    """OpenAI-style embeddings. ``model`` is "auto" (the Ollama embedding model memory uses),
    an installed Ollama embedding model (``ollama/nomic-embed-text`` or just its tag), or
    another provider's model as ``provider/model``. 404 when there's no such model, so
    callers can fall back to word search."""
    texts = [body.input] if isinstance(body.input, str) else body.input
    if not texts or any(len(t) > 32000 for t in texts):
        raise HTTPException(400, "Give 1 to 256 texts of up to 32,000 characters.")
    resolved = request.app.state.providers.resolve(body.model)
    if resolved is not None and resolved[0].kind != "ollama":
        return await _provider_embeddings(request, resolved, texts, body.dimensions)
    wanted = resolved[1] if resolved is not None else body.model
    model = await memory.embedding_model(request.app)
    same = model is not None and wanted.split(":")[0] == model.split(":")[0]
    if wanted not in ("auto", "", model) and not same:
        model = await _installed_embedder(request, wanted)
        if model is None:
            raise HTTPException(404, f"{body.model} isn't an installed embedding model here.")
    if model is None:
        raise HTTPException(404, "No embedding model is installed (try nomic-embed-text).")
    vectors = await memory.embed(request.app, texts, model, body.dimensions)
    if vectors is None:
        raise HTTPException(502, "The embedding model didn't answer.")
    return {
        "object": "list",
        "model": model,
        "data": [
            {"object": "embedding", "index": i, "embedding": v} for i, v in enumerate(vectors)
        ],
        "usage": {"prompt_tokens": 0, "total_tokens": 0},
    }


async def _installed_embedder(request: Request, wanted: str) -> str | None:
    admin = request.app.state.ollama_admin
    if admin is None:
        return None
    try:
        installed = [m["name"] for m in await admin.installed()]
    except httpx.HTTPError:
        return None
    base = wanted.split(":")[0]
    match = next((n for n in installed if n == wanted), None) or next(
        (n for n in installed if n.split(":")[0] == base), None
    )
    if match is None:
        return None
    caps = {}
    for p in request.app.state.providers.all():
        if isinstance(p, OllamaProvider):
            caps |= await p.capabilities(request.app.state.http)
    found = caps.get(match)
    if found is not None and "embedding" not in found:
        raise HTTPException(400, f"{match} is a chat model, not an embedding model.")
    return match


async def _provider_embeddings(request: Request, resolved, texts: list[str], dims) -> dict:
    provider, upstream = resolved
    body: dict = {"model": upstream, "input": texts}
    if dims:
        body["dimensions"] = dims
    try:
        resp = await request.app.state.http.post(
            provider.url("embeddings"), json=body, headers=provider.headers(), timeout=60
        )
    except httpx.HTTPError as exc:
        raise HTTPException(502, f"Provider '{provider.name}' unreachable: {exc}") from exc
    if resp.status_code >= 400:
        raise HTTPException(resp.status_code, resp.text[:500])
    out = resp.json()
    out["model"] = f"{provider.name}/{upstream}"
    return out


@router.post("/completions")
async def completions(request: Request):
    """Plain text completions for older tools: the prompt is continued as written. Ollama
    models get the chosen context length like chat does."""
    payload = await request.json()
    provider, upstream = _resolve(request, payload)
    payload["model"] = upstream
    try:
        resp = await provider.open_completion(request.app.state.http, payload)
    except httpx.HTTPError as exc:
        raise HTTPException(502, f"Provider '{provider.name}' unreachable: {exc}") from exc
    return await _relay(resp, bool(payload.get("stream")))


def _resolve(request: Request, payload: dict):
    model_id = payload.get("model")
    if not isinstance(model_id, str):
        raise HTTPException(400, "'model' is required")
    resolved = request.app.state.providers.resolve(model_id)
    if resolved is None:
        raise HTTPException(404, f"Unknown model '{model_id}'. Use '<provider>/<model>'.")
    return resolved


async def _relay(resp, stream: bool):
    if not stream:
        await resp.aread()
        await resp.aclose()
        return JSONResponse(resp.json(), status_code=resp.status_code)
    return StreamingResponse(
        resp.aiter_raw(),
        status_code=resp.status_code,
        media_type=resp.headers.get("content-type", "text/event-stream"),
        background=BackgroundTask(resp.aclose),
    )


@router.post("/chat/completions")
async def chat_completions(request: Request):
    payload = await request.json()
    provider, upstream_model = _resolve(request, payload)
    payload["model"] = upstream_model
    if payload.pop("amy_tools", False):
        scopes = getattr(request.state, "scopes", None)
        if scopes is not None and "apps" not in scopes:
            raise HTTPException(403, "amy_tools needs the 'apps' scope for this service account.")
        reply = await v1_tools.run(request.app, provider, payload)
        if payload.get("stream"):
            return StreamingResponse(
                iter(v1_tools.as_stream(reply)), media_type="text/event-stream"
            )
        return reply

    client: httpx.AsyncClient = request.app.state.http
    try:
        resp = await provider.open_chat(client, payload)
    except httpx.HTTPError as exc:
        raise HTTPException(502, f"Provider '{provider.name}' unreachable: {exc}") from exc
    return await _relay(resp, bool(payload.get("stream")))


def image_options(cfg: dict) -> dict:
    if cfg.get("task") == "video":
        return {
            "default_width": cfg.get("width", 832),
            "default_height": cfg.get("height", 480),
            "default_frames": cfg.get("frames", 33),
            "fps": cfg.get("fps", 16),
            "negative_prompt": cfg.get("negative_prompt", False),
        }
    if "size" not in cfg:
        return {}
    return {"default_size": cfg["size"], "negative_prompt": cfg.get("negative_prompt", False)}


def supports_tools(provider_kind: str, model: str) -> bool | None:
    """Whether a chat model can call tools, if the catalog knows (None = unknown)."""
    if provider_kind != "ollama":
        return None
    found = catalog.find_variant(model)
    return bool(found[0].get("tools")) if found else None
