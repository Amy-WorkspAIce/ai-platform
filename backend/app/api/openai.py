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

from app import catalog, memory
from app.security import require_api_key

router = APIRouter(prefix="/v1", dependencies=[Depends(require_api_key)])


@router.get("/models")
async def list_models(request: Request) -> dict:
    registry = request.app.state.providers
    client: httpx.AsyncClient = request.app.state.http
    providers = registry.all()
    results = await asyncio.gather(*(p.list_models(client) for p in providers))
    now = int(time.time())
    data = [
        {
            "id": f"{p.name}/{m}",
            "object": "model",
            "created": now,
            "owned_by": p.name,
            "capability": "chat",
            "tools": supports_tools(p.kind, m),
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


class EmbeddingsIn(BaseModel):
    model: str = Field(default="auto", max_length=200)
    input: str | list[str] = Field(max_length=256)


@router.post("/embeddings")
async def embeddings(request: Request, body: EmbeddingsIn) -> dict:
    """OpenAI-style embeddings from the installed Ollama embedding model. ``model`` is "auto"
    (the one memory uses) or an installed embedding model's tag. 404 when none is installed,
    so callers can fall back to word search."""
    texts = [body.input] if isinstance(body.input, str) else body.input
    if not texts or any(len(t) > 32000 for t in texts):
        raise HTTPException(400, "Give 1 to 256 texts of up to 32,000 characters.")
    model = await memory.embedding_model(request.app)
    if (
        body.model not in ("auto", "", model)
        and body.model.split(":")[0] != (model or "").split(":")[0]
    ):
        raise HTTPException(404, f"{body.model} isn't an installed embedding model here.")
    if model is None:
        raise HTTPException(404, "No embedding model is installed (try nomic-embed-text).")
    vectors = await memory.embed(request.app, texts, model)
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


@router.post("/chat/completions")
async def chat_completions(request: Request):
    payload = await request.json()
    model_id = payload.get("model")
    if not isinstance(model_id, str):
        raise HTTPException(400, "'model' is required")

    resolved = request.app.state.providers.resolve(model_id)
    if resolved is None:
        raise HTTPException(404, f"Unknown model '{model_id}'. Use '<provider>/<model>'.")
    provider, upstream_model = resolved
    payload["model"] = upstream_model

    client: httpx.AsyncClient = request.app.state.http
    upstream = client.build_request(
        "POST", provider.url("chat/completions"), json=payload, headers=provider.headers()
    )
    try:
        resp = await client.send(upstream, stream=True)
    except httpx.HTTPError as exc:
        raise HTTPException(502, f"Provider '{provider.name}' unreachable: {exc}") from exc

    if not payload.get("stream"):
        await resp.aread()
        await resp.aclose()
        return JSONResponse(resp.json(), status_code=resp.status_code)

    return StreamingResponse(
        resp.aiter_raw(),
        status_code=resp.status_code,
        media_type=resp.headers.get("content-type", "text/event-stream"),
        background=BackgroundTask(resp.aclose),
    )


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
