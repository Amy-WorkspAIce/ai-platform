"""Application entrypoint: ``uvicorn app.main:create_app --factory``."""

import asyncio
import logging
from contextlib import asynccontextmanager

import httpx
from amy_common.backup import apply_pending_restore, backup_router
from amy_common.people import People
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.middleware.gzip import GZipMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from app import __version__, backup_export, context, hardware
from app.accounts import Accounts
from app.agent import RunRegistry
from app.api import (
    access,
    agent,
    connectors,
    conversations,
    hooks,
    media,
    memory,
    models,
    openai,
    personas,
    rules,
    system,
)
from app.api import settings as settings_api
from app.api_keys import ApiKeys
from app.approvals import ApprovalRules
from app.brain_memory import BrainMemory
from app.catalog.live import LiveCatalog
from app.config import Settings, get_settings
from app.connectors import Connectors
from app.db import Database
from app.engines import EngineManager
from app.hooks import Hooks
from app.jobs import JobRegistry
from app.ollama_admin import OllamaAdmin
from app.providers import OllamaProvider, ProviderRegistry
from app.security import load_or_create_api_key
from app.user_settings import UserSettings

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")


def create_app(settings: Settings | None = None) -> FastAPI:
    settings = settings or get_settings()

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        app.state.http = httpx.AsyncClient(timeout=settings.upstream_timeout)
        app.state.live_catalog = LiveCatalog(
            settings.data_dir / "cache" / "catalog",
            app.state.http,
            hf_token=lambda: app.state.user_settings.hf_token,
        )
        warm = (
            asyncio.create_task(app.state.live_catalog.keep_warm())
            if settings.catalog_warmup
            else None
        )
        if settings.ollama_url:
            app.state.ollama_admin = OllamaAdmin(
                settings.ollama_url, app.state.http, app.state.jobs
            )
            app.state.engines.release_gpu = app.state.ollama_admin.unload_all
        repair = asyncio.create_task(app.state.engines.repair())
        app.state.background_tasks.add(repair)
        repair.add_done_callback(app.state.background_tasks.discard)
        yield
        if warm:
            warm.cancel()
        await app.state.engines.stop_all()
        await app.state.http.aclose()

    apply_pending_restore(settings.data_dir, exclude=backup_export.EXCLUDE)
    app = FastAPI(title="Amy AI Platform", version=__version__, lifespan=lifespan)
    app.state.settings = settings
    app.state.api_key = load_or_create_api_key(settings)
    app.state.providers = ProviderRegistry.from_settings(settings)
    app.state.api_keys = ApiKeys(settings.data_dir)
    app.state.ollama_admin = None
    app.state.jobs = JobRegistry()
    app.state.video_jobs = {}
    app.state.background_tasks = set()
    app.state.user_settings = UserSettings(
        settings.data_dir, settings.hf_token, settings.github_token
    )
    for provider in app.state.providers.all():
        if isinstance(provider, OllamaProvider):
            provider.context_length = lambda: context.context_size(
                settings, app.state.user_settings
            )
    app.state.agent_runs = RunRegistry()
    app.state.people = People(settings.data_dir / "accounts.db", settings.hub_secret,
                              "ai-platform", "AI Platform", "aip_")  # fmt: skip
    app.state.accounts = Accounts(
        app.state.people, settings.hub_url, app.state.api_key, lambda: app.state.http
    )
    app.state.db = Database(settings.data_dir / "amy.db", who=app.state.accounts.owner_key)
    app.state.brain_memory = BrainMemory(
        settings.brain_url, settings.brain_key, lambda: app.state.http, app.state.accounts
    )
    app.state.hooks = Hooks(app.state.db, lambda: app.state.http)
    app.state.approval_rules = ApprovalRules(app.state.db)
    app.state.connectors = Connectors(app.state)
    app.state.engines = EngineManager(
        settings.data_dir,
        app.state.jobs,
        gpu=bool(hardware.nvidia_gpus()),
        torch_index_url=settings.torch_index_url,
        idle_seconds=settings.engine_idle_minutes * 60,
    )

    app.add_middleware(GZipMiddleware, minimum_size=2048)

    if settings.cors_origins:
        app.add_middleware(
            CORSMiddleware,
            allow_origins=[o.strip() for o in settings.cors_origins.split(",") if o.strip()],
            allow_methods=["*"],
            allow_headers=["*"],
        )

    app.include_router(
        backup_router(settings.data_dir, "ai-platform", __version__,
                      exporter=backup_export.exporter(app.state.db), exclude=backup_export.EXCLUDE)
    )  # fmt: skip
    app.include_router(app.state.people.router())
    app.include_router(system.public)
    app.include_router(system.router)
    app.include_router(models.router)
    app.include_router(conversations.router)
    app.include_router(conversations.folders)
    app.include_router(memory.router)
    app.include_router(agent.router)
    app.include_router(rules.router)
    app.include_router(personas.router)
    app.include_router(hooks.router)
    app.include_router(connectors.router)
    app.include_router(access.keys)
    app.include_router(access.providers)
    app.include_router(access.hub_accounts)
    app.include_router(access.me)
    app.include_router(settings_api.router)
    app.include_router(media.api)
    app.include_router(media.v1)
    app.include_router(openai.router)

    _mount_frontend(app, settings)
    return app


def _mount_frontend(app: FastAPI, settings: Settings) -> None:
    """Serve the built React app, falling back to index.html for client-side routes."""
    static = settings.static_dir
    index = static / "index.html"
    if not index.exists():
        return

    if (static / "assets").is_dir():
        app.mount("/assets", ImmutableStaticFiles(directory=static / "assets"), name="assets")

    @app.get("/{path:path}", include_in_schema=False)
    async def spa(path: str) -> FileResponse:
        if path.split("/", 1)[0] in ("api", "v1", "mcp"):
            raise HTTPException(404, "Not found")
        candidate = (static / path).resolve()
        if path and candidate.is_file() and candidate.is_relative_to(static.resolve()):
            return FileResponse(candidate, headers=NO_CACHE)
        return FileResponse(index, headers=NO_CACHE)


NO_CACHE = {"Cache-Control": "no-cache"}


class ImmutableStaticFiles(StaticFiles):
    """Vite bundles have content hashes in their names, so they can be cached forever."""

    async def get_response(self, path, scope):
        response = await super().get_response(path, scope)
        if response.status_code == 200:
            response.headers["Cache-Control"] = "public, max-age=31536000, immutable"
        return response
