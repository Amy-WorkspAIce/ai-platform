"""Runtime configuration, read from environment variables prefixed with ``AMY_``."""

import json
import logging
from functools import lru_cache
from pathlib import Path
from typing import Annotated

from pydantic import BaseModel, ValidationError, field_validator
from pydantic_settings import BaseSettings, NoDecode, SettingsConfigDict

log = logging.getLogger(__name__)


class ProviderConfig(BaseModel):
    """An OpenAI-compatible model provider (llama.cpp server, vLLM, LM Studio, hosted APIs...)."""

    name: str
    base_url: str
    api_key: str | None = None


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="AMY_", env_file=".env", extra="ignore")

    data_dir: Path = Path("/data")

    api_key: str | None = None
    hub_secret: str | None = None
    hub_url: str | None = None

    brain_url: str | None = None
    brain_key: str | None = None

    ollama_url: str = "http://127.0.0.1:11434"

    providers: Annotated[list[ProviderConfig], NoDecode] = []

    static_dir: Path = Path("/app/static")

    cors_origins: str = ""

    gpu_vram_gb: float | None = None

    torch_index_url: str = "https://download.pytorch.org/whl/cu128"

    engine_idle_minutes: float = 10

    search_provider: str = "auto"
    searxng_url: str | None = None
    bundled_searxng: bool = False
    bundled_ollama: bool = False
    brave_api_key: str | None = None
    web_allow_private: bool = False

    hf_token: str | None = None

    catalog_warmup: bool = True

    context_tokens: int = 0

    agent_max_steps: int = 40
    agent_command_timeout: float = 600
    github_token: str | None = None

    upstream_timeout: float = 600.0

    @field_validator("providers", mode="before")
    @classmethod
    def _parse_providers(cls, value):
        if not isinstance(value, str):
            return value
        if not value.strip():
            return []
        try:
            parsed = json.loads(value)
            items = parsed if isinstance(parsed, list) else [parsed]
            return [ProviderConfig.model_validate(p) for p in items]
        except (ValueError, ValidationError) as exc:
            log.error(
                "Ignoring AMY_PROVIDERS: it must be a JSON list like "
                '[{"name": "vllm", "base_url": "http://host:8000/v1"}] (%s). '
                "Providers can also be added in Settings > Providers.",
                str(exc).splitlines()[0],
            )
            return []


@lru_cache
def get_settings() -> Settings:
    return Settings()
