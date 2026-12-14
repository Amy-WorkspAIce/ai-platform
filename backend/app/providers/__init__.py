"""The model providers the platform brokers to.

Three sources, in this order: the bundled or configured Ollama (``AMY_OLLAMA_URL``),
providers from ``AMY_PROVIDERS`` (read-only in the UI), and providers added in Settings
(``secrets/providers.json``, editable). Names are unique across all three: a model id is
``<provider>/<upstream model>``.
"""

import json
import os
import re
from pathlib import Path

from app.config import Settings
from app.providers.base import OllamaProvider, Provider

NAME = re.compile(r"^[a-z0-9][a-z0-9-]{0,31}$")


class ProviderError(ValueError):
    pass


class ProviderRegistry:
    def __init__(self, providers: list[Provider], store: Path | None = None):
        self._fixed = {p.name: p for p in providers}  # Ollama and AMY_PROVIDERS
        self._store = store
        self._saved: list[dict] = self._load()
        self._providers: dict[str, Provider] = {}
        self._rebuild()

    @classmethod
    def from_settings(cls, settings: Settings) -> "ProviderRegistry":
        providers: list[Provider] = []
        if settings.ollama_url:
            providers.append(OllamaProvider(settings.ollama_url))
        providers += [
            Provider(name=p.name, base_url=p.base_url, api_key=p.api_key)
            for p in settings.providers
        ]
        return cls(providers, settings.data_dir / "secrets" / "providers.json")

    # ------------------------------------------------------------- saved providers

    def _load(self) -> list[dict]:
        if self._store is None or not self._store.exists():
            return []
        try:
            data = json.loads(self._store.read_text(encoding="utf-8"))
            return [p for p in data if isinstance(p, dict) and NAME.match(str(p.get("name", "")))]
        except (OSError, ValueError):
            return []

    def _save(self) -> None:
        if self._store is None:
            return
        self._store.parent.mkdir(parents=True, exist_ok=True)
        tmp = self._store.with_suffix(".tmp")
        fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(self._saved, f, indent=2)
        os.replace(tmp, self._store)

    def _rebuild(self) -> None:
        providers = dict(self._fixed)
        for p in self._saved:
            if p.get("enabled", True) and p["name"] not in providers:
                providers[p["name"]] = Provider(p["name"], p["base_url"], p.get("api_key") or None)
        self._providers = providers

    def describe(self) -> list[dict]:
        """Every provider for Settings, without keys."""
        out = []
        for p in self._fixed.values():
            out.append({"name": p.name, "kind": p.kind, "base_url": p.base_url,
                        "key_set": bool(p.api_key), "enabled": True,
                        "source": "ollama" if p.kind == "ollama" else "env"})  # fmt: skip
        for p in self._saved:
            out.append({"name": p["name"], "kind": "openai", "base_url": p["base_url"],
                        "key_set": bool(p.get("api_key")), "enabled": p.get("enabled", True),
                        "source": "settings"})  # fmt: skip
        return out

    def saved(self, name: str) -> dict | None:
        return next((p for p in self._saved if p["name"] == name), None)

    def add(self, name: str, base_url: str, api_key: str | None) -> dict:
        name = name.strip().lower()
        if not NAME.match(name):
            raise ProviderError("Names are lowercase letters, numbers and dashes (up to 32).")
        if name in self._fixed or self.saved(name):
            raise ProviderError(f"There's already a provider called '{name}'.")
        entry = {"name": name, "base_url": clean_url(base_url), "api_key": api_key or None,
                 "enabled": True}  # fmt: skip
        self._saved.append(entry)
        self._save()
        self._rebuild()
        return entry

    def update(
        self,
        name: str,
        base_url: str | None = None,
        api_key: str | None = None,
        clear_key: bool = False,
        enabled: bool | None = None,
    ) -> dict:
        entry = self.saved(name)
        if entry is None:
            if name in self._fixed:
                raise ProviderError(
                    "This provider is set by the container's settings; change it there."
                )
            raise KeyError(name)
        if base_url is not None:
            entry["base_url"] = clean_url(base_url)
        if clear_key:
            entry["api_key"] = None
        elif api_key:
            entry["api_key"] = api_key
        if enabled is not None:
            entry["enabled"] = enabled
        self._save()
        self._rebuild()
        return entry

    def remove(self, name: str) -> None:
        if self.saved(name) is None:
            if name in self._fixed:
                raise ProviderError(
                    "This provider is set by the container's settings; remove it there."
                )
            raise KeyError(name)
        self._saved = [p for p in self._saved if p["name"] != name]
        self._save()
        self._rebuild()

    # ------------------------------------------------------------- lookups

    def all(self) -> list[Provider]:
        return list(self._providers.values())

    def get(self, name: str) -> Provider | None:
        return self._providers.get(name)

    def resolve(self, model_id: str) -> tuple[Provider, str] | None:
        """Split ``provider/model`` into the provider and its upstream model name.

        Only the first ``/`` is a separator: upstream names may contain slashes
        (e.g. ``ollama/hf.co/org/model:Q4_K_M``).
        """
        name, sep, upstream = model_id.partition("/")
        provider = self._providers.get(name)
        if not sep or provider is None or not upstream:
            return None
        return provider, upstream


def clean_url(url: str) -> str:
    url = url.strip().rstrip("/")
    if not re.match(r"^https?://[^\s/]+", url):
        raise ProviderError(
            "Give the address of an OpenAI-compatible API, like http://host:8080/v1."
        )
    return url


__all__ = ["OllamaProvider", "Provider", "ProviderError", "ProviderRegistry"]
