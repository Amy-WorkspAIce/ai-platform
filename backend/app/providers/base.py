"""Model providers.

The platform does not run models itself. It brokers requests to engines that speak
the OpenAI API (Ollama, llama.cpp server, vLLM, LM Studio, hosted APIs...).
Model IDs exposed by this platform are namespaced: ``<provider>/<upstream model>``.
"""

import logging
from collections.abc import Callable
from dataclasses import dataclass

import httpx

from app.providers.ollama_native import NativeChat, to_native, to_native_generate

log = logging.getLogger(__name__)


@dataclass
class Provider:
    name: str
    base_url: str
    api_key: str | None = None
    kind: str = "openai"

    def headers(self) -> dict[str, str]:
        return {"Authorization": f"Bearer {self.api_key}"} if self.api_key else {}

    def url(self, path: str) -> str:
        return self.base_url.rstrip("/") + "/" + path.lstrip("/")

    async def open_chat(self, client: httpx.AsyncClient, payload: dict, timeout=None):
        """Send an OpenAI chat request and return the response unread (streamed if the
        payload asks): read it with ``aread``/``aiter_lines``/``aiter_raw``, then ``aclose``."""
        req = client.build_request(
            "POST", self.url("chat/completions"), json=payload, headers=self.headers(),
            **({"timeout": timeout} if timeout else {}),
        )  # fmt: skip
        return await client.send(req, stream=True)

    async def open_completion(self, client: httpx.AsyncClient, payload: dict):
        """Send an OpenAI text completion (``/completions``), unread like ``open_chat``."""
        req = client.build_request(
            "POST", self.url("completions"), json=payload, headers=self.headers()
        )
        return await client.send(req, stream=True)

    async def quick_reply(self, client: httpx.AsyncClient, payload: dict, timeout=300) -> str:
        """A non-streaming completion for a background job (memory, summaries). Reasoning
        models would spend minutes, or the whole token budget, thinking about it, so ask them
        not to; a server that rejects the option gets the plain request."""
        body = {**payload, "stream": False, "reasoning_effort": "none"}
        resp = await self.open_chat(client, body, timeout)
        try:
            await resp.aread()
            if resp.status_code in (400, 422):
                await resp.aclose()
                body.pop("reasoning_effort")
                resp = await self.open_chat(client, body, timeout)
                await resp.aread()
            if resp.status_code >= 400:
                raise httpx.HTTPStatusError(
                    f"{self.name} answered {resp.status_code}: {resp.text[:300]}",
                    request=httpx.Request("POST", self.url("chat/completions")),
                    response=httpx.Response(resp.status_code),
                )
            return resp.json()["choices"][0]["message"].get("content") or ""
        finally:
            await resp.aclose()

    async def list_models(self, client: httpx.AsyncClient) -> list[str]:
        """Return upstream model names. An unreachable provider yields no models."""
        try:
            resp = await client.get(self.url("models"), headers=self.headers(), timeout=10)
            resp.raise_for_status()
            return [m["id"] for m in resp.json().get("data") or []]
        except (httpx.HTTPError, ValueError, KeyError) as exc:
            log.info("Provider %s unavailable: %s", self.name, exc)
            return []

    async def list_details(self, client: httpx.AsyncClient) -> list[dict]:
        """Chat models with what's known about them: [{name, size_gb?, tools?}]."""
        return [{"name": m} for m in await self.list_models(client)]


class OllamaProvider(Provider):
    """Ollama. Model lists use its OpenAI-compatible ``/v1``; chats go to its own
    ``/api/chat`` so each request carries the chosen context length (``num_ctx``), which
    ``/v1`` ignores."""

    def __init__(
        self,
        server_url: str,
        name: str = "ollama",
        context_length: Callable[[], int | None] | None = None,
    ):
        super().__init__(name=name, base_url=server_url.rstrip("/") + "/v1", kind="ollama")
        self.server_url = server_url.rstrip("/")
        self.context_length = context_length

    async def open_chat(self, client: httpx.AsyncClient, payload: dict, timeout=None):
        num_ctx = self.context_length() if self.context_length else None
        req = client.build_request(
            "POST", f"{self.server_url}/api/chat", json=to_native(payload, num_ctx),
            **({"timeout": timeout} if timeout else {}),
        )  # fmt: skip
        resp = await client.send(req, stream=True)
        usage = bool((payload.get("stream_options") or {}).get("include_usage"))
        return NativeChat(resp, payload["model"], bool(payload.get("stream")), usage)

    async def open_completion(self, client: httpx.AsyncClient, payload: dict):
        num_ctx = self.context_length() if self.context_length else None
        req = client.build_request(
            "POST", f"{self.server_url}/api/generate", json=to_native_generate(payload, num_ctx)
        )
        resp = await client.send(req, stream=True)
        usage = bool((payload.get("stream_options") or {}).get("include_usage"))
        return NativeChat(resp, payload["model"], bool(payload.get("stream")), usage, text=True)

    async def capabilities(self, client: httpx.AsyncClient) -> dict[str, list[str]]:
        """What each installed model can do, as Ollama reports it (completion, embedding,
        tools, vision...); empty if Ollama doesn't answer."""
        try:
            resp = await client.get(f"{self.server_url}/api/tags", timeout=10)
            resp.raise_for_status()
            return {m["name"]: m.get("capabilities") or [] for m in resp.json().get("models") or []}
        except (httpx.HTTPError, ValueError, KeyError):
            return {}

    async def list_details(self, client: httpx.AsyncClient) -> list[dict]:
        try:
            resp = await client.get(f"{self.server_url}/api/tags", timeout=10)
            resp.raise_for_status()
            models = resp.json().get("models") or []
        except (httpx.HTTPError, ValueError) as exc:
            log.info("Provider %s unavailable: %s", self.name, exc)
            return []
        out = []
        for m in models:
            caps = m.get("capabilities")
            if caps is not None and "completion" not in caps:
                continue
            out.append(
                {
                    "name": m["name"],
                    "size_gb": round(m["size"] / 1e9, 2) if m.get("size") else None,
                    "tools": ("tools" in caps) if caps is not None else None,
                }
            )
        return out
