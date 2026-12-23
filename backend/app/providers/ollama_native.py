"""OpenAI-style chat over Ollama's own ``/api/chat``.

Ollama's OpenAI-compatible ``/v1`` ignores per-request options such as ``num_ctx``, so the
context length could only be changed by restarting Ollama. Its own API takes ``options`` on
every call. These helpers turn an OpenAI chat request into a native one and the native reply
(one JSON object, or a stream of JSON lines) back into OpenAI's shape, so the rest of the
platform keeps speaking OpenAI.
"""

import json
import time
import uuid

import httpx

OPTION_FIELDS = {
    "temperature": "temperature",
    "top_p": "top_p",
    "seed": "seed",
    "frequency_penalty": "frequency_penalty",
    "presence_penalty": "presence_penalty",
    "max_tokens": "num_predict",
    "max_completion_tokens": "num_predict",
}
EFFORTS = ("low", "medium", "high")
THINK_BUDGET = {"low": 1024, "medium": 3072, "high": 6144, True: 3072}
ALWAYS_THINKS = ("gpt-oss", "deepseek-r1", "qwq", "magistral", "phi4-reasoning", "openthinker")
LEVELS_ONLY = ("gpt-oss",)
FINISH = {"stop": "stop", "length": "length", "load": "stop", "unload": "stop"}


def to_native(payload: dict, num_ctx: int | None) -> dict:
    """An OpenAI chat request as an Ollama ``/api/chat`` request."""
    body: dict = {
        "model": payload["model"],
        "messages": [_message(m) for m in payload.get("messages") or []],
        "stream": bool(payload.get("stream")),
    }
    return _common(payload, body, num_ctx)


def to_native_generate(payload: dict, num_ctx: int | None) -> dict:
    """An OpenAI text completion (``/v1/completions``) as a raw Ollama ``/api/generate``:
    the prompt is continued as written, without the model's chat template."""
    prompt = payload.get("prompt") or ""
    if isinstance(prompt, list):
        prompt = "".join(p for p in prompt if isinstance(p, str))
    body: dict = {
        "model": payload["model"],
        "prompt": prompt,
        "raw": True,
        "stream": bool(payload.get("stream")),
    }
    if payload.get("suffix"):
        body["suffix"] = payload["suffix"]
        body.pop("raw")
    return _common(payload, body, num_ctx)


def _common(payload: dict, body: dict, num_ctx: int | None) -> dict:
    options = dict(payload.get("options") or {})
    for field, option in OPTION_FIELDS.items():
        if payload.get(field) is not None:
            options[option] = payload[field]
    if payload.get("stop") is not None:
        stop = payload["stop"]
        options["stop"] = [stop] if isinstance(stop, str) else stop
    if num_ctx and "num_ctx" not in options:
        options["num_ctx"] = int(num_ctx)
    if options:
        body["options"] = options
    if payload.get("tools"):
        body["tools"] = payload["tools"]
    fmt = payload.get("response_format") or {}
    if fmt.get("type") == "json_object":
        body["format"] = "json"
    elif fmt.get("type") == "json_schema":
        body["format"] = (fmt.get("json_schema") or {}).get("schema") or "json"
    effort = payload.get("reasoning_effort")
    if effort == "none":
        body["think"] = False
    elif effort in EFFORTS:
        body["think"] = effort
    if payload.get("think") is not None:
        body["think"] = payload["think"]
    _budget_thinking(body)
    if payload.get("keep_alive") is not None:
        body["keep_alive"] = payload["keep_alive"]
    return body


def thinks_anyway(model: str) -> bool:
    """Models that think whatever they're asked (Ollama's ``think: false`` doesn't stop them)."""
    name = model.lower().split("/")[-1]
    return name.startswith(ALWAYS_THINKS) or "thinking" in name


def _budget_thinking(body: dict) -> None:
    """``max_tokens`` is room for the reply. Ollama counts thinking against ``num_predict``
    too, so a model that thinks first could spend all of it and answer nothing. A model that
    will think gets its own thinking budget on top, at the lowest level it accepts when it was
    asked not to think."""
    model = str(body.get("model") or "")
    think = body.get("think")
    if think is False and thinks_anyway(model):
        think = "low"
        if model.lower().split("/")[-1].startswith(LEVELS_ONLY):
            body["think"] = "low"
    options = body.get("options") or {}
    limit = options.get("num_predict")
    if not isinstance(limit, int) or limit <= 0 or think in (None, False):
        return
    options["num_predict"] = limit + THINK_BUDGET.get(think, THINK_BUDGET[True])


def _message(m: dict) -> dict:
    out: dict = {"role": m.get("role", "user")}
    content = m.get("content")
    if isinstance(content, list):
        texts, images = [], []
        for part in content:
            if not isinstance(part, dict):
                continue
            if part.get("type") == "text":
                texts.append(part.get("text") or "")
            elif part.get("type") == "image_url":
                url = (part.get("image_url") or {}).get("url") or ""
                if url.startswith("data:") and "," in url:
                    images.append(url.split(",", 1)[1])
        out["content"] = "\n".join(texts)
        if images:
            out["images"] = images
    else:
        out["content"] = content or ""
    if m.get("images"):
        out["images"] = m["images"]
    if m.get("tool_calls"):
        out["tool_calls"] = [_native_call(c) for c in m["tool_calls"]]
    if m.get("role") == "tool" and m.get("name"):
        out["tool_name"] = m["name"]
    thinking = m.get("reasoning") or m.get("reasoning_content")
    if thinking:
        out["thinking"] = thinking
    return out


def _native_call(call: dict) -> dict:
    fn = call.get("function") or {}
    args = fn.get("arguments")
    if isinstance(args, str):
        try:
            args = json.loads(args) if args.strip() else {}
        except ValueError:
            args = {"input": args}
    return {"function": {"name": fn.get("name", ""), "arguments": args or {}}}


def _openai_calls(calls: list[dict], start: int) -> list[dict]:
    out = []
    for n, c in enumerate(calls):
        fn = c.get("function") or {}
        args = fn.get("arguments")
        out.append(
            {
                "index": start + n,
                "id": c.get("id") or f"call_{uuid.uuid4().hex[:12]}",
                "type": "function",
                "function": {
                    "name": fn.get("name", ""),
                    "arguments": args if isinstance(args, str) else json.dumps(args or {}),
                },
            }
        )
    return out


def _usage(data: dict) -> dict:
    prompt, completion = data.get("prompt_eval_count") or 0, data.get("eval_count") or 0
    return {
        "prompt_tokens": prompt,
        "completion_tokens": completion,
        "total_tokens": prompt + completion,
    }


def _error(data) -> str | None:
    if isinstance(data, dict) and data.get("error"):
        err = data["error"]
        return err if isinstance(err, str) else json.dumps(err)
    return None


def text_to_openai(data: dict, model: str) -> dict:
    """A finished native ``/api/generate`` reply as an OpenAI ``text_completion``."""
    return {
        "id": f"cmpl-{uuid.uuid4().hex[:24]}",
        "object": "text_completion",
        "created": int(time.time()),
        "model": model,
        "choices": [
            {
                "index": 0,
                "text": data.get("response") or "",
                "logprobs": None,
                "finish_reason": FINISH.get(data.get("done_reason") or "stop", "stop"),
            }
        ],
        "usage": _usage(data),
    }


def to_openai(data: dict, model: str) -> dict:
    """A finished (non-streamed) native reply as an OpenAI ``chat.completion``."""
    msg = data.get("message") or {}
    message: dict = {"role": "assistant", "content": msg.get("content") or ""}
    if msg.get("thinking"):
        message["reasoning"] = msg["thinking"]
    calls = _openai_calls(msg.get("tool_calls") or [], 0)
    if calls:
        message["tool_calls"] = [{k: v for k, v in c.items() if k != "index"} for c in calls]
    finish = "tool_calls" if calls else FINISH.get(data.get("done_reason") or "stop", "stop")
    return {
        "id": f"chatcmpl-{uuid.uuid4().hex[:24]}",
        "object": "chat.completion",
        "created": int(time.time()),
        "model": model,
        "choices": [{"index": 0, "message": message, "finish_reason": finish}],
        "usage": _usage(data),
    }


class NativeChat:
    """An Ollama ``/api/chat`` response that reads like an OpenAI chat response: the parts
    of ``httpx.Response`` the platform uses (status, body, SSE lines, raw bytes)."""

    def __init__(
        self, resp: httpx.Response, model: str, stream: bool, usage: bool, text: bool = False
    ):
        self._resp = resp
        self.is_text = text
        self.model = model
        self.stream = stream
        self.include_usage = usage
        self.status_code = resp.status_code
        self.headers = {"content-type": "text/event-stream" if stream else "application/json"}
        self._body: bytes | None = None

    async def aclose(self) -> None:
        await self._resp.aclose()

    async def aread(self) -> bytes:
        if self._body is None:
            raw = await self._resp.aread()
            if self.status_code >= 400:
                try:
                    message = _error(json.loads(raw)) or raw.decode(errors="replace")
                except ValueError:
                    message = raw.decode(errors="replace")
                self._body = json.dumps({"error": {"message": message}}).encode()
            elif self.stream:
                self._body = b"".join([line.encode() + b"\n\n" async for line in self._sse()])
            else:
                data = json.loads(raw)
                err = _error(data)
                convert = text_to_openai if self.is_text else to_openai
                self._body = json.dumps(
                    {"error": {"message": err}} if err else convert(data, self.model)
                ).encode()
        return self._body

    def json(self):
        if self._body is None:
            raise RuntimeError("Read the response first")
        return json.loads(self._body)

    @property
    def text(self) -> str:
        return (self._body or b"").decode(errors="replace")

    async def aiter_lines(self):
        if self.status_code >= 400 or not self.stream:
            for line in (await self.aread()).decode().splitlines():
                yield line
            return
        async for line in self._sse():
            yield line

    async def aiter_raw(self):
        if self.status_code >= 400 or not self.stream:
            yield await self.aread()
            return
        async for line in self._sse():
            yield line.encode() + b"\n\n"

    async def _sse(self):
        if self.is_text:
            async for line in self._text_sse():
                yield line
            return
        cid = f"chatcmpl-{uuid.uuid4().hex[:24]}"
        created = int(time.time())
        n_calls = 0

        def chunk(delta: dict, finish=None) -> str:
            body = {
                "id": cid,
                "object": "chat.completion.chunk",
                "created": created,
                "model": self.model,
                "choices": [{"index": 0, "delta": delta, "finish_reason": finish}],
            }
            return "data: " + json.dumps(body)

        async for line in self._resp.aiter_lines():
            if not line.strip():
                continue
            try:
                data = json.loads(line)
            except ValueError:
                continue
            err = _error(data)
            if err:
                yield "data: " + json.dumps({"error": {"message": err}})
                break
            msg = data.get("message") or {}
            delta: dict = {}
            if msg.get("content"):
                delta["content"] = msg["content"]
            if msg.get("thinking"):
                delta["reasoning"] = msg["thinking"]
            if msg.get("tool_calls"):
                delta["tool_calls"] = _openai_calls(msg["tool_calls"], n_calls)
                n_calls += len(msg["tool_calls"])
            if delta:
                yield chunk({"role": "assistant", **delta})
            if data.get("done"):
                finish = "tool_calls" if n_calls else FINISH.get(data.get("done_reason"), "stop")
                yield chunk({}, finish)
                if self.include_usage:
                    yield "data: " + json.dumps(
                        {
                            "id": cid,
                            "object": "chat.completion.chunk",
                            "created": created,
                            "model": self.model,
                            "choices": [],
                            "usage": _usage(data),
                        }
                    )
                break
        yield "data: [DONE]"

    async def _text_sse(self):
        cid = f"cmpl-{uuid.uuid4().hex[:24]}"
        created = int(time.time())

        def chunk(text: str, finish=None) -> str:
            body = {
                "id": cid,
                "object": "text_completion",
                "created": created,
                "model": self.model,
                "choices": [{"index": 0, "text": text, "logprobs": None, "finish_reason": finish}],
            }
            return "data: " + json.dumps(body)

        async for line in self._resp.aiter_lines():
            if not line.strip():
                continue
            try:
                data = json.loads(line)
            except ValueError:
                continue
            err = _error(data)
            if err:
                yield "data: " + json.dumps({"error": {"message": err}})
                break
            if data.get("response"):
                yield chunk(data["response"])
            if data.get("done"):
                yield chunk("", FINISH.get(data.get("done_reason"), "stop"))
                if self.include_usage:
                    yield "data: " + json.dumps(
                        {"id": cid, "object": "text_completion", "created": created,
                         "model": self.model, "choices": [], "usage": _usage(data)}
                    )  # fmt: skip
                break
        yield "data: [DONE]"
