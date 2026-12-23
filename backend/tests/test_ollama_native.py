import asyncio
import json

import httpx

from app.providers.base import OllamaProvider
from app.providers.ollama_native import to_native


def native_stream(lines: list[dict]) -> bytes:
    return "".join(json.dumps(x) + "\n" for x in lines).encode()


def test_to_native_sends_context_and_options():
    body = to_native(
        {
            "model": "qwen3:8b",
            "stream": True,
            "max_tokens": 50,
            "temperature": 0.2,
            "stop": "END",
            "reasoning_effort": "none",
            "response_format": {"type": "json_object"},
            "tools": [{"type": "function", "function": {"name": "f", "parameters": {}}}],
            "messages": [
                {"role": "system", "content": "be brief"},
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": "what is this"},
                        {"type": "image_url", "image_url": {"url": "data:image/png;base64,QUJD"}},
                    ],
                },
                {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [
                        {"id": "c1", "function": {"name": "f", "arguments": '{"a": 1}'}}
                    ],
                },
                {"role": "tool", "tool_call_id": "c1", "name": "f", "content": "ok"},
            ],
        },
        32768,
    )
    assert body["options"] == {
        "num_ctx": 32768,
        "num_predict": 50,
        "temperature": 0.2,
        "stop": ["END"],
    }
    assert body["think"] is False and body["format"] == "json" and body["stream"] is True
    user = body["messages"][1]
    assert user == {"role": "user", "content": "what is this", "images": ["QUJD"]}
    assert body["messages"][2]["tool_calls"] == [{"function": {"name": "f", "arguments": {"a": 1}}}]
    assert body["messages"][3]["tool_name"] == "f"
    assert body["tools"][0]["function"]["name"] == "f"


def test_client_num_ctx_wins():
    body = to_native({"model": "m", "messages": [], "options": {"num_ctx": 4096}}, 32768)
    assert body["options"]["num_ctx"] == 4096


def run_provider(handler, payload, context=8192):
    seen = []

    def record(request: httpx.Request):
        seen.append(request)
        return handler(request)

    async def go():
        client = httpx.AsyncClient(transport=httpx.MockTransport(record))
        provider = OllamaProvider("http://ollama:11434", context_length=lambda: context)
        resp = await provider.open_chat(client, payload)
        try:
            if payload.get("stream"):
                lines = [line async for line in resp.aiter_lines()]
                return resp, lines
            await resp.aread()
            return resp, resp.json()
        finally:
            await resp.aclose()

    resp, out = asyncio.run(go())
    return seen, resp, out


def test_stream_reads_like_openai():
    stream = native_stream(
        [
            {"message": {"role": "assistant", "thinking": "hmm"}, "done": False},
            {"message": {"role": "assistant", "content": "Hel"}, "done": False},
            {"message": {"role": "assistant", "content": "lo"}, "done": False},
            {
                "message": {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [{"function": {"name": "f", "arguments": {"x": 2}}}],
                },
                "done": False,
            },
            {"done": True, "done_reason": "stop", "prompt_eval_count": 7, "eval_count": 3},
        ]
    )
    seen, resp, lines = run_provider(
        lambda r: httpx.Response(200, content=stream),
        {
            "model": "m",
            "stream": True,
            "stream_options": {"include_usage": True},
            "messages": [{"role": "user", "content": "hi"}],
        },
    )
    assert seen[0].url.path == "/api/chat"
    assert json.loads(seen[0].content)["options"]["num_ctx"] == 8192
    data = [
        json.loads(line[5:]) for line in lines if line.startswith("data:") and "[DONE]" not in line
    ]
    deltas = [d["choices"][0]["delta"] for d in data if d.get("choices")]
    assert "".join(d.get("content", "") for d in deltas) == "Hello"
    assert deltas[0]["reasoning"] == "hmm"
    call = next(d["tool_calls"][0] for d in deltas if d.get("tool_calls"))
    assert call["function"] == {"name": "f", "arguments": '{"x": 2}'} and call["index"] == 0
    finish = [d["choices"][0]["finish_reason"] for d in data if d.get("choices")]
    assert finish[-1] == "tool_calls"
    assert data[-1]["usage"] == {"prompt_tokens": 7, "completion_tokens": 3, "total_tokens": 10}
    assert lines[-1] == "data: [DONE]"


def test_non_stream_and_errors():
    _, resp, body = run_provider(
        lambda r: httpx.Response(
            200,
            json={
                "message": {"role": "assistant", "content": "hi"},
                "done": True,
                "done_reason": "length",
                "prompt_eval_count": 2,
                "eval_count": 1,
            },
        ),  # fmt: skip
        {"model": "m", "messages": [{"role": "user", "content": "x"}]},
    )
    assert body["object"] == "chat.completion"
    assert body["choices"][0]["message"]["content"] == "hi"
    assert body["choices"][0]["finish_reason"] == "length"

    _, resp, body = run_provider(
        lambda r: httpx.Response(404, json={"error": "model 'm' not found"}),
        {"model": "m", "messages": []},
    )
    assert resp.status_code == 404 and body == {"error": {"message": "model 'm' not found"}}


def test_quick_reply_turns_thinking_off():
    async def go():
        sent = []

        def handler(request):
            sent.append(json.loads(request.content))
            return httpx.Response(200, json={"message": {"content": "short"}, "done": True})

        client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
        provider = OllamaProvider("http://ollama:11434", context_length=lambda: 16384)
        return await provider.quick_reply(client, {"model": "m", "messages": []}), sent

    text, sent = asyncio.run(go())
    assert text == "short"
    assert sent[0]["think"] is False and sent[0]["options"]["num_ctx"] == 16384


def test_thinking_gets_its_own_budget():
    def native(model, **extra):
        msgs = [{"role": "user", "content": "hi"}]
        return to_native({"model": model, "messages": msgs, "max_tokens": 900, **extra}, None)

    plain = native("qwen3:8b", reasoning_effort="none")
    assert plain["think"] is False and plain["options"]["num_predict"] == 900

    hybrid = native("qwen3:8b", reasoning_effort="medium")
    assert hybrid["think"] == "medium" and hybrid["options"]["num_predict"] == 900 + 3072

    oss = native("gpt-oss:20b", reasoning_effort="none")
    assert oss["think"] == "low" and oss["options"]["num_predict"] == 900 + 1024

    r1 = native("deepseek-r1:8b", reasoning_effort="none")
    assert r1["think"] is False and r1["options"]["num_predict"] == 900 + 1024

    assert "num_predict" not in (native("gpt-oss:20b", max_tokens=None).get("options") or {})
