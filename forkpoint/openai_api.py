"""OpenAI-compatible chat completions, so existing clients (Ledger among them)
talk to forkpoint unchanged.

    client = OpenAI(base_url="http://127.0.0.1:8000/v1", api_key="unused")

Each completion is a forkpoint session: its id comes back in the response
(`forkpoint.session`), so it can be read, forked or continued through the
session API. A request reuses the cache of whichever session shares the
longest prefix with it, so an agent's next call, or a fork of a run with one
tool result changed, runs only the tokens past the shared part
(`usage.prompt_tokens_details.cached_tokens`).

Sampling is exact: the same messages, seed and settings give the same
completion every time, whatever else the server is doing. `seed` defaults
to 0.

Supported: messages with text content, `tools` (Qwen3's `<tool_call>` format,
parsed into `tool_calls`), `temperature`, `top_p`, `top_k`, `seed`, `n`,
`max_tokens` / `max_completion_tokens`, `stop`, `stream`, and
`chat_template_kwargs` (for example `{"enable_thinking": false}`).
"""

from __future__ import annotations

import json
import time
import uuid
from typing import Any

from fastapi import FastAPI, HTTPException
from fastapi.responses import StreamingResponse
from jinja2 import TemplateError
from jinja2.sandbox import ImmutableSandboxedEnvironment
from pydantic import BaseModel, Field

from forkpoint.scheduler import SamplingParams


class ChatRequest(BaseModel):
    model: str | None = None
    messages: list[dict[str, Any]] = Field(min_length=1)
    tools: list[dict[str, Any]] | None = None
    temperature: float = Field(1.0, ge=0.0)
    top_p: float = Field(1.0, gt=0.0, le=1.0)
    top_k: int = Field(0, ge=0)
    seed: int = 0
    n: int = Field(1, ge=1, le=64)
    max_tokens: int | None = Field(None, ge=1)
    max_completion_tokens: int | None = Field(None, ge=1)
    stop: str | list[str] | None = None
    stream: bool = False
    chat_template_kwargs: dict[str, Any] | None = None

    model_config = {"extra": "allow"}  # ignore fields we don't use (user, metadata, ...)


class ChatTemplate:
    """A Hugging Face chat template rendered the way transformers renders it."""

    def __init__(self, source: str) -> None:
        env = ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True)
        env.filters["tojson"] = lambda x, indent=None, ensure_ascii=False: json.dumps(
            x, ensure_ascii=ensure_ascii, indent=indent)
        env.globals["raise_exception"] = _raise
        env.globals["strftime_now"] = lambda fmt: time.strftime(fmt)
        self.template = env.from_string(source)

    def render(self, messages: list[dict[str, Any]], tools: list[dict[str, Any]] | None = None,
               **kwargs: Any) -> str:
        try:
            return self.template.render(messages=[_flatten(m) for m in messages], tools=tools,
                                        add_generation_prompt=True, **kwargs)
        except TemplateError as exc:
            raise HTTPException(422, f"chat template: {exc}") from exc


def _raise(msg: str):
    raise HTTPException(422, f"chat template: {msg}")


def _flatten(m: dict[str, Any]) -> dict[str, Any]:
    """Text parts joined into one string; tool call arguments left as given."""
    content = m.get("content")
    if isinstance(content, list):
        parts = []
        for part in content:
            if part.get("type") != "text":
                raise HTTPException(422, f"content of type {part.get('type')!r} isn't supported")
            parts.append(part.get("text", ""))
        m = {**m, "content": "".join(parts)}
    return m


def split_reply(text: str, want_tools: bool) -> tuple[str | None, str, list[dict[str, Any]]]:
    """(reasoning, content, tool_calls) from the model's reply."""
    reasoning = None
    if "</think>" in text:
        head, text = text.split("</think>", 1)
        reasoning = head.split("<think>", 1)[-1].strip("\n")
        text = text.lstrip("\n")
    calls: list[dict[str, Any]] = []
    if want_tools and "<tool_call>" in text:
        content, rest = text.split("<tool_call>", 1)
        for chunk in ("<tool_call>" + rest).split("<tool_call>")[1:]:
            body = chunk.split("</tool_call>", 1)[0].strip()
            try:
                call = json.loads(body)
                name, args = call["name"], call.get("arguments", {})
            except (ValueError, KeyError, TypeError):
                return reasoning, text, []  # not a well-formed call: return it as text
            calls.append({"id": "call_" + uuid.uuid4().hex[:24], "type": "function",
                          "function": {"name": name, "arguments": json.dumps(args, ensure_ascii=False)}})
        text = content.rstrip("\n")
    return reasoning, text, calls


def add_routes(app: FastAPI, *, worker, new_session, tokenizer,
               stop_ids: set[int], template: ChatTemplate | None, model_name: str) -> None:

    def decode(ids: list[int]) -> str:
        return tokenizer.decode([t for t in ids if t not in stop_ids], skip_special_tokens=False)

    @app.get("/v1/models")
    def models():
        return {"object": "list", "data": [{"id": model_name, "object": "model", "owned_by": "forkpoint"}]}

    @app.post("/v1/chat/completions")
    async def chat(body: ChatRequest):
        if template is None:
            raise HTTPException(501, "this model has no chat template")
        if body.stream and body.n != 1:
            raise HTTPException(422, "stream needs n=1")
        text = template.render(body.messages, body.tools, **(body.chat_template_kwargs or {}))
        ids = tokenizer.encode(text, add_special_tokens=False).ids
        stops = [body.stop] if isinstance(body.stop, str) else list(body.stop or [])
        max_new = body.max_completion_tokens or body.max_tokens or 2048
        created, cid = int(time.time()), "chatcmpl-" + uuid.uuid4().hex[:24]

        worker.admit(body.n)  # all or none, before any session is created

        def start(i: int):
            s, durable = new_session(ids, seed=body.seed + i, temperature=body.temperature,
                                     top_k=body.top_k, top_p=body.top_p)
            s.busy = True
            params = SamplingParams(max_new_tokens=max_new, temperature=body.temperature,
                                    top_k=body.top_k, top_p=body.top_p, seed=body.seed + i,
                                    stop_ids=frozenset(stop_ids))
            return s, durable, worker.submit(s, params, reuse=True)

        async def collect(s, out, on_text=None):
            """Read a request's tokens; returns (tokens, finish_reason, cached, text)."""
            tokens, cached, reason, text, sent = [], 0, None, "", 0
            while True:
                item = await out.get()
                if isinstance(item, Exception):
                    raise HTTPException(500, str(item))
                kind, value = item[:2]
                if kind == "start":
                    cached = value
                    continue
                if kind == "done":
                    reason = reason or ("length" if value == "length" else "stop")
                    break
                tokens.append(value)
                text = decode(tokens)
                cut = min((i for i in (text.find(x) for x in stops) if i >= 0), default=-1)
                if cut >= 0:
                    text, reason = text[:cut], "stop"
                    worker.cancel(s)
                if on_text is not None and not text.endswith("\ufffd") and len(text) > sent:
                    await on_text(text[sent:])
                    sent = len(text)
                if cut >= 0:
                    # Drain to the cancel's "done" so the session is free again.
                    while not (isinstance(item, tuple) and item[0] == "done") and \
                            not isinstance(item, Exception):
                        item = await out.get()
                    break
            return tokens, reason, cached, text

        if not body.stream:
            started = [start(i) for i in range(body.n)]
            choices, completion, cached_total = [], 0, 0
            for i, (s, durable, out) in enumerate(started):
                await durable
                tokens, reason, cached, text = await collect(s, out)
                reasoning, content, calls = split_reply(text, bool(body.tools))
                msg: dict[str, Any] = {"role": "assistant", "content": content or (None if calls else "")}
                if reasoning is not None:
                    msg["reasoning_content"] = reasoning
                if calls:
                    msg["tool_calls"] = calls
                    reason = "tool_calls"
                choices.append({"index": i, "message": msg, "finish_reason": reason,
                                "forkpoint_session": s.id})
                completion += len(tokens)
                cached_total += cached
            return {
                "id": cid, "object": "chat.completion", "created": created,
                "model": body.model or model_name, "choices": choices,
                "usage": {"prompt_tokens": len(ids) * body.n, "completion_tokens": completion,
                          "total_tokens": len(ids) * body.n + completion,
                          "prompt_tokens_details": {"cached_tokens": cached_total}},
                "forkpoint": {"sessions": [s.id for s, _, _ in started]},
            }

        s, durable, out = start(0)
        await durable  # the first chunk names the session

        async def events():
            import asyncio

            pieces: asyncio.Queue = asyncio.Queue()

            def chunk(delta: dict[str, Any], reason=None) -> str:
                return "data: " + json.dumps({
                    "id": cid, "object": "chat.completion.chunk", "created": created,
                    "model": body.model or model_name,
                    "choices": [{"index": 0, "delta": delta, "finish_reason": reason}],
                    "forkpoint": {"session": s.id}}) + "\n\n"

            async def on_text(piece: str):
                await pieces.put(piece)

            task = asyncio.ensure_future(collect(s, out, on_text))
            try:
                yield chunk({"role": "assistant", "content": ""})
                while not (task.done() and pieces.empty()):
                    getter = asyncio.ensure_future(pieces.get())
                    done, _ = await asyncio.wait({getter, task}, return_when=asyncio.FIRST_COMPLETED)
                    if getter in done:
                        yield chunk({"content": getter.result()})
                    else:
                        getter.cancel()
                tokens, reason, cached, _ = task.result()
                yield chunk({}, reason)
                yield "data: [DONE]\n\n"
            finally:
                if not task.done():  # the client went away: stop generating
                    worker.cancel(s)
                    task.cancel()

        return StreamingResponse(events(), media_type="text/event-stream")
