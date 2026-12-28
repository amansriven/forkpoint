"""HTTP API: sessions whose tokens stream as they are made.

    uv run python -m forkpoint.server --device mps --dtype bfloat16

| Call | What it does |
|---|---|
| `POST /sessions` | Start a session from a prompt (text or token ids) with a seed and sampling settings |
| `POST /sessions/{id}/generate` | Continue it, streaming each token as a server-sent event |
| `POST /sessions/{id}/fork` | A new session sharing the first `at` tokens (default all) |
| `POST /sessions/{id}/append` | Add text or token ids to the log without generating (a tool result, say) |
| `GET /sessions/{id}` | Its token log, text, and how many tokens are cached |
| `DELETE /sessions/{id}` | Forget it and free its cache |
| `GET /stats` | Pool use and how many tokens the model has run |
| `POST /v1/chat/completions` | OpenAI-compatible; see forkpoint/openai_api.py |

A session is its token log. Sampling draws from the session's seed and each
token's position, and the engine's output doesn't depend on the batch, so a
session continued in two calls produces exactly the tokens one longer call
would, and a fork continues exactly as a fresh session with the same tokens.

Between calls the engine keeps each session's cache, so a call runs only the
tokens added since the last one. A fork shares its parent's cache blocks
instead of copying them: twenty branches of a long session hold the shared
context once, and none of them recompute it. Caches are disposable; when the
pool is short the idle ones are freed and rebuilt from the log on next use.

The engine runs on one thread of its own, and only that thread touches the
engine or appends to a session's log. HTTP handlers hand it jobs through a
queue and receive tokens through per-request asyncio queues.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import queue
import threading
import uuid
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field, model_validator

from forkpoint.scheduler import Engine, SamplingParams, common_prefix


class CreateSession(BaseModel):
    prompt: str | None = None
    prompt_ids: list[int] | None = None
    seed: int = 0
    temperature: float = Field(0.0, ge=0.0)
    top_k: int = Field(0, ge=0)
    top_p: float = Field(1.0, gt=0.0, le=1.0)

    @model_validator(mode="after")
    def one_prompt(self):
        if (self.prompt is None) == (self.prompt_ids is None):
            raise ValueError("give exactly one of prompt and prompt_ids")
        return self


class Generate(BaseModel):
    max_new_tokens: int = Field(64, ge=1, le=8192)
    stop_ids: list[int] | None = None  # default: the model's end-of-turn tokens


class Fork(BaseModel):
    at: int | None = Field(None, ge=1)  # keep the first `at` tokens; default all
    # Optional new sampling settings for the branch; default the parent's.
    seed: int | None = None
    temperature: float | None = Field(None, ge=0.0)
    top_k: int | None = Field(None, ge=0)
    top_p: float | None = Field(None, gt=0.0, le=1.0)


class Append(BaseModel):
    text: str | None = None
    ids: list[int] | None = None

    @model_validator(mode="after")
    def one_input(self):
        if (self.text is None) == (self.ids is None):
            raise ValueError("give exactly one of text and ids")
        return self


@dataclass
class Session:
    id: str
    tokens: list[int]
    prompt_len: int
    settings: CreateSession
    busy: bool = False
    lock: threading.Lock = field(default_factory=threading.Lock)


class EngineThread:
    """Owns the engine; nothing else touches it."""

    def __init__(self, engine: Engine) -> None:
        self.engine = engine
        self.inbox: queue.Queue = queue.Queue()
        self._stop = threading.Event()
        self._listeners: dict[int, tuple[asyncio.AbstractEventLoop, asyncio.Queue, Session]] = {}
        self.thread = threading.Thread(target=self._loop, name="forkpoint-engine", daemon=True)

    def start(self) -> None:
        self.thread.start()

    def stop(self) -> None:
        self._stop.set()
        self.inbox.put(None)
        self.thread.join(timeout=30)

    def call(self, fn) -> asyncio.Future:
        """Run fn() on the engine thread between steps; the future gets its result."""
        loop = asyncio.get_running_loop()
        fut = loop.create_future()

        def job() -> None:
            try:
                result = fn()
            except Exception as exc:
                loop.call_soon_threadsafe(_settle, fut, None, exc)
            else:
                loop.call_soon_threadsafe(_settle, fut, result, None)

        self.inbox.put(job)
        return fut

    def submit(self, session: Session, params: SamplingParams, reuse: bool = False) -> asyncio.Queue:
        """Continue a session. This thread appends each token to the session's
        log before sending it, so a client that goes away loses nothing. The
        queue gets ("start", tokens reused from cache), ("token", id) items,
        then ("done", reason), or an exception.

        With reuse, a session with no cache of its own starts from whichever
        cache shares the longest prefix with its log."""
        loop = asyncio.get_running_loop()
        out: asyncio.Queue = asyncio.Queue()

        def job() -> None:
            e = self.engine
            try:
                tokens = list(session.tokens)
                if reuse and not e.cached_tokens(session.id):
                    src, n = e.longest_prefix(tokens)
                    if src is not None:
                        e.fork_cache(src, session.id, n)
                req = e.add(tokens, params, cache_key=session.id)
            except Exception as exc:  # report it to the caller, keep serving
                session.busy = False
                loop.call_soon_threadsafe(out.put_nowait, exc)
            else:
                self._listeners[req.id] = (loop, out, session)
                loop.call_soon_threadsafe(out.put_nowait, ("start", req.reused))

        self.inbox.put(job)
        return out

    def cancel(self, session: Session) -> None:
        """Stop the session's generation, if any; its listener gets ("done", "cancelled")."""
        def job() -> None:
            r = self.engine.cancel(session.id)
            if r is not None and r.id in self._listeners:
                self._send(r.id, ("done", "cancelled"))

        self.inbox.put(job)

    def _send(self, rid: int, item) -> None:
        loop, out, s = self._listeners[rid]
        if isinstance(item, tuple) and item[0] == "token":
            s.tokens.append(item[1])
        if not (isinstance(item, tuple) and item[0] == "token"):
            s.busy = False
            del self._listeners[rid]
        loop.call_soon_threadsafe(out.put_nowait, item)

    def _loop(self) -> None:
        e = self.engine
        while not self._stop.is_set():
            try:
                # Block only when idle; otherwise take whatever has arrived.
                item = self.inbox.get(block=not e.has_work)
            except queue.Empty:
                item = False
            while item:
                item()
                try:
                    item = self.inbox.get_nowait()
                except queue.Empty:
                    item = False
            if item is None:
                continue
            if not e.has_work:
                continue
            try:
                got = e.step()
            except Exception as exc:  # fail every live request rather than hang them
                for rid in list(self._listeners):
                    self._send(rid, exc)
                e.abort_all()
                continue
            for r in got:
                self._send(r.id, ("token", r.output[-1]))
                if r.finished:
                    self._send(r.id, ("done", r.finish_reason))


def _settle(fut: asyncio.Future, result, exc) -> None:
    if fut.done():
        return
    if exc is None:
        fut.set_result(result)
    else:
        fut.set_exception(exc)


def make_app(engine: Engine, tokenizer, stop_ids: set[int], chat_template: str | None = None,
             model_name: str = "forkpoint") -> FastAPI:
    from forkpoint import openai_api

    worker = EngineThread(engine)
    sessions: dict[str, Session] = {}

    @asynccontextmanager
    async def lifespan(app):
        worker.start()
        yield
        worker.stop()

    app = FastAPI(title="forkpoint", lifespan=lifespan)

    def get(sid: str) -> Session:
        s = sessions.get(sid)
        if s is None:
            raise HTTPException(404, f"no session {sid}")
        return s

    def text_of(ids: list[int]) -> str:
        return tokenizer.decode(ids, skip_special_tokens=False)

    @app.post("/sessions")
    def create(body: CreateSession):
        ids = body.prompt_ids if body.prompt_ids is not None else \
            tokenizer.encode(body.prompt, add_special_tokens=False).ids
        if not ids:
            raise HTTPException(422, "the prompt has no tokens")
        s = Session(uuid.uuid4().hex[:12], list(ids), len(ids), body)
        sessions[s.id] = s
        return {"id": s.id, "num_tokens": len(s.tokens)}

    @app.get("/sessions/{sid}")
    async def show(sid: str):
        s = get(sid)
        tokens, cached = await worker.call(
            lambda: (list(s.tokens), common_prefix(engine.cached_tokens(s.id), s.tokens)))
        return {"id": s.id, "tokens": tokens, "prompt_len": s.prompt_len, "busy": s.busy,
                "num_cached": cached, "text": text_of(tokens),
                "generated_text": text_of(tokens[s.prompt_len:])}

    @app.post("/sessions/{sid}/fork")
    async def fork(sid: str, body: Fork):
        src = get(sid)
        overrides = body.model_dump(exclude={"at"}, exclude_none=True)

        def do():
            at = len(src.tokens) if body.at is None else body.at
            if at > len(src.tokens):
                raise HTTPException(422, f"at={at} is past the session's {len(src.tokens)} tokens")
            child = Session(uuid.uuid4().hex[:12], src.tokens[:at], min(src.prompt_len, at),
                            src.settings.model_copy(update=overrides))
            shared = engine.fork_cache(src.id, child.id, at)
            sessions[child.id] = child
            return child, shared

        child, shared = await worker.call(do)
        return {"id": child.id, "parent": src.id, "num_tokens": len(child.tokens),
                "num_cached": shared}

    @app.post("/sessions/{sid}/append")
    async def append(sid: str, body: Append):
        s = get(sid)
        ids = body.ids if body.ids is not None else \
            tokenizer.encode(body.text, add_special_tokens=False).ids
        with s.lock:
            if s.busy:
                raise HTTPException(409, "this session is generating")
            s.busy = True
        try:
            await worker.call(lambda: s.tokens.extend(ids))
        finally:
            s.busy = False
        return {"id": s.id, "num_tokens": len(s.tokens), "appended": len(ids)}

    @app.delete("/sessions/{sid}")
    async def delete(sid: str):
        s = get(sid)
        with s.lock:
            if s.busy:
                raise HTTPException(409, "this session is generating")
            s.busy = True  # stays set: the session is going away

        def do():
            engine.drop_cache(s.id)
            sessions.pop(s.id, None)

        await worker.call(do)
        return {"id": s.id, "deleted": True}

    @app.get("/stats")
    async def stats():
        def do():
            a = engine.pool.allocator
            return {"blocks_total": a.num_blocks, "blocks_used": a.num_blocks - a.num_free,
                    "block_size": engine.pool.block_size, "parked_caches": len(engine.cache),
                    "tokens_run": engine.tokens_run, "evictions": engine.evictions,
                    "sessions": len(sessions)}
        return await worker.call(do)

    @app.post("/sessions/{sid}/generate")
    async def generate(sid: str, body: Generate):
        s = get(sid)
        with s.lock:
            if s.busy:
                raise HTTPException(409, "this session is already generating")
            s.busy = True
        st = s.settings
        params = SamplingParams(max_new_tokens=body.max_new_tokens, temperature=st.temperature,
                                top_k=st.top_k, top_p=st.top_p, seed=st.seed,
                                stop_ids=frozenset(stop_ids if body.stop_ids is None else body.stop_ids))
        out = worker.submit(s, params)

        async def events():
            finished = False
            try:
                async for chunk in stream():
                    yield chunk
                finished = True
            finally:
                if not finished:  # the client went away: stop generating
                    worker.cancel(s)

        async def stream():
            new: list[int] = []
            sent_text = ""
            while True:
                item = await out.get()
                if isinstance(item, Exception):
                    yield f"event: error\ndata: {json.dumps({'error': str(item)})}\n\n"
                    return
                kind, value = item
                if kind == "start":
                    continue
                if kind == "token":
                    new.append(value)
                    text = text_of(new)
                    # Hold back a partial UTF-8 character until it completes.
                    piece = "" if text.endswith("\ufffd") else text[len(sent_text):]
                    if piece:
                        sent_text = text
                    yield f"data: {json.dumps({'token': value, 'text': piece})}\n\n"
                else:
                    tail = text_of(new)[len(sent_text):]
                    yield ("event: done\ndata: " + json.dumps(
                        {"finish_reason": value, "num_tokens": len(s.tokens), "text": tail}) + "\n\n")
                    return

        return StreamingResponse(events(), media_type="text/event-stream")

    def new_session(ids: list[int], **settings) -> Session:
        s = Session(uuid.uuid4().hex[:12], list(ids), len(ids),
                    CreateSession(prompt_ids=list(ids), **settings))
        sessions[s.id] = s
        return s

    openai_api.add_routes(
        app, worker=worker, engine=engine, sessions=sessions, new_session=new_session,
        tokenizer=tokenizer, stop_ids=stop_ids, model_name=model_name,
        template=openai_api.ChatTemplate(chat_template) if chat_template else None)
    return app


def load(model_name: str, revision: str | None, device: str, dtype: str, num_blocks: int):
    import torch
    from huggingface_hub import snapshot_download
    from tokenizers import Tokenizer

    from forkpoint.model import Qwen3

    path = Path(snapshot_download(model_name, revision=revision))
    model = Qwen3.from_pretrained(path, dtype=getattr(torch, dtype), device=device)
    tokenizer = Tokenizer.from_file(str(path / "tokenizer.json"))
    gen = json.loads((path / "generation_config.json").read_text()) \
        if (path / "generation_config.json").exists() else {}
    eos = gen.get("eos_token_id", [])
    stop_ids = set(eos if isinstance(eos, list) else [eos])
    tok_cfg = path / "tokenizer_config.json"
    template = json.loads(tok_cfg.read_text()).get("chat_template") if tok_cfg.exists() else None
    return Engine(model, num_blocks=num_blocks), tokenizer, stop_ids, template


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--model", default="Qwen/Qwen3-0.6B")
    ap.add_argument("--revision", default="c1899de289a04d12100db370d81485cdf75e47ca")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--dtype", default="float32")
    ap.add_argument("--num-blocks", type=int, default=2048)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8000)
    args = ap.parse_args()
    import uvicorn

    engine, tokenizer, stop_ids, template = load(
        args.model, args.revision, args.device, args.dtype, args.num_blocks)
    uvicorn.run(make_app(engine, tokenizer, stop_ids, template, model_name=args.model),
                host=args.host, port=args.port)


if __name__ == "__main__":
    main()

