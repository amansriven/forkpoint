"""HTTP API: sessions whose tokens stream as they are made.

    uv run python -m forkpoint.server --device mps --dtype bfloat16

| Call | What it does |
|---|---|
| `POST /sessions` | Start a session from a prompt (text or token ids) with a seed and sampling settings |
| `POST /sessions/{id}/generate` | Continue it, streaming each token as a server-sent event |
| `GET /sessions/{id}` | Its token log and text |

A session is its token log. Sampling draws from the session's seed and each
token's position, and the engine's output doesn't depend on the batch, so a
session continued in two calls produces exactly the tokens one longer call
would. For now each call recomputes the session's cache from the log; keeping
it between calls comes with forking.

The engine runs on one thread of its own. HTTP handlers hand it requests
through a queue and receive tokens through per-request asyncio queues.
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

from forkpoint.scheduler import Engine, SamplingParams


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

    def submit(self, session: Session, params: SamplingParams) -> asyncio.Queue:
        """Continue a session. This thread appends each token to the session's
        log before sending it, so a client that goes away loses nothing; the
        queue gets ("token", id) items, then ("done", reason) or an exception."""
        loop = asyncio.get_running_loop()
        out: asyncio.Queue = asyncio.Queue()
        self.inbox.put((session, list(session.tokens), params, loop, out))
        return out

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
                session, prompt, params, loop, out = item
                try:
                    req = e.add(prompt, params)
                    self._listeners[req.id] = (loop, out, session)
                except Exception as exc:  # report it to the caller, keep serving
                    session.busy = False
                    loop.call_soon_threadsafe(out.put_nowait, exc)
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
                e.waiting.clear()
                for r in list(e.running):
                    if r.table is not None:
                        r.table.free()
                e.running.clear()
                continue
            for r in got:
                self._send(r.id, ("token", r.output[-1]))
                if r.finished:
                    self._send(r.id, ("done", r.finish_reason))


def make_app(engine: Engine, tokenizer, stop_ids: set[int]) -> FastAPI:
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
    def show(sid: str):
        s = get(sid)
        return {"id": s.id, "tokens": s.tokens, "prompt_len": s.prompt_len,
                "text": text_of(s.tokens), "generated_text": text_of(s.tokens[s.prompt_len:])}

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
            new: list[int] = []
            sent_text = ""
            while True:
                item = await out.get()
                if isinstance(item, Exception):
                    yield f"event: error\ndata: {json.dumps({'error': str(item)})}\n\n"
                    return
                kind, value = item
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
    return Engine(model, num_blocks=num_blocks), tokenizer, stop_ids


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

    engine, tokenizer, stop_ids = load(args.model, args.revision, args.device, args.dtype, args.num_blocks)
    uvicorn.run(make_app(engine, tokenizer, stop_ids), host=args.host, port=args.port)


if __name__ == "__main__":
    main()

