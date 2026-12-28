"""HTTP API: sessions whose tokens stream as they are made.

    uv run python -m forkpoint.server --device mps --dtype bfloat16 --data-dir ~/forkpoint-data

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

With `--data-dir`, sessions survive a crash. Every change to a session goes to
the token log (forkpoint/tokenlog.py), and whatever the engine thread has to
say to a client waits in an outbox until the log's commit has returned: one
sync per step, for all the sessions in it. On startup the log is replayed to
rebuild the sessions. Full cache blocks are saved in the background
(forkpoint/blockstore.py), so a session's first call after a restart loads its
cache, and recomputes only what is missing.

The server takes on as many generations as the engine runs at once plus
`--max-queue` waiting ones. Past that it answers 503 at once, before anything
is created or logged, so a burst can't pile up without limit.
"""

from __future__ import annotations

import argparse
import asyncio
import fcntl
import json
import queue
import threading
import uuid
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.responses import JSONResponse, StreamingResponse
from pydantic import BaseModel, Field, model_validator

from forkpoint import tokenlog
from forkpoint.blockstore import BlockStore, machine
from forkpoint.scheduler import Engine, SamplingParams, common_prefix
from forkpoint.tokenlog import LogFailed, Record, TokenLog


class Settings(BaseModel):
    """A session's sampling settings."""
    seed: int = 0
    temperature: float = Field(0.0, ge=0.0)
    top_k: int = Field(0, ge=0)
    top_p: float = Field(1.0, gt=0.0, le=1.0)


class CreateSession(Settings):
    prompt: str | None = None
    prompt_ids: list[int] | None = None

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
    settings: Settings
    busy: bool = False
    lock: threading.Lock = field(default_factory=threading.Lock)


def recover(records: list[Record]) -> dict[str, Session]:
    """The sessions a token log describes."""
    sessions: dict[str, Session] = {}
    for kind, meta, ids in records:
        if kind == tokenlog.CREATE:
            sessions[meta["id"]] = Session(meta["id"], ids, len(ids), Settings(**meta["settings"]))
        elif kind == tokenlog.FORK:
            tokens = sessions[meta["parent"]].tokens[: meta["at"]]
            sessions[meta["id"]] = Session(meta["id"], tokens, meta["prompt_len"],
                                           Settings(**meta["settings"]))
        elif kind == tokenlog.APPEND:
            sessions[meta["id"]].tokens.extend(ids)
        elif kind == tokenlog.DELETE:
            del sessions[meta["id"]]
        elif kind == tokenlog.TOKENS:
            for sid, token in zip(meta["ids"], ids, strict=True):
                sessions[sid].tokens.append(token)
        else:
            raise tokenlog.LogCorrupt(f"unknown record type {kind!r}; was a newer version run here?")
    return sessions


class Overloaded(RuntimeError):
    """The queue is full. Nothing was started; try again later."""


class EngineThread:
    """Owns the engine, the sessions and the token log; nothing else changes them.

    Everything it says to a handler goes through the outbox, which is emptied
    only after the log's commit: no client hears of something a crash could undo."""

    def __init__(self, engine: Engine, log: TokenLog | None = None, max_queue: int = 128) -> None:
        self.engine, self.log = engine, log
        self.max_open = engine.max_seqs + max_queue
        self.open = 0  # generations accepted and not finished
        self._open_lock = threading.Lock()
        self.sessions = recover(log.recovered) if log is not None else {}
        if log is not None:
            log.recovered = []
        self._outbox: list[tuple[asyncio.AbstractEventLoop, tuple]] = []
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
        if self.thread.is_alive():
            return  # still in a step; leave its files open
        if self.engine.store is not None:
            self.engine.store.close()
        if self.log is not None:
            self.log.close()

    def call(self, fn) -> asyncio.Future:
        """Run fn() on the engine thread between steps; the future gets its
        result once anything fn logged is durable."""
        loop = asyncio.get_running_loop()
        fut = loop.create_future()

        def job() -> None:
            try:
                result = fn()
            except Exception as exc:
                self._outbox.append((loop, (_settle, fut, None, exc)))
            else:
                self._outbox.append((loop, (_settle, fut, result, None)))

        self.inbox.put(job)
        return fut

    def admit(self, n: int = 1) -> None:
        """Take n places for generations, or raise Overloaded and take none.
        Each place must be followed by a submit(), which gives it back at the end."""
        with self._open_lock:
            if self.open + n > self.max_open:
                raise Overloaded(f"the server is full: {self.open} generations running or waiting, "
                                 f"{self.max_open} allowed")
            self.open += n

    def _release(self) -> None:
        with self._open_lock:
            self.open -= 1

    def submit(self, session: Session, params: SamplingParams, reuse: bool = False) -> asyncio.Queue:
        """Continue a session that was admitted. This thread logs each token before sending it,
        so neither a crash nor a client that goes away loses any. The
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
                self._release()
                self._outbox.append((loop, (out.put_nowait, exc)))
            else:
                self._listeners[req.id] = (loop, out, session)
                self._outbox.append((loop, (out.put_nowait, ("start", req.reused))))

        self.inbox.put(job)
        return out

    def cancel(self, session: Session) -> None:
        """Stop the session's generation, if any; its listener gets ("done", "cancelled")."""
        def job() -> None:
            r = self.engine.cancel(session.id)
            if r is not None and r.id in self._listeners:
                self._send(r.id, ("done", "cancelled"))

        self.inbox.put(job)

    # These run on the engine thread, in jobs given to call() or in the loop.

    def record(self, kind: bytes, meta: dict, ids: list[int] = ()) -> None:
        if self.log is not None:
            self.log.add(kind, meta, ids)

    def add_session(self, s: Session) -> None:
        self.record(tokenlog.CREATE, {"id": s.id, "settings": s.settings.model_dump()}, s.tokens)
        self.sessions[s.id] = s

    def fork_session(self, src: Session, child: Session) -> int:
        self.record(tokenlog.FORK, {"id": child.id, "parent": src.id, "at": len(child.tokens),
                                    "prompt_len": child.prompt_len,
                                    "settings": child.settings.model_dump()})
        self.sessions[child.id] = child
        return self.engine.fork_cache(src.id, child.id, len(child.tokens))

    def append_tokens(self, s: Session, ids: list[int]) -> None:
        self.record(tokenlog.APPEND, {"id": s.id}, ids)
        s.tokens.extend(ids)

    def delete_session(self, s: Session) -> None:
        self.record(tokenlog.DELETE, {"id": s.id})
        self.engine.drop_cache(s.id)
        self.sessions.pop(s.id, None)

    def _send(self, rid: int, item) -> None:
        loop, out, s = self._listeners[rid]
        if not (isinstance(item, tuple) and item[0] == "token"):
            s.busy = False
            self._release()
            del self._listeners[rid]
        self._outbox.append((loop, (out.put_nowait, item)))

    def _publish(self) -> None:
        """Make what was logged durable, then let the clients hear of it."""
        if self.log is not None:
            try:
                self.log.commit()
            except LogFailed as exc:
                self._fail(exc)
        self._flush()

    def _flush(self) -> None:
        for loop, (fn, *args) in self._outbox:
            loop.call_soon_threadsafe(fn, *args)
        self._outbox.clear()

    def _fail(self, exc: LogFailed) -> None:
        """The log can't be written, so memory is ahead of it. Answer everyone,
        now and later, with the error; a restart returns to the logged state."""
        failed = []
        for loop, (fn, *args) in self._outbox:
            args = (args[0], None, exc) if fn is _settle else (exc,)
            failed.append((loop, (fn, *args)))
        self._outbox = failed
        for rid in list(self._listeners):
            self._send(rid, exc)
        self.engine.abort_all()

    def _next_job(self, block: bool, timeout: float | None = None):
        """A job, None to stop, or False if there is none."""
        try:
            return self.inbox.get(block=block, timeout=timeout)
        except queue.Empty:
            return False

    def _loop(self) -> None:
        e = self.engine
        unsaved = False
        while not self._stop.is_set():
            # Block only when idle; otherwise take whatever has arrived. With
            # cache blocks still to save, look again soon.
            item = self._next_job(block=not e.has_work, timeout=0.005 if unsaved else None)
            while item:
                item()
                item = self._next_job(block=False)
            self._publish()
            if item is None:
                continue
            if not e.has_work:
                unsaved = e.save_blocks()
                continue
            try:
                got = e.step()
            except Exception as exc:  # fail every live request rather than hang them
                for rid in list(self._listeners):
                    self._send(rid, exc)
                e.abort_all()
                self._flush()
                continue
            unsaved = True
            if got:
                self.record(tokenlog.TOKENS, {"ids": [self._listeners[r.id][2].id for r in got]},
                            [r.output[-1] for r in got])
            for r in got:
                self._listeners[r.id][2].tokens.append(r.output[-1])
                self._send(r.id, ("token", r.output[-1], r.digests[-1] if r.digests else None))
                if r.finished:
                    self._send(r.id, ("done", r.finish_reason))
            self._publish()


def _settle(fut: asyncio.Future, result, exc) -> None:
    if fut.done():
        return
    if exc is None:
        fut.set_result(result)
    else:
        fut.set_exception(exc)


def make_app(engine: Engine, tokenizer, stop_ids: set[int], chat_template: str | None = None,
             model_name: str = "forkpoint", log: TokenLog | None = None,
             max_queue: int = 128) -> FastAPI:
    from forkpoint import openai_api

    worker = EngineThread(engine, log, max_queue)
    sessions = worker.sessions
    vocab_size = engine.runner.model.cfg.vocab_size

    @asynccontextmanager
    async def lifespan(app):
        worker.start()
        yield
        worker.stop()

    app = FastAPI(title="forkpoint", lifespan=lifespan)

    @app.exception_handler(LogFailed)
    async def log_failed(request, exc):
        return JSONResponse({"detail": str(exc)}, status_code=503)

    @app.exception_handler(Overloaded)
    async def overloaded(request, exc):
        return JSONResponse({"detail": str(exc)}, status_code=503, headers={"Retry-After": "1"})

    def get(sid: str) -> Session:
        s = sessions.get(sid)
        if s is None:
            raise HTTPException(404, f"no session {sid}")
        return s

    def text_of(ids: list[int]) -> str:
        return tokenizer.decode(ids, skip_special_tokens=False)

    def ids_of(text: str | None, ids: list[int] | None) -> list[int]:
        if ids is None:
            return tokenizer.encode(text, add_special_tokens=False).ids
        if any(not 0 <= t < vocab_size for t in ids):
            raise HTTPException(422, f"token ids must be from 0 to {vocab_size - 1}")
        return ids

    @app.post("/sessions")
    async def create(body: CreateSession):
        ids = ids_of(body.prompt, body.prompt_ids)
        if not ids:
            raise HTTPException(422, "the prompt has no tokens")
        s, durable = new_session(ids, seed=body.seed, temperature=body.temperature,
                                 top_k=body.top_k, top_p=body.top_p)
        await durable
        return {"id": s.id, "num_tokens": len(ids)}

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
            if src.id not in sessions:
                raise HTTPException(404, f"no session {sid}")
            at = len(src.tokens) if body.at is None else body.at
            if at > len(src.tokens):
                raise HTTPException(422, f"at={at} is past the session's {len(src.tokens)} tokens")
            child = Session(uuid.uuid4().hex[:12], src.tokens[:at], min(src.prompt_len, at),
                            src.settings.model_copy(update=overrides))
            return child, worker.fork_session(src, child)

        child, shared = await worker.call(do)
        return {"id": child.id, "parent": src.id, "num_tokens": len(child.tokens),
                "num_cached": shared}

    @app.post("/sessions/{sid}/append")
    async def append(sid: str, body: Append):
        s = get(sid)
        ids = ids_of(body.text, body.ids)
        with s.lock:
            if s.busy:
                raise HTTPException(409, "this session is generating")
            s.busy = True
        try:
            await worker.call(lambda: worker.append_tokens(s, ids))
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

        await worker.call(lambda: worker.delete_session(s))
        return {"id": s.id, "deleted": True}

    @app.get("/stats")
    async def stats():
        def do():
            a = engine.pool.allocator
            return {"blocks_total": a.num_blocks, "blocks_used": a.num_blocks - a.num_free,
                    "block_size": engine.pool.block_size, "parked_caches": len(engine.cache),
                    "tokens_run": engine.tokens_run, "evictions": engine.evictions,
                    "generations_open": worker.open, "generations_allowed": worker.max_open,
                    "sessions": len(sessions), "tokens_restored": engine.tokens_restored,
                    "log_commits": log.commits if log is not None else None,
                    "block_store": engine.store.stats() if engine.store is not None else None}
        return await worker.call(do)

    @app.post("/sessions/{sid}/generate")
    async def generate(sid: str, body: Generate):
        s = get(sid)
        with s.lock:
            if s.busy:
                raise HTTPException(409, "this session is already generating")
            worker.admit()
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
                kind, value, *digest = item
                if kind == "start":
                    continue
                if kind == "token":
                    new.append(value)
                    text = text_of(new)
                    # Hold back a partial UTF-8 character until it completes.
                    piece = "" if text.endswith("\ufffd") else text[len(sent_text):]
                    if piece:
                        sent_text = text
                    event = {"token": value, "text": piece}
                    if digest[0] is not None:
                        event["digest"] = digest[0]
                    yield f"data: {json.dumps(event)}\n\n"
                else:
                    tail = text_of(new)[len(sent_text):]
                    yield ("event: done\ndata: " + json.dumps(
                        {"finish_reason": value, "num_tokens": len(s.tokens), "text": tail}) + "\n\n")
                    return

        return StreamingResponse(events(), media_type="text/event-stream")

    def new_session(ids: list[int], **settings) -> tuple[Session, asyncio.Future]:
        """A session, and a future that is done when it is durable. Jobs run in
        order, so it can be submitted at once; its id mustn't be sent before."""
        s = Session(uuid.uuid4().hex[:12], list(ids), len(ids), Settings(**settings))
        return s, worker.call(lambda: worker.add_session(s))

    openai_api.add_routes(
        app, worker=worker, new_session=new_session,
        tokenizer=tokenizer, stop_ids=stop_ids, model_name=model_name,
        template=openai_api.ChatTemplate(chat_template) if chat_template else None)
    return app


def load(model_name: str, revision: str | None, device: str, dtype: str, num_blocks: int,
         **engine_kw):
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
    return Engine(model, num_blocks=num_blocks, **engine_kw), tokenizer, stop_ids, template


def open_data_dir(path: Path, engine: Engine, belongs_to: dict, sync: str = "full",
                  save_blocks: bool = True, max_block_bytes: int = 32 << 30) -> TokenLog:
    """Open a data directory for this engine: the token log, which is returned,
    and the saved cache blocks, which the engine will use.

    belongs_to says what the tokens and blocks were made with (model, revision,
    dtype, device). The directory is locked for as long as the process lives;
    a killed server's lock goes with it."""
    path = Path(path)
    if not path.is_dir():
        path.mkdir(parents=True)
        tokenlog.sync_dir(path.parent, tokenlog.SYNCS[sync])
    lock = open(path / "lock", "w")
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        lock.close()
        raise RuntimeError(f"another server is using {path}") from None
    try:
        log = TokenLog(path / "tokens.log", belongs_to, sync, lock)
    except BaseException:
        lock.close()
        raise
    if save_blocks:
        engine.store = BlockStore(path / "blocks", {
            **belongs_to, "block_size": engine.pool.block_size, "rows": engine.runner.rows,
            "key_tile": engine.runner.key_tile, **machine()}, max_bytes=max_block_bytes)
    return log


def arguments() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--model", default="Qwen/Qwen3-0.6B")
    ap.add_argument("--revision", default="c1899de289a04d12100db370d81485cdf75e47ca")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--dtype", default="float32")
    ap.add_argument("--num-blocks", type=int, default=2048)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--max-queue", type=int, default=128,
                    help="generations that may wait for a place in the batch; more get a 503")
    ap.add_argument("--data-dir", type=Path, help="keep sessions here, so they survive a crash "
                    "(default: in memory only)")
    ap.add_argument("--sync", choices=sorted(tokenlog.SYNCS), default="full",
                    help="full (default) reaches stable storage; fsync is faster, but on macOS a "
                    "power cut can lose tokens that were already sent")
    ap.add_argument("--no-block-store", action="store_true",
                    help="don't save cache blocks; a restart recomputes them")
    ap.add_argument("--max-block-gib", type=float, default=32,
                    help="delete the least recently used saved blocks above this size")
    ap.add_argument("--digests", action="store_true",
                    help="send a hash of each token's logits with it, to check runs bit for bit")
    return ap


def main(args: argparse.Namespace) -> None:
    import uvicorn

    engine, tokenizer, stop_ids, template = load(
        args.model, args.revision, args.device, args.dtype, args.num_blocks,
        record_digests=args.digests)
    log = None
    if args.data_dir is None:
        print("no --data-dir: sessions are kept in memory and won't survive a restart", flush=True)
    else:
        log = open_data_dir(
            args.data_dir, engine, {"model": args.model, "revision": args.revision,
                                    "dtype": args.dtype, "device": args.device},
            args.sync, not args.no_block_store, int(args.max_block_gib * 2**30))
    uvicorn.run(make_app(engine, tokenizer, stop_ids, template, model_name=args.model, log=log,
                         max_queue=args.max_queue),
                host=args.host, port=args.port)


if __name__ == "__main__":
    main(arguments().parse_args())
