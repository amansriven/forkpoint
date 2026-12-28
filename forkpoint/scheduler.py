"""The scheduler: requests join and leave the batch at every step.

Each step builds one batch under two limits, a token budget and the free
blocks in the pool:

1. Running requests first, oldest first. Each feeds the tokens it hasn't yet
   run: one while decoding, or the next chunk of its prompt (prefill is cut
   into chunks to fit the budget). If the pool can't hold a request's new
   tokens, the newest running request is preempted: its blocks are freed and
   it goes back to the front of the queue, keeping the tokens it has made.
   When it is admitted again it recomputes them.
2. Then waiting requests, first come first served, while there is budget,
   room in the pool and a free seat (max_seqs).

A request can carry a cache key (the server uses the session id). When it
finishes, its blocks are parked under that key instead of freed, with the
tokens they hold, and the next request with the same key starts from them and
runs only the tokens past the longest shared prefix. fork_cache() gives a new
key a table that shares a prefix of another key's blocks, so branches of one
session store their common context once. Parked caches are disposable: when
the pool is short, the least recently used are freed before any running
request is preempted, and a request whose cache is gone recomputes it.

With a block store (forkpoint/blockstore.py), each block is named when it
fills up, and a copy is handed to the store's writer thread, a few per step so
that no step waits for it. A request that is about to run tokens whose blocks
already exist takes them instead: from the pool if another session holds the
same block, else from disk. A block that is missing or damaged ends that, and
the request computes from there on as usual.

The runner computes each request's numbers independently of the batch (see
forkpoint/runner.py), so none of this changes any output: chunked prefill,
other requests joining or leaving, and recompute after preemption all give the
tokens the request would get alone. Sampling draws its random number from the
request's seed and the token's position, never from shared state, so sampled
output is reproducible too.
"""

from __future__ import annotations

import hashlib
from collections import OrderedDict, deque
from collections.abc import Hashable
from dataclasses import dataclass, field

import torch

from forkpoint.blockstore import BlockStore, next_name
from forkpoint.kv import BlockTable, KVPool, OutOfBlocks
from forkpoint.model import Qwen3
from forkpoint.runner import Runner, Work


@dataclass(frozen=True)
class SamplingParams:
    max_new_tokens: int = 256
    temperature: float = 0.0  # 0 means greedy
    top_k: int = 0            # 0 means no limit
    top_p: float = 1.0
    seed: int = 0
    stop_ids: frozenset[int] = frozenset()


@dataclass
class Request:
    id: int
    prompt: list[int]
    params: SamplingParams
    output: list[int] = field(default_factory=list)
    table: BlockTable | None = None
    computed: int = 0         # tokens of prompt + output whose keys/values are cached
    finish_reason: str | None = None
    preemptions: int = 0
    digests: list[str] = field(default_factory=list)  # one per sampled token, if recorded
    cache_key: Hashable | None = None
    reused: int = 0           # tokens whose keys/values came from a parked cache
    ran: int = 0              # tokens this request put through the model
    restored: int = 0         # tokens whose keys/values came from the block store
    restore: list[bytes] = field(default_factory=list)  # names of the next blocks to take

    @property
    def tokens(self) -> list[int]:
        return self.prompt + self.output

    @property
    def finished(self) -> bool:
        return self.finish_reason is not None


@dataclass
class Cached:
    """A parked cache: a table and the tokens its blocks hold."""
    table: BlockTable
    tokens: list[int]


def common_prefix(a: list[int], b: list[int]) -> int:
    n = 0
    for x, y in zip(a, b, strict=False):
        if x != y:
            break
        n += 1
    return n


def _mix(seed: int, position: int) -> int:
    """splitmix64 of (seed, position): the random stream for one token."""
    z = (seed * 0x9E3779B97F4A7C15 + position + 1) & 0xFFFFFFFFFFFFFFFF
    z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & 0xFFFFFFFFFFFFFFFF
    z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & 0xFFFFFFFFFFFFFFFF
    return (z ^ (z >> 31)) & 0x7FFFFFFFFFFFFFFF


def sample(logits: torch.Tensor, p: SamplingParams, position: int) -> int:
    """Pick the token at `position` from float32 logits [vocab]. Depends only on
    the logits, the settings and the position."""
    if p.temperature == 0:
        return int(logits.argmax())
    x = (logits / p.temperature).cpu()
    probs, order = torch.sort(torch.softmax(x, dim=-1), descending=True, stable=True)
    if p.top_k:
        probs = probs[: p.top_k]
    if p.top_p < 1.0:
        cum = torch.cumsum(probs, dim=0)
        keep = int((cum < p.top_p).sum()) + 1  # the smallest set reaching top_p
        probs = probs[:keep]
    cdf = torch.cumsum(probs.double(), dim=0)
    u = torch.rand(1, generator=torch.Generator().manual_seed(_mix(p.seed, position)),
                   dtype=torch.float64) * cdf[-1]
    i = min(int(torch.searchsorted(cdf, u)), len(probs) - 1)
    return int(order[i])


class Engine:
    def __init__(self, model: Qwen3, num_blocks: int, block_size: int = 16, max_seqs: int = 32,
                 max_batch_tokens: int = 2048, record_digests: bool = False,
                 store: BlockStore | None = None, saves_per_step: int = 8, **runner_kw) -> None:
        self.pool = KVPool.for_model(model, num_blocks, block_size)
        self.runner = Runner(model, self.pool, **runner_kw)
        self.max_seqs, self.max_batch_tokens = max_seqs, max_batch_tokens
        self.record_digests = record_digests
        self.store, self.saves_per_step = store, saves_per_step
        self.waiting: deque[Request] = deque()
        self.running: list[Request] = []  # admission order, oldest first
        self.cache: OrderedDict[Hashable, Cached] = OrderedDict()  # least recently used first
        self._next_id = 0
        self.steps = 0
        self.tokens_run = 0   # tokens put through the model, over all requests
        self.tokens_restored = 0  # tokens whose cache was taken from a saved or shared block
        self.evictions = 0    # parked caches freed to make room

    def add(self, prompt: list[int], params: SamplingParams = SamplingParams(),
            cache_key: Hashable | None = None) -> Request:
        """Queue a request. With a cache_key, start from the cache parked under
        it (keeping the part that matches the prompt) and park the request's
        own cache under it when it finishes."""
        if not prompt:
            raise ValueError("empty prompt")
        if cache_key is not None and self._request_with_key(cache_key) is not None:
            raise ValueError(f"a request with cache key {cache_key!r} is already queued")
        req = Request(self._next_id, list(prompt), params, cache_key=cache_key)
        self._next_id += 1
        c = self.cache.pop(cache_key, None) if cache_key is not None else None
        if c is not None:
            # The last prompt token always runs: its logits pick the next token.
            n = min(common_prefix(c.tokens, req.prompt), len(req.prompt) - 1)
            c.table.truncate(n)
            req.table, req.computed, req.reused = c.table, n, n
        self.waiting.append(req)
        return req

    def _request_with_key(self, key: Hashable) -> Request | None:
        for r in (*self.running, *self.waiting):
            if r.cache_key == key:
                return r
        return None

    def cached_tokens(self, key: Hashable) -> list[int]:
        """The tokens whose keys/values are held under key, parked or in use."""
        if key in self.cache:
            return self.cache[key].tokens
        r = self._request_with_key(key)
        if r is None or r.table is None:
            return []
        return r.tokens[: r.computed]

    def fork_cache(self, src: Hashable, dst: Hashable, num_tokens: int | None = None) -> int:
        """Park, under dst, a table sharing the first num_tokens (default all)
        of src's cached tokens. No keys or values are copied; a partly filled
        last block is copied only when a branch first writes to it. Returns the
        number of tokens shared (fewer if src's cache holds fewer)."""
        if dst == src or self._request_with_key(dst) is not None:
            raise ValueError(f"cache key {dst!r} is in use")
        if src in self.cache:
            table, tokens = self.cache[src].table, self.cache[src].tokens
            self.cache.move_to_end(src)
        else:
            r = self._request_with_key(src)
            table, tokens = (r.table, r.tokens[: r.computed]) if r and r.table else (None, [])
        n = len(tokens) if num_tokens is None else min(num_tokens, len(tokens))
        self.drop_cache(dst)
        child = table.fork(n) if table is not None else self.pool.new_table()
        self.cache[dst] = Cached(child, list(tokens[: child.num_tokens]))
        return child.num_tokens

    def longest_prefix(self, tokens: list[int]) -> tuple[Hashable | None, int]:
        """The cache key, parked or in use, whose cached tokens share the longest
        prefix with tokens, and that prefix's length."""
        best, n = None, 0
        for key, c in self.cache.items():
            m = common_prefix(c.tokens, tokens)
            if m > n:
                best, n = key, m
        for r in (*self.running, *self.waiting):
            if r.cache_key is not None and r.table is not None:
                m = common_prefix(r.tokens[: r.computed], tokens)
                if m > n:
                    best, n = r.cache_key, m
        return best, n

    def cancel(self, key: Hashable) -> Request | None:
        """Stop the queued or running request with this cache key, keeping
        what it has cached. Returns it, or None if there is none."""
        r = self._request_with_key(key)
        if r is None:
            return None
        (self.running if r in self.running else self.waiting).remove(r)
        r.finish_reason = "cancelled"
        self._retire(r)
        return r

    def _retire(self, req: Request) -> None:
        """Park a finished request's cache under its key, or free it."""
        if req.table is not None:
            if req.cache_key is not None:
                self.cache[req.cache_key] = Cached(req.table, req.tokens[: req.computed])
            else:
                req.table.free()
        req.table = None

    def drop_cache(self, key: Hashable) -> None:
        c = self.cache.pop(key, None)
        if c is not None:
            c.table.free()

    def live_tables(self) -> list[BlockTable]:
        """Every table holding blocks: running, waiting and parked."""
        reqs = [r.table for r in (*self.running, *self.waiting) if r.table is not None]
        return reqs + [c.table for c in self.cache.values()]

    def _room(self, need: int, reserved: int, keep: Request) -> bool:
        """Free parked caches (least recently used first), then the caches of
        waiting requests, until need blocks are free. True if they are."""
        def short() -> bool:
            return need > self.pool.allocator.num_free - reserved
        while short() and self.cache:
            _, c = self.cache.popitem(last=False)
            c.table.free()
            self.evictions += 1
        for r in reversed(self.waiting):
            if not short():
                break
            if r is not keep and r.table is not None:
                r.table.free()
                r.table, r.computed, r.reused = None, 0, 0
        return not short()

    def _name_blocks(self, table: BlockTable, tokens: list[int]) -> None:
        """Name the blocks that tokens, all of them cached, have filled."""
        bs, names = self.pool.block_size, self.pool.allocator.names
        while table.named < len(tokens) // bs:
            i = table.named
            prev = names[table.blocks[i - 1]] if i else self.store.root
            self.pool.allocator.set_name(
                table.blocks[i], next_name(prev, tokens[i * bs: (i + 1) * bs]))
            table.named += 1

    def save_blocks(self) -> bool:
        """Hand the store copies of up to saves_per_step unsaved full blocks,
        without ever waiting for it. Returns whether there are more."""
        if self.store is None:
            return False
        names, take = self.pool.allocator.names, {}
        limit = self.saves_per_step if self.store.has_room() else 0
        tables = self.live_tables()
        for t in tables:
            while t.saved < t.named:
                block = t.blocks[t.saved]
                if names[block] not in self.store and names[block] not in take:
                    if len(take) == limit:
                        break
                    take[names[block]] = block
                t.saved += 1
        if take:
            for name, data in zip(take, self.pool.read_blocks(list(take.values())), strict=True):
                self.store.save(name, data)
        return any(t.saved < t.named for t in tables)

    def _find_blocks(self, req: Request, table: BlockTable) -> None:
        """List the blocks the request can take instead of computing them: the
        unbroken run that exists from where its cache ends."""
        req.restore = []
        if self.store is None:
            return
        a, bs, tokens = self.pool.allocator, self.pool.block_size, req.tokens
        name = a.names[table.blocks[table.named - 1]] if table.named else self.store.root
        # The last token always runs: its logits pick the next one.
        for i in range(table.named, (len(tokens) - 1) // bs):
            name = next_name(name, tokens[i * bs: (i + 1) * bs])
            if name not in a.by_name and name not in self.store:
                break
            req.restore.append(name)

    def _restore(self, req: Request) -> None:
        """Take the request's next blocks, at most one step's worth of tokens."""
        a, bs, table = self.pool.allocator, self.pool.block_size, req.table
        names = req.restore[: max(1, self.max_batch_tokens // bs)]
        wanted = [n for n in names if n not in a.by_name]
        data = dict(zip(wanted, self.store.load(wanted), strict=True))
        filled: dict[int, bytearray] = {}
        for name in names:
            block = a.by_name.get(name)
            if block is not None:
                a.incref(block)
            elif name not in data:
                break  # the session holding it was evicted just now: read it next step
            elif data[name] is None or not self._room(1, 0, req):
                req.restore = []  # compute from here on
                break
            else:
                block = a.allocate()
                a.set_name(block, name)
                filled[block] = data[name]
            if table.num_tokens % bs:  # a partial copy of this very block
                table.truncate(table.num_tokens // bs * bs)
            table.append_full(block)
            req.restore.pop(0)
        if filled:
            self.pool.write_blocks(list(filled), list(filled.values()))
        gained = table.num_tokens - req.computed
        req.computed = table.num_tokens
        req.restored += gained
        self.tokens_restored += gained

    @property
    def has_work(self) -> bool:
        return bool(self.waiting or self.running)

    def _preempt(self, req: Request) -> None:
        req.table.free()
        req.table, req.computed, req.restore = None, 0, []
        req.preemptions += 1
        self.running.remove(req)
        self.waiting.appendleft(req)

    def _schedule(self) -> list[tuple[Request, int]]:
        budget = self.max_batch_tokens
        reserved = 0  # blocks the scheduled requests will take when the runner grows them
        batch: list[tuple[Request, int]] = []

        # Before anything is scheduled: sharing a block can make its holder
        # need one more, for a copy on write.
        for req in self.running:
            if req.restore:
                self._restore(req)

        i = 0
        while i < len(self.running) and budget > 0:
            req = self.running[i]
            if req.restore:  # more next step; the others go on meanwhile
                i += 1
                continue
            n = min(len(req.tokens) - req.computed, budget)
            need = req.table.blocks_needed(n)
            self._room(need, reserved, req)
            while need > self.pool.allocator.num_free - reserved:
                victim = self.running[-1]
                if victim is req:
                    break
                self._preempt(victim)
            if need > self.pool.allocator.num_free - reserved:
                if not batch and len(self.running) == 1:
                    raise OutOfBlocks(f"request {req.id} needs more blocks than the pool has")
                self._preempt(req)
                break
            batch.append((req, n))
            reserved += need
            budget -= n
            i += 1

        while self.waiting and budget > 0 and len(self.running) < self.max_seqs:
            req = self.waiting[0]
            n = min(len(req.tokens) - req.computed, budget)
            table = req.table if req.table is not None else self.pool.new_table()
            self._find_blocks(req, table)
            need = 1 if req.restore else table.blocks_needed(n)
            if not self._room(need, reserved, req):
                if not self.running and not batch:
                    raise OutOfBlocks(f"request {req.id} doesn't fit in an empty pool")
                break
            self.waiting.popleft()
            req.table = table
            self.running.append(req)
            if req.restore:
                continue  # it takes its blocks from the next step on
            batch.append((req, n))
            reserved += need
            budget -= n
        return batch

    def step(self) -> list[Request]:
        """Run one batch. Returns the requests that got a new token."""
        batch = self._schedule()
        if not batch:
            return []
        works = [Work(r.table, r.tokens[r.computed: r.computed + n], r.computed + n == len(r.tokens))
                 for r, n in batch]
        logits = self.runner.forward(works)
        self.steps += 1
        out = []
        for (req, n), lg in zip(batch, logits, strict=True):
            req.computed += n
            req.ran += n
            self.tokens_run += n
            if self.store is not None:
                self._name_blocks(req.table, req.tokens[: req.computed])
            if lg is None:
                continue
            position = len(req.tokens)
            if self.record_digests:
                req.digests.append(hashlib.sha1(lg.cpu().numpy().tobytes()).hexdigest()[:16])
            tok = sample(lg, req.params, position)
            req.output.append(tok)
            out.append(req)
            if tok in req.params.stop_ids:
                req.finish_reason = "stop"
            elif len(req.output) >= req.params.max_new_tokens:
                req.finish_reason = "length"
            if req.finished:
                self.running.remove(req)
                self._retire(req)
        self.save_blocks()
        return out

    def abort_all(self) -> list[Request]:
        """Drop every queued and running request and every parked cache (after
        a failed step). Returns the requests dropped."""
        dropped = [*self.running, *self.waiting]
        for r in dropped:
            if r.table is not None:
                r.table.free()
                r.table = None
        self.running.clear()
        self.waiting.clear()
        for key in list(self.cache):
            self.drop_cache(key)
        return dropped

    def run(self) -> None:
        while self.has_work:
            self.step()
