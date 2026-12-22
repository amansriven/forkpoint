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

The runner computes each request's numbers independently of the batch (see
forkpoint/runner.py), so none of this changes any output: chunked prefill,
other requests joining or leaving, and recompute after preemption all give the
tokens the request would get alone. Sampling draws its random number from the
request's seed and the token's position, never from shared state, so sampled
output is reproducible too.
"""

from __future__ import annotations

import hashlib
from collections import deque
from dataclasses import dataclass, field

import torch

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

    @property
    def tokens(self) -> list[int]:
        return self.prompt + self.output

    @property
    def finished(self) -> bool:
        return self.finish_reason is not None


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
                 max_batch_tokens: int = 2048, record_digests: bool = False, **runner_kw) -> None:
        self.pool = KVPool.for_model(model, num_blocks, block_size)
        self.runner = Runner(model, self.pool, **runner_kw)
        self.max_seqs, self.max_batch_tokens = max_seqs, max_batch_tokens
        self.record_digests = record_digests
        self.waiting: deque[Request] = deque()
        self.running: list[Request] = []  # admission order, oldest first
        self._next_id = 0
        self.steps = 0

    def add(self, prompt: list[int], params: SamplingParams = SamplingParams()) -> Request:
        if not prompt:
            raise ValueError("empty prompt")
        req = Request(self._next_id, list(prompt), params)
        self._next_id += 1
        self.waiting.append(req)
        return req

    @property
    def has_work(self) -> bool:
        return bool(self.waiting or self.running)

    def _preempt(self, req: Request) -> None:
        req.table.free()
        req.table, req.computed = None, 0
        req.preemptions += 1
        self.running.remove(req)
        self.waiting.appendleft(req)

    def _schedule(self) -> list[tuple[Request, int]]:
        budget = self.max_batch_tokens
        reserved = 0  # blocks the scheduled requests will take when the runner grows them
        batch: list[tuple[Request, int]] = []

        i = 0
        while i < len(self.running) and budget > 0:
            req = self.running[i]
            n = min(len(req.tokens) - req.computed, budget)
            need = req.table.blocks_needed(n)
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
            n = min(len(req.tokens), budget)
            table = self.pool.new_table()
            need = table.blocks_needed(n)
            if need > self.pool.allocator.num_free - reserved:
                if not self.running and not batch:
                    raise OutOfBlocks(f"request {req.id} doesn't fit in an empty pool")
                break
            self.waiting.popleft()
            req.table = table
            self.running.append(req)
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
                req.table.free()
                req.table = None
                self.running.remove(req)
        return out

    def run(self) -> None:
        while self.has_work:
            self.step()
