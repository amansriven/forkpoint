"""Week 3: forking.

A session's cache outlives the call that built it, and forks share their
parent's blocks. Every check compares against a fresh engine given the same
tokens, strictly: the same tokens and bit-identical logits for each one. So a
branch sees only the text before its fork point, whatever its parent or its
siblings write afterwards, including into a block they share.

The storage exit test (20 branches of one long session hold the shared
prefix once, and none of them recompute it) runs at 2,000 tokens by default.
FORKPOINT_LONG=32000 runs it at the plan's 32,000; on a Mac's GPU in bfloat16
(FORKPOINT_TEST_DEVICE=mps FORKPOINT_TEST_DTYPE=bfloat16) that takes a few
minutes.
"""

import os
import random

import pytest
import torch

from forkpoint.model import Qwen3
from forkpoint.scheduler import Engine, SamplingParams

MODEL, REVISION = "Qwen/Qwen3-0.6B", "c1899de289a04d12100db370d81485cdf75e47ca"
BS = 16


@pytest.fixture(scope="module")
def model():
    from huggingface_hub import snapshot_download

    dtype = getattr(torch, os.environ.get("FORKPOINT_TEST_DTYPE", "float32"))
    device = os.environ.get("FORKPOINT_TEST_DEVICE", "cpu")
    return Qwen3.from_pretrained(snapshot_download(MODEL, revision=REVISION), dtype=dtype, device=device)


def engine(model, **kw):
    kw.setdefault("num_blocks", 1200)
    return Engine(model, block_size=BS, record_digests=True, **kw)


def fresh(model, tokens, params):
    """The reference: the same tokens in an engine of their own, no cache."""
    e = engine(model, num_blocks=max(1200, -(-(len(tokens) + params.max_new_tokens) // BS) + 2),
               max_batch_tokens=4096)
    r = e.add(tokens, params)
    e.run()
    return r.output, r.digests


def run(e, *reqs):
    e.run()
    return [(r.output, r.digests) for r in reqs]


GREEDY = SamplingParams(max_new_tokens=8)


def sampled(seed, n=8):
    return SamplingParams(max_new_tokens=n, temperature=0.8, top_k=50, top_p=0.9, seed=seed)


def rand_tokens(rng, n):
    return [rng.randrange(150_000) for _ in range(n)]


def test_cache_kept_between_calls(model):
    rng = random.Random(1)
    prompt = rand_tokens(rng, 200)
    e = engine(model)
    first = e.add(prompt, sampled(3), cache_key="s")
    e.run()
    assert "s" in e.cache and len(e.cache["s"].tokens) == len(first.tokens) - 1

    # Continue with a tool result appended: only the new tokens run.
    log = first.tokens + rand_tokens(rng, 21)
    second = e.add(log, sampled(3), cache_key="s")
    assert second.reused == len(first.tokens) - 1
    e.run()
    assert second.ran == len(log) - second.reused + len(second.output) - 1
    assert (second.output, second.digests) == fresh(model, log, sampled(3))
    e.pool.allocator.check(e.live_tables())


def test_edited_history_reuses_only_the_common_prefix(model):
    rng = random.Random(2)
    prompt = rand_tokens(rng, 100)
    e = engine(model)
    e.add(prompt, GREEDY, cache_key="s")
    e.run()
    edited = prompt[:37] + rand_tokens(rng, 5)  # change history from token 37 on
    r = e.add(edited, GREEDY, cache_key="s")
    assert r.reused == 37
    e.run()
    assert (r.output, r.digests) == fresh(model, edited, GREEDY)
    e.pool.allocator.check(e.live_tables())


@pytest.mark.parametrize("parent_first", [True, False])
def test_forks_match_fresh_runs(model, parent_first):
    """Branches at block boundaries, mid-block, inside the prompt and at the end,
    with and without new text, greedy and sampled, all running together. The
    parent keeps going too, writing into the block it shares with mid-block
    forks; with parent_first it does so before any branch runs."""
    rng = random.Random(3)
    prompt = rand_tokens(rng, 157)
    e = engine(model)
    parent = e.add(prompt, sampled(11, n=12), cache_key="parent")
    e.run()
    log = parent.tokens  # 169 tokens, 168 cached

    cuts = [1, 15, 16, 17, 64, 100, 156, 157, 160, 167, 168, 169]
    branches = []
    for i, at in enumerate(cuts):
        key = f"b{i}"
        shared = e.fork_cache("parent", key, at)
        assert shared == min(at, len(log) - 1)
        tail = rand_tokens(rng, i % 3 * 4)  # 0, 4 or 8 new tokens
        params = GREEDY if i % 2 else sampled(100 + i)
        branches.append((key, log[:at] + tail, params, shared))
    # Forking copies nothing: no new blocks until a branch writes.
    e.pool.allocator.check(e.live_tables())
    used_after_fork = e.pool.allocator.num_blocks - e.pool.allocator.num_free
    assert used_after_fork == -(-(len(log) - 1) // BS)

    more = log + rand_tokens(rng, 6)
    if parent_first:
        cont = e.add(more, sampled(11), cache_key="parent")
        (cont_out,) = run(e, cont)
    reqs = [e.add(tokens, params, cache_key=key) for key, tokens, params, _ in branches]
    if not parent_first:
        cont = e.add(more, sampled(11), cache_key="parent")
    got = run(e, *reqs)
    if not parent_first:
        cont_out = (cont.output, cont.digests)

    for (key, tokens, params, shared), r, out in zip(branches, reqs, got, strict=True):
        assert r.reused == min(shared, len(tokens) - 1), key
        assert out == fresh(model, tokens, params), f"branch {key} differs from a fresh run"
    assert cont_out == fresh(model, more, sampled(11)), "the parent was disturbed by its forks"
    e.pool.allocator.check(e.live_tables())


def test_fork_of_a_running_session(model):
    """Forking mid-generation shares what the parent has cached so far."""
    rng = random.Random(4)
    prompt = rand_tokens(rng, 40)
    e = engine(model)
    parent = e.add(prompt, GREEDY, cache_key="p")
    for _ in range(4):
        e.step()
    assert not parent.finished and parent.computed > len(prompt)
    shared = e.fork_cache("p", "c")
    assert shared == parent.computed
    branch_log = parent.tokens[:shared] + rand_tokens(rng, 3)
    e.run()
    r = e.add(branch_log, sampled(5), cache_key="c")
    e.run()
    assert (r.output, r.digests) == fresh(model, branch_log, sampled(5))
    assert (parent.output, parent.digests) == fresh(model, prompt, GREEDY)


def test_idle_caches_are_evicted_and_rebuilt(model):
    """A pool too small for every parked cache frees the idle ones (oldest
    first) before preempting anything, and a session whose cache was freed
    recomputes it from its log with the same result."""
    rng = random.Random(5)
    e = engine(model, num_blocks=30)
    logs = {}
    for i in range(6):  # 6 sessions of ~100 tokens: ~42 blocks parked if all kept
        r = e.add(rand_tokens(rng, 96), GREEDY, cache_key=i)
        e.run()
        logs[i] = r.tokens
    assert e.evictions > 0
    assert list(e.cache) == sorted(e.cache)  # the survivors are the newest
    for i in range(6):
        log = logs[i] + rand_tokens(rng, 3)
        r = e.add(log, sampled(i), cache_key=i)
        e.run()
        assert (r.output, r.digests) == fresh(model, log, sampled(i)), f"session {i}"
        e.pool.allocator.check(e.live_tables())


def test_twenty_branches_store_the_prefix_once(model):
    """Weeks 3 exit test: 20 branches from one long session store the shared
    prefix once, and none of them recompute any of it."""
    length = int(os.environ.get("FORKPOINT_LONG", "2000"))
    branches, new = 20, 8
    rng = random.Random(6)
    prompt = rand_tokens(rng, length)
    prefix_blocks = -(-length // BS)
    e = engine(model, num_blocks=prefix_blocks + branches * 4 + 8, max_batch_tokens=4096)
    parent = e.add(prompt, SamplingParams(max_new_tokens=1), cache_key="parent")
    e.run()
    assert parent.ran == length
    parent_blocks = list(e.cache["parent"].table.blocks)

    reqs = []
    for i in range(branches):
        e.fork_cache("parent", i)
        # Each branch: the same context plus a different "tool result".
        reqs.append(e.add(prompt + rand_tokens(rng, 5), sampled(i, n=new), cache_key=i))
    run_before = e.tokens_run
    e.run()

    # None of the shared context ran again: each branch ran its 5 new tokens
    # and fed back its own samples.
    assert e.tokens_run - run_before == branches * (5 + new - 1)
    assert all(r.reused == length for r in reqs)
    # The prefix's full blocks are the same physical blocks in every branch.
    full = length // BS
    for i in range(branches):
        assert e.cache[i].table.blocks[:full] == parent_blocks[:full]
    a = e.pool.allocator
    used = a.num_blocks - a.num_free
    own_per_branch = -(-(length % BS + 5 + new - 1) // BS)
    assert used <= prefix_blocks + branches * own_per_branch
    a.check(e.live_tables())
    print(f"\n{length}-token prefix: {used} blocks for 21 sessions "
          f"(the prefix alone is {prefix_blocks}; copies would take {21 * prefix_blocks})")

    # Spot-check two branches against fresh runs (each a full prefill).
    for i in (0, branches - 1):
        assert (reqs[i].output, reqs[i].digests) == fresh(model, reqs[i].prompt, sampled(i, n=new))
