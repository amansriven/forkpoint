"""The model on the paged cache: same numbers as the contiguous cache, and
forks that continue exactly as a fresh run of the same tokens would.

Every comparison is exact (torch.equal), not within a tolerance: each side
makes the same sequence of forward calls, so any difference is a bug.
"""

import pytest
import torch

from forkpoint.kv import ContiguousKV, KVPool, PagedKV
from forkpoint.model import Qwen3

MODEL, REVISION = "Qwen/Qwen3-0.6B", "c1899de289a04d12100db370d81485cdf75e47ca"


@pytest.fixture(scope="module")
def model():
    from huggingface_hub import snapshot_download

    return Qwen3.from_pretrained(snapshot_download(MODEL, revision=REVISION), dtype=torch.float32)


def ids(n, seed):
    g = torch.Generator().manual_seed(seed)
    return torch.randint(0, 150_000, (n,), generator=g).tolist()


def run(model, kv, chunks, steps):
    """Feed each chunk of tokens in one pass, then decode greedily for steps.
    Returns (tokens decoded, logits after each pass), the last decoded token
    fed in too, so kv ends holding everything."""
    logits_seen = []
    for c in chunks:
        logits = model(torch.tensor(c), kv)
        logits_seen.append(logits)
    out = []
    for _ in range(steps):
        tok = int(logits.argmax())
        out.append(tok)
        logits = model(torch.tensor([tok]), kv)
        logits_seen.append(logits)
    return out, logits_seen


def same(a, b):
    return len(a) == len(b) and all(torch.equal(x, y) for x, y in zip(a, b, strict=True))


@pytest.mark.parametrize("block_size", [1, 7, 16])
def test_paged_equals_contiguous(model, block_size):
    pool = KVPool.for_model(model, num_blocks=200, block_size=block_size)
    prompt = ids(37, seed=1)
    kv = PagedKV(pool)
    full_paged = model(torch.tensor(prompt), kv, last_only=False)
    full_ref = model(torch.tensor(prompt), ContiguousKV(model.cfg.num_hidden_layers), last_only=False)
    assert torch.equal(full_paged, full_ref)
    kv.free()

    kv = PagedKV(pool)
    got = run(model, kv, [prompt], 20)
    want = run(model, ContiguousKV(model.cfg.num_hidden_layers), [prompt], 20)
    assert got[0] == want[0] and same(got[1], want[1])
    assert kv.length == 37 + 20 and len(kv.table.blocks) == -(-57 // block_size)
    kv.free()
    pool.allocator.check([])


def test_fork_mid_block(model):
    pool = KVPool.for_model(model, num_blocks=40, block_size=16)
    L = model.cfg.num_hidden_layers
    prompt = ids(37, seed=2)
    parent = PagedKV(pool)
    gen, _ = run(model, parent, [prompt], 10)  # parent holds prompt + gen: 47 tokens
    blocks_before = pool.allocator.num_free

    at = 37 + 4  # 41: inside the third block
    child = parent.fork(at)
    assert child.length == at  # nothing reprocessed
    assert pool.allocator.num_free == blocks_before  # and nothing copied yet
    pool.allocator.check([parent.table, child.table])

    # The child takes a different token at position 41, then decodes.
    x = (gen[4] + 1) % 150_000
    got_child = run(model, child, [[x]], 8)
    # Reference: a fresh cache fed the same calls the child's history saw.
    ref = ContiguousKV(L)
    model(torch.tensor(prompt), ref)
    for tok in gen[:4]:
        model(torch.tensor([tok]), ref)
    want_child = run(model, ref, [[x]], 8)
    assert got_child[0] == want_child[0] and same(got_child[1], want_child[1])

    # The parent, after the child's writes, still continues as if alone.
    ref = ContiguousKV(L)
    run(model, ref, [prompt], 10)
    tok = gen[-1]
    for _ in range(5):
        logits, logits_ref = model(torch.tensor([tok]), parent), model(torch.tensor([tok]), ref)
        assert torch.equal(logits, logits_ref)
        tok = int(logits.argmax())

    pool.allocator.check([parent.table, child.table])
    parent.free()
    child.free()
    assert pool.allocator.num_free == 40
    pool.allocator.check([])


def test_many_forks_share_the_prefix(model):
    """Four forks of a 64-token prefix add blocks only for what they write."""
    pool = KVPool.for_model(model, num_blocks=40, block_size=16)
    root = PagedKV(pool)
    model(torch.tensor(ids(64, seed=3)), root)  # 4 full blocks
    forks = [root.fork() for _ in range(4)]
    assert pool.allocator.num_free == 36
    outs = [run(model, f, [[100 + i]], 3)[0] for i, f in enumerate(forks)]
    assert pool.allocator.num_free == 36 - 4  # one new block each, none copied
    assert len({tuple(o) for o in outs}) > 1  # different first tokens lead somewhere different
    pool.allocator.check([root.table] + [f.table for f in forks])
    for f in forks + [root]:
        f.free()
    pool.allocator.check([])
