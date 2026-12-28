"""Saved cache blocks: the same bytes however they were computed, loaded ones as
good as recomputed ones bit for bit, damaged ones never used, and saving them
never in the way."""

import os
import random
import threading

import pytest
import torch

from forkpoint.blockstore import BlockStore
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


def engine(model, path=None, **kw):
    kw.setdefault("num_blocks", 300)
    store = BlockStore(path, {"model": MODEL}, write_rate=1e12) if path is not None else None
    return Engine(model, block_size=BS, record_digests=True, store=store, **kw)


def close(e):
    """What an idle server does: hand over the rest, write it, stop."""
    while e.save_blocks():
        pass
    e.pool.allocator.check(e.live_tables())
    e.store.close()


def go(e, tokens, params, key=None):
    r = e.add(tokens, params, cache_key=key)
    e.run()
    return r


def result(r):
    return r.output, r.digests


def sampled(seed, n=8):
    return SamplingParams(max_new_tokens=n, temperature=0.8, top_k=50, top_p=0.9, seed=seed)


def rand_tokens(rng, n):
    return [rng.randrange(150_000) for _ in range(n)]


def files(path):
    return {f.name: f.read_bytes() for f in path.iterdir()}


def test_block_bytes_dont_depend_on_how_they_were_computed(model, tmp_path):
    """Decoded a token at a time, prefilled in one pass, prefilled in odd chunks,
    and prefilled among other sessions: the same files with the same bytes."""
    rng = random.Random(1)
    e = engine(model, tmp_path / "decode")
    log = go(e, rand_tokens(rng, 5), sampled(1, n=60), "s").tokens
    close(e)
    want = files(tmp_path / "decode")
    assert len(want) == 4  # 64 of the 65 tokens are cached

    one = SamplingParams(max_new_tokens=1)
    e = engine(model, tmp_path / "prefill")
    go(e, log, one, "s")
    close(e)
    assert files(tmp_path / "prefill") == want

    e = engine(model, tmp_path / "chunks", max_batch_tokens=7)
    go(e, log, one, "s")
    close(e)
    assert files(tmp_path / "chunks") == want

    e = engine(model, tmp_path / "batch")
    for i in range(5):
        e.add(rand_tokens(rng, 20 + 9 * i), sampled(i), cache_key=i)
    go(e, log, one, "s")
    close(e)
    got = files(tmp_path / "batch")
    assert {n: got[n] for n in want} == want


def test_loaded_equals_recomputed(model, tmp_path):
    """After a restart a session loads its blocks and runs only the rest, with
    the tokens and logits of an engine that computed everything."""
    rng = random.Random(2)
    e = engine(model, tmp_path)
    log = go(e, rand_tokens(rng, 100), sampled(3, n=12), "s").tokens
    close(e)
    more = log + rand_tokens(rng, 5)  # 117 tokens, 111 of them cached before

    e = engine(model, tmp_path)
    r = go(e, more, sampled(3), "s")
    assert r.restored == 96 and r.ran == 117 - 96 + 7
    assert e.store.loaded == 6 and e.store.rejected == 0
    assert result(r) == result(go(engine(model), more, sampled(3)))
    close(e)

    # A prompt that ends exactly on a block still runs its last token.
    e = engine(model, tmp_path)
    r = go(e, log[:96], sampled(4))
    assert r.restored == 80
    assert result(r) == result(go(engine(model), log[:96], sampled(4)))
    close(e)


@pytest.mark.parametrize("damage", ["flip", "short", "empty", "missing", "swapped"])
def test_damaged_blocks_are_recomputed(model, tmp_path, damage):
    rng = random.Random(3)
    e = engine(model, tmp_path)
    log = go(e, rand_tokens(rng, 90), sampled(3, n=10), "s").tokens
    names = [e.pool.allocator.names[b].hex() + ".kv" for b in e.cache["s"].table.blocks[:6]]
    close(e)
    good = files(tmp_path)
    bad = tmp_path / names[3]
    data = bytearray(good[bad.name])
    if damage == "flip":
        data[len(data) // 2] ^= 1
        bad.write_bytes(data)
    elif damage == "short":
        bad.write_bytes(data[:-4096])
    elif damage == "empty":
        bad.write_bytes(b"")
    elif damage == "missing":
        bad.unlink()
    else:  # another block's file, whole and valid, under this name
        bad.write_bytes(good[names[4]])

    e = engine(model, tmp_path)
    r = go(e, log, sampled(5), "s")
    assert r.restored == 48  # the three blocks before it
    assert e.store.rejected == (damage != "missing")
    assert result(r) == result(go(engine(model), log, sampled(5)))
    close(e)
    after = files(tmp_path)  # and the block was computed and saved again
    assert {n: after[n] for n in good} == good


def test_forks_share_files_and_blocks(model, tmp_path):
    """Branches name the shared blocks alike, so there is one file for each, and
    after a restart one copy in the pool, even if they all start at once."""
    rng = random.Random(4)
    prompt = rand_tokens(rng, 160)
    tails = [rand_tokens(rng, 5) for _ in range(6)]
    e = engine(model, tmp_path)
    go(e, prompt, SamplingParams(max_new_tokens=1), "parent")
    for i in range(6):
        e.fork_cache("parent", i)
        e.add(prompt + tails[i], sampled(i, n=4), cache_key=i)
    e.run()
    close(e)
    assert len(files(tmp_path)) == 10

    e = engine(model, tmp_path)
    reqs = [e.add(prompt + t, sampled(i), cache_key=i) for i, t in enumerate(tails)]
    e.run()
    assert all(r.restored == 160 for r in reqs)
    assert e.store.loaded == 10
    a = e.pool.allocator
    assert a.num_blocks - a.num_free == 10 + 6  # each branch's own tokens fit in one block
    for r, t in zip(reqs, tails, strict=True):
        assert result(r) == result(go(engine(model), prompt + t, r.params))
    close(e)


def test_edited_history(model, tmp_path):
    """Cutting a session back inside a saved block and writing something else
    leaves no trace of the old text in the pool's names or the files."""
    rng = random.Random(5)
    log = rand_tokens(rng, 80)
    e = engine(model, tmp_path)
    go(e, log, sampled(1), "s")
    edited = log[:37] + rand_tokens(rng, 40)
    r = go(e, edited, sampled(1), "s")
    assert r.reused == 37
    assert result(r) == result(go(engine(model), edited, sampled(1)))
    r = go(e, log, sampled(2), "other")  # the original text, from the files
    assert result(r) == result(go(engine(model), log, sampled(2)))
    close(e)
    e = engine(model, tmp_path)
    r = go(e, edited, sampled(1), "s")
    assert r.restored == 64
    assert result(r) == result(go(engine(model), edited, sampled(1)))
    close(e)


def test_a_small_pool_and_restores(model, tmp_path):
    """Restoring under memory pressure, with preemption and eviction going on."""
    rng = random.Random(6)
    prompts = [rand_tokens(rng, 60 + 17 * i) for i in range(8)]
    e = engine(model, tmp_path)
    logs = [go(e, p, sampled(i), i).tokens for i, p in enumerate(prompts)]
    close(e)
    e = engine(model, tmp_path, num_blocks=26, max_batch_tokens=64)
    reqs = [e.add(log, sampled(i, n=20), cache_key=i) for i, log in enumerate(logs)]
    while e.has_work:
        e.step()
        e.pool.allocator.check(e.live_tables())
    assert e.evictions + sum(r.preemptions for r in reqs) > 0 and e.tokens_restored > 0
    for r in reqs:
        assert result(r) == result(go(engine(model), r.prompt, r.params)), r.id
    close(e)


def test_a_stuck_writer_never_blocks_a_step(model, tmp_path):
    """With the disk hung, steps go on and output is unchanged; nothing waits
    and memory is bounded. When it recovers, every block gets saved."""
    rng = random.Random(7)
    log = rand_tokens(rng, 200)
    e = engine(model, tmp_path)
    e.store.queue_bytes = 1  # room for one step's blocks only
    gate, write = threading.Event(), e.store._write

    def stuck(*a):
        gate.wait()
        return write(*a)

    e.store._write = stuck
    r = go(e, log, sampled(1), "s")
    assert result(r) == result(go(engine(model), log, sampled(1)))
    assert e.store.written == 0 and e.store._jobs.qsize() < e.saves_per_step
    assert e.save_blocks()  # still some to save
    gate.set()
    while e.save_blocks():
        pass
    close(e)
    assert len(files(tmp_path)) == 207 // BS


def test_a_failing_disk_loses_only_blocks(model, tmp_path):
    rng = random.Random(8)
    e = engine(model, tmp_path)

    def full(*a):
        raise OSError(28, "No space left on device")

    e.store._write = full
    log = rand_tokens(rng, 50)
    r = go(e, log, sampled(1), "s")
    assert result(r) == result(go(engine(model), log, sampled(1)))
    close(e)
    assert e.store.write_errors == 3 and files(tmp_path) == {}


def test_store_files(tmp_path):
    """Leftovers are cleaned up, the size limit holds, other setups see nothing."""
    s = BlockStore(tmp_path, {"dtype": "a"}, write_rate=1e12)
    names = [bytes([i]) * 32 for i in range(10)]
    for n in names:
        s.save(n, n * 100)
    s.close()
    (tmp_path / "half.tmp").write_bytes(b"x")
    size = (tmp_path / f"{names[0].hex()}.kv").stat().st_size
    s = BlockStore(tmp_path, {"dtype": "b"}, max_bytes=5 * size, write_rate=1e12)
    assert not (tmp_path / "half.tmp").exists()
    assert s.root != BlockStore(tmp_path / "x", {"dtype": "a"}).root
    assert bytes(s.load([names[0]])[0]) == names[0] * 100  # now the most recently used
    s.save(b"n" * 32, b"new")
    s.close()
    assert names[0] in s and b"n" * 32 in s and names[1] not in s
    assert s.stats()["bytes"] <= 5 * size
    assert len(list(tmp_path.glob("*.kv"))) == s.stats()["files"]
