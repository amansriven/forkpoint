"""Weeks 1-2 exit test: 32 mixed-length requests at once all match their solo output.

"Match" is strict: the same tokens and, for every token, bit-identical logits
(compared by digest). Each batched variant changes how requests share the
engine: all at once with chunked prefill, a pool small enough to force
preemption and recompute, and requests arriving while others run.

Runs on the CPU in float32 by default. FORKPOINT_TEST_DEVICE=mps and
FORKPOINT_TEST_DTYPE=bfloat16 run it on a Mac's GPU, where matrix multiplies
do change with the number of rows (from 16 up in bfloat16), so only the
runner's fixed shapes keep the outputs equal.
"""

import os
import random

import pytest
import torch

from forkpoint.model import Qwen3
from forkpoint.scheduler import Engine, SamplingParams, _mix, sample

MODEL, REVISION = "Qwen/Qwen3-0.6B", "c1899de289a04d12100db370d81485cdf75e47ca"
N = 32


@pytest.fixture(scope="module")
def model():
    from huggingface_hub import snapshot_download

    dtype = getattr(torch, os.environ.get("FORKPOINT_TEST_DTYPE", "float32"))
    device = os.environ.get("FORKPOINT_TEST_DEVICE", "cpu")
    return Qwen3.from_pretrained(snapshot_download(MODEL, revision=REVISION), dtype=dtype, device=device)


@pytest.fixture(scope="module")
def requests():
    rng = random.Random(7)
    out = []
    for i in range(N):
        prompt = [rng.randrange(150_000) for _ in range(rng.randint(3, 300))]
        greedy = i % 2 == 0
        params = SamplingParams(max_new_tokens=rng.randint(4, 16),
                                temperature=0.0 if greedy else 0.8, top_k=0 if greedy else 50,
                                top_p=1.0 if greedy else 0.9, seed=1000 + i)
        out.append((prompt, params))
    return out


def engine(model, **kw):
    kw.setdefault("num_blocks", 1200)
    return Engine(model, record_digests=True, **kw)


@pytest.fixture(scope="module")
def solo(model, requests):
    """Each request alone in an engine of its own."""
    results = []
    for prompt, params in requests:
        e = engine(model)
        r = e.add(prompt, params)
        e.run()
        assert e.pool.allocator.num_free == e.pool.allocator.num_blocks
        results.append((r.output, r.digests))
    return results


def check(reqs, solo):
    for i, (r, (want_tokens, want_digests)) in enumerate(zip(reqs, solo, strict=True)):
        assert r.finished, f"request {i} didn't finish"
        assert r.output == want_tokens, f"request {i}: tokens differ"
        assert r.digests == want_digests, f"request {i}: logits differ"


def test_solo_runs_look_right(requests, solo):
    lengths = [len(p) for p, _ in requests]
    assert min(lengths) < 10 and max(lengths) > 250
    assert all(len(t) == p.max_new_tokens for (t, _), (_, p) in zip(solo, requests, strict=True))
    # Sampled requests don't just repeat the greedy choice.
    assert len({tuple(t) for t, _ in solo}) == N


def test_32_at_once_with_chunked_prefill(model, requests, solo):
    e = engine(model, max_seqs=32, max_batch_tokens=512)
    reqs = [e.add(p, s) for p, s in requests]
    e.run()
    check(reqs, solo)
    assert e.pool.allocator.num_free == e.pool.allocator.num_blocks


def test_preemption_and_recompute(model, requests, solo):
    # 40 blocks hold 640 tokens: the longest request (316) fits alone, but a few
    # requests part way through their prompts fill the pool.
    e = engine(model, num_blocks=40, max_seqs=32, max_batch_tokens=256)
    reqs = [e.add(p, s) for p, s in requests]
    e.run()
    check(reqs, solo)
    assert sum(r.preemptions for r in reqs) > 0, "the pool was big enough to never preempt"
    assert e.pool.allocator.num_free == e.pool.allocator.num_blocks


def test_requests_join_while_others_run(model, requests, solo):
    e = engine(model, max_seqs=12, max_batch_tokens=256)
    reqs, pending = [], list(requests)
    while pending or e.has_work:
        for _ in range(min(3, len(pending))):  # three new arrivals per step
            reqs.append(e.add(*pending.pop(0)))
        e.step()
    check(reqs, solo)


def test_stop_token_ends_a_request(model, requests, solo):
    prompt, params = requests[0]
    tokens, _ = solo[0]
    stop_at = tokens[2]
    e = engine(model)
    r = e.add(prompt, SamplingParams(max_new_tokens=params.max_new_tokens, stop_ids=frozenset({stop_at})))
    e.run()
    assert r.finish_reason == "stop" and r.output == tokens[: tokens.index(stop_at) + 1]


def test_sampling_depends_only_on_logits_seed_and_position():
    logits = torch.randn(1000, generator=torch.Generator().manual_seed(0))
    p = SamplingParams(temperature=0.9, top_p=0.95, seed=5)
    assert sample(logits, p, 10) == sample(logits.clone(), p, 10)
    draws = {sample(logits, p, pos) for pos in range(50)}
    assert len(draws) > 5  # different positions draw different numbers
    assert _mix(5, 10) != _mix(5, 11) and _mix(5, 10) != _mix(6, 10)
    assert sample(logits, SamplingParams(), 3) == int(logits.argmax())
