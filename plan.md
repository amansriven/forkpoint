# forkpoint: build plan

## Goal

Build an LLM inference server where every generation is a saved session. You can return to any token, fork it, change one thing and continue, and the session survives a crash. Ledger is the first user.

The budget is one weekend test, then seven weeks at 10 to 12 hours a week. Nothing gets built until the weekend test passes.

**Done means all four of these hold:**

- Forking a 32,000-token session reprocesses none of the shared context.
- An unchanged fork produces the same tokens as the original, even under load.
- Killing the server loses no acknowledged tokens.
- Ledger can fork a failed agent run, change a tool result and compare the two outcomes.

**The pieces already exist separately.** vLLM has a beta [batch-invariant mode](https://docs.vllm.ai/en/latest/features/batch_invariance/), which makes output independent of what else is in the batch. An open [vLLM-Omni pull request](https://github.com/vllm-project/vllm-omni/pull/4909) adds copy-on-write forking for a diffusion cache. The claim to prove is that forking, durability and exact replay work together in one server built for debugging agents.

## Weekend test: go or no-go

Run vLLM as it ships and look for a gap worth filling. The harness is in [weekend/](weekend/README.md), and the thresholds below are locked in [weekend/thresholds.toml](weekend/thresholds.toml). Use Qwen3-8B on one A100 or H100, with fixed seeds and 200 prompts.

| Run | Setup | What it shows |
|---|---|---|
| A | One request at a time | The reference output |
| A_inv | One request at a time, invariant mode on | The reference for C and D: invariant kernels can change output even at batch size 1 |
| B | 32 at once, invariant mode off | How often normal serving diverges |
| C | 32 at once, invariant mode on | What the mode fixes, and its speed cost |
| D | Run C plus prefix-cache hits and a cache small enough to force preemption | Whether exactness holds under pressure; the vLLM docs don't say |
| E | Resume a 32,000-token context: cached, cold, and after a restart | What losing a session costs |

Record the share of replays that differ from their reference run, the position of the first different token, tokens per second, and time to first token.

**Go if at least two of these are true:**

- Run D has any mismatches against A_inv.
- Invariant mode costs more than 20% of throughput (C against B).
- Resuming after a restart takes at least 5 times as long as a cached resume, including with a disk-backed cache such as LMCache.

If fewer than two are true, stop and write up the measurements as a short post. The thresholds are judgment calls, so change them before you see results, not after.

**If the verdict is Go but run D is clean** (preemptions and prefix-cache hits above 0, no mismatches against A_inv), vLLM's replay already held up under pressure in this test. Exact replay then stops being a selling point: weeks 5–6 shrink to reusing vLLM's approach and passing the replay exit test, and the project leads with forking and durability. This rule was added on 2026-12-21, before any results.

### Result: Go, 3 of 3 (2026-12-21, Grace A100-PCIE-40GB, job 21015797)

| Criterion | Measured | Threshold |
|---|---|---|
| Run D has mismatches against A_inv | 1 of 200 (238 preemptions, 299,296 prefix-cache hits) | ≥ 1 |
| Invariant mode throughput cost, 1 − C/B | 0.337 (669 → 444 tok/s) | ≥ 0.20 |
| Full-restart resume / cached resume | 24.6 (1.663 s vs 0.068 s; cold prefill 4.173 s) | ≥ 5 |

The "Go but run D is clean" rule does not apply as written, but its premise needs care. D's one mismatch (prompt 133) is not caused by memory pressure: every batched invariant run differs from A_inv on prompt 133 and only there, with or without pressure, chunking, overlapped scheduling or the prefix cache (`weekend/diag.sh`, job 21016264). So the Go rests on criteria 2 and 3, which are enough on their own. What the test found about exact replay on this A100:

- **One reproducible gap:** prompt 133 comes out differently at batch size 32 than at batch size 1, every time, under every setting tried. Invariant mode leaves at least one operation that depends on batch size.
- **One rare one-off:** in job 21015797, run C differed from A_inv on 38 prompts instead of 1. Seven later runs of C with identical inputs, and D in the same job, gave the usual result, so something in that one process came out differently.

Exact replay stays a selling point, because stock vLLM does not deliver it here. Weeks 5–6 start from these two cases (details in `weekend/NOTES.md`, "Full run" and "Diagnosis").

## Milestones

The project is showable from the end of week 3.

### Weeks 1–2: core engine

- [x] Load Qwen3-0.6B in PyTorch and match HuggingFace greedy output token for token
  - 2026-12-22: `forkpoint/model.py`, checked by `tests/test_model_vs_hf.py`. In float32 on the CPU, prompt logits are bit-identical to HuggingFace's eager attention and greedy tokens match on 5 prompts of 4 to 424 tokens. bfloat16 also matched on all 5, on the CPU and on the Mac's GPU (MPS).
- [x] Write the block allocator with reference counts, and a block table per session
  - 2026-12-22: `forkpoint/kv.py`. A fork shares its parent's blocks and copies a shared, partly filled last block before writing to it. Growth is all or nothing, so a full pool leaves a session unchanged. On Qwen3-0.6B the paged cache gives bit-identical logits to a contiguous one at block sizes 1, 7 and 16, and a fork mid-block continues exactly as a fresh run of the same calls (`tests/test_kv.py`, `tests/test_paged_model.py`). Attention still runs one sequence at a time; batching comes with the scheduler.
- [x] Write the scheduler: requests join and leave the batch at every step
  - 2026-12-22: `forkpoint/scheduler.py` (token budget, chunked prefill, preemption with recompute, sampling seeded by request and position) on `forkpoint/runner.py`, which keeps every kernel's shape independent of the batch: token-wise work on fixed 32-row tiles, attention per query over fixed 128-key tiles with a float32 online softmax, rotary values from a table. The batched engine still gives HuggingFace's greedy tokens on step 1's prompts.
- [x] Add a streaming HTTP API
  - 2026-12-22: `forkpoint/server.py` (`python -m forkpoint.server`): `POST /sessions`, `POST /sessions/{id}/generate` streaming server-sent events, `GET /sessions/{id}`. A session is its token log; the engine thread appends each token before sending it, so a client that disconnects loses nothing. A session continued in two calls gives exactly the tokens of one longer call, and concurrent sessions match their solo output (`tests/test_server.py`). Each call recomputes the session's cache from the log; keeping it between calls comes with forking.
- [x] **Exit test:** 32 mixed-length requests at once all match their solo output on the test prompts
  - 2026-12-22: passes (`tests/test_scheduler.py`): 32 requests of 3 to 300 tokens, half greedy and half sampled, give the same tokens and bit-identical logits as alone, all at once with chunked prefill, under a 40-block pool that forces preemption, and arriving three per step. Passes on the CPU in float32 and on the Mac's GPU in bfloat16. Running the MLP on an unpadded batch makes it fail on both, by logits while the tokens still match.

### Week 3: forking (first showable version)

- [ ] Fork by copying the block table and raising reference counts
- [ ] Copy a partly filled block only when a branch first writes to it
- [ ] Connect Ledger: fork a failed run, change one tool result, compare outcomes
- [ ] **Exit test:** 20 branches from one 32,000-token session store the shared prefix once

### Week 4: durability

- [ ] Log every token to disk before sending it to the client
- [ ] Write cache blocks to SSD in the background, with checksums
- [ ] On restart, load saved blocks and recompute any that are missing
- [ ] **Exit test:** 1,000 random `SIGKILL`s, zero acknowledged tokens lost

### Weeks 5–6: exact replay

- [ ] Make sampling depend only on the session's seed and token position
- [ ] Swap in batch-invariant matrix multiply and attention, using vLLM's as the reference
- [ ] Make a block computed in one pass identical to one built token by token
- [ ] **Exit test:** 10,000 replays under load, zero mismatches

### Week 7: benchmarks and release

- [ ] Run the benchmarks on Qwen3-8B
- [ ] Write the README around one demo: rewinding a failed agent run
- [ ] Publish the design doc, raw results and a short write-up
- [ ] **Exit test:** one command reproduces every published number

## Design decisions

**The token log is the truth, and the cache is disposable.** Tokens are tiny, so each one can be safely on disk before the client sees it. Qwen3-8B's cache takes about 144 KiB per token, or 4.4 GiB for a 32,000-token session. Saving it in the background keeps generation fast, and a lost block can be recomputed from the log.

**Cache blocks go in plain append-only files, not Talus.** A 16-token block is about 2.25 MiB, and an LSM tree would keep rewriting it during compaction. Talus can hold the session index: which session owns which block, and where it sits on disk.

**Forks must never see discarded text.** A [2026 paper](https://arxiv.org/pdf/2608.15939) found that when a session keeps its old cache after a rollback, the model still acts on the deleted branch. This happened in 25 of 45 test cases, even through LangGraph's own time-travel feature. vLLM and SGLang avoid it by matching the cache to the request text. This design keeps session handles, so it needs an explicit test for the bug.

**Batch invariance by fixed shapes.** A kernel whose shape depends on the batch can round differently for the same row: on the Mac, a matrix multiply's row changes between 1 and 2 rows on the CPU, and from 16 rows in bfloat16 on the GPU. The runner pads token-wise work to fixed tiles and runs attention per query over fixed key tiles, so chunked prefill, batching and recompute after preemption can't change a token. The cost is padding: a lone decoding session still runs a 32-row tile.

**Python first.** Write the scheduler and cache manager in Python and PyTorch. Move a part to C++ only if profiling shows it is the bottleneck.

### API

| Call | What it does |
|---|---|
| `POST /sessions` | Start a session with a prompt, seed and sampling settings |
| `POST /sessions/{id}/generate` | Continue it and stream tokens |
| `POST /sessions/{id}/fork` | Branch at a token, with optional replacement text |
| `POST /sessions/{id}/replay` | Regenerate from a token and report the first mismatch |
| `GET /sessions/{id}/tree` | List its branches and where each one split |

## Benchmarks

Every number is measured against vLLM and SGLang on the same GPU, model and prompts, with their prefix caching turned on.

| Measure | Compared with | Target |
|---|---|---|
| Time to first token after forking at 32,000 tokens | vLLM and SGLang with the prefix cached | No slower |
| Resume time after a restart | vLLM cold, and vLLM with LMCache | Faster than both |
| Replay mismatches under load | vLLM with invariant mode on and off | 0 in 10,000 |
| Acknowledged tokens lost across 1,000 kills | None; a pass/fail check | 0 |
| Throughput at 32 concurrent requests | vLLM with invariant mode on | At least 50% |

The throughput target is low on purpose. A seven-week Python engine won't match vLLM, so report the gap and explain where it comes from.

## Scope and stop rules

**Leave out:** multiple GPUs, quantization, speculative decoding, swapping to CPU memory, a web interface, and any second model family.

| Risk | What to do |
|---|---|
| The core engine isn't correct by the end of week 2 | Stop. The rest depends on it |
| Exact replay still fails after week 6 | Guarantee it for one GPU type and fixed settings, and publish the remaining mismatch rate |
| GPU queues are long | Develop on Qwen3-0.6B on any free GPU; save H100 time for final runs |
| Someone ships the same thing first | Compare against it directly, then focus on the Ledger debugging use case |
