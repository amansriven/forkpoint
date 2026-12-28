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

- [x] Fork by copying the block table and raising reference counts
  - 2026-12-27: a session's cache now outlives the call that built it: when a request finishes, its blocks are parked under the session's id with the tokens they hold, and the next call runs only the tokens past the longest shared prefix (`Engine.fork_cache`, `forkpoint/scheduler.py`). Parked caches are disposable: when the pool is short, the least recently used are freed before anything is preempted, and a session whose cache is gone recomputes it from its log. API: `POST /sessions/{id}/fork`, `/append`, `DELETE /sessions/{id}`, `GET /stats`. Every fork test compares against a fresh engine given the same tokens, by tokens and bit-identical logits (`tests/test_fork.py`, `tests/test_server.py`).
- [x] Copy a partly filled block only when a branch first writes to it
  - 2026-12-27: forking copies no keys or values; a branch copies a shared, partly filled last block on its first write. Twelve branches cut at block boundaries, mid-block, inside the prompt and at the end, running alongside a parent that keeps writing into the blocks it shares, all match fresh runs, in either order. Disabling the copy makes a later branch read a block its sibling overwrote, and the test fails.
- [x] Connect Ledger: fork a failed run, change one tool result, compare outcomes
  - 2026-12-27: `POST /v1/chat/completions` (OpenAI-compatible, `forkpoint/openai_api.py`), where each completion is a session that starts from whichever cache shares the longest prefix with it. `examples/ledger_fork.py` records a refund agent with Ledger (`ledger-runtime` 0.2.1 from PyPI): the record wrongly says "delivered" and the agent denies; a live rerun of the model call with nothing changed is identical to the recording, reusing 210 prompt tokens; the fork with the record corrected refunds, reusing 188. Found on the way: Ledger replays a tool's dict result with its keys sorted, so an agent that serializes the dict as-is sends a different prompt on replay than live. The demo fixes its field order; worth fixing in Ledger.
- [x] **Exit test:** 20 branches from one 32,000-token session store the shared prefix once
  - 2026-12-27: passes (`tests/test_fork.py`, `FORKPOINT_LONG=32000`, Mac GPU in bfloat16): 21 sessions hold 2,020 blocks, against 2,000 for the prefix alone and 42,000 for copies. Every branch's full blocks are the parent's own, the branches ran 240 tokens in all (their own 12 each) and none of the 32,000 shared ones, and two branches checked against fresh 32,000-token runs match by tokens and bit-identical logits. 13.7 minutes, most of it the three full prefills. The default run uses 2,000 tokens.

### Week 4: durability

- [x] Log every token to disk before sending it to the client
  - 2026-12-28: `forkpoint/tokenlog.py`, on with `--data-dir`. One append-only file; the engine thread commits each step's tokens for all sessions as one checksummed frame with one sync, and every reply waits until the commit returns. Creates, forks, appends and deletes go through it too. A torn last frame is dropped whole; damage before a valid frame is refused, because cutting there would lose acknowledged tokens; a failed sync stops all acknowledgements until a restart. `tests/test_tokenlog.py` cuts and damages the log at every byte and interrupts recovery at every step. On this Mac (M6) `F_FULLFSYNC` takes 4.0 ms at the median and 6.9 ms at p99, and `os.fsync` 0.03 ms, because it stops at the drive's cache. `--sync full` is the default. Throughput without and with durability, on the GPU: 93.6 and 91.9 tokens/s at 32 sessions (-2%), 29.7 and 26.5 for one session (-11%). On the CPU the difference at 32 sessions is within noise. Replaying a log of a million tokens takes 0.14 s.
- [x] Write cache blocks to SSD in the background, with checksums
  - 2026-12-28: `forkpoint/blockstore.py`. One file per full block, named by a hash chain over its tokens that starts from the model, revision and dtype, and also the device, kernel sizes, torch and OS versions, since those change the bits too. The engine copies up to 8 blocks a step (0.3% of step time) and a writer thread does the rest; with the disk hung, steps go on, output is unchanged and memory stays bounded. Writes are paced at 400 MB/s: flat out, they raised the log's p99 sync from 5 to 35 ms. A block's bytes are the same from decode, one-pass prefill, 7-token chunks and a shared batch, on the CPU in float32 and the Mac's GPU in bfloat16 (`tests/test_blockstore.py`).
- [x] On restart, load saved blocks and recompute any that are missing
  - 2026-12-28: a request takes the blocks that exist, from the pool if another session holds them, else from disk, at most one step's worth at a time; from the first one that is missing or fails its checksum it computes as before. Tokens and logits are bit-identical to a fresh engine's, with blocks flipped, cut short, emptied, removed or swapped, and in a pool small enough to preempt. Branches restarted together load their shared prefix once. First token of an 8,000-token session on the GPU: 0.28 s cached, 0.47 s after a restart (0.92 GB loaded), 13.4 s recomputed. The server is ready in 1.0 s.
- [x] **Exit test:** 1,000 random `SIGKILL`s, zero acknowledged tokens lost
  - 2026-12-28: passes (`tests/test_durability.py`, `FORKPOINT_KILLS=1000`, 5 servers, Mac GPU in bfloat16, 12.2 minutes): 886 sessions received 39,052 tokens and lost none, and every token and logit digest matched a run that was never killed. 473 kills were at chosen points or during them (192 in a sync, 123 half way through a log write, 95 half way through a block file, 55 just after sending, 8 while cutting a torn log), the rest at random times, 83 of them before the server was ready. A SIGKILL keeps the page cache, so it can't show a missing sync; after 507 of the kills the harness (`tests/crash_harness.py`) also played a power cut, damaging the log past its last completed sync. It damaged 1,135 saved blocks too. Planted bugs are permanent tests: sending before the sync and skipping block checksums both fail the harness. A first run stopped at kill 813 on a false alarm in the harness: it expected a session to persist whose creation had been neither synced nor answered. It now checks that synced bytes never change. The default run is 20 kills on the CPU.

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

**Cache blocks go in plain files, not Talus.** A 16-token block is about 2.25 MiB, and an LSM tree would keep rewriting it during compaction. Each block is a file named by its contents' hash chain, so no index is needed: a session's tokens say which files it needs.

**Forks must never see discarded text.** A [2026 paper](https://arxiv.org/pdf/2608.15939) found that when a session keeps its old cache after a rollback, the model still acts on the deleted branch. This happened in 25 of 45 test cases, even through LangGraph's own time-travel feature. vLLM and SGLang avoid it by matching the cache to the request text. This design keeps session handles, so it needs an explicit test for the bug.

**Batch invariance by fixed shapes.** A kernel whose shape depends on the batch can round differently for the same row: on the Mac, a matrix multiply's row changes between 1 and 2 rows on the CPU, and from 16 rows in bfloat16 on the GPU. The runner pads token-wise work to fixed tiles and runs attention per query over fixed key tiles, so chunked prefill, batching and recompute after preemption can't change a token. The cost is padding: a lone decoding session still runs a 32-row tile.

Attention is the exception, because per-query tiles made a 32,000-token prefill take hours. It runs in float32, where on both the CPU and the Mac's GPU a row's result doesn't depend on the number of rows (from 2) or batches, so each session's queries share every key tile and sessions are stacked in the batch dimension. Two things still varied on the GPU and were replaced: a multiply by a transposed view (the key tile is now made contiguous first) and `torch.sum` over large tensors (now a fixed-order pairwise sum). The bit-exact tests on both devices are what show it holds; CUDA needs the same checks in weeks 5–6.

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
