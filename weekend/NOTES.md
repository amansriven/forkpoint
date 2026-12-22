# Notes from checking the harness on the Mac

## vLLM API check (2026-12-19, against docs.vllm.ai/en/stable)

- **`VLLM_BATCH_INVARIANT`**: still the switch, read as `bool(int(...))`, so `"0"`/`"1"` is right. The docs conflict on the GPU: the env-var reference says compute capability 9.0 or higher, the feature page says 8.0. The source says 8.0, so an A100 works; see "Running on Grace" below.
- **Metrics**: the counters are `vllm:num_preemptions`, `vllm:prefix_cache_hits` and `vllm:prefix_cache_queries`. `metric(m, "preempt")` matches only `num_preemptions`, because `read_metrics` keeps counters and gauges, and `request_num_preemptions` is a histogram. `"prefix_cache_hits"` also matches `vllm:external_prefix_cache_hits`, which is 0 without a KV connector, so the sum is unchanged.
- **`LLM.get_metrics()`** with `disable_log_stats=False`: matches the docs example.
- **`TokensPrompt`**: the docs list it under `vllm` and `vllm.inputs.llm`. Changed both imports to `from vllm import TokensPrompt`, which has been stable for many versions.
- **`SamplingParams(seed=...)`, `max_num_seqs`, `enable_prefix_caching`, `max_model_len`**: unchanged.
- **`num_gpu_blocks_override`**: not found in the docs search. It is a long-standing CacheConfig field, but the smoke test should confirm that run D's log shows 400 GPU blocks.

## LMCache check (2026-12-19, against LMCache's dev docs)

- **Connector**: `LMCacheMPConnector` with `kv_connector_module_path="lmcache.integration.vllm.lmcache_mp_connector"` and `kv_role="kv_both"` matches the docs. The module path is required on vLLM 0.20 or later. Without it, vLLM may silently fall back to its bundled connector, which speaks an older protocol. `lmcache.mp.host` and `lmcache.mp.port` are the right keys, and the default port is 5555.
- **Server flags**: `lmcache server --host --port --l1-size-gb --eviction-policy LRU --l2-adapter '<json>'` matches the docs.
- **Fixed: `"shared": true` added to the default fs L2 adapter in `run_e.sh`.** The docs list it as what enables persistence across restarts. Without it, the full-restart resume might not reload from disk. That would make the restart look slow and bias criterion 3 toward Go.
- **Caveat, not fixed**: after a server restart, the L2 files are probably still in the OS page cache, so the "disk" reload is faster than it would be after a real machine crash. That makes criterion 3 harder to pass, so it errs toward No-go. The fs adapter has a `"use_odirect": true` option to bypass the page cache. Try it through `LMCACHE_L2_ADAPTER` if you want the stricter measurement.
- **Smoke-test check**: `lmcache_server_restarted.log` should show L2 hits on the full-restart load.

## make_prompts.py dry run (2026-12-19, Mac, tokenizer and Dolly only)

- 200 prompts, 1,521 to 2,644 tokens (median 1,536). They all share the first 1,508 tokens: the 1,500-token system message plus template tokens, which is 94 full 16-token blocks for run D to hit.
- User parts after the prefix: median 28 tokens, 90th percentile 271, max 1,136, so all are under the 2,000 cap. Most prompts are short questions, so the work is dominated by the shared prefix and the up-to-512-token outputs.
- Long context: 31,839 tokens. It sits a little under 32,000 because truncating and re-encoding loses tokens, and that is within the script's tolerance of 500.
- Rerunning produces the same sha256 values: prompts.jsonl `a95c84fb…`, long_context.json `8feacf13…`. The cluster run should match unless the tokenizer or Dolly revision changed.
- Added an assert that all prompts share at least `SHARED_PREFIX_TOKENS` leading tokens, and the script now prints the shared prefix length.

## GPU-hours estimate (2026-12-19, one H100 80 GB, from the settings in common.py)

These are rough estimates from first principles, not measurements. The smoke test will give the real numbers.

- **Engine starts**: 9 in all (5 replay runs, then 4 in run E: local, store and two loads). Each one loads 16 GB of bf16 weights and builds CUDA graphs: about 2 to 3 minutes, or up to about 5 minutes on a first start before the compile cache is warm. That's **20 to 45 minutes**, and it doesn't shrink in the smoke test.
- **Output**: at most 200 prompts × 512 tokens, so 102,400 tokens per replay run. The prompts are about 1,536 tokens, so prefill is minor.
  - **A** (one at a time): decoding one sequence is memory-bound, about 16 GB / 3.35 TB/s ≈ 5 ms a token, or about 150 to 200 tokens/s. That's **about 10 minutes**.
  - **A_inv**: invariant kernels are slower, assumed 1.5 to 3 times. That's **15 to 30 minutes**.
  - **B, C, D** (32 at once): thousands of tokens/s, so a few minutes each. D also recomputes preempted requests. That's **5 to 10 minutes** for the three together.
- **Run E** apart from engine starts: six 32,000-token prefills of about 2 to 4 s each, plus the 30 s settle after storing. That's **2 to 3 minutes**.
- **Full run: about 1 to 1.5 GPU-hours.** The README's "4 to 6 hours" is conservative, and `--time=08:00:00` leaves plenty of margin.
- **Smoke run** (estimated for 8 prompts per replay run; now 32, see below; run E at full size): almost all engine starts, so **25 to 50 minutes**. `--time=01:00:00` could be tight on a first start with a cold compile cache. **Suggestion: submit the smoke test with `--time=01:30:00`.**
- If run A turns out much slower than 150 tokens/s, the full-run time scales with it. The smoke test's tokens/s in `A.json` shows this within minutes.

## Run D's cache: 400 blocks never preempted (smoke job 21014092, 2026-12-21)

- vLLM applied the setting ("Overriding num_gpu_blocks=9142 with num_gpu_blocks_override=400", "GPU KV cache size: 6,400 tokens"), yet `vllm:num_preemptions` stayed 0 over 32 prompts. In vLLM 0.33.0 that counter is incremented from the scheduler's preempted requests (`v1/metrics/loggers.py`), and `prefix_cache_hits` (46,624 = 31 × 1,504) came through the same path, so the reading is right: D really never ran out.
- The first 32 prompts take 94 shared blocks plus 237 of their own, 331 in all, leaving 69 for output. Outputs averaged 163 tokens, but requests finish at different times and free their blocks, so the estimate above (590 blocks at 128 tokens each) assumed more overlap than happens.
- The admission check (`scheduler_reserve_full_isl`, on by default) covers the prompt only, not the output, so a smaller cache still admits requests and then preempts them as they grow.
- Run D now gets 256 blocks: 4,096 tokens, exactly one `max_model_len` request. The longest request needs 198. 256 is below the 331 the first 32 prompts need, so the cache is full from the first step, and an output block that no finished request has freed has to come from preempting another request.
- **256 failed at startup** (job 21015099): "To serve at least one request with the model's max seq len (4096), 0.56 GiB KV cache is needed, which is larger than the available KV cache memory (0.56 GiB) ... estimated maximum model length is 4080", which is 255 blocks: vLLM keeps one block back. Run D now gets **260**, four blocks of margin; still far below the 331 needed at the start.
- The plan allowed this before any results: README step "lower the block count with `--small-cache-blocks`". No threshold changed.

## Smoke test size (2026-12-21, computed from data/prompts.jsonl)

- **Superseded (see below):** Run D's cache was 400 blocks. With the shared prefix stored once, the first 8 prompts need at most 392 blocks even if every output reaches 512 tokens, so an 8-prompt smoke test could never preempt. The first 32 need about 590 blocks at 128 output tokens each and 1,355 at 512. The smoke test now uses 32, which also tests the real batch size.
- The extra 24 prompts add at most 12,288 output tokens per run: about 1 to 1.5 minutes for A and 2 to 4 for A_inv at the speeds assumed above. `--time=01:30:00` still fits on an H100; for an A100 see below.
- `huggingface-cli` is gone from current `huggingface_hub` (checked on 2.8.0; vLLM 0.35.0 requires 2.0 or later). The download command is now `hf download`.

## Running on Grace (2026-12-21)

The available allocations are Grace and FASTER, not ACES, so the test moves from an H100 to an A100. This was decided before any results exist, and the thresholds are unchanged.

- **vLLM 0.35.0 supports invariant mode on an A100**, from reading the source, not from running it. `enable_batch_invariant_mode()` in `vllm/model_executor/determinism/batch_invariant.py` has a branch for compute capability 8.x that replaces mm, addmm, matmul and linear with Triton kernels. vLLM's determinism tests require "CUDA >= Ampere (SM80)".
- **Criterion 2 may lean toward Go.** The tuned matmul settings cover Ada, Hopper and Blackwell, so an A100 falls back to untuned defaults. Report the throughput cost as an A100 number. If the verdict depends on criterion 2 being close to 20%, say so in the write-up.
- **Criterion 1 is unaffected as a test**, but its result holds for the A100 only: the H100 uses different kernels.
- **Time**: these scale the H100 estimate by memory bandwidth (about 1.6 TB/s against 3.35), so expect about 100 tokens/s for A. The full run is then about 17 to 20 minutes for A, 25 to 60 for A_inv, 10 to 20 for B, C and D, and 20 to 45 for engine starts: **about 1.5 to 2.5 hours**. The smoke test is **35 to 75 minutes**, so it now asks for `--time=02:00:00`.
- **Memory**: a 40 GB A100 is enough. After 16 GB of weights, about 18 GB is left for the cache at vLLM's default 0.9 memory limit. The 32,000-token session takes 4.4 GiB, and 32 typical requests without prefix sharing take about 10 GiB.
- **Not checked**: Grace's glibc (`setup.sh` checks for 2.28+), its NVIDIA driver version against torch 2.14, and its GPU charge rate.

## Pinned versions (2026-12-21)

`setup.sh` now pins **vLLM 0.33.0 and LMCache 0.5.9**. Resolved for Linux and Python 3.12, but not yet run on a GPU.

- vLLM 0.34.0 and later need `opentelemetry-api>=1.45.1`, while LMCache 0.4.4 and later cap it at 1.40.0. An unpinned install on Grace therefore paired vLLM 0.35.0 with LMCache 0.4.3, which has no `lmcache_mp_connector` module and targets CUDA 12. Run E would have failed after all the replay runs.
- vLLM 0.33.0 is the newest version that resolves with LMCache 0.5.9. It pins torch 2.14.0, the version LMCache's `pyproject.toml` builds against. Its source has the same A100 branch for invariant mode as 0.35.0.
- vLLM needs llguidance 1.7.x, whose x86_64 wheel needs glibc 2.31. Grace has 2.28, so it builds from source with Rust. The first try filled the home folder's 10,000-file quota, so `setup.sh` and the job now keep caches on `$SCRATCH`, and the build is limited to 4 jobs because login nodes allow 8 cores.
- torch 2.14.0 here uses CUDA 13, which needs NVIDIA driver 580 or later. Preflight now checks that torch can use the GPU and that the LMCache connector imports.

## First run on a Grace A100 (2026-12-21)

- Node g079: A100-PCIE-40GB, driver 580.196.07. torch 2.14.0 (CUDA 13.0) sees the GPU, and vLLM 0.33.0 and the LMCache 0.5.9 connector both import.
- **Importing them from scratch took 13 min 27 s**, with only 31 s of CPU time. A second import in the same job hadn't finished after about 6 minutes. The job starts vLLM 9 times, so it now unpacks the environment from `env.tar` onto local disk first.
- Grace rejects jobs that don't set `--ntasks`.
- **FlashInfer's sampler is off** (`VLLM_USE_FLASHINFER_SAMPLER=0` in `run_all.sh`). The first smoke test (job 21013104) failed in vLLM's warm-up because FlashInfer compiles with `nvcc`, which the node lacks. In vLLM 0.33.0, `sample()` in `v1/worker/gpu/sample/sampler.py` skips that sampler for any batch with a per-request seed. All requests here are seeded, so results are unaffected.
- That same file samples from each request's seed and token position. This is what week 5's first item plans to build, so check how far vLLM's version already goes before writing one.

## Full run (job 21015797, node g062, 2026-12-21): what replay mismatches tell us

**Superseded in part by "Diagnosis" below:** the 38 C mismatches were a one-off of that job's C process, not an effect of what else was in the batch.

- Summary in `results/summary.md` on Grace, copied to `results-21015797/`. Verdict Go, 3 of 3; numbers in `plan.md`.
- Mismatches against the reference: B vs A 111/200 (normal kernels, expected); **C vs A_inv 38/200**; D vs A_inv 1/200 (prompt 133, also in C's list); A_inv vs A 107/200 (expected).
- Across jobs (smoke 21014092 on g060 vs full run on g062, first 32 prompts): A 0/32 differ, A_inv 0/32 differ, **C 7/32 differ** (4, 9, 11, 17, 23, 24, 27), and those 7 are exactly C's mismatches against A_inv in the full run. Smoke C matched A_inv on all 32.
- C's total output also changed between two full-run jobs with identical inputs: 37,636 tokens (job 21015099) and 37,650 (job 21015797). That job's C outputs were overwritten, so only the totals can be compared.
- So one request at a time is exact across processes and nodes, and 32 at once is not, with or without memory pressure. What changes the first 32 prompts' output between smoke and full run is what else is in the batch: in the full run, prompts 33–200 join as earlier ones finish, so their prefills share steps with the first 32's decodes. In D, the prefix cache shrinks those prefills to a few blocks, which may be why D mismatched less than C.
- Not yet known: whether the trigger is mixed prefill/decode steps, chunked prefill (C prefills up to 32 × ~1,536 tokens with no prefix cache), or something that varies between runs (the 37,636 vs 37,650 totals suggest scheduling or kernel choice is not fixed even with identical inputs). vLLM tunes invariant mode for Ada, Hopper and Blackwell, not the A100, so the result may also be A100-specific.
- On this A100, vLLM 0.33.0 caps a step at 8,192 tokens (the log's "compile range (1, 8192)"), so C splits its prompts into chunks; A_inv, one prompt of at most 2,644 tokens at a time, never does.
- **Next experiment: `diag.sh`** (about 25 min of GPU). Six variants of C, each changing one thing: two unchanged repeats (does C repeat itself?), waves of 32 (no prompt joins while others run, as in the smoke test), chunked prefill off, async scheduling off, and the prefix cache on. `diag_compare.py` compares each with the full run's A_inv and C.

## Diagnosis (diag.sh, job 21016264, 2026-12-22)

| Variant of C | Output tokens | vs A_inv | vs job 21015797's C |
|---|---|---|---|
| C_rep1, C_rep2 (unchanged) | 37,636 | 1 [133] | 37 |
| C_waves32 (no prompt joins mid-run) | 37,636 | 1 [133] | 37 |
| C_nochunk (chunked prefill off) | 37,636 | 1 [133] | 37 |
| C_sync (async scheduling off) | 37,636 | 1 [133] | 37 |
| C_prefix (prefix cache on) | 37,636 | 1 [133] | 37 |

- Every variant gives the same 37,636 tokens, and so did C in job 21015099 and D in job 21015797. Seven batched invariant runs over three jobs agree; job 21015797's C (37,650 tokens, 38 mismatches) is the only outlier.
- So the smoke-vs-full difference on prompts 4, 9, 11, 17, 23, 24 and 27 came from that one process, not from prompts joining the batch: C_waves32 reproduces the smoke test's conditions and matches the other variants.
- **Prompt 133 differs from A_inv in every batched invariant run** (all six variants, D, and the outlier); in D it first differs at token 108. None of chunking, overlapped scheduling, the prefix cache or memory pressure changes it. Some operation still depends on batch size. Next step: rerun prompt 133 at batch 1 and in its batch-32 group with logits saved around token 108, and compare layer by layer.
- **The outlier is not explained.** In the same job, D and A_inv were normal. Candidates: a kernel picked per process (Triton autotuning, cuBLAS heuristics), a torch.compile cache entry built differently, or the node (g062). Its log, compared with job 21016264's for run C (compile-cache hits vs fresh compiles, autotuning lines), is the cheapest first check. Measuring how often it happens needs repeated runs of C.
- **Log check (2026-12-22): no difference.** The outlier C and a normal one (C_rep1, job 21016264) both compiled from scratch in about 42 s, with nothing loaded from cache and no autotuning lines. Their compile-cache folders differ (`7e307935c2`, `097563f49d`; the smoke test's C used `00e72eefea`), so each job compiles anew, probably because the environment is staged to a new path (`/tmp/job.<id>/...`) every job. Same node and same job as a normal D and A_inv, so the node is a weaker suspect too. Still unexplained.
- Side effect: every engine start in every job recompiles (about 40 s each) and adds a folder under `$SCRATCH/cache/vllm/torch_compile_cache`. Staging to a fixed path would allow reuse, but then a stale cache could carry one run's kernels into another, which matters for a determinism test; leave it until that is understood.
- Throughput: C_prefix 665 tok/s vs C 442: the prefix cache alone makes invariant mode about as fast as B without it (669). C_waves32 is slower (241 tok/s) because each wave waits for its longest request.

