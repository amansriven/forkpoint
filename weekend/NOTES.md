# Notes from checking the harness on the Mac

## vLLM API check (2026-12-19, against docs.vllm.ai/en/stable)

- **`VLLM_BATCH_INVARIANT`**: still the switch, read as `bool(int(...))`, so `"0"`/`"1"` is right. **Use an H100 (ACES), not an A100 (Grace).** The env-var reference says invariant mode requires compute capability 9.0 or higher. The feature page says 8.0, but its tuned-matmul path lists only Ada, Hopper and Blackwell. On an A100, run C may be slower or less invariant than on an H100, which would skew criteria 1 and 2.
- **Metrics**: the counters are `vllm:num_preemptions`, `vllm:prefix_cache_hits` and `vllm:prefix_cache_queries`. `metric(m, "preempt")` matches only `num_preemptions`, because `read_metrics` keeps counters and gauges, and `request_num_preemptions` is a histogram. `"prefix_cache_hits"` also matches `vllm:external_prefix_cache_hits`, which is 0 without a KV connector, so the sum is unchanged.
- **`LLM.get_metrics()`** with `disable_log_stats=False`: matches the docs example.
- **`TokensPrompt`**: the docs list it under `vllm` and `vllm.inputs.llm`. Changed both imports to `from vllm import TokensPrompt`, which has been stable for many versions.
- **`SamplingParams(seed=...)`, `max_num_seqs`, `enable_prefix_caching`, `max_model_len`**: unchanged.
- **`num_gpu_blocks_override`**: not found in the docs search. It is a long-standing CacheConfig field, but the smoke test should confirm that run D's log shows 400 GPU blocks.
