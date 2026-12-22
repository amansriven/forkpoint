"""Replay runs A to D: generate the same 200 prompts under different settings.

    python weekend/run_replay.py --run A

Each run is its own process, because VLLM_BATCH_INVARIANT must be set before
vLLM is imported. Writes results/<run>.jsonl (the tokens) and
results/<run>.json (timing, counters, versions).

Batch-invariant kernels are different kernels, so they can change the output
even at batch size 1. Runs C and D are therefore compared with A_inv (batch
size 1, invariant mode on), not with A.
"""

import argparse
import os
import sys
import time

RUNS = {
    "A": dict(max_num_seqs=1, invariant=False, prefix_cache=False, small_cache=False,
              note="one at a time: reference for B"),
    "A_inv": dict(max_num_seqs=1, invariant=True, prefix_cache=False, small_cache=False,
                  note="one at a time, invariant mode on: reference for C and D"),
    "B": dict(max_num_seqs=32, invariant=False, prefix_cache=False, small_cache=False,
              note="32 at once, invariant mode off"),
    "C": dict(max_num_seqs=32, invariant=True, prefix_cache=False, small_cache=False,
              note="32 at once, invariant mode on"),
    "D": dict(max_num_seqs=32, invariant=True, prefix_cache=True, small_cache=True,
              note="run C plus prefix-cache hits and a cache small enough to force preemption"),
}

# Run D's KV cache, in 16-token blocks. vLLM keeps one block back, so 256
# held only 4,080 tokens and vLLM refused to start with max_model_len 4096;
# 260 leaves a few blocks of margin. The longest request here needs 198. The
# first 32 prompts need 331 blocks before any output, so the cache is full from
# the first step and output blocks have to come from preempting other requests.
# 400 left 69 blocks free, and the 2026-12-21 smoke run never preempted.
SMALL_CACHE_BLOCKS = 260


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True, choices=RUNS)
    ap.add_argument("--limit", type=int, help="first N prompts only, for a smoke test")
    ap.add_argument("--small-cache-blocks", type=int, default=SMALL_CACHE_BLOCKS)
    # Diagnostic variants of a run (diag.sh). Each writes <name>.jsonl instead
    # of <run>.jsonl, so the run it varies is not overwritten.
    ap.add_argument("--name", help="output name; defaults to the run's name")
    ap.add_argument("--prefix-cache", choices=["on", "off"], help="override the run's setting")
    ap.add_argument("--chunked-prefill", choices=["on", "off"],
                    help="off: whole prompts only, never split across steps")
    ap.add_argument("--async-scheduling", choices=["on", "off"],
                    help="off: schedule each step after the last one finishes")
    ap.add_argument("--waves", type=int,
                    help="submit the prompts N at a time, each wave finishing before the next")
    args = ap.parse_args()
    cfg = dict(RUNS[args.run])
    name = args.name or args.run
    if args.prefix_cache:
        cfg["prefix_cache"] = args.prefix_cache == "on"

    # Must happen before vLLM is imported.
    os.environ["VLLM_BATCH_INVARIANT"] = "1" if cfg["invariant"] else "0"

    from vllm import LLM
    from vllm import TokensPrompt

    from common import (
        MODEL, REPLAY_MAX_MODEL_LEN, RESULTS, environment, load_prompts, metric,
        read_metrics, sampling_params, write_json,
    )

    prompts = load_prompts()[: args.limit]
    engine_args = dict(
        model=MODEL,
        max_model_len=REPLAY_MAX_MODEL_LEN,
        max_num_seqs=cfg["max_num_seqs"],
        enable_prefix_caching=cfg["prefix_cache"],
        disable_log_stats=False,
    )
    if cfg["small_cache"]:
        engine_args["num_gpu_blocks_override"] = args.small_cache_blocks
    if args.chunked_prefill:
        engine_args["enable_chunked_prefill"] = args.chunked_prefill == "on"
    if args.async_scheduling:
        engine_args["async_scheduling"] = args.async_scheduling == "on"

    t0 = time.perf_counter()
    llm = LLM(**engine_args)
    boot_s = time.perf_counter() - t0

    inputs = [TokensPrompt(prompt_token_ids=p["prompt_token_ids"]) for p in prompts]
    params = [sampling_params(p["id"]) for p in prompts]

    wave = args.waves or len(inputs)
    t0 = time.perf_counter()
    outputs = []
    for s in range(0, len(inputs), wave):
        outputs += llm.generate(inputs[s:s + wave], params[s:s + wave])
    wall_s = time.perf_counter() - t0

    rows = []
    for p, out in zip(prompts, outputs):
        c = out.outputs[0]
        rows.append({"id": p["id"], "token_ids": list(c.token_ids), "finish_reason": c.finish_reason})

    metrics = read_metrics(llm)
    out_tokens = sum(len(r["token_ids"]) for r in rows)
    summary = {
        "run": args.run,
        "name": name,
        "waves": args.waves,
        **cfg,
        "engine_args": engine_args,
        "num_prompts": len(rows),
        "boot_s": boot_s,
        "wall_s": wall_s,
        "output_tokens": out_tokens,
        "tokens_per_s": out_tokens / wall_s,
        "preemptions": metric(metrics, "preempt"),
        "prefix_cache_hits": metric(metrics, "prefix_cache_hits"),
        "prefix_cache_queries": metric(metrics, "prefix_cache_queries"),
        "metrics": metrics,
        "env": environment(),
    }

    import json

    RESULTS.mkdir(parents=True, exist_ok=True)
    with (RESULTS / f"{name}.jsonl").open("w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    write_json(RESULTS / f"{name}.json", summary)

    print(f"{name}: {len(rows)} prompts, {out_tokens} tokens in {wall_s:.1f}s "
          f"({summary['tokens_per_s']:.0f} tok/s), preemptions={summary['preemptions']}, "
          f"prefix_cache_hits={summary['prefix_cache_hits']}")
    if name == "D" and not summary["preemptions"]:
        print("WARNING: run D saw no preemptions; lower --small-cache-blocks and rerun", file=sys.stderr)


if __name__ == "__main__":
    main()
