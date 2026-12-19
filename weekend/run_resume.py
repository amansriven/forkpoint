"""Run E: what it costs to resume a 32,000-token session.

Time to first token (TTFT) is measured as the wall time of a generate() call
with max_tokens=1 and nothing else running: prefill plus one decode step.

    python weekend/run_resume.py local
        One engine, no LMCache. Measures the cold TTFT (nothing cached), the
        cached TTFT (same prompt again, prefix cache hit), and engine boot time.
        A restart without LMCache costs boot time plus a cold prefill.

    python weekend/run_resume.py lmcache --phase store
    python weekend/run_resume.py lmcache --phase load --label engine_restart
        A fresh engine connected to an `lmcache server`. `store` sends the
        prompt once so LMCache keeps its cache; `load` starts a new engine and
        measures TTFT. run_e.sh calls `load` twice: once with the LMCache
        server still running, once after restarting it from its disk tier.
"""

import argparse
import statistics
import time

REPEATS = 3


def ttft(llm, ids) -> float:
    from vllm.inputs import TokensPrompt

    from common import sampling_params

    t0 = time.perf_counter()
    llm.generate([TokensPrompt(prompt_token_ids=ids)], sampling_params(0, max_tokens=1), use_tqdm=False)
    return time.perf_counter() - t0


def build(lmcache: bool, port: int):
    from vllm import LLM

    from common import MODEL, RESUME_MAX_MODEL_LEN

    kw = dict(model=MODEL, max_model_len=RESUME_MAX_MODEL_LEN, enable_prefix_caching=True,
              disable_log_stats=False)
    if lmcache:
        from vllm.config import KVTransferConfig

        kw["kv_transfer_config"] = KVTransferConfig(
            kv_connector="LMCacheMPConnector",
            kv_connector_module_path="lmcache.integration.vllm.lmcache_mp_connector",
            kv_role="kv_both",
            kv_connector_extra_config={"lmcache.mp.host": "127.0.0.1", "lmcache.mp.port": port},
        )
    t0 = time.perf_counter()
    llm = LLM(**kw)
    return llm, time.perf_counter() - t0


def warm_up(llm, ids) -> None:
    """One short request first, so kernel compilation isn't counted as resume
    time. Its tokens are reversed, so it shares no prefix with the real prompt."""
    ttft(llm, ids[::-1][:2048])


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="mode", required=True)
    sub.add_parser("local")
    lm = sub.add_parser("lmcache")
    lm.add_argument("--phase", choices=["store", "load"], required=True)
    lm.add_argument("--label", default="store")
    lm.add_argument("--port", type=int, default=5555)
    lm.add_argument("--settle-s", type=float, default=30.0,
                    help="wait after storing, so LMCache can finish writing")
    args = ap.parse_args()

    from common import RESULTS, environment, load_long_context, metric, read_metrics, write_json

    ids = load_long_context()

    if args.mode == "local":
        llm, boot_s = build(lmcache=False, port=0)
        warm_up(llm, ids)
        cold = [ttft(llm, ids)]                       # first request: nothing cached
        cached = [ttft(llm, ids) for _ in range(REPEATS)]
        for _ in range(REPEATS - 1):                  # more cold samples
            llm.reset_prefix_cache()
            cold.append(ttft(llm, ids))
        result = {
            "prompt_tokens": len(ids),
            "boot_s": boot_s,
            "cold_ttft_s": cold,
            "cached_ttft_s": cached,
            "cold_ttft_median_s": statistics.median(cold),
            "cached_ttft_median_s": statistics.median(cached),
            "env": environment(),
        }
        write_json(RESULTS / "E_local.json", result)
        print(f"E local: cold {result['cold_ttft_median_s']:.3f}s, "
              f"cached {result['cached_ttft_median_s']:.3f}s, boot {boot_s:.1f}s")
        return

    llm, boot_s = build(lmcache=True, port=args.port)
    warm_up(llm, ids)
    t = ttft(llm, ids)
    metrics = read_metrics(llm)
    result = {
        "phase": args.phase,
        "label": args.label,
        "prompt_tokens": len(ids),
        "boot_s": boot_s,
        "ttft_s": t,
        "external_prefix_cache_hits": metric(metrics, "external_prefix_cache_hits"),
        "metrics": metrics,
        "env": environment(),
    }
    if args.phase == "store":
        time.sleep(args.settle_s)
    write_json(RESULTS / f"E_lmcache_{args.label}.json", result)
    print(f"E lmcache {args.label}: ttft {t:.3f}s, boot {boot_s:.1f}s, "
          f"external cache hits {result['external_prefix_cache_hits']}")


if __name__ == "__main__":
    main()
