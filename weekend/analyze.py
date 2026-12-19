"""Compare the runs, apply thresholds.toml and write results/summary.md.

    python weekend/analyze.py [--results DIR]

The verdict is Go, No-go, or Undecided. Undecided means a criterion couldn't
be measured (a missing run, run D with no preemption, LMCache that never
reloaded) and measuring it could still change the answer.
"""

import argparse
import json
import statistics
import tomllib
from pathlib import Path

HERE = Path(__file__).resolve().parent

PAIRS = [  # (run, reference, why)
    ("B", "A", "batching with normal kernels"),
    ("C", "A_inv", "batching with invariant kernels"),
    ("D", "A_inv", "invariant kernels + prefix cache + preemption"),
    ("A_inv", "A", "invariant kernels against normal ones, batch size 1 (expected to differ)"),
]


def load_tokens(path: Path) -> dict[int, list[int]]:
    with path.open() as f:
        return {r["id"]: r["token_ids"] for r in map(json.loads, f)}


def load_json(path: Path):
    return json.loads(path.read_text()) if path.exists() else None


def first_diff(a: list[int], b: list[int]) -> int | None:
    """Index of the first differing token, or None if identical."""
    for i, (x, y) in enumerate(zip(a, b)):
        if x != y:
            return i
    return None if len(a) == len(b) else min(len(a), len(b))


def compare(run: dict[int, list[int]], ref: dict[int, list[int]]) -> dict:
    ids = sorted(set(run) & set(ref))
    diffs = [d for i in ids if (d := first_diff(run[i], ref[i])) is not None]
    return {
        "prompts": len(ids),
        "mismatches": len(diffs),
        "mismatch_share": len(diffs) / len(ids) if ids else None,
        "first_diff_min": min(diffs) if diffs else None,
        "first_diff_median": statistics.median(diffs) if diffs else None,
    }


def criterion(name: str, value, threshold, holds: bool | None, note: str = "") -> dict:
    """holds is True, False, or None when it couldn't be measured."""
    return {"name": name, "value": value, "threshold": threshold, "holds": holds, "note": note}


def evaluate(results: Path, th: dict) -> dict:
    runs = {n: load_tokens(results / f"{n}.jsonl") for n in ("A", "A_inv", "B", "C", "D")
            if (results / f"{n}.jsonl").exists()}
    meta = {n: load_json(results / f"{n}.json") for n in runs}

    comparisons = {}
    for run, ref, why in PAIRS:
        if run in runs and ref in runs:
            comparisons[f"{run} vs {ref}"] = {"why": why, **compare(runs[run], runs[ref])}

    crits = []

    # 1. Run D mismatches
    d = comparisons.get("D vs A_inv")
    if d is None:
        crits.append(criterion("Run D has mismatches", None, th["d_mismatches_min"], None, "run D or A_inv missing"))
    else:
        pre = (meta["D"] or {}).get("preemptions")
        hits = (meta["D"] or {}).get("prefix_cache_hits")
        valid = bool(pre) and bool(hits)
        holds = d["mismatches"] >= th["d_mismatches_min"]
        note = f"preemptions={pre}, prefix_cache_hits={hits}"
        if not valid and not holds:
            holds, note = None, note + "; no pressure was applied, so a clean result proves nothing"
        crits.append(criterion("Run D has mismatches", d["mismatches"], th["d_mismatches_min"], holds, note))

    # 2. Invariant-mode throughput cost
    if meta.get("B") and meta.get("C"):
        cost = 1 - meta["C"]["tokens_per_s"] / meta["B"]["tokens_per_s"]
        crits.append(criterion("Invariant mode throughput cost (1 - C/B)", round(cost, 3),
                               th["invariant_throughput_cost_min"], cost >= th["invariant_throughput_cost_min"],
                               f"B {meta['B']['tokens_per_s']:.0f} tok/s, C {meta['C']['tokens_per_s']:.0f} tok/s"))
    else:
        crits.append(criterion("Invariant mode throughput cost (1 - C/B)", None,
                               th["invariant_throughput_cost_min"], None, "run B or C missing"))

    # 3. Restart slowdown
    e = load_json(results / "E_local.json")
    full = load_json(results / "E_lmcache_full_restart.json")
    engine = load_json(results / "E_lmcache_engine_restart.json")
    resume = {}
    if e is None:
        crits.append(criterion("Restart resume / cached resume", None, th["restart_slowdown_min"], None,
                               "E_local missing"))
    else:
        cached = e["cached_ttft_median_s"]
        cold = e["cold_ttft_median_s"]
        resume = {"cached_s": cached, "cold_s": cold, "boot_s": e["boot_s"]}
        options = {"cold prefill": cold}
        note = []
        if full:
            resume["lmcache_full_restart_s"] = full["ttft_s"]
            options["LMCache after full restart"] = full["ttft_s"]
            if full["ttft_s"] > 0.5 * cold:
                note.append("LMCache's full-restart resume is close to cold: it probably didn't reload "
                            "from disk. Check its L2 adapter before trusting this criterion")
        else:
            note.append("no LMCache full-restart result")
        if engine:
            resume["lmcache_engine_restart_s"] = engine["ttft_s"]
        best_name, best = min(options.items(), key=lambda kv: kv[1])
        ratio = best / cached
        holds = ratio >= th["restart_slowdown_min"]
        lmcache_trusted = full is not None and full["ttft_s"] <= 0.5 * cold
        if holds and not lmcache_trusted:
            holds = None  # a working disk cache might still bring the ratio under the bar
        note.insert(0, f"fastest restart path: {best_name}")
        crits.append(criterion("Restart resume / cached resume", round(ratio, 1),
                               th["restart_slowdown_min"], holds, "; ".join(note)))

    true = sum(c["holds"] is True for c in crits)
    unknown = sum(c["holds"] is None for c in crits)
    need = th["min_criteria_true"]
    if true >= need:
        verdict = "Go"
    elif true + unknown < need:
        verdict = "No-go"
    else:
        verdict = "Undecided"

    return {"verdict": verdict, "criteria_true": true, "criteria_unknown": unknown, "criteria": crits,
            "comparisons": comparisons, "resume": resume,
            "throughput": {n: m["tokens_per_s"] for n, m in meta.items() if m},
            "env": next((m["env"] for m in meta.values() if m), None)}


def fmt(v) -> str:
    if v is None:
        return "–"
    if isinstance(v, float):
        return f"{v:.3f}" if v < 10 else f"{v:.1f}"
    return str(v)


def render(r: dict, th: dict) -> str:
    holds = {True: "yes", False: "no", None: "unknown"}
    lines = [
        "# Weekend test results", "",
        f"**Verdict: {r['verdict']}** ({r['criteria_true']} of 3 criteria true, "
        f"{r['criteria_unknown']} unknown; {th['min_criteria_true']} needed)", "",
        "## Criteria", "",
        "| Criterion | Measured | Threshold | True? | Notes |", "|---|---|---|---|---|",
    ]
    for c in r["criteria"]:
        lines.append(f"| {c['name']} | {fmt(c['value'])} | {fmt(c['threshold'])} | {holds[c['holds']]} | {c['note']} |")
    lines += ["", "## Replay against reference", "",
              "| Comparison | What it tests | Prompts | Mismatches | Share | First diff (min) | First diff (median) |",
              "|---|---|---|---|---|---|---|"]
    for name, c in r["comparisons"].items():
        lines.append(f"| {name} | {c['why']} | {c['prompts']} | {c['mismatches']} | {fmt(c['mismatch_share'])} "
                     f"| {fmt(c['first_diff_min'])} | {fmt(c['first_diff_median'])} |")
    if r["throughput"]:
        lines += ["", "## Throughput", "", "| Run | Tokens/s |", "|---|---|"]
        lines += [f"| {n} | {v:.0f} |" for n, v in r["throughput"].items()]
    if r["resume"]:
        lines += ["", "## Resuming a 32,000-token session (seconds to first token)", "",
                  "| Path | Seconds |", "|---|---|"]
        labels = {"cached_s": "Cached (prefix cache hit)", "cold_s": "Cold prefill",
                  "lmcache_engine_restart_s": "LMCache, vLLM restarted, server kept running",
                  "lmcache_full_restart_s": "LMCache, both restarted, reloaded from disk",
                  "boot_s": "Engine boot (not counted)"}
        lines += [f"| {labels[k]} | {fmt(v)} |" for k, v in r["resume"].items()]
    if r["env"]:
        lines += ["", "## Environment", "", "```", json.dumps(r["env"], indent=2), "```"]
    return "\n".join(lines) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", type=Path, default=HERE / "results")
    args = ap.parse_args()
    th = tomllib.loads((HERE / "thresholds.toml").read_text())
    r = evaluate(args.results, th)
    md = render(r, th)
    (args.results / "summary.md").write_text(md)
    (args.results / "summary.json").write_text(json.dumps(r, indent=2) + "\n")
    print(md)


if __name__ == "__main__":
    main()
