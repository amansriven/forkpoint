"""Tests for the go/no-go logic, on made-up results. No GPU needed:

    python3 -m unittest weekend/test_analyze.py
"""

import json
import sys
import tempfile
import tomllib
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from analyze import HERE, evaluate, first_diff, render  # noqa: E402

TH = tomllib.loads((HERE / "thresholds.toml").read_text())
BASE = {i: [i, 1, 2, 3, 4, 5] for i in range(10)}


def write(d: Path, name: str, tokens=None, meta=None) -> None:
    if tokens is not None:
        with (d / f"{name}.jsonl").open("w") as f:
            for i, t in tokens.items():
                f.write(json.dumps({"id": i, "token_ids": t}) + "\n")
    if meta is not None:
        (d / f"{name}.json").write_text(json.dumps({"env": {}, **meta}))


def diverge(tokens, ids, at=3):
    out = {i: list(t) for i, t in tokens.items()}
    for i in ids:
        out[i][at] = -1
    return out


def scenario(d: Path, *, d_tokens=BASE, preempt=5, b_tps=1000, c_tps=900,
             cold=10.0, cached=0.5, full=None) -> None:
    write(d, "A", BASE, {"tokens_per_s": 30})
    write(d, "A_inv", BASE, {"tokens_per_s": 25})
    write(d, "B", diverge(BASE, [1, 2]), {"tokens_per_s": b_tps})
    write(d, "C", BASE, {"tokens_per_s": c_tps})
    write(d, "D", d_tokens, {"tokens_per_s": 800, "preemptions": preempt, "prefix_cache_hits": 100})
    (d / "E_local.json").write_text(json.dumps(
        {"cold_ttft_median_s": cold, "cached_ttft_median_s": cached, "boot_s": 60}))
    if full is not None:
        (d / "E_lmcache_full_restart.json").write_text(json.dumps({"ttft_s": full}))


class FirstDiff(unittest.TestCase):
    def test_cases(self):
        self.assertIsNone(first_diff([1, 2, 3], [1, 2, 3]))
        self.assertEqual(first_diff([1, 2, 3], [1, 9, 3]), 1)
        self.assertEqual(first_diff([1, 2], [1, 2, 3]), 2)  # one stopped early


class Verdict(unittest.TestCase):
    def run_case(self, **kw):
        with tempfile.TemporaryDirectory() as t:
            d = Path(t)
            scenario(d, **kw)
            r = evaluate(d, TH)
            render(r, TH)  # must not crash
            return r

    def holds(self, r):
        return [c["holds"] for c in r["criteria"]]

    def test_go_when_d_breaks_and_restart_is_slow(self):
        r = self.run_case(d_tokens=diverge(BASE, [4]), full=1.0)  # LMCache reloads, ratio 2
        self.assertEqual(self.holds(r), [True, False, False])
        self.assertEqual(r["verdict"], "No-go")
        r = self.run_case(d_tokens=diverge(BASE, [4]), cached=0.1, full=1.0)  # ratio 10
        self.assertEqual(self.holds(r), [True, False, True])
        self.assertEqual(r["verdict"], "Go")

    def test_no_go_when_everything_is_fine(self):
        r = self.run_case(full=1.0)
        self.assertEqual(self.holds(r), [False, False, False])
        self.assertEqual(r["verdict"], "No-go")
        self.assertEqual(r["comparisons"]["B vs A"]["mismatches"], 2)
        self.assertEqual(r["comparisons"]["B vs A"]["first_diff_min"], 3)

    def test_throughput_cost(self):
        r = self.run_case(c_tps=700, full=1.0)  # 30% cost
        self.assertEqual(self.holds(r)[1], True)

    def test_clean_d_without_preemption_is_unknown(self):
        r = self.run_case(preempt=0, c_tps=700, full=1.0)
        self.assertEqual(self.holds(r), [None, True, False])
        self.assertEqual(r["verdict"], "Undecided")

    def test_d_mismatch_counts_even_without_preemption(self):
        r = self.run_case(preempt=0, d_tokens=diverge(BASE, [0]), full=1.0)
        self.assertIs(self.holds(r)[0], True)

    def test_slow_restart_unknown_if_lmcache_never_reloaded(self):
        r = self.run_case(full=9.5)  # close to cold: didn't reload
        self.assertIsNone(self.holds(r)[2])
        r = self.run_case(full=None)
        self.assertIsNone(self.holds(r)[2])

    def test_missing_runs_are_unknown(self):
        with tempfile.TemporaryDirectory() as t:
            r = evaluate(Path(t), TH)
            self.assertEqual(self.holds(r), [None, None, None])
            self.assertEqual(r["verdict"], "Undecided")


if __name__ == "__main__":
    unittest.main()
