"""End to end on a Mac: the real writers (run_replay.py, run_resume.py) feed the
real reader (analyze.py), with a fake vllm module standing in for the GPU.

Catches format drift: if a writer renames a field that analyze.py reads, the
verdict here stops being Go. Run with:  python3 -m unittest weekend/test_e2e.py
"""

import json
import os
import subprocess
import sys
import tempfile
import textwrap
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent

# The fake engine. Its timings and outputs are rigged so all three criteria hold:
# run D (small cache) changes one prompt's output and reports preemptions,
# invariant mode is slower, and a restart resume is much slower than a cached one.
FAKE_VLLM = {
    "__init__.py": '''
        import json, os, time
        from pathlib import Path
        from vllm.v1.metrics.reader import Counter

        __version__ = "0.0.fake"
        COLD, DISK, CACHED = 0.20, 0.05, 0.005
        LMCACHE_DIR = Path(os.environ["FAKE_LMCACHE_DIR"])

        class SamplingParams:
            def __init__(self, seed=None, max_tokens=16, **kw):
                self.seed, self.max_tokens = seed, max_tokens

        def TokensPrompt(prompt_token_ids):
            return {"prompt_token_ids": prompt_token_ids}

        class _Completion:
            def __init__(self, token_ids):
                self.token_ids, self.finish_reason = token_ids, "length"

        class _Output:
            def __init__(self, token_ids):
                self.outputs = [_Completion(token_ids)]

        class LLM:
            def __init__(self, **kw):
                self.kw, self.cached = kw, set()
                self.invariant = os.environ.get("VLLM_BATCH_INVARIANT") == "1"
                self.small = "num_gpu_blocks_override" in kw
                self.lmcache = "kv_transfer_config" in kw

            def _ttft(self, key):
                marker = LMCACHE_DIR / str(hash(key))
                if key in self.cached:
                    time.sleep(CACHED)
                elif self.lmcache and marker.exists():
                    time.sleep(DISK)
                else:
                    time.sleep(COLD)
                self.cached.add(key)
                if self.lmcache:
                    marker.write_text("stored")

            def generate(self, inputs, params, use_tqdm=True):
                if not isinstance(params, list):
                    params = [params] * len(inputs)
                if len(inputs) == 1 and params[0].max_tokens == 1:
                    self._ttft(tuple(inputs[0]["prompt_token_ids"]))
                    return [_Output([1])]
                time.sleep(0.10 if self.invariant else 0.04)
                outs = []
                for p in params:
                    toks = [p.seed * 7 % 1000 + j for j in range(p.max_tokens)]
                    if self.small and p.seed % 4 == 0:
                        toks[5] += 1  # a preempted request comes back different
                    outs.append(_Output(toks))
                return outs

            def reset_prefix_cache(self):
                self.cached.clear()

            def get_metrics(self):
                return [
                    Counter("vllm:num_preemptions", {}, 7 if self.small else 0),
                    Counter("vllm:prefix_cache_hits", {}, 100 if self.kw.get("enable_prefix_caching") else 0),
                    Counter("vllm:external_prefix_cache_hits", {}, 50 if self.lmcache else 0),
                ]
    ''',
    "config.py": '''
        class KVTransferConfig:
            def __init__(self, **kw):
                self.__dict__.update(kw)
    ''',
    "v1/__init__.py": "",
    "v1/metrics/__init__.py": "",
    "v1/metrics/reader.py": '''
        from dataclasses import dataclass

        @dataclass
        class Counter:
            name: str
            labels: dict
            value: int

        @dataclass
        class Gauge:
            name: str
            labels: dict
            value: float
    ''',
}


class EndToEnd(unittest.TestCase):
    def test_writers_feed_analyze(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            for rel, src in FAKE_VLLM.items():
                path = tmp / "fake" / "vllm" / rel
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(textwrap.dedent(src))
            data, results, lmc = tmp / "data", tmp / "results", tmp / "lmcache"
            data.mkdir()
            lmc.mkdir()
            with (data / "prompts.jsonl").open("w") as f:
                for i in range(8):
                    f.write(json.dumps({"id": i, "category": "qa", "prompt_token_ids": [1, 2, 3, i]}) + "\n")
            (data / "long_context.json").write_text(json.dumps({"prompt_token_ids": list(range(3000))}))

            env = {**os.environ, "PYTHONPATH": str(tmp / "fake"), "FORKPOINT_DATA": str(data),
                   "FORKPOINT_RESULTS": str(results), "FAKE_LMCACHE_DIR": str(lmc)}

            def run(*args):
                p = subprocess.run([sys.executable, *args], cwd=HERE, env=env,
                                   capture_output=True, text=True)
                self.assertEqual(p.returncode, 0, f"{args} failed:\n{p.stderr}")

            for name in ("A", "A_inv", "B", "C", "D"):
                run("run_replay.py", "--run", name)
            run("run_resume.py", "local")
            run("run_resume.py", "lmcache", "--phase", "store", "--settle-s", "0")
            run("run_resume.py", "lmcache", "--phase", "load", "--label", "engine_restart")
            run("run_resume.py", "lmcache", "--phase", "load", "--label", "full_restart")
            run("analyze.py", "--results", str(results))

            r = json.loads((results / "summary.json").read_text())
            crits = {c["name"]: c for c in r["criteria"]}
            self.assertEqual(r["verdict"], "Go", json.dumps(crits, indent=2))
            self.assertEqual(r["criteria_true"], 3)
            self.assertEqual(crits["Run D has mismatches"]["value"], 2)  # seeds 1000 and 1004
            self.assertIn("**Verdict: Go**", (results / "summary.md").read_text())

            # diag.sh: every variant of C runs, writes under its own name, and
            # leaves the full run's C alone. The fake model ignores the options,
            # so every variant matches A_inv and C exactly.
            diag = tmp / "diag"
            p = subprocess.run(["bash", "diag.sh"], cwd=HERE, capture_output=True, text=True,
                               env={**env, "PY": sys.executable, "BASELINE": str(results),
                                    "FORKPOINT_RESULTS": str(diag)})
            self.assertEqual(p.returncode, 0, p.stdout + p.stderr)
            self.assertNotIn("FAILED", p.stdout)
            variants = ["C_nochunk", "C_prefix", "C_rep1", "C_rep2", "C_sync", "C_waves32"]
            self.assertEqual(sorted(f.stem for f in diag.glob("*.jsonl")), variants)
            rows = [l.split() for l in (diag / "compare.txt").read_text().splitlines()
                    if l.split() and l.split()[0] in variants]
            self.assertEqual(len(rows), 6)
            self.assertTrue(all(r[2:5] == ["0", "0", "0"] for r in rows), rows)
            self.assertEqual(json.loads((diag / "C_waves32.json").read_text())["waves"], 32)
            args = json.loads((diag / "C_nochunk.json").read_text())["engine_args"]
            self.assertIs(args["enable_chunked_prefill"], False)
            self.assertIs(json.loads((diag / "C_prefix.json").read_text())["prefix_cache"], True)


if __name__ == "__main__":
    unittest.main()
