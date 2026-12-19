# Loop backlog (unattended work on forkpoint)

Rules (from memory: autonomous-loop-rules):
- Prep for the weekend test only. No engine code (weeks 1–2 onward) until the weekend test returns Go.
- Work on the local `claude/auto` branch. Commit each finished item. Never `git push`, never touch `main`.
- Never edit `weekend/thresholds.toml`: the thresholds are locked before results exist.
- Do one item per iteration, top first. Tick it, add a one-line result under it, commit.
- If an item needs the GPU cluster, a decision by the user, or a secret, move it to "Needs the user" and go on.
- When no unticked item is left, stop the loop. Do not invent new work.
- Save tokens: terse replies, trim tool output (tail, grep), no re-reading files.
- Hard stop: 2026-12-19 09:33 CST (user's request). At the start of every tick, run `date`; if it is at or past that time, stop the loop without starting an item. Don't start an item that can't finish before then.

## Queue

- [x] 1. Run `python3 -m unittest weekend/test_analyze.py` and `python3 -m py_compile weekend/*.py`. Fix any failure.
  - Result (2026-12-19): 8/8 tests pass, all 7 scripts compile. Nothing to fix.
- [x] 2. Lint the shell scripts (`run_all.sh`, `run_e.sh`, `setup.sh`, `slurm/weekend.sbatch`) with shellcheck via `uvx shellcheck-py` and the Python with `uvx ruff check`. Fix real bugs only, not style.
  - Result (2026-12-19): shellcheck clean on all 4 scripts. ruff: 13 findings, none bugs (11 style; implicit concat in analyze.py:158 and broad except in common.py:101 are deliberate). No changes.
- [x] 3. Check every vLLM API the harness uses against current vLLM docs (Context7): `VLLM_BATCH_INVARIANT`, `LLM(...)` arguments, `TokensPrompt`, the preemption metric name read by `metric()`, `SamplingParams(seed=...)`. Write findings to `weekend/NOTES.md`; fix clear mismatches.
  - Result (2026-12-19): API mostly current; TokensPrompt import moved to `vllm`. Invariant mode wants compute capability 9.0+, so prefer H100. Details in NOTES.md.
- [x] 4. Same for LMCache: `KVTransferConfig(kv_connector="LMCacheMPConnector", ...)`, the server command in `run_e.sh`, and `LMCACHE_L2_ADAPTER`. Add findings to `weekend/NOTES.md`.
  - Result (2026-12-19): connector and server flags match the docs; added `"shared": true` to the default L2 adapter so the disk tier survives a restart. Page-cache caveat in NOTES.md.
- [x] 5. Dry-run `make_prompts.py` on the Mac in a throwaway venv (tokenizer and Dolly only, no weights). Check that every prompt starts with exactly 1,500 shared tokens, user parts are ≤ 2,000 tokens, and the long context is exactly 32,000. Add a check for these to the script if it lacks one.
  - Result (2026-12-19): ran OK, reproducible; shared prefix 1,508 tokens, user parts ≤ 1,136, long context 31,839. Added a shared-prefix assert. Details in NOTES.md.
- [x] 6. Add an end-to-end analyze test: build a fake `results/` folder with files in the exact format `run_replay.py` and `run_resume.py` write, run `analyze.py` on it, and check `summary.md`. Catches format drift between writers and reader.
  - Result (2026-12-19): added `weekend/test_e2e.py` (fake vllm module, real writers, real analyze; expects Go, 2 D mismatches). Passes in 2s; renaming a writer field makes it fail. Added `FORKPOINT_DATA` override to common.py.
- [x] 7. Write `weekend/preflight.sh`, run first in the sbatch job: GPU present and its type, free disk on `$SCRATCH` for weights and the LMCache disk tier, `HF_HOME` has Qwen3-8B, the data files exist. Fails fast with a clear message.
  - Result (2026-12-19): added `weekend/preflight.sh` (GPU compute capability ≥ 9.0, vllm+lmcache, weights, data, ≥ 10 GiB for the L2 tier), called before run_all.sh in the sbatch. Each check tested with fake tools on the Mac.
- [x] 8. Estimate GPU hours for the smoke and full runs from the settings in `common.py` and write them, with the reasoning, into `weekend/NOTES.md`, so the sbatch `--time` lines can be checked.
  - Result (2026-12-19): full run about 1 to 1.5 GPU-hours (8 h limit is ample); smoke 25 to 50 min, so suggest `--time=01:30:00`. Details in NOTES.md.

## Needs the user

- Fill in the `#SBATCH` partition and account lines for ACES.
- Run the smoke test (suggest `--time=01:30:00`), then the full run, on the cluster.
