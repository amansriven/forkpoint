# Weekend test

Before building anything, measure where stock vLLM falls short. If it doesn't fall short enough, forkpoint isn't worth building. The reasoning is in [plan.md](../plan.md#weekend-test-go-or-no-go); the go/no-go thresholds are locked in [thresholds.toml](thresholds.toml) before any results exist.

The setup is Qwen3-8B on one H100 (ACES), with 200 prompts and a fixed seed for each prompt.

## Runs

| Run | Setup | Compared with |
|---|---|---|
| A | One request at a time | – (reference for B) |
| A_inv | One request at a time, invariant mode on | – (reference for C and D) |
| B | 32 at once, invariant mode off | A |
| C | 32 at once, invariant mode on | A_inv |
| D | Run C plus prefix-cache hits and a 400-block cache, which forces preemption | A_inv |
| E | Resume a 32,000-token context: cached, cold, and after restarts with and without LMCache | – |

A_inv isn't in the original plan. Batch-invariant kernels are different kernels, so they can change the output even at batch size 1. Comparing C with A would count that change as a batching mismatch.

Every prompt starts with the same 1,500-token system message. Prefix caching is off in A to C and on in D, so only D gets cache hits.

## Go if at least two are true

1. Run D has any mismatches against A_inv.
2. Invariant mode costs at least 20% of throughput (C against B).
3. The fastest resume after a full restart (cold prefill, or LMCache reloading from disk) takes at least 5 times as long as a cached resume.

`analyze.py` says **Undecided** instead of guessing when a criterion couldn't be measured and could still change the answer. That happens when run D saw no preemption and no mismatches, or when LMCache never reloaded from disk but the ratio would otherwise pass.

## Running it on the cluster

On a login node, from the repo root:

```sh
export HF_HOME=$SCRATCH/hf
weekend/setup.sh                                  # venv with vLLM and LMCache
weekend/.venv/bin/python weekend/make_prompts.py  # downloads Dolly and the tokenizer; writes weekend/data/
weekend/.venv/bin/huggingface-cli download Qwen/Qwen3-8B   # weights, about 16 GB
```

Smoke test (8 prompts per replay run, about 30 minutes), then the full run (about 4 to 6 hours):

```sh
SMOKE=1 sbatch --time=01:00:00 weekend/slurm/weekend.sbatch
sbatch weekend/slurm/weekend.sbatch
```

Check the `#SBATCH` lines in `weekend/slurm/weekend.sbatch` first: the partition and your account. The job targets ACES (H100), because invariant mode needs an H100-class GPU; see NOTES.md.

Results go to `weekend/results/`. The verdict is in `summary.md`, and `python3 weekend/analyze.py` redoes it from the raw files.

## Things to check in the smoke test

- **Run D's output reports preemptions above 0.** If it doesn't, lower the block count with `--small-cache-blocks`.
- **`E.log` shows LMCache storing and retrieving.** If the full-restart resume is about as slow as a cold prefill, the disk tier didn't reload. Try another L2 adapter through `LMCACHE_L2_ADAPTER` (LMCache's `nixl_store_dynamic` can persist and recover) before you count criterion 3.
- **Neither LMCache step fails on startup.** The LMCache connector API changes often. `pip-freeze.txt` records which versions ran.

## Files

| File | What it does |
|---|---|
| `preflight.sh` | Run first by the sbatch job: checks for an H100, vllm and lmcache, the downloaded weights, the data files and disk space, and stops with a clear message if any is missing |
| `make_prompts.py` | Builds the prompts as token ids, so tokenization can't differ between runs |
| `run_replay.py` | Runs A, A_inv, B, C and D; one process per run, because invariant mode is fixed at import |
| `run_resume.py`, `run_e.sh` | Run E, including starting, killing and restarting the LMCache server |
| `analyze.py` | Compares the runs, applies the thresholds and writes the verdict |
| `test_analyze.py` | Tests the verdict logic on made-up results: `python3 -m unittest weekend/test_analyze.py` |
| `test_e2e.py` | Runs the real writers against a fake vllm module, then analyze.py, and expects Go: `python3 -m unittest weekend/test_e2e.py` |
