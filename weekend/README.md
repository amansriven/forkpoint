# Weekend test

Before building anything, measure where stock vLLM falls short. If it doesn't fall short enough, forkpoint isn't worth building. The reasoning is in [plan.md](../plan.md#weekend-test-go-or-no-go); the go/no-go thresholds are locked in [thresholds.toml](thresholds.toml) before any results exist.

The setup is Qwen3-8B on one A100 (Grace), with 200 prompts and a fixed seed for each prompt.

## Runs

| Run | Setup | Compared with |
|---|---|---|
| A | One request at a time | – (reference for B) |
| A_inv | One request at a time, invariant mode on | – (reference for C and D) |
| B | 32 at once, invariant mode off | A |
| C | 32 at once, invariant mode on | A_inv |
| D | Run C plus prefix-cache hits and a 256-block cache, which forces preemption | A_inv |
| E | Resume a 32,000-token context: cached, cold, and after restarts with and without LMCache | – |

A_inv isn't in the original plan. Batch-invariant kernels are different kernels, so they can change the output even at batch size 1. Comparing C with A would count that change as a batching mismatch.

Every prompt starts with the same 1,500-token system message. Prefix caching is off in A to C and on in D, so only D gets cache hits.

## Go if at least two are true

1. Run D has any mismatches against A_inv.
2. Invariant mode costs at least 20% of throughput (C against B).
3. The fastest resume after a full restart (cold prefill, or LMCache reloading from disk) takes at least 5 times as long as a cached resume.

`analyze.py` says **Undecided** instead of guessing when a criterion couldn't be measured and could still change the answer. That happens when run D saw no preemption and no mismatches, or when LMCache never reloaded from disk but the ratio would otherwise pass.

## Running it on the cluster

On a Grace login node. Everything large goes on `$SCRATCH`, to stay off the home quota:

```sh
cd $SCRATCH && git clone -b claude/auto https://github.com/amansriven/forkpoint.git && cd forkpoint
export HF_HOME=$SCRATCH/hf XDG_CACHE_HOME=$SCRATCH/cache UV_CACHE_DIR=$SCRATCH/uv-cache UV_PYTHON_INSTALL_DIR=$SCRATCH/uv-python
export PATH=$HOME/.local/bin:$PATH
command -v uv || curl -LsSf https://astral.sh/uv/install.sh | sh
weekend/setup.sh                                  # venv with vLLM and LMCache
weekend/.venv/bin/python weekend/make_prompts.py  # downloads Dolly and the tokenizer; writes weekend/data/
weekend/.venv/bin/hf download Qwen/Qwen3-8B   # weights, about 16 GB
```

Smoke test (32 prompts per replay run, about 35 to 75 minutes), then the full run (about 1.5 to 2.5 hours). `ACCOUNT` is your Grace number from `myproject`:

```sh
SMOKE=1 sbatch --account=ACCOUNT --time=02:00:00 weekend/slurm/weekend.sbatch
sbatch --account=ACCOUNT weekend/slurm/weekend.sbatch
```

Submit from the same shell, so the job inherits `HF_HOME` and `PATH`. Run `gpuavail` first to confirm the A100 name in `weekend/slurm/weekend.sbatch`. vLLM ships tuned invariant matmul settings for the H100 but not the A100, so criterion 2 is an A100 number and may overstate the cost on newer GPUs; see NOTES.md.

Results go to `weekend/results/`. The verdict is in `summary.md`, and `python3 weekend/analyze.py` redoes it from the raw files.

## Things to check in the smoke test

- **Run D's output reports preemptions above 0.** If it doesn't, lower the block count with `--small-cache-blocks`.
- **`E.log` shows LMCache storing and retrieving.** If the full-restart resume is about as slow as a cold prefill, the disk tier didn't reload. Try another L2 adapter through `LMCACHE_L2_ADAPTER` (LMCache's `nixl_store_dynamic` can persist and recover) before you count criterion 3.
- **Neither LMCache step fails on startup.** The LMCache connector API changes often. `pip-freeze.txt` records which versions ran.

## Files

| File | What it does |
|---|---|
| `preflight.sh` | Run first by the sbatch job: checks for an A100 or newer, vllm and lmcache, the downloaded weights, the data files and disk space, and stops with a clear message if any is missing |
| `pack_env.sh`, `stage_env.sh` | Pack the Python environment into `env.tar` (login node), and unpack it onto the node's local disk (job) |
| `make_prompts.py` | Builds the prompts as token ids, so tokenization can't differ between runs |
| `run_replay.py` | Runs A, A_inv, B, C and D; one process per run, because invariant mode is fixed at import |
| `run_resume.py`, `run_e.sh` | Run E, including starting, killing and restarting the LMCache server |
| `analyze.py` | Compares the runs, applies the thresholds and writes the verdict |
| `test_analyze.py` | Tests the verdict logic on made-up results: `python3 -m unittest weekend/test_analyze.py` |
| `test_e2e.py` | Runs the real writers against a fake vllm module, then analyze.py, and expects Go: `python3 -m unittest weekend/test_e2e.py` |
