#!/bin/bash
# Submit from the repo root, with your account number from `myproject`:
#   Smoke test first:  SMOKE=1 sbatch --account=ACCOUNT --time=02:00:00 weekend/slurm/weekend.sbatch
#   Full run:          sbatch --account=ACCOUNT weekend/slurm/weekend.sbatch
#   Another script:    RUN_SCRIPT=diag.sh sbatch --account=ACCOUNT --time=01:00:00 weekend/slurm/weekend.sbatch
#
# Written for TAMU HPRC Grace (A100). Pass the account on the command line, so
# it stays out of this public repo. Partition and gres come from HPRC training
# slides (2026-12-21): run `gpuavail` on Grace to confirm them.
#SBATCH --job-name=forkpoint-weekend
#SBATCH --partition=gpu
#SBATCH --gres=gpu:a100:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=96G
#SBATCH --time=08:00:00
#SBATCH --output=forkpoint-weekend-%j.log

set -euo pipefail
cd "${SLURM_SUBMIT_DIR}/weekend"
# Keep model weights off the home quota, and fail rather than download on a
# compute node: run make_prompts.py on the login node first, which fetches them.
export HF_HOME=${HF_HOME:-$SCRATCH/hf}
export HF_HUB_OFFLINE=1
# vLLM and Triton cache compiled kernels: keep those off the home file quota too.
export XDG_CACHE_HOME=${XDG_CACHE_HOME:-$SCRATCH/cache}
export TRITON_CACHE_DIR=${TRITON_CACHE_DIR:-$SCRATCH/cache/triton}
# Run from the node's local disk: imports from scratch take minutes each time.
ENV_DIR=${TMPDIR:-/tmp}/forkpoint-env-$SLURM_JOB_ID
trap 'rm -rf "$ENV_DIR"' EXIT
time ./stage_env.sh "$ENV_DIR"
export PY="$ENV_DIR/.venv/bin/python"
export PATH="$ENV_DIR/.venv/bin:$PATH"
./preflight.sh
./"${RUN_SCRIPT:-run_all.sh}"
