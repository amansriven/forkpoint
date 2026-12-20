#!/bin/bash
# Submit from the repo root:  sbatch weekend/slurm/weekend.sbatch
# Smoke test first:           SMOKE=1 sbatch --time=01:30:00 weekend/slurm/weekend.sbatch
#
# Written for TAMU HPRC ACES (H100): vLLM invariant mode needs compute
# capability 9.0+, so not Grace A100s. Partition and gres checked against the ACES
# docs (2026-12-20). Set the account line: run `myproject` on ACES to find yours.
#SBATCH --job-name=forkpoint-weekend
#SBATCH --partition=gpu
#SBATCH --gres=gpu:h100:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=96G
#SBATCH --time=08:00:00
#SBATCH --output=forkpoint-weekend-%j.log
##SBATCH --account=YOUR_ACCOUNT

set -euo pipefail
cd "${SLURM_SUBMIT_DIR}/weekend"
# Keep model weights off the home quota, and fail rather than download on a
# compute node: run make_prompts.py on the login node first, which fetches them.
export HF_HOME=${HF_HOME:-$SCRATCH/hf}
export HF_HUB_OFFLINE=1
export PY="$PWD/.venv/bin/python"
export PATH="$PWD/.venv/bin:$PATH"
./preflight.sh
./run_all.sh
