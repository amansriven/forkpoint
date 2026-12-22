#!/usr/bin/env bash
# Why did run C (32 at once, invariant mode) mismatch A_inv on 38 of 200 prompts
# in the full run (job 21015797), when the smoke run's C matched on all 32?
# Each variant below is run C with one thing changed. diag_compare.py then
# compares every variant with that run's A_inv and C. See NOTES.md, "Full run".
#   RUN_SCRIPT=diag.sh sbatch --account=ACCOUNT --time=01:00:00 weekend/slurm/weekend.sbatch
set -uo pipefail
cd "$(dirname "$0")" || exit 1
PY=${PY:-python}
export VLLM_USE_FLASHINFER_SAMPLER=0  # see run_all.sh
export FORKPOINT_RESULTS=${FORKPOINT_RESULTS:-results-diag}
BASELINE=${BASELINE:-results-21015797}
for f in A_inv C; do
  [[ -f "$BASELINE/$f.jsonl" ]] || { echo "missing $BASELINE/$f.jsonl: copy the full run's results there"; exit 1; }
done
mkdir -p "$FORKPOINT_RESULTS"

# Keep going if one variant fails, so one bad option doesn't cost the rest.
variant() {
  local name=$1; shift
  echo "== $name $*"
  "$PY" run_replay.py --run C --name "$name" "$@" 2>&1 | tee "$FORKPOINT_RESULTS/$name.log" \
    || echo "FAILED: $name"
}
variant C_rep1                             # unchanged: does C repeat itself?
variant C_waves32 --waves 32               # no prompt joins while others run
variant C_nochunk --chunked-prefill off    # prompts never split across steps
variant C_sync --async-scheduling off      # no overlap between steps
variant C_prefix --prefix-cache on         # D's prefix cache, without its small cache
variant C_rep2                             # unchanged again

"$PY" diag_compare.py --baseline "$BASELINE" --results "$FORKPOINT_RESULTS" \
  | tee "$FORKPOINT_RESULTS/compare.txt"
