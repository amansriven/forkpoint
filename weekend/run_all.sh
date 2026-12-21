#!/usr/bin/env bash
# The whole weekend test, in order. SMOKE=1 runs 32 prompts per replay run into
# results-smoke/, to check the pipeline before spending GPU hours. Fewer than
# that can fit in run D's 400-block cache, so it would never preempt.
set -euo pipefail
cd "$(dirname "$0")"
PY=${PY:-python}
if [[ "${SMOKE:-0}" == 1 ]]; then
  export FORKPOINT_RESULTS=results-smoke; LIMIT=(--limit 32)
else
  export FORKPOINT_RESULTS=results; LIMIT=()
fi
# vLLM warms up FlashInfer's sampler, which compiles with nvcc, and Grace nodes
# have none. Every request here is seeded, and vLLM never uses that sampler for
# seeded requests, so turning it off doesn't change any output.
export VLLM_USE_FLASHINFER_SAMPLER=0
mkdir -p "$FORKPOINT_RESULTS"
# uv-made venvs have no pip, so fall back to uv
"$PY" -m pip freeze > "$FORKPOINT_RESULTS/pip-freeze.txt" 2>/dev/null \
  || uv pip freeze --python "$PY" > "$FORKPOINT_RESULTS/pip-freeze.txt"
nvidia-smi > "$FORKPOINT_RESULTS/nvidia-smi.txt" || true

[[ -f data/prompts.jsonl && -f data/long_context.json ]] || "$PY" make_prompts.py

# Fast runs first, so a broken setup fails early. A and A_inv are the slow ones.
for run in B C D A A_inv; do
  echo "== run $run"
  "$PY" run_replay.py --run "$run" "${LIMIT[@]}" 2>&1 | tee "$FORKPOINT_RESULTS/$run.log"
done

./run_e.sh 2>&1 | tee "$FORKPOINT_RESULTS/E.log"
"$PY" analyze.py --results "$FORKPOINT_RESULTS"
