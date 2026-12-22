#!/usr/bin/env bash
# Checks the job can finish before it spends GPU hours. Run first in the sbatch
# job (it is), or by hand on a compute node:  weekend/preflight.sh
# Exits non-zero on the first failure, with a message saying what to fix.
set -euo pipefail
cd "$(dirname "$0")"
PY=${PY:-python}
MODEL=${FORKPOINT_MODEL:-Qwen/Qwen3-8B}
DATA=${FORKPOINT_DATA:-data}
HF=${HF_HOME:-$HOME/.cache/huggingface}
L2_DIR=${LMCACHE_L2_DIR:-${TMPDIR:-/tmp}/forkpoint-lmcache-l2}

fail() { echo "preflight FAILED: $*" >&2; exit 1; }
ok() { echo "preflight ok: $*"; }

# Free GiB on the filesystem holding $1 (or its nearest existing parent)
free_gib() {
  local d=$1
  while [[ ! -e "$d" ]]; do d=$(dirname "$d"); done
  df -Pk "$d" | awk 'NR==2 {printf "%d", $4 / 1048576}'
}

# 1. GPU: invariant mode needs compute capability 8.0+, an A100 or newer (see NOTES.md)
command -v nvidia-smi >/dev/null || fail "nvidia-smi not found: not on a GPU node?"
gpu=$(nvidia-smi --query-gpu=name,compute_cap --format=csv,noheader | head -1) \
  || fail "nvidia-smi could not list a GPU"
[[ -n "$gpu" ]] || fail "no GPU visible (check --gres)"
cap=${gpu##*, }
[[ "${cap%%.*}" -ge 8 ]] || fail "GPU is '$gpu'; invariant mode needs compute capability 8.0+ (an A100 on Grace)"
ok "GPU $gpu"

# 2. Python environment
"$PY" -c "import vllm, lmcache" 2>/dev/null || fail "$PY cannot import vllm and lmcache: run weekend/setup.sh"
"$PY" -c "import torch, sys; sys.exit(not torch.cuda.is_available())" \
  || fail "torch cannot use the GPU: the NVIDIA driver ($(nvidia-smi --query-gpu=driver_version --format=csv,noheader | head -1)) may be too old for its CUDA version"
"$PY" -c "import lmcache.integration.vllm.lmcache_mp_connector" \
  || fail "the LMCache connector for run E does not import (error above): rerun weekend/setup.sh"
command -v lmcache >/dev/null || fail "lmcache CLI not on PATH (run E starts the server with it)"
ok "vllm $("$PY" -c 'import vllm; print(vllm.__version__)'), lmcache CLI found"

# 3. Model weights already downloaded (the job runs with HF_HUB_OFFLINE=1)
snap=$(ls -d "$HF/hub/models--${MODEL//\//--}/snapshots/"*/ 2>/dev/null | head -1 || true)
[[ -n "$snap" && -f "$snap/config.json" ]] || fail "$MODEL not in $HF/hub: run hf download $MODEL on the login node"
compgen -G "$snap*.safetensors" >/dev/null || fail "$MODEL in $snap has no .safetensors weights: the download is incomplete"
ok "$MODEL weights in $snap"

# 4. Input data
for f in prompts.jsonl long_context.json; do
  [[ -s "$DATA/$f" ]] || fail "$DATA/$f missing: run make_prompts.py on the login node"
done
ok "data files in $DATA"

# 5. Disk: the LMCache disk tier holds one 32K-token session, about 4.4 GiB
need=10
have=$(free_gib "$L2_DIR")
[[ "$have" -ge "$need" ]] || fail "only $have GiB free for the LMCache disk tier at $L2_DIR; need $need (set LMCACHE_L2_DIR)"
ok "$have GiB free for the LMCache disk tier at $L2_DIR"

echo "preflight passed"
