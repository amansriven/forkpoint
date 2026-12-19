#!/usr/bin/env bash
# Create weekend/.venv with vLLM, LMCache and the dataset tools.
# On the cluster, run this on a login node (compute nodes may lack internet).
set -euo pipefail
cd "$(dirname "$0")"
if command -v uv >/dev/null; then
  uv venv --python 3.12 .venv
  uv pip install --python .venv/bin/python vllm lmcache datasets
else
  python3 -m venv .venv
  .venv/bin/pip install --upgrade pip
  .venv/bin/pip install vllm lmcache datasets
fi
.venv/bin/python -c "import vllm, lmcache; print('vllm', vllm.__version__)"
echo "Next: .venv/bin/python make_prompts.py   (downloads the model's tokenizer and Dolly)"
