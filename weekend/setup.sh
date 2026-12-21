#!/usr/bin/env bash
# Create weekend/.venv with vLLM, LMCache and the dataset tools.
# On the cluster, run this on a login node (compute nodes may lack internet).
set -euo pipefail
cd "$(dirname "$0")"
# The vllm, lmcache and torch wheels need glibc 2.28+; without this check pip
# would try to build vLLM from source.
if glibc=$(getconf GNU_LIBC_VERSION 2>/dev/null); then
  glibc=${glibc##* }
  [[ "$(printf '%s\n' 2.28 "$glibc" | sort -V | head -1)" == 2.28 ]] \
    || { echo "glibc is $glibc; the vLLM wheels need 2.28+" >&2; exit 1; }
fi
if command -v uv >/dev/null; then
  uv venv --python 3.12 .venv
  uv pip install --python .venv/bin/python vllm lmcache datasets
else
  python3 -c 'import sys; sys.exit(sys.version_info < (3, 11))' \
    || { echo "$(python3 --version) is too old (need 3.11+): install uv, or load a newer Python module" >&2; exit 1; }
  python3 -m venv .venv
  .venv/bin/pip install --upgrade pip
  .venv/bin/pip install vllm lmcache datasets
fi
.venv/bin/python -c "import vllm, lmcache; print('vllm', vllm.__version__)"
echo "Next: .venv/bin/python make_prompts.py   (downloads the model's tokenizer and Dolly)"
