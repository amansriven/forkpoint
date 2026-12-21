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
# Grace's home folder allows only 10,000 files, and building llguidance installs
# Rust under the cache folder. Keep all of it on scratch.
if [[ -n "${SCRATCH:-}" ]]; then
  export XDG_CACHE_HOME=${XDG_CACHE_HOME:-$SCRATCH/cache}
  export UV_CACHE_DIR=${UV_CACHE_DIR:-$SCRATCH/uv-cache}
  export UV_PYTHON_INSTALL_DIR=${UV_PYTHON_INSTALL_DIR:-$SCRATCH/uv-python}
fi
# Grace suspends accounts that use more than 8 cores on login nodes.
export CARGO_BUILD_JOBS=${CARGO_BUILD_JOBS:-4} UV_CONCURRENT_BUILDS=1 UV_CONCURRENT_INSTALLS=4
# Pinned together: both wheels are built for torch 2.14.0. Left unpinned, uv
# pairs the newest vLLM with an old LMCache that lacks run E's connector (see
# NOTES.md). llguidance has no wheel for glibc 2.28, so it builds from source.
PKGS=(vllm==0.33.0 lmcache==0.5.9 datasets)
if command -v uv >/dev/null; then
  uv venv --clear --python 3.12 .venv
  uv pip install --python .venv/bin/python "${PKGS[@]}"
else
  python3 -c 'import sys; sys.exit(sys.version_info < (3, 11))' \
    || { echo "$(python3 --version) is too old (need 3.11+): install uv, or load a newer Python module" >&2; exit 1; }
  python3 -m venv .venv
  .venv/bin/pip install --upgrade pip
  .venv/bin/pip install "${PKGS[@]}"
fi
.venv/bin/python - <<'EOF'
import importlib.util
from importlib.metadata import version

import lmcache, vllm  # noqa: E401,F401

if importlib.util.find_spec("lmcache.integration.vllm.lmcache_mp_connector") is None:
    raise SystemExit(f"lmcache {version('lmcache')} has no lmcache_mp_connector, which run E needs")
print("installed:", *(f"{p} {version(p)}" for p in ("vllm", "lmcache", "torch")))
EOF
./pack_env.sh
echo "Next: .venv/bin/python make_prompts.py   (downloads the model's tokenizer and Dolly)"
