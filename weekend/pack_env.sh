#!/usr/bin/env bash
# Pack .venv and its Python into weekend/env.tar, so the job can unpack one big
# file onto the node's local disk. Importing vLLM straight from Grace's scratch
# took over 13 minutes, because it touches tens of thousands of small files.
# setup.sh runs this; rerun it by hand after changing the environment.
set -euo pipefail
cd "$(dirname "$0")"
[[ -x .venv/bin/python ]] || { echo "no .venv: run setup.sh first" >&2; exit 1; }
pyroot=$(dirname "$(dirname "$(readlink -f .venv/bin/python)")")
case "$(basename "$pyroot")" in
  cpython-*) ;;
  *) echo "$pyroot is not a Python installed by uv, so it can't be moved" >&2; exit 1 ;;
esac
echo "packing .venv and $pyroot (this can take several minutes)"
rm -f env.tar
tar -cf env.tar.tmp .venv -C "$(dirname "$pyroot")" "$(basename "$pyroot")"
mv env.tar.tmp env.tar
echo "wrote $PWD/env.tar ($(du -h env.tar | cut -f1))"
