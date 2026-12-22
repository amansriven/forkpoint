#!/usr/bin/env bash
# Unpack env.tar into DEST and point it at its new location.
#   stage_env.sh DEST    then use DEST/.venv/bin/python
set -euo pipefail
dest=${1:?usage: stage_env.sh DEST}
cd "$(dirname "$0")"
[[ -f env.tar ]] || { echo "env.tar missing: run weekend/pack_env.sh on the login node" >&2; exit 1; }
mkdir -p "$dest"
dest=$(cd "$dest" && pwd -P)

# Room for the environment plus 10 GiB for run E's LMCache disk tier
need=$(( $(wc -c < env.tar) / 1048576 + 10240 ))
have=$(df -Pk "$dest" | awk 'NR==2 {printf "%d", $4 / 1024}')
[[ "$have" -ge "$need" ]] || { echo "$dest has $have MiB free; need $need" >&2; exit 1; }

tar -xf env.tar -C "$dest"
pys=("$dest"/cpython-*)
[[ ${#pys[@]} -eq 1 && -x "${pys[0]}/bin/python3" ]] || { echo "env.tar should hold exactly one Python" >&2; exit 1; }

# A venv stores absolute paths in three places: the python link, pyvenv.cfg and
# the first lines of the scripts in bin/ (run E needs the lmcache one).
ln -sfn "${pys[0]}/bin/python3" "$dest/.venv/bin/python"
sed -i.bak "s#^home = .*#home = ${pys[0]}/bin#" "$dest/.venv/pyvenv.cfg"
grep -lIE '/weekend/\.venv/bin/python' "$dest"/.venv/bin/* | while IFS= read -r f; do
  [[ -L "$f" ]] || sed -i.bak -E "s#/[^ '\"]*/weekend/\.venv/bin/python#$dest/.venv/bin/python#g" "$f"
done
rm -f "$dest"/.venv/pyvenv.cfg.bak "$dest"/.venv/bin/*.bak

"$dest/.venv/bin/python" - "$dest" <<'EOF'
import sys
for p in (sys.prefix, sys.base_prefix):
    if not p.startswith(sys.argv[1]):
        raise SystemExit(f"staged Python still uses {p}")
EOF
echo "environment staged in $dest"
