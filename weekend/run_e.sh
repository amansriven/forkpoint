#!/usr/bin/env bash
# Run E: resume a 32,000-token session cached, cold, and after restarts.
# Needs the `lmcache` command (pip install lmcache). Results go to results/E_*.json.
set -euo pipefail
cd "$(dirname "$0")"
PY=${PY:-python}
RESULTS=${FORKPOINT_RESULTS:-results}
PORT=${LMCACHE_PORT:-5555}
# The disk tier should be on the node's local SSD, not a network filesystem.
L2_DIR=${LMCACHE_L2_DIR:-${TMPDIR:-/tmp}/forkpoint-lmcache-l2}
L2_ADAPTER=${LMCACHE_L2_ADAPTER:-"{\"type\": \"fs\", \"base_path\": \"$L2_DIR\", \"shared\": true}"}
mkdir -p "$RESULTS"

SERVER=""
stop_server() {
  if [[ -n "$SERVER" ]]; then
    kill -9 "$SERVER" 2>/dev/null || true
    wait "$SERVER" 2>/dev/null || true
    SERVER=""
  fi
}
trap stop_server EXIT

start_server() {
  lmcache server --host 127.0.0.1 --port "$PORT" --l1-size-gb 16 --eviction-policy LRU \
    --l2-adapter "$L2_ADAPTER" > "$RESULTS/lmcache_server_$1.log" 2>&1 &
  SERVER=$!
  for _ in $(seq 120); do
    "$PY" -c "import socket,sys; s=socket.socket(); sys.exit(s.connect_ex(('127.0.0.1', $PORT)))" && return
    kill -0 "$SERVER" 2>/dev/null || { echo "lmcache server exited; see $RESULTS/lmcache_server_$1.log" >&2; exit 1; }
    sleep 1
  done
  echo "lmcache server didn't open port $PORT" >&2; exit 1
}

echo "== E: cached and cold, no LMCache"
"$PY" run_resume.py local

echo "== E: LMCache"
rm -rf "$L2_DIR"; mkdir -p "$L2_DIR"
start_server first
"$PY" run_resume.py lmcache --phase store --port "$PORT"
"$PY" run_resume.py lmcache --phase load --label engine_restart --port "$PORT"

# Crash the LMCache server (SIGKILL, as a machine failure would) and bring it
# back on the same disk tier. Its memory tier is gone; only disk can help.
stop_server
start_server restarted
"$PY" run_resume.py lmcache --phase load --label full_restart --port "$PORT"
stop_server
echo "== E done; disk tier holds $(du -sh "$L2_DIR" | cut -f1)"
