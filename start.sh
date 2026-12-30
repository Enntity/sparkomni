#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# SparkOmni launcher: native Glitter SM121 server + Studio Gateway (+ optional Token2Wav vocoder).
#
# Usage:
#   ./start.sh                 start native glitter serve-sparkomni (:8018) + Studio UI (:8080)
#   ./start.sh stop            stop running SparkOmni processes
#   ./start.sh status          check /health of Glitter backend & Studio gateway
#   ./start.sh smoke           run end-to-end API/SSE/duplex verification
#   ./start.sh cli [args...]   run SparkOmni interactive terminal client
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"
if [[ -f .env ]]; then set -a; . ./.env; set +a; fi

GLITTER_BIN=${GLITTER_BIN:-$HOME/glitter-minicpmo/build/glitter}
MODEL_PACK=${MODEL_PACK:-$HOME/models/minicpmo-5.5-nvfp4.sparkle}
HOST=${HOST:-0.0.0.0}
ENGINE_PORT=${ENGINE_PORT:-8018}
STUDIO_PORT=${STUDIO_PORT:-8080}
TOKEN2WAV_URL=${TOKEN2WAV_URL:-}
MAX_CTX=${MAX_CTX:-262144}
CHUNK=${CHUNK:-16384}
PID_DIR=${PID_DIR:-/tmp/sparkomni-pids}
mkdir -p "$PID_DIR"

cmd=${1:-start}
shift || true

case "$cmd" in
  stop)
    for f in "$PID_DIR"/*.pid; do
      [[ -f "$f" ]] || continue
      pid=$(cat "$f")
      if kill -0 "$pid" 2>/dev/null; then
        kill "$pid" 2>/dev/null || true
      fi
      rm -f "$f"
    done
    echo "[sparkomni] stopped"
    ;;
  status)
    curl -sf "http://127.0.0.1:${STUDIO_PORT}/health" | python3 -m json.tool || \
    curl -sf "http://127.0.0.1:${ENGINE_PORT}/health" | python3 -m json.tool
    ;;
  smoke)
    python3 install/smoke.py --url "http://127.0.0.1:${STUDIO_PORT}" "$@"
    ;;
  cli)
    python3 clients/sparkomni_cli.py --url "http://127.0.0.1:${STUDIO_PORT}" "$@"
    ;;
  start)
    if [[ ! -x "$GLITTER_BIN" ]]; then
      echo "[sparkomni] ERROR: GLITTER_BIN not executable: $GLITTER_BIN" >&2
      exit 1
    fi
    "$GLITTER_BIN" serve-sparkomni \
      --model "$MODEL_PACK" \
      --host "$HOST" \
      --port "$ENGINE_PORT" \
      --max-ctx "$MAX_CTX" \
      --chunk "$CHUNK" \
      --web-dir "$PWD/web" \
      >"$PID_DIR/engine.log" 2>&1 &
    echo $! >"$PID_DIR/engine.pid"

    echo -n "[sparkomni] waiting for Glitter SM121 engine on :${ENGINE_PORT}"
    for _ in $(seq 1 90); do
      if curl -sf "http://127.0.0.1:${ENGINE_PORT}/health" >/dev/null 2>&1; then
        echo " READY"
        break
      fi
      echo -n "."
      sleep 0.5
    done

    gw_args=(--backend "http://127.0.0.1:${ENGINE_PORT}" --host "$HOST" --port "$STUDIO_PORT" --web-dir "$PWD/web")
    if [[ -n "$TOKEN2WAV_URL" ]]; then
      gw_args+=(--token2wav "$TOKEN2WAV_URL")
    fi
    python3 gateway/omni_gateway.py "${gw_args[@]}" >"$PID_DIR/gateway.log" 2>&1 &
    echo $! >"$PID_DIR/gateway.pid"
    sleep 0.4
    echo "[sparkomni] Live Studio: http://127.0.0.1:${STUDIO_PORT}"
    echo "[sparkomni] Native API:  http://127.0.0.1:${ENGINE_PORT}"
    ;;
  *)
    echo "Usage: ./start.sh [start|stop|status|smoke|cli]" >&2
    exit 2
    ;;
esac
