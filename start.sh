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
TOKEN2WAV_PORT=${TOKEN2WAV_PORT:-8019}
TOKEN2WAV_URL=${TOKEN2WAV_URL:-}
TOKEN2WAV_DOCKER=${TOKEN2WAV_DOCKER:-0}
TOKEN2WAV_IMAGE=${TOKEN2WAV_IMAGE:-sparkomni-token2wav:latest}
TOKEN2WAV_CONTAINER=${TOKEN2WAV_CONTAINER:-sparkomni-token2wav}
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
    if command -v docker >/dev/null 2>&1 && docker ps -q -f "name=^${TOKEN2WAV_CONTAINER}$" | grep -q .; then
      docker rm -f "$TOKEN2WAV_CONTAINER" >/dev/null 2>&1 || true
    fi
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
    if [[ "$TOKEN2WAV_DOCKER" == "1" ]] && command -v docker >/dev/null 2>&1; then
      docker rm -f "$TOKEN2WAV_CONTAINER" >/dev/null 2>&1 || true
      t2w_mounts=(-v "${MODEL_PACK}/token2wav:/token2wav:ro" -v "$PWD/gateway:/app:ro")
      t2w_args=(--model-dir /token2wav --host 127.0.0.1 --port "$TOKEN2WAV_PORT")
      if [[ -n "${TOKEN2WAV_REF_WAV:-}" && -f "${TOKEN2WAV_REF_WAV}" ]]; then
        t2w_mounts+=(-v "${TOKEN2WAV_REF_WAV}:/ref.wav:ro")
        t2w_args+=(--ref-wav /ref.wav)
      fi
      docker run -d --name "$TOKEN2WAV_CONTAINER" --gpus all --network host \
        --label io.enntity.owner="${ACCORD_OWNER:-sparkomni}" \
        --label io.enntity.job="sparkomni-token2wav" \
        "${t2w_mounts[@]}" \
        "$TOKEN2WAV_IMAGE" \
        "${t2w_args[@]}" \
        >"$PID_DIR/token2wav.cid"
      TOKEN2WAV_URL="http://127.0.0.1:${TOKEN2WAV_PORT}"
      echo -n "[sparkomni] waiting for Token2Wav 24 kHz vocoder on :${TOKEN2WAV_PORT}"
      for _ in $(seq 1 60); do
        if curl -sf "${TOKEN2WAV_URL}/health" >/dev/null 2>&1; then
          echo " READY"
          break
        fi
        echo -n "."
        sleep 0.5
      done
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
    if [[ -n "${DEMO_DIR:-}" ]]; then
      gw_args+=(--demo-assets "$DEMO_DIR")
    fi
    python3 gateway/omni_gateway.py "${gw_args[@]}" >"$PID_DIR/gateway.log" 2>&1 &
    echo $! >"$PID_DIR/gateway.pid"
    sleep 0.4
    echo "[sparkomni] Live Studio: http://127.0.0.1:${STUDIO_PORT}"
    echo "[sparkomni] Native API:  http://127.0.0.1:${ENGINE_PORT}"
    if [[ -n "$TOKEN2WAV_URL" ]]; then
      echo "[sparkomni] Vocoder:     ${TOKEN2WAV_URL} (24 kHz Token2Wav)"
    fi
    ;;
  *)
    echo "Usage: ./start.sh [start|stop|status|smoke|cli]" >&2
    exit 2
    ;;
esac
