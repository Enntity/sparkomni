#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Download the published NVFP4 Sparkle checkpoint (`Enntity/MiniCPM-o-5_5-NVFP4-Sparkle`)
# at its pinned Hugging Face revision and verify every file against
# `install/minicpmo-5.5-nvfp4.sha256`.
#
# Usage:
#   install/fetch.sh [MODEL_PACK_DIR]
#
# Writes MODEL_PACK_DIR (default ~/models/minicpmo-5.5-nvfp4.sparkle, ~23 GiB).
# Uses native `hf` / `huggingface-cli` if available, else runs a slim Python Docker
# container so nothing needs to be installed on the host. No HF login required.
set -euo pipefail
here=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
dest=${1:-${MODEL_PACK:-$HOME/models/minicpmo-5.5-nvfp4.sparkle}}
mkdir -p "$(dirname "$dest")"
dest=$(cd "$(dirname "$dest")" && pwd)/$(basename "$dest")

read -r repo rev < <(python3 -c 'import json,sys; p=json.load(open(sys.argv[1]))["checkpoints"]["minicpmo-5.5-nvfp4"]["published"]; print(p["repo"], p["revision"])' "$here/checkpoints.json")
[[ $rev =~ ^[0-9a-f]{40}$ ]] || {
  echo "[sparkomni-fetch] install/checkpoints.json: missing pinned 40-char revision" >&2
  exit 2
}

if [[ -f "$dest/.verified" && -f "$dest/sparkle.json" ]]; then
  echo "[sparkomni-fetch] already verified: $dest"
  exit 0
fi

partial="$dest.partial"
mkdir -p "$partial"

echo "[sparkomni-fetch] downloading $repo @ ${rev:0:12} -> $dest (~23 GiB)..."
if command -v hf >/dev/null 2>&1; then
  HF_HUB_DISABLE_TELEMETRY=1 hf download "$repo" --revision "$rev" --local-dir "$partial" --exclude README.md --exclude .gitattributes
  rm -rf "$partial/.cache"
elif command -v docker >/dev/null 2>&1; then
  image=python:3.12-slim@sha256:4840d514c583a4d3d8cad3940e68dee6f0f6f3635c12fcd0a3d74c21a5b93a54
  docker run --rm -e HOME=/tmp -e HF_HUB_DISABLE_TELEMETRY=1 -v "$partial:/out" "$image" sh -euc "
    pip install -q --no-cache-dir --root-user-action=ignore 'huggingface_hub[hf_xet]>=1.0,<3'
    hf download $repo --revision $rev --local-dir /out --exclude README.md --exclude .gitattributes
    rm -rf /out/.cache
    chown -R $(id -u):$(id -g) /out"
else
  echo "[sparkomni-fetch] ERROR: install huggingface_hub (\`pip install 'huggingface_hub[hf_xet]'\`) or Docker to fetch weights." >&2
  exit 1
fi

echo "[sparkomni-fetch] verifying SHA-256 checksums..."
if command -v sha256sum >/dev/null 2>&1; then
  (cd "$partial" && sha256sum --quiet -c "$here/minicpmo-5.5-nvfp4.sha256")
else
  (cd "$partial" && shasum -a 256 -c "$here/minicpmo-5.5-nvfp4.sha256" >/dev/null)
fi

rm -rf "$dest"
mv "$partial" "$dest"
touch "$dest/.verified"
echo "[sparkomni-fetch] verified OK: $dest"
