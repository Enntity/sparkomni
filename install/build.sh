#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Build SparkOmni against the pinned public Apache-2.0 Glitter SDK (install/glitter-source.json).
#
# Usage:
#   install/build.sh --native [--prefix DIR]   build native sparkomni-server + libglitter_sparkle_minicpmo.so
#   install/build.sh --docker                  build the SparkOmni Docker image and print its tag
#   install/build.sh --tag                     print the deterministic Docker image tag
set -euo pipefail
here=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
product=$(cd "$here/.." && pwd)

mode=native
prefix=${SPARKOMNI_PREFIX:-$HOME/.local/share/sparkomni}
while [[ $# -gt 0 ]]; do
  case "$1" in
    --native) mode=native; shift ;;
    --docker) mode=docker; shift ;;
    --tag) mode=tag; shift ;;
    --prefix) prefix=${2:?--prefix requires a path}; shift 2 ;;
    -h|--help)
      sed -n '2,10p' "$0"
      exit 0
      ;;
    *) echo "unknown option: $1" >&2; exit 2 ;;
  esac
done

tree_hash() {
  if git -C "$product" rev-parse HEAD >/dev/null 2>&1; then
    {
      git -C "$product" rev-parse HEAD:install 2>/dev/null || true
      git -C "$product" rev-parse HEAD:sparkle 2>/dev/null || true
      git -C "$product" rev-parse HEAD:gateway 2>/dev/null || true
      git -C "$product" rev-parse HEAD:web 2>/dev/null || true
    } | sha1sum | cut -c1-12
  else
    echo "local"
  fi
}

image_tag() {
  echo "${SPARKOMNI_IMAGE_REPO:-ghcr.io/enntity/sparkomni}:$(tree_hash)"
}

if [[ "$mode" == "tag" ]]; then
  image_tag
  exit 0
fi

read -r repo commit pin_tree < <(python3 -c 'import json,sys; m=json.load(open(sys.argv[1])); print(m["repository"], m["commit"], m["tree"])' "$here/glitter-source.json")
[[ $commit =~ ^[0-9a-f]{40}$ && $pin_tree =~ ^[0-9a-f]{40}$ ]] || {
  echo "install/glitter-source.json: invalid commit/tree pin" >&2
  exit 2
}

jobs=${GLITTER_BUILD_JOBS:-$(awk -v cores="$(nproc 2>/dev/null || sysctl -n hw.ncpu 2>/dev/null || echo 4)" \
  '/^MemAvailable:/ { j = int($2 / 2097152); if (j > cores) j = cores; if (j < 4) j = 4; print j }' \
  /proc/meminfo 2>/dev/null || echo 4)}
[[ ${jobs:-} =~ ^[1-9][0-9]*$ ]] || jobs=4

cache_root=${SPARKOMNI_BUILD_DIR:-$HOME/.cache/sparkomni}
mkdir -p "$cache_root"
context=$(mktemp -d "$cache_root/build.XXXXXX")
trap 'rm -rf "$context"' EXIT

echo "[sparkomni-build] fetching pinned public Glitter SDK ($commit)..." >&2
git init -q "$context/engine"
GIT_LFS_SKIP_SMUDGE=1 git -C "$context/engine" fetch -q --depth 1 "$repo" "$commit"
GIT_LFS_SKIP_SMUDGE=1 git -C "$context/engine" -c advice.detachedHead=false checkout -q --detach FETCH_HEAD
actual_tree=$(git -C "$context/engine" rev-parse 'HEAD^{tree}')
if [[ "$actual_tree" != "$pin_tree" ]]; then
  echo "[sparkomni-build] ERROR: fetched Glitter tree $actual_tree != pinned $pin_tree" >&2
  exit 1
fi

if [[ "$mode" == "native" ]]; then
  mkdir -p "$prefix"
  cuda_flag=OFF
  nvcc_args=()
  if [[ -x /usr/local/cuda/bin/nvcc ]] || command -v nvcc >/dev/null 2>&1; then
    nvcc_bin=${CUDACXX:-$(command -v nvcc || echo /usr/local/cuda/bin/nvcc)}
    cuda_flag=ON
    nvcc_args=(-DCMAKE_CUDA_COMPILER="$nvcc_bin" -DGLITTER_CUDA_ARCH="${GLITTER_CUDA_ARCH:-sm_121a}")
  fi
  gen_args=()
  if command -v ninja >/dev/null 2>&1; then
    gen_args=(-GNinja)
  fi

  echo "[sparkomni-build] building Glitter core SDK + SparkOmni Sparkle ($jobs jobs, CUDA=$cuda_flag)..." >&2
  cmake -S "$context/engine" -B "$context/core-out" "${gen_args[@]}" \
    -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_INSTALL_PREFIX="$prefix" \
    -DCMAKE_INSTALL_LIBDIR=lib \
    -DGLITTER_CUDA="$cuda_flag" \
    -DGLITTER_TRT=OFF \
    "${nvcc_args[@]}" >&2
  cmake --build "$context/core-out" --target glitter glitter_runtime glitter_trt -j "$jobs" >&2
  cmake --install "$context/core-out" >&2

  cmake -S "$product/sparkle" -B "$context/sparkle-out" "${gen_args[@]}" \
    -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_PREFIX_PATH="$prefix" \
    -DCMAKE_INSTALL_PREFIX="$prefix" \
    -DCMAKE_INSTALL_LIBDIR=lib \
    "${nvcc_args[@]}" >&2
  cmake --build "$context/sparkle-out" -j "$jobs" >&2
  cmake --install "$context/sparkle-out" >&2

  echo "[sparkomni-build] installed: $prefix/bin/sparkomni-server" >&2
  echo "$prefix/bin/sparkomni-server"
  exit 0
fi

# Docker image build
img=$(image_tag)
cp -a "$product/install" "$product/sparkle" "$product/gateway" "$product/web" "$product/clients" \
      "$product/LICENSE" "$product/NOTICE" "$context/"
cp "$here/dockerignore" "$context/.dockerignore"
echo "[sparkomni-build] building Docker image $img ($jobs jobs)..." >&2
docker build --build-arg "SOURCE_TREE=$(tree_hash)" --build-arg "BUILD_JOBS=$jobs" \
  -f "$context/install/Dockerfile" -t "$img" "$context" >&2
echo "$img"
