#!/usr/bin/env bash
# Build the pinned llama-server (CPU only). Network: one git clone. No sudo.
# Provenance: new in P04; the pin and flags are the ones used for the protocol test.
set -euo pipefail
DEST=${1:?usage: build_llama.sh <dir outside the repository> [jobs]}
JOBS=${2:-2}
TAG=b13000
COMMIT=8b8de44c287ae2390adbb7a6d7e251f514602c43
[ -d "$DEST/.git" ] || git clone --depth 1 --branch "$TAG" https://github.com/ggml-org/llama.cpp "$DEST"
[ "$(git -C "$DEST" rev-parse HEAD)" = "$COMMIT" ] || { echo "revision drift: expected $COMMIT" >&2; exit 1; }
cmake -S "$DEST" -B "$DEST/build" -DCMAKE_BUILD_TYPE=Release -DGGML_NATIVE=OFF -DGGML_AVX2=ON \
  -DGGML_FMA=ON -DGGML_F16C=ON -DLLAMA_CURL=OFF -DLLAMA_OPENSSL=OFF -DLLAMA_BUILD_TESTS=OFF
cmake --build "$DEST/build" -j "$JOBS" --target llama-server
"$DEST/build/bin/llama-server" --version
uname -m
c++ --version | head -1
