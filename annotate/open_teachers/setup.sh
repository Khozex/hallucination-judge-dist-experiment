#!/usr/bin/env bash
# Builds the pinned llama.cpp and prepares one teacher's weights.
#   usage: open_teachers/setup.sh <gptoss|muse|qwen38>
# For a GPU other than NVIDIA, set LLAMA_CMAKE_FLAGS (default: -DGGML_CUDA=ON).
set -euo pipefail

NAME=$1
LLAMA_TAG=v0.7.0

cd "$(dirname "$0")/.."
CONFIG=teachers/$NAME.json
WORK=$PWD/.llama
LLAMA=$WORK/llama.cpp
config() { python3 -c 'import json, sys; print(json.load(open(sys.argv[1]))[sys.argv[2]])' "$CONFIG" "$1"; }
hf() { uvx --from huggingface_hub hf download "$@"; }

if [ ! -x "$LLAMA/build/bin/llama-server" ]; then
  git clone --depth 1 --branch "$LLAMA_TAG" https://github.com/ggml-org/llama.cpp "$LLAMA"
  # shellcheck disable=SC2086
  cmake -S "$LLAMA" -B "$LLAMA/build" -DCMAKE_BUILD_TYPE=Release ${LLAMA_CMAKE_FLAGS:--DGGML_CUDA=ON}
  cmake --build "$LLAMA/build" --parallel --target llama-server llama-quantize
fi

convert() { # <weights directory> <output> [extra arguments]
  [ -d "$LLAMA/.venv" ] || uv venv "$LLAMA/.venv"
  uv pip install --python "$LLAMA/.venv" -r "$LLAMA/requirements/requirements-convert_hf_to_gguf.txt"
  "$LLAMA/.venv/bin/python" "$LLAMA/convert_hf_to_gguf.py" "$1" --outfile "$2" "${@:3}"
}

mkdir -p "$WORK/gguf"
WEIGHTS=$WORK/weights/$NAME
GGUF=$WORK/gguf/$(config gguf)
if [ ! -f "$GGUF" ]; then
  case $NAME in
  muse)
    hf meta-models/Muse-Glimmer-30B-GGUF "$(config gguf)" \
      --revision b44f1072cf75e918a1b82a3a17b45c4389b076e7 --local-dir "$WORK/gguf"
    ;;
  gptoss)
    hf "$(config weights_repo)" --revision "$(config weights_rev)" --local-dir "$WEIGHTS"
    convert "$WEIGHTS" "$GGUF.part"
    mv "$GGUF.part" "$GGUF"
    ;;
  qwen38)
    hf "$(config weights_repo)" --revision "$(config weights_rev)" --local-dir "$WEIGHTS"
    convert "$WEIGHTS" "$WORK/gguf/$NAME-bf16.gguf" --outtype bf16
    "$LLAMA/build/bin/llama-quantize" "$WORK/gguf/$NAME-bf16.gguf" "$GGUF.part" "$(config quant)"
    mv "$GGUF.part" "$GGUF"
    rm "$WORK/gguf/$NAME-bf16.gguf"
    ;;
  esac
fi

echo "$(config gguf_sha256)  $GGUF" | sha256sum --check
