#!/usr/bin/env bash
# Serves one teacher on http://127.0.0.1:8080 until interrupted.
#   usage: open_teachers/serve.sh <gptoss|muse|qwen38> [parallel slots, default 4]
# Use fewer slots if the context does not fit in GPU memory.
set -euo pipefail

NAME=$1
SLOTS=${2:-4}
REASONING_BUDGET=2048
TOKENS_PER_SLOT=$((8192 + REASONING_BUDGET)) # input and answer, plus the reasoning

cd "$(dirname "$0")/.."
GGUF=$(python3 -c 'import json, sys; print(json.load(open(sys.argv[1]))["gguf"])' "teachers/$NAME.json")

exec .llama/llama.cpp/build/bin/llama-server --model ".llama/gguf/$GGUF" \
  --host 127.0.0.1 --port 8080 --jinja \
  --n-gpu-layers 999 --flash-attn on \
  --parallel "$SLOTS" --ctx-size $((SLOTS * TOKENS_PER_SLOT))
