#!/usr/bin/env bash
# Runs the 51 students and the untrained model on the test split.
#   usage: evaluate/evaluate_all.sh <cuda|rocm>
set -euo pipefail

GPU=$1
cd "$(dirname "$0")"
evaluate() { uv run --project ../train --extra "$GPU" python evaluate.py "$@"; }

evaluate untrained
for seed in 42 43 44; do
  for source in fable gemini sol majority gptoss muse qwen38 majority_open gold; do
    [ "$source" = gold ] || evaluate "$source" full "$seed"
    evaluate "$source" verdict "$seed"
  done
done
