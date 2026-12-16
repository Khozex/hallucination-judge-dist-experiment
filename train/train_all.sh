#!/usr/bin/env bash
# Trains the 51 students one after the other, skipping the ones already trained.
#   usage: train/train_all.sh <cuda|rocm>
set -euo pipefail

GPU=$1
cd "$(dirname "$0")"
for seed in 42 43 44; do
  for source in fable gemini sol majority gptoss muse qwen38 majority_open gold; do
    for variant in full verdict; do
      [ "$source/$variant" = gold/full ] && continue # the human labels have no reasoning
      [ -d "../models/$source/$variant/seed$seed/adapter" ] && continue
      uv run --extra "$GPU" python train.py "$source" "$variant" "$seed"
    done
  done
done
