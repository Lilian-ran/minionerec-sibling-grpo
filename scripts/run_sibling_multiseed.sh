#!/usr/bin/env bash
set -euo pipefail

: "${OUTPUT_ROOT:?Set OUTPUT_ROOT to the experiment output directory}"
script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
for seed in 42 7 2026; do
  for method in vanilla sibling; do
    bash "$script_dir/train_and_evaluate.sh" "$OUTPUT_ROOT/${method}_2k_seed${seed}" 2000 "$seed" 0.04 "$method"
  done
done

