#!/usr/bin/env bash
set -euo pipefail

: "${OUTPUT_ROOT:?Set OUTPUT_ROOT to the experiment output directory}"
script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
for budget in 5000 10000 20000; do
  bash "$script_dir/train_and_evaluate.sh" "$OUTPUT_ROOT/grpo_${budget}_seed42" "$budget" 42 0.01 vanilla
done

