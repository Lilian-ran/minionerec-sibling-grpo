#!/usr/bin/env bash
set -euo pipefail

if [[ $# -ne 2 ]]; then
  echo "Usage: MINIONEREC_ROOT=/path/to/MiniOneRec bash $0 CHECKPOINT OUTPUT_DIR" >&2
  exit 2
fi
: "${MINIONEREC_ROOT:?Set MINIONEREC_ROOT to the upstream MiniOneRec checkout}"

extension_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
data_root="${DATA_ROOT:-$MINIONEREC_ROOT/data/Amazon}"
category=Industrial_and_Scientific
dataset="${category}_5_2016-10-2018-11"
train="$data_root/train/$dataset.csv"
valid="$data_root/valid/$dataset.csv"
info="$data_root/info/$dataset.txt"
index="$data_root/index/$category.index.json"
generator="$MINIONEREC_ROOT/evaluate.py"
checkpoint="$1"
output="$2"
python_bin="${PYTHON:-python}"

for file in "$generator" "$checkpoint/config.json" "$train" "$valid" "$info" "$index"; do
  if [[ ! -f "$file" ]]; then
    echo "Missing required file: $file" >&2
    exit 1
  fi
done

mkdir -p -- "$output"
staging="$(mktemp -d "$output/.eval.XXXXXXXX")"
trap 'rm -f -- "$staging/valid_beam50.json" "$staging/item_level_metrics.json"; rmdir -- "$staging"' EXIT
export TOKENIZERS_PARALLELISM=false
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"

"$python_bin" "$generator" \
  --base_model "$checkpoint" \
  --info_file "$info" \
  --category "$category" \
  --test_data_path "$valid" \
  --result_json_data "$staging/valid_beam50.json" \
  --batch_size "${EVAL_BATCH_SIZE:-2}" \
  --num_beams 50 --max_new_tokens 16 --length_penalty 0.0

"$python_bin" "$extension_root/src/minionerec_ext/item_level_eval.py" \
  --index "$index" --train "$train" --target "$valid" \
  --prediction "checkpoint=$staging/valid_beam50.json" --require-alignment \
  --output-dir "$staging" > /dev/null

mv -f -- "$staging/valid_beam50.json" "$staging/item_level_metrics.json" "$output/"
echo "Validation predictions: $output/valid_beam50.json"
echo "Item-level metrics: $output/item_level_metrics.json"
