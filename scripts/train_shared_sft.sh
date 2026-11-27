#!/usr/bin/env bash
set -euo pipefail

: "${MINIONEREC_ROOT:?Set MINIONEREC_ROOT to the patched upstream MiniOneRec checkout}"
: "${OUTPUT_ROOT:?Set OUTPUT_ROOT to the experiment output directory}"

python_bin="${PYTHON:-python}"
base_model="${BASE_MODEL:-Qwen/Qwen2.5-1.5B}"
data_root="${DATA_ROOT:-$MINIONEREC_ROOT/data/Amazon}"
category=Industrial_and_Scientific
dataset="${category}_5_2016-10-2018-11"
trainer="$MINIONEREC_ROOT/sft.py"
train="$data_root/train/$dataset.csv"
valid="$data_root/valid/$dataset.csv"
index="$data_root/index/$category.index.json"
metadata="$data_root/index/$category.item.json"
output="$OUTPUT_ROOT/full_1p5b_retrain_seed42"

for file in "$trainer" "$train" "$valid" "$index" "$metadata"; do
  if [[ ! -f "$file" ]]; then
    echo "Missing required file: $file" >&2
    exit 1
  fi
done

export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
export WANDB_MODE=disabled
export TOKENIZERS_PARALLELISM=false

# The pinned trainer evaluates and saves every 5% of the run and reloads the
# best validation-loss checkpoint before exporting final_checkpoint.
"$python_bin" "$trainer" \
  --base_model "$base_model" \
  --train_file "$train" --eval_file "$valid" \
  --sid_index_path "$index" --item_meta_path "$metadata" \
  --category "$category" --output_dir "$output" \
  --sample -1 --seed 42 --num_epochs 3 \
  --batch_size 64 --micro_batch_size 8 --learning_rate 3e-4 \
  --cutoff_len 512 --train_from_scratch False --freeze_LLM False \
  --save_only_model True

echo "Shared SFT checkpoint: $output/final_checkpoint"
