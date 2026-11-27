#!/usr/bin/env bash
set -euo pipefail

# Run after integrating this repository's sibling advantage into MiniOneRec.
# Required environment variables:
#   MINIONEREC_ROOT  - upstream MiniOneRec checkout
#   MODEL_PATH       - shared Qwen2.5-1.5B SFT checkpoint
#   OUTPUT_ROOT      - directory for checkpoints and validation predictions

: "${MINIONEREC_ROOT:?Set MINIONEREC_ROOT}"
: "${MODEL_PATH:?Set MODEL_PATH}"
: "${OUTPUT_ROOT:?Set OUTPUT_ROOT}"

cd "${MINIONEREC_ROOT}"
for budget in 5000 10000 20000; do
  output_dir="${OUTPUT_ROOT}/grpo_${budget}_seed42"
  python rl.py \
    --model_path "${MODEL_PATH}" \
    --train_file data/Amazon/train/Industrial_and_Scientific_5_2016-10-2018-11.csv \
    --eval_file data/Amazon/valid/Industrial_and_Scientific_5_2016-10-2018-11.csv \
    --info_file data/Amazon/info/Industrial_and_Scientific_5_2016-10-2018-11.txt \
    --sid_index_path data/Amazon/index/Industrial_and_Scientific.index.json \
    --item_meta_path data/Amazon/index/Industrial_and_Scientific.item.json \
    --category Industrial_and_Scientific \
    --output_dir "${output_dir}" \
    --train_batch_size 4 \
    --eval_batch_size 4 \
    --gradient_accumulation_steps 2 \
    --num_train_epochs 1 \
    --learning_rate 3e-6 \
    --beta 0.01 \
    --reward_type ranking \
    --num_generations 4 \
    --beam_search True \
    --max_train_samples "${budget}" \
    --seed 42 \
    --report_to none
done

