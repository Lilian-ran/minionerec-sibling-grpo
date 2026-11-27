#!/usr/bin/env bash
set -euo pipefail

# Fair paired comparison: only sibling_grpo changes inside each seed pair.
: "${MINIONEREC_ROOT:?Set MINIONEREC_ROOT}"
: "${MODEL_PATH:?Set MODEL_PATH}"
: "${OUTPUT_ROOT:?Set OUTPUT_ROOT}"

cd "${MINIONEREC_ROOT}"
for seed in 42 7 2026; do
  for method in vanilla sibling; do
    sibling=False
    if [[ "${method}" == "sibling" ]]; then sibling=True; fi
    output_dir="${OUTPUT_ROOT}/${method}_2k_seed${seed}"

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
      --beta 0.04 \
      --reward_type ranking \
      --num_generations 4 \
      --beam_search True \
      --max_train_samples 2000 \
      --sibling_grpo "${sibling}" \
      --sibling_alpha 0.5 \
      --seed "${seed}" \
      --report_to none
  done
done

