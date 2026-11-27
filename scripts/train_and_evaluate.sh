#!/usr/bin/env bash
set -euo pipefail

if (( $# < 5 || $# > 6 )); then
  echo "Usage: bash $0 RUN_DIR TRAIN_SAMPLES SEED BETA vanilla|sibling [GLOBAL_WEIGHT]" >&2
  exit 2
fi
: "${MINIONEREC_ROOT:?Set MINIONEREC_ROOT to the patched upstream checkout}"
: "${MODEL_PATH:?Set MODEL_PATH to the shared SFT checkpoint}"

run_dir=$1
budget=$2
seed=$3
beta=$4
alpha=${6:-0.5}
case "${LEGACY_REWARD_LOOKUP:-False}" in
  True|true|1) legacy=True; protocol=legacy_merged_lookup ;;
  False|false|0) legacy=False; protocol=row_completion ;;
  *) echo "LEGACY_REWARD_LOOKUP must be True or False" >&2; exit 2 ;;
esac
case "$5" in
  vanilla) sibling=False ;;
  sibling) sibling=True ;;
  *) echo "Expected vanilla or sibling, got $5" >&2; exit 2 ;;
esac

script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
MINIONEREC_ROOT="$(cd "$MINIONEREC_ROOT" && pwd)"
export MINIONEREC_ROOT
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
export TOKENIZERS_PARALLELISM=false
data_dir=${DATA_ROOT:-"$MINIONEREC_ROOT/data/Amazon"}
DATA_ROOT="$(cd "$data_dir" && pwd)"
export DATA_ROOT
model=$MODEL_PATH
if [[ -d "$model" ]]; then model="$(cd "$model" && pwd)"; fi
mkdir -p "$run_dir"
run_dir="$(cd "$run_dir" && pwd)"
if [[ -e "$run_dir/final_checkpoint" ]]; then
  echo "A final_checkpoint already exists in $run_dir. Choose a new run directory or use evaluate_checkpoint.sh." >&2
  exit 1
fi
if [[ -f "$run_dir/reward_target_mode.txt" ]] && [[ "$(<"$run_dir/reward_target_mode.txt")" != "$protocol" ]]; then
  echo "This directory belongs to a different reward protocol. Choose a new run directory." >&2
  exit 1
fi
echo "$protocol" > "$run_dir/reward_target_mode.txt"

category=Industrial_and_Scientific
split_name=${category}_5_2016-10-2018-11
cd "$MINIONEREC_ROOT"
"${PYTHON:-python}" rl.py \
  --model_path "$model" --category "$category" --output_dir "$run_dir" \
  --train_file "$DATA_ROOT/train/$split_name.csv" --eval_file "$DATA_ROOT/valid/$split_name.csv" \
  --info_file "$DATA_ROOT/info/$split_name.txt" \
  --sid_index_path "$DATA_ROOT/index/$category.index.json" --item_meta_path "$DATA_ROOT/index/$category.item.json" \
  --seed "$seed" --max_train_samples "$budget" --sample_train False \
  --train_batch_size 4 --eval_batch_size 4 --gradient_accumulation_steps 2 --num_train_epochs 1 \
  --learning_rate 3e-6 --beta "$beta" --reward_type ranking --num_generations 4 --beam_search True \
  --sibling_grpo "$sibling" --sibling_alpha "$alpha" --legacy_reward_lookup "$legacy" \
  --dynamic_sampling False --sync_ref_model False --mask_all_zero False \
  --test_during_training False --eval_strategy epoch --save_strategy no --report_to none

bash "$script_dir/evaluate_checkpoint.sh" "$run_dir/final_checkpoint" "$run_dir/evaluation_valid"
