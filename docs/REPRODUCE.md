# 在单卡上复现实验

只想了解评估修正时，可以先运行[首页的 CPU 测试](../README.md#快速验证)。下面的步骤从固定版本的 MiniOneRec 出发，在一张支持 BF16 的 NVIDIA GPU 上训练、生成验证集候选，并为同一份预测计算 SID 级和商品级 HR/NDCG。

## 1. 准备代码、数据与环境

从本扩展仓库根目录运行。示例使用 Linux Bash、Python 3.11 和 CUDA 12.4。上游这个提交已包含本次使用的 Amazon Industrial 训练集、验证集、商品资料和三层 SID 索引。两个补丁分别接入当时使用的单卡 SFT 保存设置、GRPO 样本预算和兄弟分支优势计算。

```bash
export EXT_ROOT="$PWD"
export MINIONEREC_ROOT="$EXT_ROOT/../MiniOneRec-upstream"
export OUTPUT_ROOT="$EXT_ROOT/outputs"
export CUDA_VISIBLE_DEVICES=0

git clone https://github.com/AkaliKong/MiniOneRec.git "$MINIONEREC_ROOT"
git -C "$MINIONEREC_ROOT" checkout --detach 5f4f733cfda387f7f6f8f158db0d300eed9471c6
git -C "$MINIONEREC_ROOT" apply --check "$EXT_ROOT"/patches/*.patch
git -C "$MINIONEREC_ROOT" apply "$EXT_ROOT"/patches/*.patch

python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install --index-url https://download.pytorch.org/whl/cu124 torch==2.6.0
python -m pip install -r requirements-training.txt -e .
python -m unittest discover -s tests -v
```

训练依赖按实验环境列在 [requirements-training.txt](../requirements-training.txt) 中。首次加载底座时需要访问 Hugging Face，也可以把 `BASE_MODEL` 设为已经下载的 Qwen2.5-1.5B 目录。多组训练会各自保留最终权重和验证预测，准备磁盘空间时请按运行组数估算。

## 2. 建立共用的 SFT 起点

```bash
bash scripts/train_shared_sft.sh
export MODEL_PATH="$OUTPUT_ROOT/full_1p5b_retrain_seed42/final_checkpoint"
bash scripts/evaluate_checkpoint.sh "$MODEL_PATH" "$OUTPUT_ROOT/sft_validation"
```

如果已有包含新增 SID 词表的同一份 SFT 权重和 tokenizer，可直接将 `MODEL_PATH` 指向该目录，从验证步骤开始。历史共用 SFT 的 `model.safetensors` SHA-256 为 `91ca7d47edd16d2dc76c74448cf34753b0316d9dc67d2c3e654f4a8817ef2a06`，用于识别原实验权重。重新训练得到的权重和指标可能有差异。预算对照表里 SFT 对应的 0 条指 GRPO 样本数。

## 3. 训练并评估

只跑一个对照可以先用前两条命令，比较 seed 42 下的 Vanilla 和 Sibling。要重跑全部实验，可改用后面的两个批处理脚本。单组入口的参数依次为输出目录、样本预算、种子、KL 系数、方法，以及可选的全局优势权重。

```bash
bash scripts/train_and_evaluate.sh "$OUTPUT_ROOT/example_vanilla" 2000 42 0.04 vanilla
bash scripts/train_and_evaluate.sh "$OUTPUT_ROOT/example_sibling" 2000 42 0.04 sibling 0.5
```

默认用每条样本自己的答案计算训练奖励。原实验使用「按历史序列查最后一个答案」的规则，并将验证集的答案并入查找表。仓库里的历史 GRPO 数字均来自旧规则。要对照旧实现，可使用独立的输出目录显式运行下方命令。每组目录的 `reward_target_mode.txt` 会记录实际使用的规则。

```bash
LEGACY_REWARD_LOOKUP=True bash scripts/train_and_evaluate.sh "$OUTPUT_ROOT/legacy_vanilla" 2000 42 0.04 vanilla
LEGACY_REWARD_LOOKUP=True bash scripts/train_and_evaluate.sh "$OUTPUT_ROOT/legacy_sibling" 2000 42 0.04 sibling 0.5
```

只检查奖励目标覆盖时，无需 GPU 或模型权重。

```bash
python scripts/audit_reward_targets.py --data-root "$MINIONEREC_ROOT/data/Amazon"
```

| 批处理命令 | 实验 |
|---|---|
| `bash scripts/run_budget_sweep.sh` | 同一 SFT 起点，seed 42，普通 GRPO 的 5k、10k、20k 训练规模，KL 系数 0.01 |
| `bash scripts/run_sibling_multiseed.sh` | 同一 SFT 起点，每组 2k 条，种子 42、7 和 2026 分别比较 Vanilla 与 Sibling，KL 系数 0.04 |

**抽样单位。** 上游将历史 SID 预测、商品标题到 SID、标题历史到下一 SID 三类任务拼接为训练集，按运行种子打乱后取前 N 条。一个种子内，两种方法看到相同的 2,000 条训练样本；不同种子的子集可以不同。训练时每条提示生成 4 个候选，学习率为 `3e-6`，单卡批量 4，梯度累积 2，训练 1 轮。保留原实验的种子传递方式：命令行种子用于数据打乱和训练入口初始化，TRL 配置内的种子沿用上游默认值。

**权重消融。** 全组与兄弟分支等权时传 `sibling 0.5`。将最后两个参数改为 `sibling 0.75`，使用新的输出目录，就能复核不同权重的对照。只有 seed 42 另测了 0.25。各组已发布的结果见[消融表](../results/sibling_alpha_ablation.csv)。

## 4. 读取与复核结果

训练脚本用每个 GRPO 运行的 `final_checkpoint` 做目录前缀约束的 beam search，在完整的 4,532 条验证样本上解码。beam 宽度 50，生成上限 16 个 token，长度惩罚 0，默认每批 2 条。每组输出：

- `evaluation_valid/valid_beam50.json` 保存按验证样本顺序生成的候选。
- `evaluation_valid/item_level_metrics.json` 中，`checkpoint.sid_level` 和 `checkpoint.item_level` 分别对应两种计分口径；例如 `checkpoint.item_level.ndcg["10"]`。同码商品按训练集目标商品频次展开。
- `final_checkpoint/` 保存这一组的模型和 tokenizer，可用 `bash scripts/evaluate_checkpoint.sh CHECKPOINT OUTPUT_DIR` 单独重做验证。

如果已有上游格式的预测，可以跳过训练和解码，在 CPU 上只用 Python 标准库重新计分。严格校验按行核对历史提示和目标 SID，也接受带对应用户、商品标识的预测。旧的仅含候选列表的文件可省略 `--require-alignment`，此时需自行保证样本顺序。

```bash
dataset=Industrial_and_Scientific_5_2016-10-2018-11
data="$MINIONEREC_ROOT/data/Amazon"
python src/minionerec_ext/item_level_eval.py \
  --index "$data/index/Industrial_and_Scientific.index.json" \
  --train "$data/train/$dataset.csv" --target "$data/valid/$dataset.csv" \
  --prediction "checkpoint=$OUTPUT_ROOT/example_sibling/evaluation_valid/valid_beam50.json" \
  --require-alignment --output-dir "$OUTPUT_ROOT/rescored"
```

对照发布的[训练规模结果](../results/budget_sweep.csv)与[三种子结果](../results/sibling_grpo_multiseed.csv)时，请同时核对验证集、商品级计分和训练奖励规则。修正奖励后需要重新训练，单独对已有预测重新计分只能检查评估环节。

