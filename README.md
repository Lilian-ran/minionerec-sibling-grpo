# MiniOneRec: Item-level Evaluation & Sibling-GRPO

这个项目在 Amazon Industrial 上研究两个问题：模型猜对三层语义 ID（SID）时，是否也推荐对了具体商品？在相同训练预算下，利用 SID 树的局部奖励能否改善商品排序？我在单卡上复现 MiniOneRec，编写商品级评估器，并把 [DASO](https://github.com/LucasXinYu/DASO) 的 Sibling-GRPO 组件接入训练器，与普通 GRPO 做配对实验。

> Upstream: [AkaliKong/MiniOneRec](https://github.com/AkaliKong/MiniOneRec)  
> Backbone: Qwen2.5-1.5B · Dataset: Amazon Industrial · Task: next-item recommendation

## 项目结果

在 4,532 条验证样本中，238 条的目标商品与其他商品共用 SID。对同一组 10k GRPO 预测，按 SID 计分的 NDCG@10 是 **0.1108**，展开成具体商品后是 **0.1036**。两次计分复用同一份模型输出，同码商品的展开会改变它们在前十名中的位置。

**历史训练有一处验证标签泄漏。** 原版训练器用历史序列查找奖励目标，遇到重复历史时，验证集的答案能覆盖训练答案。Industrial 训练集和验证集共享 294 个 SID 历史，其中 256 个在两边最后记录的目标不同。下表、训练规模对照和三种子消融中的 GRPO 分数均来自旧训练方式。新入口默认逐条读取训练样本自己的答案，修正后的训练收益尚待重新测量。[复核方式](docs/REPRODUCE.md) · [奖励目标审计](scripts/audit_reward_targets.py)

| 模块 | 结果 |
|---|---|
| 商品级评估 | 3,686 个商品中仅 31 个共用完整 SID（0.84%），却覆盖 5.25% 的验证目标。 |
| 历史训练规模对照 | 从同一 1.5B SFT 权重出发，比较 5k、10k、20k 三种样本预算。10k 的商品级 HR@10/NDCG@10 在三个预算中最高，为 `0.1461/0.1036`。 |
| 历史 Sibling-GRPO 对照 | 每个种子内两种方法使用同一批 2,000 条训练样本。三个种子上，Sibling 的商品级 HR@10 和 NDCG@10 均高于 Vanilla，按均值计算的相对差异为 `+0.82%/+0.31%`。 |

## 方法概览

```mermaid
flowchart LR
    A[商品标题与描述] --> B[文本向量]
    B --> C[RQ-VAE]
    C --> D[三层 SID]
    E[用户历史 SID] --> F[Qwen2.5 SFT]
    D --> F
    F --> G[GRPO]
    G --> H[约束 Beam Search]
    H --> I[SID-level 预测]
    I --> J[碰撞桶按训练集热度展开]
    J --> K[严格 item-level HR/NDCG]
    D --> L[SID 树 sibling 分组]
    L --> G
```

Vanilla GRPO 在同一 prompt 的全部候选之间计算全局优势：

```text
A_global = (reward - group_mean) / (group_std + eps)
```

SID 具有树结构。Sibling-GRPO 在每一层把共享父前缀的候选按下一 token 分组，只在兄弟节点之间计算局部相对优势：

```text
A = alpha * A_global + (1 - alpha) * A_sibling
```

这里的 `alpha` 是全组优势的权重。seed 42 先比较 0.25、0.5、0.75 和普通 GRPO，再用另外两个种子比较 0.5、0.75 和普通 GRPO。0.75 在第一个种子的 NDCG@10 最高；0.5 的三个种子均值最高，因此最终采用 0.5。[逐种子消融结果](results/sibling_alpha_ablation.csv)

## 结果

### 1. 历史 GRPO 训练样本规模

以下均为冲突桶经训练集热度展开后的验证集 item-level 指标：

| 方法 | 训练样本 | HR@10 | NDCG@10 |
|---|---:|---:|---:|
| SFT | 0 | 0.140997 | 0.100487 |
| GRPO | 5,000 | 0.140556 | 0.100880 |
| GRPO | **10,000** | **0.146072** | **0.103635** |
| GRPO | 20,000 | 0.144086 | 0.103528 |

作为另一个参照，SASRec 在相同的 4,532 条验证样本上获得商品级 HR@10 **0.129965**、NDCG@10 **0.106697**。历史 10k GRPO 命中了更多前十商品，但 SASRec 的 NDCG@10 更高。SASRec 按验证集 NDCG@10 选择权重，表中 10k GRPO 使用约束 beam 搜索。[基线配置与结果](results/sasrec_validation.json)

### 2. 历史 Sibling-GRPO 三随机种子

每个种子内固定相同 SFT checkpoint、2,000 条训练样本、训练轮数、batch、4 rollouts、`lr=3e-6`、`beta=0.04` 和 `beam=50`。

| Seed | Vanilla HR@10 | Sibling HR@10 | Vanilla NDCG@10 | Sibling NDCG@10 |
|---:|---:|---:|---:|---:|
| 42 | 0.142542 | **0.143866** | 0.102344 | **0.102688** |
| 7 | 0.142983 | **0.144086** | 0.101821 | **0.102221** |
| 2026 | 0.142763 | **0.143866** | 0.101949 | **0.102169** |
| **Mean** | 0.142763 | **0.143939** | 0.102038 | **0.102359** |

平均相对增量为 HR@10 `+0.82%`、NDCG@10 `+0.31%`。这是方向一致但幅度较小的结果，不表述为统计显著提升。

## 仓库结构

```text
.
├── src/minionerec_ext/
│   ├── sibling_grpo.py       # 全局/局部 advantage 计算
│   └── item_level_eval.py    # SID 碰撞感知的商品级评估
├── patches/                  # 针对固定上游版本的 SFT 和 GRPO 训练补丁
├── scripts/
│   ├── audit_semantic_ids.py # SID 碰撞与码本利用率审计
│   ├── audit_reward_targets.py # 核对旧查找表中的奖励目标覆盖
│   └── *.sh                  # 单卡 SFT、GRPO、验证解码及两组对照
├── configs/                  # 可复现实验参数
├── results/                  # 简历数字对应的轻量汇总表
├── docs/                     # 方法、复现和证据说明
└── tests/                    # 不依赖真实数据的最小单元测试
```

## 快速验证

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e .
python -m unittest discover -s tests -v
```

商品级评估示例：

```bash
python -m minionerec_ext.item_level_eval \
  --index /path/to/Industrial_and_Scientific.index.json \
  --train /path/to/train.csv \
  --target /path/to/valid.csv \
  --prediction grpo10k=/path/to/valid_beam50.json \
  --output-dir outputs/item_level_eval
```

要重跑实验，请按[单卡复现说明](docs/REPRODUCE.md)准备固定版本的上游代码和 Qwen2.5-1.5B。仓库提供[上游补丁](patches/)、[共用 SFT 训练脚本](scripts/train_shared_sft.sh)和[单组 GRPO 训练及评估入口](scripts/train_and_evaluate.sh)。每个实验从共用 SFT 权重开始，在完整验证集上用 50 个 beam 解码，输出逐样本预测和商品级指标。仓库只发布聚合结果。

## 结果边界

- 5k/10k/20k 是单 seed 的训练样本规模对照；10k 仅表示所测试规模中的最优值。
- Sibling-GRPO 的多 seed 结果来自验证集，尚未声称多数据集泛化或统计显著。
- 商品级评估只用训练集目标商品频次决定同码商品的展开顺序，之后与对应验证行的真实商品比对。
- 本实现对应公开方法中的 sibling-relative advantage 组件，不代表完整复现 DASO 的全部训练机制。

## Attribution

本项目基于 Apache-2.0 许可的 MiniOneRec 进行研究扩展。MiniOneRec 与相关方法的著作权归原作者所有；详情见 [NOTICE](NOTICE) 和 [方法说明](docs/METHOD.md)。

