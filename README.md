# MiniOneRec: Item-level Evaluation & Sibling-GRPO

面向生成式推荐的 MiniOneRec 研究扩展：在 Amazon Industrial 上复现单卡 SFT/GRPO 主链路，修正 Semantic ID（SID）碰撞造成的商品级评估偏差，并将 sibling-relative advantage 适配到三层 SID 树。

> Upstream: [AkaliKong/MiniOneRec](https://github.com/AkaliKong/MiniOneRec)  
> Backbone: Qwen2.5-1.5B · Dataset: Amazon Industrial · Task: next-item recommendation

## 核心成果

| 模块 | 结果 |
|---|---|
| 商品级评估 | 3,686 个商品中 31 个商品共享完整 SID；冲突覆盖 5.25% 验证样本。10k GRPO 的 NDCG@10 从 SID-level `0.1108` 修正为 item-level `0.1036`。 |
| 训练规模对照 | 在统一 1.5B SFT 起点下比较 5k/10k/20k GRPO 样本；10k 的严格 item-level HR@10/NDCG@10 最优，相比 SFT 从 `0.1410/0.1005` 提升至 `0.1461/0.1036`。 |
| Sibling-GRPO | 固定 2,000 条训练样本，在 3 个随机种子上均提升严格 item-level HR@10 和 NDCG@10；平均相对增量 `+0.82%/+0.31%`。 |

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

三随机种子消融后选择 `alpha=0.5`。

## 结果

### 1. GRPO 训练样本规模

以下均为冲突桶经训练集热度展开后的验证集 item-level 指标：

| 方法 | 训练样本 | HR@10 | NDCG@10 |
|---|---:|---:|---:|
| SFT | 0 | 0.140997 | 0.100487 |
| GRPO | 5,000 | 0.140556 | 0.100880 |
| GRPO | **10,000** | **0.146072** | **0.103635** |
| GRPO | 20,000 | 0.144086 | 0.103528 |

### 2. Sibling-GRPO 三随机种子

公平对照固定相同 SFT checkpoint、2,000 条训练样本、训练轮数、batch、4 rollouts、`lr=3e-6`、`beta=0.04` 和 `beam=50`。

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
├── scripts/
│   ├── audit_semantic_ids.py # SID 碰撞与码本利用率审计
│   └── run_*.sh              # 预算对照与 Sibling-GRPO 配置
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

完整 SFT/GRPO 训练依赖上游 MiniOneRec、Amazon 数据和 Qwen checkpoint。详细步骤见 [复现说明](docs/REPRODUCE.md)。本仓库不提交原始数据、模型权重或逐样本预测。

## 结果边界

- 5k/10k/20k 是单 seed 的训练样本规模对照；10k 仅表示所测试规模中的最优值。
- Sibling-GRPO 的多 seed 结果来自验证集，尚未声称多数据集泛化或统计显著。
- 商品级评估使用训练集目标频次对冲突 SID 桶排序，不读取验证/测试答案。
- 本实现对应公开方法中的 sibling-relative advantage 组件，不代表完整复现 DASO 的全部训练机制。

## Attribution

本项目基于 Apache-2.0 许可的 MiniOneRec 进行研究扩展。MiniOneRec 与相关方法的著作权归原作者所有；详情见 [NOTICE](NOTICE) 和 [方法说明](docs/METHOD.md)。

