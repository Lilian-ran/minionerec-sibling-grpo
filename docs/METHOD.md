# Method

## 1. Why item-level evaluation is necessary

MiniOneRec predicts a sequence of Semantic-ID tokens. Quantization is not necessarily one-to-one: multiple item IDs may share the same complete SID. A SID-level hit therefore proves that the symbol was recovered, but not that the exact catalog item was ranked correctly.

The evaluator in this repository builds `SID -> [item IDs]` buckets and expands each predicted SID using target-item frequency computed from the training split only. The expanded item list is then evaluated against the true `item_id`. Validation or test labels are never used for bucket ordering.

## 2. Sibling-relative advantage

Vanilla GRPO normalizes all completion rewards generated for one prompt. For a hierarchical SID, candidates make a sequence of decisions along a tree. At each depth, the sibling component:

1. groups completions by their shared parent prefix;
2. groups them again by the next child token;
3. assigns each child node the mean reward of completions passing through it;
4. normalizes node scores among siblings;
5. averages local advantages over SID depths.

The final advantage is:

```text
A = alpha * A_global + (1 - alpha) * A_sibling
```

Seed 42 covered global weights 0.25, 0.5, 0.75 and the vanilla control. The follow-up compared 0.5, 0.75 and vanilla at seeds 7 and 2026. Of the settings tested on all three seeds, 0.5 had the highest mean item-level HR@10 and NDCG@10. [Ablation results](../results/sibling_alpha_ablation.csv)

## 3. Where the reward target comes from

The historical MiniOneRec trainer built one history-to-target lookup across training tasks, then updated it with validation targets. A repeated history can have several legitimate next items. The last entry wins, even if it belongs to the validation split. On Industrial, 294 SID histories occur in both splits, and 256 of those keys have different final targets in the two splits. The historical budget and sibling comparisons share this issue. Using the same lookup on both sides of a comparison does not establish what the difference would be after correction.

The new GRPO entry point takes the expected answer from the current dataset row for each generated candidate. The validation split is still used for validation. To investigate the old behavior, explicitly select the historical protocol described in the [run guide](REPRODUCE.md). The [lookup audit](../scripts/audit_reward_targets.py) reports aggregate counts using the original order of the full SID-history splits, before any training budget is drawn.

## 4. Attribution boundary

The sibling-relative advantage component follows the public DASO project. This repository contributes the MiniOneRec integration, collision-aware evaluation and paired experiments on three-level Semantic IDs. [DASO code](https://github.com/LucasXinYu/DASO) · [DASO paper](https://arxiv.org/abs/2608.20611)

