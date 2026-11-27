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

`alpha=0.5` had the best three-seed mean among the tested settings.

## 3. Attribution boundary

The sibling-relative component was adapted from the public Sibling-GRPO/DASO implementation idea and integrated into MiniOneRec's three-level SID tree. This repository does not claim invention of the underlying algorithm or reproduction of every mechanism described by the full DASO paper.

