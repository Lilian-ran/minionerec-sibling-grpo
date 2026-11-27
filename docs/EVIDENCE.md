# Resume claim to evidence map

| Resume claim | Public evidence |
|---|---|
| 3,686 items; 31 collision items; 5.25% affected validation targets | `results/sid_audit.json`, `scripts/audit_semantic_ids.py` |
| 10k is best among tested 5k/10k/20k scales | `results/budget_sweep.csv`, `configs/experiments.json` |
| SFT item HR/NDCG 0.1410/0.1005 -> GRPO-10k 0.1461/0.1036 | `results/budget_sweep.csv` |
| Three seeds all improve with Sibling-GRPO | `results/sibling_grpo_multiseed.csv` |
| Mean relative gains +0.82% HR and +0.31% NDCG | computed from the mean row in `results/sibling_grpo_multiseed.csv` |
| Strict item-level evaluation | `src/minionerec_ext/item_level_eval.py` and its unit tests |
| Tree-local credit assignment | `src/minionerec_ext/sibling_grpo.py` and its unit tests |

All headline metrics in this repository are validation metrics. The repository does not present them as final held-out test results.

