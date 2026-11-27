# Reproduction guide

## Lightweight verification

The unit tests use synthetic SIDs and run on CPU:

```bash
pip install -e .
python -m unittest discover -s tests -v
```

They verify:

- SID token parsing;
- per-prompt global GRPO normalization;
- sibling comparison under a shared parent;
- `alpha=1` equivalence to vanilla global advantage;
- the difference between SID-level hits and collision-aware item ranks.

## Full MiniOneRec experiment

1. Check out upstream MiniOneRec at the commit recorded in `NOTICE`.
2. Prepare the Amazon Industrial train/valid/test CSVs, item metadata, SID index and `info.txt` following upstream instructions.
3. Train or obtain the common Qwen2.5-1.5B SFT checkpoint.
4. Integrate `src/minionerec_ext/sibling_grpo.py` into the trainer where rewards are converted to advantages.
5. Keep the SFT checkpoint, data subset, optimizer, KL coefficient, rollout count and decoding settings identical between Vanilla and Sibling-GRPO.
6. Run the three paired seeds and evaluate with the item-level evaluator.

The exact public-safe parameters are recorded in `configs/experiments.json`. Raw Amazon data, Qwen weights, model checkpoints and per-sample predictions are intentionally excluded.

## Item-level evaluation inputs

- `index.json`: item ID to SID-token list;
- `train.csv`: used only to compute target-item popularity;
- `valid/test.csv`: supplies the true item ID;
- prediction JSON: upstream MiniOneRec output containing `predict` SID lists.

