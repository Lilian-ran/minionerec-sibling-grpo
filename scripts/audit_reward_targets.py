"""Audit the upstream SidDataset reward lookup on full Industrial train/valid CSVs.

Keys are ordered SID histories joined with "::". The last row for each key wins
within each split, then validation entries overwrite shared training keys. This
audit counts SID-history rows before subsampling. It does not evaluate a model
or auxiliary title/description prompts. Only aggregate counts are printed.
"""

from __future__ import annotations

import argparse
import ast
import csv
import json
from collections import Counter
from pathlib import Path


CSV_NAME = "Industrial_and_Scientific_5_2016-10-2018-11.csv"


def read_sid_targets(path: Path) -> list[tuple[str, str]]:
    rows = []
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        if not {"history_item_sid", "item_sid"}.issubset(reader.fieldnames or []):
            raise ValueError(f"{path}: missing history_item_sid or item_sid column")
        for row_number, row in enumerate(reader, 1):
            history = ast.literal_eval(row["history_item_sid"])
            if not isinstance(history, list) or not all(isinstance(sid, str) for sid in history):
                raise ValueError(f"{path}: invalid SID history on data row {row_number}")
            rows.append(("::".join(history), row["item_sid"]))
    return rows


def summarize_split(rows: list[tuple[str, str]], last_target: dict[str, str]) -> dict[str, int]:
    occurrences = Counter(key for key, _ in rows)
    conflicts = {key for key, label in rows if label != last_target[key]}
    return {
        "rows": len(rows),
        "unique_history_keys": len(last_target),
        "history_keys_with_multiple_rows": sum(count > 1 for count in occurrences.values()),
        "history_keys_with_multiple_targets": len(conflicts),
        "rows_disagreeing_with_split_last_target": sum(label != last_target[key] for key, label in rows),
    }


def audit_targets(train: list[tuple[str, str]], valid: list[tuple[str, str]]) -> dict:
    train_last = dict(train)
    valid_last = dict(valid)
    merged = {**train_last, **valid_last}
    shared_keys = train_last.keys() & valid_last.keys()
    changed_keys = {key for key in shared_keys if train_last[key] != valid_last[key]}
    transitions = Counter(
        (train_last[key] == label, merged[key] == label)
        for key, label in train
        if key in changed_keys
    )
    return {
        "train": summarize_split(train, train_last),
        "valid": summarize_split(valid, valid_last),
        "validation_over_train_lookup": {
            "shared_history_keys": len(shared_keys),
            "train_rows_with_shared_keys": sum(key in shared_keys for key, _ in train),
            "valid_rows_with_shared_keys": sum(key in shared_keys for key, _ in valid),
            "history_keys_with_changed_lookup_target": len(changed_keys),
            # Count every training row whose lookup value changes, even if
            # both the old and new values differ from its own target SID.
            "train_rows_with_changed_lookup_target": sum(transitions.values()),
            "changed_rows_matching_own_target_before_only": transitions[True, False],
            "changed_rows_matching_own_target_after_only": transitions[False, True],
            "changed_rows_matching_own_target_neither_time": transitions[False, False],
            "train_rows_disagreeing_with_merged_target": sum(label != merged[key] for key, label in train),
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, required=True, help="Path to upstream data/Amazon")
    args = parser.parse_args()
    train = read_sid_targets(args.data_root / "train" / CSV_NAME)
    valid = read_sid_targets(args.data_root / "valid" / CSV_NAME)
    print(json.dumps(audit_targets(train, valid), indent=2))


if __name__ == "__main__":
    main()
