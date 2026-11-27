"""Collision-aware item-level evaluation for Semantic-ID recommendation."""

from __future__ import annotations

import argparse
import ast
import csv
import json
import math
from collections import Counter, defaultdict
from pathlib import Path


TOPKS = (1, 3, 5, 10, 20, 50)


def normalize_sid(value: object) -> str:
    if isinstance(value, list):
        value = value[0] if value else ""
    return str(value).strip().strip('"').strip()


def item_sort_key(item_id: str) -> tuple[int, str]:
    try:
        return int(item_id), item_id
    except ValueError:
        return 2**63 - 1, item_id


def rank_of(target: str, candidates: list[str]) -> int | None:
    try:
        return candidates.index(target)
    except ValueError:
        return None


def expand_candidates(
    predicted_sids: list[str],
    sid_to_items: dict[str, list[str]],
    popularity: Counter[str],
) -> list[str]:
    """Expand each predicted SID into items using train-only popularity."""

    expanded: list[str] = []
    seen: set[str] = set()
    for sid in predicted_sids:
        ranked = sorted(
            sid_to_items.get(sid, []),
            key=lambda item: (-popularity[item], item_sort_key(item)),
        )
        for item in ranked:
            if item not in seen:
                seen.add(item)
                expanded.append(item)
    return expanded


def topk_metrics(ranks: list[int | None]) -> dict[str, dict[str, float]]:
    samples = len(ranks)
    return {
        "hr": {
            str(k): sum(rank is not None and rank < k for rank in ranks) / samples
            for k in TOPKS
        },
        "ndcg": {
            str(k): sum(
                1.0 / math.log2(rank + 2)
                for rank in ranks
                if rank is not None and rank < k
            )
            / samples
            for k in TOPKS
        },
    }


def evaluate_predictions(
    predictions: list[dict],
    target_rows: list[dict[str, str]],
    item_to_sid: dict[str, str],
    popularity: Counter[str],
    *,
    require_alignment: bool = False,
) -> dict:
    if len(predictions) != len(target_rows):
        raise ValueError("prediction and target row counts differ")
    if not target_rows:
        raise ValueError("no target rows to evaluate")

    sid_to_items: dict[str, list[str]] = defaultdict(list)
    for item_id, sid in item_to_sid.items():
        sid_to_items[sid].append(item_id)

    sid_ranks: list[int | None] = []
    item_ranks: list[int | None] = []
    ambiguous_targets = 0
    invalid_predictions = 0
    total_predictions = 0
    aligned_rows = 0

    for row_number, (prediction, row) in enumerate(zip(predictions, target_rows), 1):
        target_item = str(row["item_id"])
        target_sid = item_to_sid[target_item]
        if "item_sid" in row and normalize_sid(row["item_sid"]) != target_sid:
            raise ValueError(f"row {row_number}: target CSV item_sid differs from the catalog")
        if check_row_alignment(prediction, row, target_sid, row_number):
            aligned_rows += 1
        elif require_alignment:
            raise ValueError(f"row {row_number}: cannot verify prediction and target alignment")
        if not isinstance(prediction.get("predict"), list):
            raise ValueError(f"row {row_number}: expected a predict list")
        predicted_sids = [normalize_sid(value) for value in prediction["predict"]]
        sid_ranks.append(rank_of(target_sid, predicted_sids))
        expanded = expand_candidates(predicted_sids, sid_to_items, popularity)
        item_ranks.append(rank_of(target_item, expanded))
        ambiguous_targets += len(sid_to_items[target_sid]) > 1
        invalid_predictions += sum(sid not in sid_to_items for sid in predicted_sids)
        total_predictions += len(predicted_sids)

    return {
        "samples": len(target_rows),
        "alignment_checked_rows": aligned_rows,
        "ambiguous_target_samples": ambiguous_targets,
        "sid_level": topk_metrics(sid_ranks),
        "item_level": topk_metrics(item_ranks),
        "invalid_sid_prediction_rate": (
            invalid_predictions / total_predictions if total_predictions else 0.0
        ),
    }


def check_row_alignment(
    prediction: dict, row: dict[str, str], target_sid: str, row_number: int
) -> bool:
    """Check identifiers when available and the prompt/answer emitted by upstream."""
    shared_ids = prediction.keys() & row.keys() & {"user_id", "item_id"}
    for key in shared_ids:
        if str(prediction[key]) != str(row[key]):
            raise ValueError(f"row {row_number}: prediction {key} differs from target")
    has_answer = "output" in prediction
    if has_answer and normalize_sid(prediction["output"]) != target_sid:
        raise ValueError(f"row {row_number}: prediction output differs from target SID")

    prompt_prefix = (
        "Can you predict the next possible item the user may expect, "
        "given the following chronological interaction history: "
    )
    prompt = prediction.get("input")
    has_history = (
        isinstance(prompt, str)
        and prompt.startswith(prompt_prefix)
        and "history_item_sid" in row
    )
    if has_history:
        history = ast.literal_eval(row["history_item_sid"])
        if prompt[len(prompt_prefix):].strip() != ", ".join(history):
            raise ValueError(f"row {row_number}: prediction history differs from target")
    return (has_history and has_answer) or shared_ids == {"user_id", "item_id"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--index", type=Path, required=True)
    parser.add_argument("--train", type=Path, required=True)
    parser.add_argument("--target", type=Path, required=True)
    parser.add_argument(
        "--prediction", action="append", required=True, help="label=/path/to/file.json"
    )
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument(
        "--require-alignment",
        action="store_true",
        help="Require an upstream prompt/answer or matching user and item IDs for every row.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    raw_index = json.loads(args.index.read_text(encoding="utf-8"))
    item_to_sid = {
        str(item_id): "".join(tokens) for item_id, tokens in raw_index.items()
    }
    popularity: Counter[str] = Counter()
    with args.train.open("r", encoding="utf-8-sig", newline="") as handle:
        for row in csv.DictReader(handle):
            popularity[str(row["item_id"])] += 1
    with args.target.open("r", encoding="utf-8-sig", newline="") as handle:
        targets = list(csv.DictReader(handle))

    results = {}
    for spec in args.prediction:
        label, path = spec.split("=", 1)
        predictions = json.loads(Path(path).read_text(encoding="utf-8"))
        results[label] = evaluate_predictions(
            predictions, targets, item_to_sid, popularity, require_alignment=args.require_alignment
        )

    output_path = args.output_dir / "item_level_metrics.json"
    output_path.write_text(
        json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(output_path)


if __name__ == "__main__":
    main()

