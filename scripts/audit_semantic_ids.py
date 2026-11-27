#!/usr/bin/env python3
"""Audit Semantic ID collisions, codebook usage, and affected recommendation samples."""

from __future__ import annotations

import argparse
import csv
import html
import json
import math
import re
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean


TOKEN_PATTERN = re.compile(r"<[^>]+>")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--index", type=Path, required=True)
    parser.add_argument("--items", type=Path, required=True)
    parser.add_argument("--train", type=Path, required=True)
    parser.add_argument("--valid", type=Path, required=True)
    parser.add_argument("--test", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--codebook-size", type=int, default=256)
    return parser.parse_args()


def normalized_entropy(counter: Counter[str], codebook_size: int) -> tuple[float, float]:
    total = sum(counter.values())
    if total == 0:
        return 0.0, 0.0
    entropy = -sum((count / total) * math.log(count / total) for count in counter.values())
    maximum = math.log(codebook_size) if codebook_size > 1 else 1.0
    return entropy, entropy / maximum


def percentile(values: list[int], fraction: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    position = (len(ordered) - 1) * fraction
    lower = math.floor(position)
    upper = math.ceil(position)
    if lower == upper:
        return float(ordered[lower])
    return ordered[lower] * (upper - position) + ordered[upper] * (position - lower)


def normalize_title(value: str) -> str:
    value = html.unescape(value).lower()
    return re.sub(r"[^a-z0-9]+", " ", value).strip()


def audit_split(
    path: Path,
    sid_to_items: dict[tuple[str, ...], list[str]],
    item_to_sid: dict[str, tuple[str, ...]],
    item_collision_type: dict[str, str],
) -> dict:
    samples = 0
    covered = 0
    ambiguous_samples = 0
    ambiguous_target_items: set[str] = set()
    collision_type_samples: Counter[str] = Counter()
    target_counts: Counter[str] = Counter()
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        for row in csv.DictReader(handle):
            samples += 1
            item_id = str(row["item_id"])
            target_counts[item_id] += 1
            sid = item_to_sid.get(item_id)
            if sid is None:
                continue
            covered += 1
            if len(sid_to_items[sid]) > 1:
                ambiguous_samples += 1
                ambiguous_target_items.add(item_id)
                collision_type_samples[item_collision_type[item_id]] += 1
    return {
        "samples": samples,
        "covered_targets": covered,
        "coverage_rate": covered / samples if samples else 0.0,
        "ambiguous_target_samples": ambiguous_samples,
        "ambiguous_target_sample_rate": ambiguous_samples / samples if samples else 0.0,
        "ambiguous_unique_target_items": len(ambiguous_target_items),
        "unique_target_items": len(target_counts),
        "collision_type_samples": dict(collision_type_samples),
    }


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    item_to_tokens_raw = json.loads(args.index.read_text(encoding="utf-8"))
    metadata = json.loads(args.items.read_text(encoding="utf-8"))
    item_to_sid: dict[str, tuple[str, ...]] = {}
    invalid_sid_items: list[str] = []
    for item_id, value in item_to_tokens_raw.items():
        if isinstance(value, list):
            tokens = tuple(str(token) for token in value)
        else:
            tokens = tuple(TOKEN_PATTERN.findall(str(value)))
        if not tokens:
            invalid_sid_items.append(str(item_id))
            continue
        item_to_sid[str(item_id)] = tokens

    depths = sorted({len(tokens) for tokens in item_to_sid.values()})
    max_depth = max(depths, default=0)
    sid_to_items: dict[tuple[str, ...], list[str]] = defaultdict(list)
    for item_id, sid in item_to_sid.items():
        sid_to_items[sid].append(item_id)

    collision_groups = {sid: ids for sid, ids in sid_to_items.items() if len(ids) > 1}
    collided_items = sum(len(ids) for ids in collision_groups.values())
    group_sizes = [len(ids) for ids in collision_groups.values()]
    collision_group_types: Counter[str] = Counter()
    collision_item_types: Counter[str] = Counter()
    item_collision_type: dict[str, str] = {}
    for sid, item_ids in collision_groups.items():
        normalized_titles = {
            normalize_title(str(metadata.get(item_id, {}).get("title", ""))) for item_id in item_ids
        }
        group_type = "same_normalized_title" if len(normalized_titles) == 1 else "distinct_title_or_variant"
        collision_group_types[group_type] += 1
        collision_item_types[group_type] += len(item_ids)
        for item_id in item_ids:
            item_collision_type[item_id] = group_type

    layer_stats = []
    for layer in range(max_depth):
        counts = Counter(tokens[layer] for tokens in item_to_sid.values() if len(tokens) > layer)
        entropy, entropy_norm = normalized_entropy(counts, args.codebook_size)
        layer_stats.append(
            {
                "layer": layer + 1,
                "used_codes": len(counts),
                "codebook_size": args.codebook_size,
                "utilization_rate": len(counts) / args.codebook_size,
                "entropy_nats": entropy,
                "normalized_entropy": entropy_norm,
                "most_common_codes": counts.most_common(10),
            }
        )

    prefix_stats = []
    for depth in range(1, max_depth + 1):
        prefixes = Counter(tokens[:depth] for tokens in item_to_sid.values() if len(tokens) >= depth)
        sizes = list(prefixes.values())
        prefix_stats.append(
            {
                "depth": depth,
                "unique_prefixes": len(prefixes),
                "mean_items_per_prefix": mean(sizes) if sizes else 0.0,
                "median_items_per_prefix": percentile(sizes, 0.5),
                "p95_items_per_prefix": percentile(sizes, 0.95),
                "max_items_per_prefix": max(sizes, default=0),
            }
        )

    branch_counts: dict[int, list[int]] = defaultdict(list)
    children: dict[tuple[str, ...], set[str]] = defaultdict(set)
    for sid in item_to_sid.values():
        for depth in range(len(sid)):
            children[sid[:depth]].add(sid[depth])
    for prefix, next_tokens in children.items():
        branch_counts[len(prefix)].append(len(next_tokens))
    trie_stats = []
    for depth in sorted(branch_counts):
        values = branch_counts[depth]
        trie_stats.append(
            {
                "prefix_depth": depth,
                "nodes": len(values),
                "mean_branching_factor": mean(values),
                "p95_branching_factor": percentile(values, 0.95),
                "max_branching_factor": max(values),
            }
        )

    collision_examples = []
    ordered_groups = sorted(collision_groups.items(), key=lambda pair: (-len(pair[1]), pair[0]))
    for sid, item_ids in ordered_groups[:20]:
        collision_examples.append(
            {
                "sid": "".join(sid),
                "size": len(item_ids),
                "items": [
                    {
                        "item_id": item_id,
                        "title": metadata.get(item_id, {}).get("title", ""),
                    }
                    for item_id in item_ids
                ],
            }
        )

    split_stats = {
        "train": audit_split(args.train, sid_to_items, item_to_sid, item_collision_type),
        "valid": audit_split(args.valid, sid_to_items, item_to_sid, item_collision_type),
        "test": audit_split(args.test, sid_to_items, item_to_sid, item_collision_type),
    }

    report = {
        "summary": {
            "items_in_index": len(item_to_tokens_raw),
            "valid_sid_items": len(item_to_sid),
            "invalid_sid_items": len(invalid_sid_items),
            "sid_depths": depths,
            "unique_full_sids": len(sid_to_items),
            "collision_groups": len(collision_groups),
            "collided_items": collided_items,
            "collided_item_rate": collided_items / len(item_to_sid) if item_to_sid else 0.0,
            "max_collision_group_size": max(group_sizes, default=1),
            "collision_group_types": dict(collision_group_types),
            "collision_item_types": dict(collision_item_types),
        },
        "layer_stats": layer_stats,
        "prefix_stats": prefix_stats,
        "trie_stats": trie_stats,
        "split_stats": split_stats,
        "collision_examples": collision_examples,
        "invalid_sid_item_ids": invalid_sid_items,
    }
    json_path = args.output_dir / "sid_audit.json"
    json_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    summary = report["summary"]
    lines = [
        "# Semantic ID 审计",
        "",
        "## 核心结论",
        "",
        f"- 商品数：{summary['valid_sid_items']:,}",
        f"- 唯一完整 SID：{summary['unique_full_sids']:,}",
        f"- SID 冲突组：{summary['collision_groups']:,}",
        f"- 位于冲突组的商品：{summary['collided_items']:,}（{summary['collided_item_rate']:.2%}）",
        f"- 最大冲突组大小：{summary['max_collision_group_size']}",
        f"- 同标题重复冲突组：{summary['collision_group_types'].get('same_normalized_title', 0)}",
        f"- 不同标题或变体冲突组：{summary['collision_group_types'].get('distinct_title_or_variant', 0)}",
        "",
        "## 分层码本利用率",
        "",
        "| 层 | 使用 code 数 | 利用率 | 归一化熵 |",
        "|---:|---:|---:|---:|",
    ]
    for row in layer_stats:
        lines.append(
            f"| {row['layer']} | {row['used_codes']} / {row['codebook_size']} | "
            f"{row['utilization_rate']:.2%} | {row['normalized_entropy']:.4f} |"
        )
    lines.extend(
        [
            "",
            "## 各数据集受 SID 冲突影响的目标样本",
            "",
            "| 切分 | 样本数 | 冲突目标样本 | 比例 | 同标题重复 | 不同标题/变体 |",
            "|---|---:|---:|---:|---:|---:|",
        ]
    )
    for split, row in split_stats.items():
        lines.append(
            f"| {split} | {row['samples']:,} | {row['ambiguous_target_samples']:,} | "
            f"{row['ambiguous_target_sample_rate']:.2%} | "
            f"{row['collision_type_samples'].get('same_normalized_title', 0):,} | "
            f"{row['collision_type_samples'].get('distinct_title_or_variant', 0):,} |"
        )
    lines.extend(["", "## 最大冲突示例", ""])
    for example in collision_examples[:10]:
        item_text = "；".join(f"{item['item_id']}：{item['title']}" for item in example["items"])
        lines.append(f"- `{example['sid']}`（{example['size']} 个商品）：{item_text}")
    lines.extend(
        [
            "",
            "## 如何解释",
            "",
            "完整 SID 冲突意味着生成模型即使正确生成 SID，也无法只靠该 SID 唯一确定真实商品。",
            "因此下一步需要结合冲突率、受影响样本比例和解码逻辑，决定是增加区分 token、调整码本，还是在同 SID 商品间增加重排。",
            "",
        ]
    )
    md_path = args.output_dir / "sid_audit.md"
    md_path.write_text("\n".join(lines), encoding="utf-8")
    print(json_path)
    print(md_path)


if __name__ == "__main__":
    main()
