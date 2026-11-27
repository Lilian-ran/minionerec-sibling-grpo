"""Sibling-relative credit assignment for hierarchical Semantic IDs.

The functions in this module are intentionally independent of the MiniOneRec
trainer so the core algorithm can be unit-tested without model checkpoints.
"""

from __future__ import annotations

import re
from collections import defaultdict
from collections.abc import Sequence

import torch


SID_TOKEN_PATTERN = re.compile(r"<[^>]+>")


def parse_sid_tokens(completion: str) -> list[str]:
    """Extract atomic SID tokens such as ``<a_1><b_2><c_3>``."""

    return SID_TOKEN_PATTERN.findall(completion.strip())


def _check_inputs(
    completions: Sequence[str], rewards: torch.Tensor, num_generations: int
) -> None:
    if rewards.ndim != 1:
        raise ValueError("rewards must be a one-dimensional tensor")
    if num_generations < 2:
        raise ValueError("num_generations must be at least 2")
    if len(completions) != rewards.numel():
        raise ValueError("completions and rewards must have equal length")
    if len(completions) % num_generations:
        raise ValueError("input length must be divisible by num_generations")


def compute_global_advantages(
    rewards: torch.Tensor, num_generations: int, eps: float = 1e-4
) -> torch.Tensor:
    """Compute vanilla GRPO reward normalization inside each prompt group."""

    if rewards.ndim != 1 or rewards.numel() % num_generations:
        raise ValueError("rewards must be 1-D and divisible by num_generations")
    grouped = rewards.reshape(-1, num_generations)
    means = grouped.mean(dim=1, keepdim=True)
    stds = grouped.std(dim=1, keepdim=True)
    return ((grouped - means) / (stds + eps)).reshape(-1)


def compute_sibling_advantages(
    completions: Sequence[str],
    rewards: torch.Tensor,
    num_generations: int,
    eps: float = 1e-4,
) -> tuple[torch.Tensor, float]:
    """Compute local advantages between child tokens sharing a SID parent.

    At each SID depth, candidates are grouped by their parent prefix. The mean
    reward of each child token is treated as its node score, and sibling node
    scores are normalized within the parent. Per-depth advantages are averaged
    to obtain one local advantage per completion.

    Returns:
        A tensor aligned with ``rewards`` and the average number of child nodes
        participating in sibling comparisons per prompt.
    """

    _check_inputs(completions, rewards, num_generations)
    output = torch.zeros_like(rewards)
    total_child_nodes = 0
    prompt_count = 0

    for start in range(0, len(completions), num_generations):
        end = start + num_generations
        group_completions = completions[start:end]
        group_rewards = rewards[start:end]
        parsed = [parse_sid_tokens(text) for text in group_completions]
        depths = [len(tokens) for tokens in parsed]
        max_common_depth = min(depths) if depths and min(depths) > 0 else 0
        per_depth: list[torch.Tensor] = []

        for depth in range(max_common_depth):
            level_advantage = torch.zeros(
                num_generations, dtype=rewards.dtype, device=rewards.device
            )
            parent_groups: dict[tuple[str, ...], list[int]] = defaultdict(list)
            for index, tokens in enumerate(parsed):
                parent_groups[tuple(tokens[:depth])].append(index)

            for indices in parent_groups.values():
                if len(indices) < 2:
                    continue
                child_groups: dict[str, list[int]] = defaultdict(list)
                for index in indices:
                    child_groups[parsed[index][depth]].append(index)
                if len(child_groups) < 2:
                    continue

                total_child_nodes += len(child_groups)
                node_scores = {
                    token: group_rewards[child_indices].mean()
                    for token, child_indices in child_groups.items()
                }
                scores = torch.stack(list(node_scores.values()))
                mean = scores.mean()
                std = scores.std()
                for token, child_indices in child_groups.items():
                    advantage = (node_scores[token] - mean) / (std + eps)
                    for index in child_indices:
                        level_advantage[index] = advantage

            per_depth.append(level_advantage)

        if per_depth:
            output[start:end] = torch.stack(per_depth).mean(dim=0)
        prompt_count += 1

    return output, total_child_nodes / max(prompt_count, 1)


def blend_global_and_sibling_advantages(
    completions: Sequence[str],
    rewards: torch.Tensor,
    num_generations: int,
    alpha: float = 0.5,
    eps: float = 1e-4,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Blend vanilla global GRPO and tree-local sibling advantages."""

    if not 0.0 <= alpha <= 1.0:
        raise ValueError("alpha must be in [0, 1]")
    _check_inputs(completions, rewards, num_generations)
    global_advantage = compute_global_advantages(rewards, num_generations, eps)
    sibling_advantage, group_count = compute_sibling_advantages(
        completions, rewards, num_generations, eps
    )
    blended = alpha * global_advantage + (1.0 - alpha) * sibling_advantage
    diagnostics = {
        "alpha": alpha,
        "global_std": global_advantage.std().item(),
        "sibling_std": sibling_advantage.std().item(),
        "sibling_child_nodes_per_prompt": group_count,
    }
    return blended, diagnostics

