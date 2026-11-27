"""Target selection and ranking rewards used by the MiniOneRec trainer patch."""

from collections.abc import Mapping, Sequence


def reward_targets(
    examples: Sequence[Mapping[str, str]],
    source: str,
    prompt_to_history: Mapping[str, str],
    history_to_target: Mapping[str, str],
) -> list[str]:
    if source == "row":
        # The sampler repeats the complete example for each rollout.
        return [example["completion"] for example in examples]
    if source == "legacy":
        return [history_to_target[prompt_to_history[example["prompt"]]] for example in examples]
    raise ValueError(f"Unknown reward target source: {source!r}")


def exact_match_rewards(completions: Sequence[str], targets: Sequence[str]) -> list[float]:
    return [
        float(candidate.strip('\n" ') == target.strip('\n" '))
        for candidate, target in zip(completions, targets, strict=True)
    ]


def rank_position_rewards(
    completions: Sequence[str], targets: Sequence[str], miss_penalties: Sequence[float]
) -> list[float]:
    """Apply upstream rank-dependent miss penalties only to groups containing a hit."""
    group_size = len(miss_penalties)
    if group_size == 0 or len(completions) % group_size:
        raise ValueError("Expected complete groups of rollout candidates")
    matches = [
        candidate.strip('\n"') == target.strip('\n"')
        for candidate, target in zip(completions, targets, strict=True)
    ]
    rewards = []
    for start in range(0, len(matches), group_size):
        group = matches[start : start + group_size]
        if any(group):
            rewards.extend(0.0 if hit else penalty for hit, penalty in zip(group, miss_penalties))
        else:
            rewards.extend([0.0] * group_size)
    return rewards
