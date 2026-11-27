"""Research extensions for hierarchical Semantic-ID recommendation."""

from .sibling_grpo import (
    blend_global_and_sibling_advantages,
    compute_global_advantages,
    compute_sibling_advantages,
    parse_sid_tokens,
)

__all__ = [
    "blend_global_and_sibling_advantages",
    "compute_global_advantages",
    "compute_sibling_advantages",
    "parse_sid_tokens",
]

