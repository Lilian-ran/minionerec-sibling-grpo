import unittest

import torch

from minionerec_ext.sibling_grpo import (
    blend_global_and_sibling_advantages,
    compute_global_advantages,
    compute_sibling_advantages,
    parse_sid_tokens,
)


class SiblingGrpoTest(unittest.TestCase):
    def test_parse_sid_tokens(self) -> None:
        self.assertEqual(
            parse_sid_tokens("<a_1><b_2><c_3>"),
            ["<a_1>", "<b_2>", "<c_3>"],
        )

    def test_global_advantages_are_centered_per_prompt(self) -> None:
        rewards = torch.tensor([1.0, 0.0, 0.5, 0.5, 3.0, 1.0, 2.0, 0.0])
        advantages = compute_global_advantages(rewards, num_generations=4)
        grouped = advantages.reshape(2, 4)
        self.assertTrue(
            torch.allclose(grouped.mean(dim=1), torch.zeros(2), atol=1e-5)
        )

    def test_sibling_advantage_rewards_better_child_with_same_parent(self) -> None:
        completions = [
            "<a_0><b_0><c_0>",
            "<a_0><b_1><c_0>",
            "<a_1><b_0><c_0>",
            "<a_1><b_1><c_0>",
        ]
        rewards = torch.tensor([1.0, 0.0, 0.8, 0.2])
        advantages, group_count = compute_sibling_advantages(
            completions, rewards, num_generations=4
        )
        self.assertGreater(advantages[0], advantages[1])
        self.assertGreater(advantages[2], advantages[3])
        self.assertGreater(group_count, 0)

    def test_alpha_one_matches_vanilla_grpo(self) -> None:
        completions = [
            "<a_0><b_0><c_0>",
            "<a_0><b_1><c_0>",
            "<a_1><b_0><c_0>",
            "<a_1><b_1><c_0>",
        ]
        rewards = torch.tensor([1.0, 0.0, 0.8, 0.2])
        blended, diagnostics = blend_global_and_sibling_advantages(
            completions, rewards, num_generations=4, alpha=1.0
        )
        expected = compute_global_advantages(rewards, num_generations=4)
        self.assertTrue(torch.allclose(blended, expected))
        self.assertAlmostEqual(diagnostics["alpha"], 1.0)


if __name__ == "__main__":
    unittest.main()

