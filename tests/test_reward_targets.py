import math
import unittest

from minionerec_ext.reward_targets import exact_match_rewards, rank_position_rewards, reward_targets


class RewardTargetTests(unittest.TestCase):
    def test_same_history_distinct_targets_stay_with_their_rollout_groups(self):
        a, b = "<a_1><b_1><c_1>", "<a_1><b_1><c_2>"
        first = {"prompt": "shared history", "completion": a + "\n"}
        second = {"prompt": "shared history", "completion": b + "\n"}
        examples = [first] * 4 + [second] * 4
        candidates = [a, "miss", b, "miss"] * 2
        weights = [1 / math.log2(i + 2) for i in range(4)]
        penalties = [-weight / sum(weights) for weight in weights]

        # An upstream train/valid lookup keeps only the last target for this key.
        prompt_to_history = {"shared history": "key"}
        history_to_target = {"key": b}
        current = reward_targets(examples, "row", prompt_to_history, history_to_target)
        historical = reward_targets(examples, "legacy", prompt_to_history, history_to_target)
        self.assertEqual(current, [a + "\n"] * 4 + [b + "\n"] * 4)
        self.assertEqual(historical, [b] * 8)
        self.assertEqual(exact_match_rewards(candidates, current), [1, 0, 0, 0, 0, 0, 1, 0])
        self.assertEqual(exact_match_rewards(candidates, historical), [0, 0, 1, 0] * 2)
        p0, p1, p2, p3 = penalties
        self.assertEqual(rank_position_rewards(candidates, current, penalties),
                         [0, p1, p2, p3, p0, p1, 0, p3])
        self.assertEqual(rank_position_rewards(candidates, historical, penalties), [p0, p1, 0, p3] * 2)
        self.assertEqual(rank_position_rewards(["miss"] * 8, current, penalties), [0.0] * 8)

    def test_absent_row_completion_does_not_fall_back_to_a_lookup(self):
        with self.assertRaises(KeyError):
            reward_targets([{"prompt": "p"}], "row", {"p": "key"}, {"key": "validation target"})
        self.assertEqual(reward_targets([{"completion": "row target"}], "row", {}, {}), ["row target"])


if __name__ == "__main__":
    unittest.main()
