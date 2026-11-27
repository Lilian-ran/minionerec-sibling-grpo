from collections import Counter
import unittest

from minionerec_ext.item_level_eval import evaluate_predictions, expand_candidates


class ItemLevelEvaluationTest(unittest.TestCase):
    def test_collision_bucket_is_sorted_by_train_popularity(self) -> None:
        expanded = expand_candidates(
            ["<a_0><b_0><c_0>"],
            {"<a_0><b_0><c_0>": ["1", "2"]},
            Counter({"2": 10, "1": 3}),
        )
        self.assertEqual(expanded, ["2", "1"])

    def test_sid_hit_can_differ_from_item_rank(self) -> None:
        item_to_sid = {
            "1": "<a_0><b_0><c_0>",
            "2": "<a_0><b_0><c_0>",
            "3": "<a_1><b_0><c_0>",
        }
        targets = [{"item_id": "1"}]
        predictions = [{"predict": ["<a_0><b_0><c_0>"]}]
        result = evaluate_predictions(
            predictions,
            targets,
            item_to_sid,
            Counter({"2": 10, "1": 1}),
        )
        self.assertAlmostEqual(result["sid_level"]["hr"]["1"], 1.0)
        self.assertAlmostEqual(result["item_level"]["hr"]["1"], 0.0)
        self.assertAlmostEqual(result["item_level"]["hr"]["3"], 1.0)
        self.assertEqual(result["ambiguous_target_samples"], 1)


if __name__ == "__main__":
    unittest.main()

