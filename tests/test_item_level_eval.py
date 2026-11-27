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
        self.assertEqual(result["alignment_checked_rows"], 0)

    def test_strict_alignment_accepts_upstream_prompts_and_checks_row_order(self) -> None:
        history_prefix = (
            "Can you predict the next possible item the user may expect, "
            "given the following chronological interaction history: "
        )
        # The targets collide, so checking the generated answer alone cannot detect a swap.
        index = {"1": "<a>", "2": "<a>"}
        targets = [
            {"item_id": "1", "item_sid": "<a>", "history_item_sid": "['<b>', '<c>']"},
            {"item_id": "2", "item_sid": "<a>", "history_item_sid": "['<c>']"},
        ]
        predictions = [
            {"input": history_prefix + "<b>, <c>", "output": "<a>\n", "predict": ["<a>"]},
            {"input": history_prefix + "<c>", "output": "<a>\n", "predict": ["<a>"]},
        ]
        result = evaluate_predictions(predictions, targets, index, Counter(), require_alignment=True)
        self.assertEqual(result["alignment_checked_rows"], 2)
        with self.assertRaisesRegex(ValueError, "row 1: prediction history"):
            evaluate_predictions(predictions[::-1], targets, index, Counter(), require_alignment=True)

    def test_wrong_reference_sid_is_rejected_even_without_strict_mode(self) -> None:
        with self.assertRaisesRegex(ValueError, "row 1: prediction output"):
            evaluate_predictions(
                [{"output": "<b>\n", "predict": []}], [{"item_id": "1"}], {"1": "<a>"}, Counter()
            )

    def test_strict_mode_rejects_unidentified_predictions(self) -> None:
        with self.assertRaisesRegex(ValueError, "cannot verify"):
            evaluate_predictions(
                [{"predict": []}], [{"item_id": "1"}], {"1": "<a>"}, Counter(),
                require_alignment=True,
            )


if __name__ == "__main__":
    unittest.main()

