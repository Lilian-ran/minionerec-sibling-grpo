import csv
import tempfile
import unittest
from pathlib import Path

from scripts.audit_reward_targets import audit_targets, read_sid_targets


class RewardTargetAuditTest(unittest.TestCase):
    def test_overwrite_counts_keys_and_rows_separately(self):
        train = [
            ("one", "A"), ("one", "B"), ("one", "C"), ("one", "A"),
            ("two", "E"), ("two", "E"), ("three", "F"), ("three", "G"), ("four", "H"),
        ]
        valid = [("one", "D"), ("one", "B"), ("two", "E"), ("five", "J")]
        counts = audit_targets(train, valid)
        self.assertEqual(
            counts["train"],
            {
                "rows": 9,
                "unique_history_keys": 4,
                "history_keys_with_multiple_rows": 3,
                "history_keys_with_multiple_targets": 2,
                "rows_disagreeing_with_split_last_target": 3,
            },
        )
        self.assertEqual(
            counts["validation_over_train_lookup"],
            {
                "shared_history_keys": 2,
                "train_rows_with_shared_keys": 6,
                "valid_rows_with_shared_keys": 3,
                "history_keys_with_changed_lookup_target": 1,
                "train_rows_with_changed_lookup_target": 4,
                "changed_rows_matching_own_target_before_only": 2,
                "changed_rows_matching_own_target_after_only": 1,
                "changed_rows_matching_own_target_neither_time": 1,
                "train_rows_disagreeing_with_merged_target": 4,
            },
        )
        self.assertEqual(counts["valid"]["rows_disagreeing_with_split_last_target"], 1)

    def test_csv_keys_match_upstream_order_and_ignore_user_id(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "examples.csv"
            with path.open("w", newline="", encoding="utf-8") as stream:
                writer = csv.writer(stream)
                writer.writerow(["user_id", "history_item_sid", "item_sid"])
                writer.writerow(["u1", "['<a>', '<b>']", "first"])
                writer.writerow(["u2", "['<a>', '<b>']", "second"])
                writer.writerow(["u1", "['<b>', '<a>']", "third"])
            rows = read_sid_targets(path)
        self.assertEqual(rows, [
            ("<a>::<b>", "first"), ("<a>::<b>", "second"), ("<b>::<a>", "third"),
        ])


if __name__ == "__main__":
    unittest.main()
