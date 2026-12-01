import unittest

from fixture import make_fixture
from metrics import classification_metrics


class MetricTests(unittest.TestCase):
    def test_synthetic_image_fixture_is_six_unique_records(self):
        records = make_fixture()
        self.assertEqual(len(records), 6)
        self.assertEqual(len({record["record_id"] for record in records}), 6)
        self.assertEqual(len({record["group_id"] for record in records}), 6)
        self.assertEqual([record["label"] for record in records], [0, 0, 0, 1, 1, 1])

    def test_issue_classification_example_has_explicit_binary_average(self):
        result = classification_metrics([1, 1, 0, 0], [1, 0, 1, 0])
        self.assertEqual(result, {
            "averaging": "binary", "positive_label": 1, "zero_division": 0.0,
            "true_positive": 1, "false_positive": 1, "false_negative": 1,
            "true_negative": 1, "precision": 0.5, "recall": 0.5,
        })

    def test_no_predicted_positives_gives_zero_precision(self):
        result = classification_metrics([1, 0], [0, 0])
        self.assertEqual(result["precision"], 0.0)
        self.assertEqual(result["recall"], 0.0)

    def test_no_true_positives_gives_zero_recall(self):
        result = classification_metrics([0, 0], [1, 0])
        self.assertEqual(result["precision"], 0.0)
        self.assertEqual(result["recall"], 0.0)

    def test_invalid_lengths_labels_and_averaging_fail(self):
        with self.assertRaisesRegex(ValueError, "same nonzero length"):
            classification_metrics([1], [])
        with self.assertRaisesRegex(ValueError, "only integer labels"):
            classification_metrics([1, 2], [1, 0])
        with self.assertRaisesRegex(ValueError, "averaging='binary'"):
            classification_metrics([1], [1], averaging="macro")


if __name__ == "__main__":
    unittest.main()
