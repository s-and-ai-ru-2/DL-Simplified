import random
import unittest
from pipeline import MajorityClassBaseline, load_fixture


class TestIndianCurrencyBaseline(unittest.TestCase):
    def setUp(self):
        random.seed(42)
        self.records = load_fixture()
        self.train_split = [r for r in self.records if r["group_id"] == "grp_train"]
        self.val_split = [r for r in self.records if r["group_id"] == "grp_val"]
        self.test_split = [r for r in self.records if r["group_id"] == "grp_test"]

    def test_training_only_fit_and_held_out_evaluation(self):
        baseline = MajorityClassBaseline().fit(self.train_split)
        self.assertEqual(baseline.majority_label_, 0)
        self.assertEqual(baseline.class_counts_, {0: 1, 1: 1})

        self.assertEqual(baseline.predict(self.val_split), [0, 0])
        self.assertEqual(baseline.predict(self.test_split), [0, 0])
        self.assertAlmostEqual(baseline.evaluate_accuracy(self.val_split), 0.5)
        self.assertAlmostEqual(baseline.evaluate_accuracy(self.test_split), 0.5)

        imbalanced_train = self.train_split + [
            {"record_id": "ic_extra", "group_id": "grp_train", "pixels": [[0] * 4 for _ in range(4)], "label": 1}
        ]
        imb_baseline = MajorityClassBaseline().fit(imbalanced_train)
        self.assertEqual(imb_baseline.majority_label_, 1)
        self.assertEqual(imb_baseline.predict(self.test_split), [1, 1])

    def test_failure_cases_unfitted_empty_and_leakage(self):
        with self.assertRaises(RuntimeError):
            MajorityClassBaseline().predict(self.test_split)

        with self.assertRaises(ValueError):
            MajorityClassBaseline().fit([])

        fitted = MajorityClassBaseline().fit(self.train_split)
        with self.assertRaises(ValueError):
            fitted.evaluate_accuracy(self.train_split)


if __name__ == "__main__":
    unittest.main()
