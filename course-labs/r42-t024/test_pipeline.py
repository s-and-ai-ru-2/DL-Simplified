import random
import unittest
from pipeline import compute_binary_metrics, evaluate_records, load_fixture


class TestGTSRBMetrics(unittest.TestCase):
    def setUp(self):
        random.seed(42)
        self.records = load_fixture()
        self.train_split = [r for r in self.records if r["group_id"] == "grp_train"]
        self.val_split = [r for r in self.records if r["group_id"] == "grp_val"]
        self.test_split = [r for r in self.records if r["group_id"] == "grp_test"]

    def test_exact_reference_vector_and_fixture_evaluation(self):
        # Required reference verification: truth=[1,1,0,0], prediction=[1,0,1,0] -> precision=recall=0.5
        metrics = compute_binary_metrics([1, 1, 0, 0], [1, 0, 1, 0])
        self.assertAlmostEqual(metrics["precision"], 0.5)
        self.assertAlmostEqual(metrics["recall"], 0.5)
        self.assertAlmostEqual(metrics["f1"], 0.5)
        self.assertAlmostEqual(metrics["macro_precision"], 0.5)
        self.assertAlmostEqual(metrics["macro_recall"], 0.5)
        self.assertAlmostEqual(metrics["accuracy"], 0.5)

        # Held-out test split evaluation using diagonal pixel rule (prediction=1 if pixels[0][0]==255 else 0)
        test_preds = [1 if r["pixels"][0][0] == 255 else 0 for r in self.test_split]
        test_metrics = evaluate_records(self.test_split, test_preds)
        self.assertAlmostEqual(test_metrics["precision"], 1.0)
        self.assertAlmostEqual(test_metrics["recall"], 1.0)
        self.assertAlmostEqual(test_metrics["accuracy"], 1.0)

    def test_zero_denominator_and_invalid_input_handling(self):
        # All-zero predictions on positive ground truth -> TP+FP=0 (zero denominator for precision)
        zero_pred_metrics = compute_binary_metrics([1, 1, 0, 0], [0, 0, 0, 0], zero_division=0.0)
        self.assertEqual(zero_pred_metrics["precision"], 0.0)
        self.assertEqual(zero_pred_metrics["recall"], 0.0)

        with self.assertRaises(ZeroDivisionError):
            compute_binary_metrics([1, 1, 0, 0], [0, 0, 0, 0], zero_division="raise")

        with self.assertRaises(ValueError):
            compute_binary_metrics([1, 0], [1])

        with self.assertRaises(ValueError):
            compute_binary_metrics([1, 2], [1, 0])


if __name__ == "__main__":
    unittest.main()
