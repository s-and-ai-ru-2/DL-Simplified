import math
import os
import unittest
try:
    from .pipeline import (
        load_fixture,
        preprocess,
        split_by_group,
        CPUSmokeModel,
        validate_schema,
    )
except ImportError:
    from pipeline import (
        load_fixture,
        preprocess,
        split_by_group,
        CPUSmokeModel,
        validate_schema,
    )

FIXTURE_PATH = os.path.join(os.path.dirname(__file__), "fixture.json")


class TestMalariaSmokePipeline(unittest.TestCase):
    def setUp(self):
        self.records = load_fixture(FIXTURE_PATH)

    def test_fixture_schema_and_boundaries(self):
        """Verify fixture contains exactly 6 samples with valid schema and group IDs."""
        self.assertEqual(len(self.records), 6, "Expected exactly 6 synthetic fixture records.")
        self.assertLessEqual(len(self.records), 32, "Boundary violation: sample count must be <= 32.")

        record_ids = set()
        labels = []
        for r in self.records:
            self.assertIn("record_id", r)
            self.assertIn("group_id", r)
            self.assertIn("pixels", r)
            self.assertIn("label", r)
            self.assertNotIn(r["record_id"], record_ids, f"Duplicate record_id: {r['record_id']}")
            record_ids.add(r["record_id"])
            labels.append(r["label"])
            # Dimensions
            self.assertEqual(len(r["pixels"]), 4)
            self.assertTrue(all(len(row) == 4 for row in r["pixels"]))

        self.assertEqual(labels.count(0), 3, "Expected 3 negative (all-zero) images.")
        self.assertEqual(labels.count(1), 3, "Expected 3 positive (diagonal) images.")

    def test_group_split_separation(self):
        """Verify explicit group-based partition without cross-split leakage."""
        test_groups = ["DONOR-G3"]
        train_records, test_records = split_by_group(self.records, test_groups)

        self.assertEqual(len(train_records), 4)
        self.assertEqual(len(test_records), 2)

        train_group_ids = {r["group_id"] for r in train_records}
        test_group_ids = {r["group_id"] for r in test_records}

        self.assertTrue(train_group_ids.isdisjoint(test_group_ids), "Group leakage detected between splits!")

    def test_pipeline_smoke_run(self):
        """Verify model interface correctness: finite loss, <=20 steps, correct shape."""
        train_records, test_records = split_by_group(self.records, test_groups=["DONOR-G3"])
        X_train, y_train = preprocess(train_records)
        X_test, y_test = preprocess(test_records)

        model = CPUSmokeModel(input_dim=16, seed=42)
        train_res = model.train_smoke_step(X_train, y_train, max_steps=15)

        # 1. Step count check
        self.assertLessEqual(train_res["recorded_step_count"], 20)
        self.assertEqual(train_res["recorded_step_count"], 15)

        # 2. Finite loss check
        for loss in train_res["losses"]:
            self.assertTrue(math.isfinite(loss), f"Loss must be finite, got {loss}")

        # 3. Prediction shape check
        preds = model.predict(X_test)
        self.assertEqual(len(preds), len(test_records))
        self.assertEqual(len(preds[0]), 1)

    def test_deliberate_failure_on_corrupt_data(self):
        """Verify that validation checks fail non-zero upon schema corruption."""
        corrupt_fixture = [
            {"record_id": "ERR-01", "group_id": "G1", "pixels": [[0, 0], [0, 0]], "label": 0}
        ]
        with self.assertRaises(ValueError):
            validate_schema(corrupt_fixture)

        # Exceeding maximum step bounds must also fail
        model = CPUSmokeModel(input_dim=16, seed=42)
        X, y = preprocess(self.records)
        with self.assertRaises(ValueError):
            model.train_smoke_step(X, y, max_steps=25)


if __name__ == "__main__":
    unittest.main()
