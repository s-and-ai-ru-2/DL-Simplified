import copy
import os
import random
import unittest

try:
    from .pipeline import (
        load_fixture,
        validate_record_schema,
        split_by_group,
        CXRSmokeClassifier,
    )
except ImportError:
    from pipeline import (
        load_fixture,
        validate_record_schema,
        split_by_group,
        CXRSmokeClassifier,
    )

FIXTURE_PATH = os.path.join(os.path.dirname(__file__), "fixture.json")


class TestChestXRayRobustness(unittest.TestCase):
    def setUp(self):
        self.records = load_fixture(FIXTURE_PATH)
        self.classifier = CXRSmokeClassifier(seed=42)

    def test_fixture_schema_and_boundaries(self):
        """Verify fixture contains 6 samples of 4x4 pixels with patient groups."""
        self.assertEqual(len(self.records), 6)
        self.assertLessEqual(len(self.records), 32)
        patient_groups = {r["group_id"] for r in self.records}
        self.assertEqual(len(patient_groups), 3)

    def test_group_split_isolation(self):
        """Verify train and test partitions share no patient groups."""
        train_set, test_set = split_by_group(self.records, test_groups=["PATIENT-C"])
        self.assertEqual(len(train_set), 4)
        self.assertEqual(len(test_set), 2)
        train_groups = {r["group_id"] for r in train_set}
        test_groups = {r["group_id"] for r in test_set}
        self.assertTrue(train_groups.isdisjoint(test_groups))

    def test_order_permutation_invariance_with_stable_ids(self):
        """
        Robustness Property:
        Reordering input records preserves identical predictions when aligned by record_id.
        """
        original_records = self.records
        # Create a deterministically permuted order
        shuffled_records = copy.deepcopy(original_records)
        random.Random(1337).shuffle(shuffled_records)

        # Confirm order was actually changed
        self.assertNotEqual(
            [r["record_id"] for r in original_records],
            [r["record_id"] for r in shuffled_records],
            "Permutation failed to alter sequence order."
        )

        preds_orig = self.classifier.predict_batch(original_records)
        preds_shuffled = self.classifier.predict_batch(shuffled_records)

        # Align outputs by record_id
        map_orig = {p["record_id"]: p for p in preds_orig}
        map_shuffled = {p["record_id"]: p for p in preds_shuffled}

        self.assertEqual(set(map_orig.keys()), set(map_shuffled.keys()))
        for rec_id, p_orig in map_orig.items():
            p_shuf = map_shuffled[rec_id]
            self.assertEqual(p_orig["predicted_label"], p_shuf["predicted_label"])
            self.assertAlmostEqual(p_orig["probability"], p_shuf["probability"], places=5)

    def test_rejection_of_unsupported_inputs(self):
        """
        Failure Handling:
        Shape mismatches and missing required fields must be strictly rejected.
        """
        # Case A: Shape mismatch (3x4 instead of 4x4)
        bad_shape = copy.deepcopy(self.records[0])
        bad_shape["pixels"] = [[0, 0, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0]]
        with self.assertRaises(ValueError):
            self.classifier.predict_record(bad_shape)

        # Case B: Missing required field
        missing_field = copy.deepcopy(self.records[0])
        del missing_field["pixels"]
        with self.assertRaises(ValueError):
            self.classifier.predict_record(missing_field)

    def test_deliberate_assertion_failure(self):
        """Ensure check exits non-zero if expected result is altered."""
        preds = self.classifier.predict_batch(self.records)
        with self.assertRaises(AssertionError):
            self.assertEqual(preds[0]["record_id"], "DELIBERATELY_CORRUPTED_ID")


if __name__ == "__main__":
    unittest.main()
