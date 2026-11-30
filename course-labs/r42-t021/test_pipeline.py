import random
import unittest
from pipeline import SchemaValidationError, load_fixture, validate_records


class TestDCGANMNISTContract(unittest.TestCase):
    def setUp(self):
        random.seed(42)
        self.records = load_fixture()
        # Explicit train / validation / test separation by group_id
        self.train_split = [r for r in self.records if r["group_id"] == "grp_a"]
        self.val_split = [r for r in self.records if r["group_id"] == "grp_b"]
        self.test_split = [r for r in self.records if r["group_id"] == "grp_c"]

    def test_valid_fixture_and_splits_pass(self):
        self.assertEqual(len(self.records), 6)
        self.assertEqual(validate_records(self.records), [])
        self.assertEqual(validate_records(self.train_split), [])
        self.assertEqual(validate_records(self.val_split), [])
        self.assertEqual(validate_records(self.test_split), [])

        # Verify concrete fixture values: 3 all-zero (label 0) and 3 diagonal-255 (label 1)
        zeros = [r for r in self.records if r["label"] == 0]
        ones = [r for r in self.records if r["label"] == 1]
        self.assertEqual(len(zeros), 3)
        self.assertEqual(len(ones), 3)
        for r in zeros:
            self.assertTrue(all(val == 0 for row in r["pixels"] for val in row))
        for r in ones:
            for i in range(4):
                self.assertEqual(r["pixels"][i][i], 255)

    def test_missing_id_malformed_fields_and_duplicate_id_report_specific_reasons(self):
        bad_batch = [
            # 1. Missing record_id
            {
                "group_id": "grp_x",
                "pixels": [[0] * 4 for _ in range(4)],
                "label": 0,
            },
            # 2. Malformed tensor shape & out-of-range pixel + invalid text label
            {
                "record_id": "bad_02",
                "group_id": "grp_x",
                "pixels": [[0, 300], [0, 0]],
                "label": "not_an_int",
            },
            # 3. Valid first occurrence followed by duplicate record_id
            {
                "record_id": "dup_01",
                "group_id": "grp_y",
                "pixels": [[0] * 4 for _ in range(4)],
                "label": 1,
            },
            {
                "record_id": "dup_01",
                "group_id": "grp_y",
                "pixels": [[0] * 4 for _ in range(4)],
                "label": 1,
            },
        ]

        with self.assertRaises(SchemaValidationError) as ctx:
            validate_records(bad_batch)

        failures = ctx.exception.failures
        # Ensure all 4 records were inspected without silently dropping after the first error
        reported = {(f.record_id, f.field) for f in failures}
        self.assertIn(("<missing_id@0>", "record_id"), reported)
        self.assertIn(("bad_02", "pixels"), reported)
        self.assertIn(("bad_02", "label"), reported)
        self.assertIn(("dup_01", "record_id"), reported)

        dup_failure = [f for f in failures if f.record_id == "dup_01"][0]
        self.assertIn("Duplicate", dup_failure.reason)


if __name__ == "__main__":
    unittest.main()
