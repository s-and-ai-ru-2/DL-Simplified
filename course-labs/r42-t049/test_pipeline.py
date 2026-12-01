import copy
import unittest
from pathlib import Path

from pipeline import (
    load_and_validate_fixture,
    predict_records_by_id,
    run_perturbation_check,
    split_by_group,
    validate_records,
    validate_split_separation,
)

FIXTURE_PATH = Path(__file__).resolve().parent / "fixture.json"


class TestTransferLearningPerturbation(unittest.TestCase):
    def test_fixture_schema_and_split_separation(self):
        records = load_and_validate_fixture(FIXTURE_PATH)
        self.assertEqual(len(records), 6)
        self.assertEqual(len([r for r in records if r["label"] == 0]), 3)
        self.assertEqual(len([r for r in records if r["label"] == 1]), 3)

        splits = split_by_group(records)
        self.assertEqual({k: len(v) for k, v in splits.items()}, {"train": 2, "validation": 2, "test": 2})

    def test_record_order_perturbation_preserves_id_aligned_predictions(self):
        result = run_perturbation_check(FIXTURE_PATH, seed=42)
        self.assertEqual(result["purpose"], "PIPELINE_VERIFICATION_ONLY")
        self.assertNotEqual(result["original_order_ids"], result["reordered_ids"])
        self.assertTrue(result["order_invariant_after_id_alignment"])

        preds = result["predictions_by_id"]
        self.assertEqual(len(preds), 6)
        for item in preds.values():
            self.assertEqual(item["mobilenet_smoke_pred"], item["expected"])
            self.assertEqual(item["resnet_smoke_pred"], item["expected"])

    def test_reject_missing_field(self):
        records = load_and_validate_fixture(FIXTURE_PATH)
        bad = copy.deepcopy(records)
        del bad[0]["pixels"]
        with self.assertRaises(ValueError):
            validate_records(bad)

    def test_reject_shape_mismatch(self):
        records = load_and_validate_fixture(FIXTURE_PATH)
        bad = copy.deepcopy(records)
        bad[1]["pixels"] = [[255, 0], [0, 255]]
        with self.assertRaises(ValueError):
            predict_records_by_id(bad)

    def test_reject_unseen_label_and_group_leakage(self):
        records = load_and_validate_fixture(FIXTURE_PATH)
        unseen = copy.deepcopy(records)
        unseen[0]["label"] = 9
        with self.assertRaises(ValueError):
            validate_records(unseen)

        splits = split_by_group(records)
        splits["test"][0]["group_id"] = splits["train"][0]["group_id"]
        with self.assertRaises(ValueError):
            validate_split_separation(splits)


if __name__ == "__main__":
    unittest.main()
