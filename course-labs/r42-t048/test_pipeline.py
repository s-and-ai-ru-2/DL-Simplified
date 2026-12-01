import copy
import json
import tempfile
import unittest
from pathlib import Path

from pipeline import (
    load_and_validate_fixture,
    run_error_analysis,
    split_by_group,
    validate_split_separation,
)

FIXTURE_PATH = Path(__file__).resolve().parent / "fixture.json"


class TestDataAugmentationErrorAnalysis(unittest.TestCase):
    def test_fixture_schema_and_split_counts(self):
        records = load_and_validate_fixture(FIXTURE_PATH)
        self.assertEqual(len(records), 6)
        self.assertEqual(len([r for r in records if r["label"] == 0]), 3)
        self.assertEqual(len([r for r in records if r["label"] == 1]), 3)

        splits = split_by_group(records)
        self.assertEqual({k: len(v) for k, v in splits.items()}, {"train": 2, "validation": 2, "test": 2})

    def test_injected_error_reported_and_correct_omitted(self):
        result = run_error_analysis(FIXTURE_PATH, seed=42)
        self.assertEqual(result["purpose"], "PIPELINE_VERIFICATION_ONLY")

        report = result["error_report"]
        self.assertEqual(report["total_evaluated"], 6)
        self.assertEqual(report["correct_count"], 5)
        self.assertEqual(report["error_count"], 1)
        self.assertEqual(sum(report["reason_counts"].values()), report["error_count"])
        self.assertEqual(report["reason_counts"], {"false_negative_missed_signal": 1})

        self.assertEqual(len(report["errors"]), 1)
        err = report["errors"][0]
        self.assertEqual(err["record_id"], "syn_006")
        self.assertEqual(err["expected"], 1)
        self.assertEqual(err["predicted"], 0)
        self.assertEqual(err["reason_category"], "false_negative_missed_signal")

        error_ids = {row["record_id"] for row in report["errors"]}
        for correct_id in ("syn_001", "syn_002", "syn_003", "syn_004", "syn_005"):
            self.assertNotIn(correct_id, error_ids)

    def test_zero_errors_when_no_injection(self):
        result = run_error_analysis(FIXTURE_PATH, seed=42, injected_overrides={})
        report = result["error_report"]
        self.assertEqual(report["correct_count"], 6)
        self.assertEqual(report["error_count"], 0)
        self.assertEqual(report["reason_counts"], {})
        self.assertEqual(report["errors"], [])

    def test_failure_on_unknown_override_id(self):
        with self.assertRaises(ValueError):
            run_error_analysis(FIXTURE_PATH, seed=42, injected_overrides={"missing_id": 0})

    def test_failure_on_invalid_shape_and_group_leakage(self):
        with open(FIXTURE_PATH, "r", encoding="utf-8") as f:
            payload = json.load(f)
        payload["records"][0]["pixels"] = [[0, 0], [0, 0]]

        with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as tmp:
            json.dump(payload, tmp)
            tmp_path = Path(tmp.name)

        try:
            with self.assertRaises(ValueError):
                load_and_validate_fixture(tmp_path)
        finally:
            tmp_path.unlink(missing_ok=True)

        records = load_and_validate_fixture(FIXTURE_PATH)
        bad_prefix = copy.deepcopy(records)
        bad_prefix[2]["group_id"] = "bad_prefix_0"
        with self.assertRaises(ValueError):
            split_by_group(bad_prefix)

        splits = split_by_group(records)
        splits["validation"][0]["group_id"] = splits["train"][0]["group_id"]
        with self.assertRaises(ValueError):
            validate_split_separation(splits)


if __name__ == "__main__":
    unittest.main()
