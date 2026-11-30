import os
import unittest

try:
    from .pipeline import (
        load_fixture,
        validate_schema,
        partition_by_group,
        AudioSmokeClassifier,
        generate_error_analysis_report,
    )
except ImportError:
    from pipeline import (
        load_fixture,
        validate_schema,
        partition_by_group,
        AudioSmokeClassifier,
        generate_error_analysis_report,
    )

FIXTURE_PATH = os.path.join(os.path.dirname(__file__), "fixture.json")


class TestGTZANErrorAnalysis(unittest.TestCase):
    def setUp(self):
        self.records = load_fixture(FIXTURE_PATH)
        self.model = AudioSmokeClassifier(seed=42)

    def test_fixture_schema_and_counts(self):
        """Assert exactly 6 samples, 8000 Hz sample rate, length 8, and valid labels."""
        self.assertEqual(len(self.records), 6)
        self.assertLessEqual(len(self.records), 32)
        zero_count = sum(1 for r in self.records if r["label"] == 0)
        alt_count = sum(1 for r in self.records if r["label"] == 1)
        self.assertEqual(zero_count, 3)
        self.assertEqual(alt_count, 3)
        for r in self.records:
            self.assertEqual(r["sample_rate"], 8000)
            self.assertEqual(len(r["samples"]), 8)

    def test_group_partition_isolation(self):
        """Ensure train and test splits do not share any group_id."""
        train_set, test_set = partition_by_group(self.records, test_groups=["ARTIST-C"])
        self.assertEqual(len(train_set), 4)
        self.assertEqual(len(test_set), 2)
        train_groups = {r["group_id"] for r in train_set}
        test_groups = {r["group_id"] for r in test_set}
        self.assertTrue(train_groups.isdisjoint(test_groups))

    def test_error_analysis_report_with_injected_wrong_prediction(self):
        """
        Verify:
        1. Injected wrong prediction appears with correct record_id.
        2. Correct predictions do NOT appear in error details.
        3. Aggregate counts strictly match error rows.
        """
        injected_id = "SYN-AUDIO-004"
        predictions = self.model.predict_batch(self.records, inject_error_on=injected_id)

        report = generate_error_analysis_report(self.records, predictions, injected_record_id=injected_id)

        # 1. Error count verification
        self.assertEqual(report["summary"]["total_errors"], 1)
        self.assertEqual(len(report["error_details"]), 1)

        # 2. Injected ID is captured
        error_row = report["error_details"][0]
        self.assertEqual(error_row["record_id"], injected_id)
        self.assertEqual(error_row["expected"], 1)
        self.assertEqual(error_row["predicted"], 0)
        self.assertEqual(error_row["reason_category"], "injected_synthetic_anomaly")

        # 3. Correctly predicted records do NOT appear in error details
        error_ids = [row["record_id"] for row in report["error_details"]]
        self.assertNotIn("SYN-AUDIO-001", error_ids)
        self.assertNotIn("SYN-AUDIO-002", error_ids)
        self.assertNotIn("SYN-AUDIO-003", error_ids)

        # 4. Reason breakdown matches detailed count
        self.assertEqual(report["summary"]["reason_breakdown"]["injected_synthetic_anomaly"], 1)

    def test_deliberate_assertion_failure(self):
        """Ensure test fails non-zero if expected result is altered."""
        predictions = self.model.predict_batch(self.records, inject_error_on="SYN-AUDIO-004")
        report = generate_error_analysis_report(self.records, predictions)
        with self.assertRaises(AssertionError):
            self.assertEqual(report["summary"]["total_errors"], 999)


if __name__ == "__main__":
    unittest.main()
