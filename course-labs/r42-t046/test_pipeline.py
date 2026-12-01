import copy
import json
import tempfile
import unittest
from pathlib import Path
from pipeline import load_and_validate_fixture, run_smoke_pipeline, split_by_group

FIXTURE_PATH = Path(__file__).parent / "fixture.json"


class TestWeatherCnnSmokePipeline(unittest.TestCase):
    def test_fixture_schema_and_counts(self):
        records = load_and_validate_fixture(FIXTURE_PATH)
        self.assertEqual(len(records), 6)
        zeros = [r for r in records if r["label"] == 0]
        ones = [r for r in records if r["label"] == 1]
        self.assertEqual(len(zeros), 3)
        self.assertEqual(len(ones), 3)

    def test_smoke_run_deterministic_and_finite(self):
        res1 = run_smoke_pipeline(FIXTURE_PATH, seed=42)
        res2 = run_smoke_pipeline(FIXTURE_PATH, seed=42)

        self.assertEqual(res1, res2)
        self.assertEqual(res1["purpose"], "PIPELINE_VERIFICATION_ONLY")
        self.assertEqual(res1["train_metrics"]["steps_executed"], 2)
        self.assertEqual(res1["test_prediction_shape"], [2])
        self.assertTrue(0.0 <= res1["test_predictions"][0] <= 1.0)

    def test_failure_on_invalid_shape(self):
        with open(FIXTURE_PATH, "r", encoding="utf-8") as f:
            payload = json.load(f)
        payload["records"][0]["pixels"] = [[0, 0], [0, 0]]

        with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as tmp:
            json.dump(payload, tmp)
            tmp_path = tmp.name

        with self.assertRaises(ValueError):
            load_and_validate_fixture(tmp_path)

    def test_failure_on_group_leakage(self):
        records = load_and_validate_fixture(FIXTURE_PATH)
        leaked = copy.deepcopy(records)
        leaked[2]["group_id"] = "bad_prefix_0"
        with self.assertRaises(ValueError):
            split_by_group(leaked)


if __name__ == "__main__":
    unittest.main()
