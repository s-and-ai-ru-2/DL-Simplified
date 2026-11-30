import json
import unittest
from pathlib import Path
from pipeline import build_report


class ErrorReportTests(unittest.TestCase):
    def setUp(self):
        self.records = json.loads((Path(__file__).parent / "fixture.json").read_text())["records"]

    def test_injected_wrong_prediction_is_reported_by_id(self):
        predictions = [0, 0, 0, 1, 1, 0]
        report = build_report(self.records, predictions)
        self.assertEqual(report["errors"], [{"record_id": "d3", "expected": 1, "predicted": 0,
                                               "reason_category": "injected_demo_error"}])
        self.assertEqual(report["error_count"], 1)

    def test_correct_predictions_do_not_appear(self):
        self.assertEqual(build_report(self.records, [r["label"] for r in self.records]),
                         {"errors": [], "error_count": 0})

    def test_invalid_shape_fails(self):
        broken = [dict(r) for r in self.records]
        broken[0] = dict(broken[0], pixels=[[0]])
        with self.assertRaises(ValueError):
            build_report(broken, [r["label"] for r in broken])


if __name__ == "__main__":
    unittest.main()
