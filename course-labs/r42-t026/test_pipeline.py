import json
import unittest
from pathlib import Path
from pipeline import run


class PipelineTests(unittest.TestCase):
    def setUp(self):
        self.fixture = json.loads((Path(__file__).parent / "fixture.json").read_text())

    def test_bounded_interface_and_finite_outputs(self):
        result = run(self.fixture["records"])
        self.assertEqual(len(result["predictions"]), 6)
        self.assertTrue(all(p in (0, 1) for p in result["predictions"]))
        self.assertEqual(result["steps"], 1)
        self.assertEqual(result["model"], "constant_majority_baseline")

    def test_rejects_oversized_or_malformed_data(self):
        with self.assertRaises(ValueError):
            run(self.fixture["records"] * 6)
        with self.assertRaises(ValueError):
            run([{"record_id": "x", "text": 3, "label": 0}])

    def test_split_is_explicit_and_disjoint(self):
        s = run(self.fixture["records"])["splits"]
        self.assertFalse(set(s["train"]) & set(s["validation"]) | set(s["train"]) & set(s["test"]) | set(s["validation"]) & set(s["test"]))


if __name__ == "__main__":
    unittest.main()
