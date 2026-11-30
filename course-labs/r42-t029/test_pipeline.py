import json
import unittest
from pathlib import Path
from pipeline import predict


class RobustnessTests(unittest.TestCase):
    def setUp(self):
        self.records = json.loads((Path(__file__).parent / "fixture.json").read_text())["records"]

    def test_record_order_does_not_change_id_aligned_predictions(self):
        expected = predict(self.records)
        reversed_aligned = predict(list(reversed(self.records)))
        self.assertEqual(expected, reversed_aligned)

    def test_wrong_shape_is_rejected(self):
        malformed = [dict(r) for r in self.records]
        malformed[0] = dict(malformed[0], pixels=[[0, 0]])
        with self.assertRaises(ValueError):
            predict(malformed)

    def test_missing_field_is_rejected(self):
        malformed = [dict(r) for r in self.records]
        del malformed[0]["group_id"]
        with self.assertRaises(ValueError):
            predict(malformed)


if __name__ == "__main__":
    unittest.main()
