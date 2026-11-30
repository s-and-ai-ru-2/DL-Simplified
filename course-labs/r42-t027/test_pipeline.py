import json
import unittest
from pathlib import Path
from pipeline import CONFIG, dump_config, load_config


class ConfigTests(unittest.TestCase):
    def setUp(self):
        self.records = json.loads((Path(__file__).parent / "fixture.json").read_text())["records"]

    def test_round_trip_reconstructs_splits(self):
        self.assertEqual(load_config(dump_config(CONFIG), self.records), CONFIG)

    def test_unknown_field_rejected(self):
        bad = dict(CONFIG, mystery=True)
        with self.assertRaises(ValueError):
            load_config(json.dumps(bad), self.records)

    def test_overlapping_or_missing_split_rejected(self):
        bad = json.loads(dump_config(CONFIG))
        bad["splits"]["test"] = ["t5"]
        with self.assertRaises(ValueError):
            load_config(json.dumps(bad), self.records)

    def test_wrong_feature_order_rejected(self):
        bad = json.loads(dump_config(CONFIG))
        bad["feature_order"] = ["label"]
        with self.assertRaises(ValueError):
            load_config(json.dumps(bad), self.records)


if __name__ == "__main__":
    unittest.main()
