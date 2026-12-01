import copy
import json
import tempfile
import unittest
from pathlib import Path

from pipeline import (
    load_config,
    load_fixture,
    predict_single,
    run_pipeline,
    save_config,
    validate_config,
)

BASE_DIR = Path(__file__).resolve().parent
CONFIG_PATH = BASE_DIR / "config.json"
FIXTURE_PATH = BASE_DIR / "fixture.json"


class TestYogaPoseCNNConfigPipeline(unittest.TestCase):
    def test_fixture_contract_and_counts(self):
        records = load_fixture(FIXTURE_PATH)
        self.assertEqual(len(records), 6)
        zeros = [r for r in records if r["label"] == 0]
        ones = [r for r in records if r["label"] == 1]
        self.assertEqual(len(zeros), 3)
        self.assertEqual(len(ones), 3)
        self.assertEqual(len({r["record_id"] for r in records}), 6)
        self.assertEqual({r["group_id"] for r in records}, {"grp_a", "grp_b", "grp_c"})

    def test_reproducible_roundtrip_predictions(self):
        first_run = run_pipeline(CONFIG_PATH, FIXTURE_PATH)
        cfg = load_config(CONFIG_PATH)
        with tempfile.TemporaryDirectory() as tmpdir:
            reloaded_path = Path(tmpdir) / "reloaded_config.json"
            save_config(cfg, reloaded_path)
            second_run = run_pipeline(reloaded_path, FIXTURE_PATH)

        self.assertEqual(first_run["splits"], second_run["splits"])
        for split_name in ("train", "validation", "test"):
            for item in second_run["splits"][split_name]:
                self.assertEqual(item["predicted_label"], item["expected_label"])

    def test_reject_unknown_field(self):
        cfg = load_config(CONFIG_PATH)
        bad_cfg = copy.deepcopy(cfg)
        bad_cfg["unexpected_field"] = True
        with self.assertRaises(ValueError):
            validate_config(bad_cfg)

    def test_reject_contradictory_splits(self):
        cfg = load_config(CONFIG_PATH)
        bad_cfg = copy.deepcopy(cfg)
        bad_cfg["splits"]["validation"] = ["rec_001", "rec_005"]
        with self.assertRaises(ValueError):
            validate_config(bad_cfg)

    def test_reject_contradictory_device(self):
        cfg = load_config(CONFIG_PATH)
        bad_cfg = copy.deepcopy(cfg)
        bad_cfg["algorithm"]["device"] = "cuda"
        with self.assertRaises(ValueError):
            validate_config(bad_cfg)

    def test_reject_incompatible_input_shape(self):
        with self.assertRaises(ValueError):
            predict_single([[0, 0, 0], [0, 0, 0], [0, 0, 0]], 127.5)


if __name__ == "__main__":
    unittest.main()
