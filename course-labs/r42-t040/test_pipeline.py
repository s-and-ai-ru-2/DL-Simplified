import copy
import os
import tempfile
import unittest

try:
    from .pipeline import (
        load_fixture,
        split_by_group,
        ColourisationAutoencoderModel,
        validate_image_record,
        SUPPORTED_SCHEMA_VERSION,
    )
except ImportError:
    from pipeline import (
        load_fixture,
        split_by_group,
        ColourisationAutoencoderModel,
        validate_image_record,
        SUPPORTED_SCHEMA_VERSION,
    )

FIXTURE_PATH = os.path.join(os.path.dirname(__file__), "fixture.json")


class TestSavedModelInterface(unittest.TestCase):
    def setUp(self):
        self.records = load_fixture(FIXTURE_PATH)
        self.model = ColourisationAutoencoderModel(seed=42)

    def test_fixture_schema_and_group_splits(self):
        """Verify fixture contains 6 samples of 4x4 images with non-overlapping group splits."""
        self.assertEqual(len(self.records), 6)
        train_set, test_set = split_by_group(self.records, test_groups=["SPLIT-C"])
        self.assertEqual(len(train_set), 4)
        self.assertEqual(len(test_set), 2)
        train_groups = {r["group_id"] for r in train_set}
        test_groups = {r["group_id"] for r in test_set}
        self.assertTrue(train_groups.isdisjoint(test_groups))

    def test_save_and_reload_predictions_agree_within_tolerance(self):
        """Verify reloaded model produces identical predictions within explicit tolerance (1e-5)."""
        test_record = self.records[1]  # white diagonal sample
        pred_before = self.model.predict(test_record)["predicted_colour_map"]

        with tempfile.NamedTemporaryFile(suffix=".json", delete=False) as tmp:
            tmp_path = tmp.name

        try:
            self.model.save_parameters(tmp_path)
            # Reload into a completely new model instance
            reloaded_model = ColourisationAutoencoderModel.load_parameters(tmp_path)
            pred_after = reloaded_model.predict(test_record)["predicted_colour_map"]

            self.assertEqual(len(pred_before), len(pred_after))
            for b, a in zip(pred_before, pred_after):
                self.assertAlmostEqual(b, a, places=5)
        finally:
            if os.path.exists(tmp_path):
                os.remove(tmp_path)

    def test_schema_version_mismatch_fails_cleanly(self):
        """Verify that loading a model with an incompatible schema_version fails with ValueError."""
        with tempfile.NamedTemporaryFile(suffix=".json", delete=False) as tmp:
            tmp_path = tmp.name

        try:
            self.model.save_parameters(tmp_path)
            # Tamper with the saved version
            import json
            with open(tmp_path, "r", encoding="utf-8") as f:
                data = json.load(f)
            data["schema_version"] = "99.0.0"
            with open(tmp_path, "w", encoding="utf-8") as f:
                json.dump(data, f)

            with self.assertRaises(ValueError) as ctx:
                ColourisationAutoencoderModel.load_parameters(tmp_path)
            self.assertIn("Schema version mismatch", str(ctx.exception))
        finally:
            if os.path.exists(tmp_path):
                os.remove(tmp_path)

    def test_prediction_input_validation(self):
        """Verify prediction function rejects corrupted shapes or missing fields."""
        bad_shape = copy.deepcopy(self.records[0])
        bad_shape["pixels"] = [[0, 0], [0, 0]]  # 2x2 instead of 4x4
        with self.assertRaises(ValueError):
            self.model.predict(bad_shape)

        missing_field = copy.deepcopy(self.records[0])
        del missing_field["record_id"]
        with self.assertRaises(ValueError):
            self.model.predict(missing_field)

    def test_deliberate_assertion_failure(self):
        """Ensure test check exits non-zero if expected assertion is altered."""
        pred = self.model.predict(self.records[0])
        with self.assertRaises(AssertionError):
            self.assertEqual(pred["record_id"], "DELIBERATELY_WRONG_ID")


if __name__ == "__main__":
    unittest.main()
