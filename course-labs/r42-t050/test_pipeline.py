import copy
import json
import tempfile
import unittest
from pathlib import Path

from pipeline import (
    TinyMlpPipeline,
    load_and_validate_fixture,
    load_pipeline,
    predict_image,
    run_saved_pipeline_check,
    save_pipeline,
    split_by_group,
    validate_split_separation,
)

FIXTURE_PATH = Path(__file__).resolve().parent / "fixture.json"


class TestSavedMlpPipelineInterface(unittest.TestCase):
    def test_fixture_schema_and_split_separation(self):
        records = load_and_validate_fixture(FIXTURE_PATH)
        self.assertEqual(len(records), 6)
        self.assertEqual(len([r for r in records if r["label"] == 0]), 3)
        self.assertEqual(len([r for r in records if r["label"] == 1]), 3)

        splits = split_by_group(records)
        self.assertEqual({k: len(v) for k, v in splits.items()}, {"train": 2, "validation": 2, "test": 2})

    def test_save_load_roundtrip_without_training_data(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            artifact_path = Path(tmpdir) / "mlp_pipeline.json"
            result = run_saved_pipeline_check(
                FIXTURE_PATH, artifact_path=artifact_path, seed=42, tolerance=1e-9
            )
            self.assertEqual(result["purpose"], "PIPELINE_VERIFICATION_ONLY")
            self.assertLessEqual(result["max_abs_diff"], 1e-9)

            reloaded = load_pipeline(artifact_path)
            zero_pred = predict_image(reloaded, [[0, 0, 0, 0]] * 4)
            diag_pred = predict_image(
                reloaded,
                [[255, 0, 0, 0], [0, 255, 0, 0], [0, 0, 255, 0], [0, 0, 0, 255]],
            )
            self.assertEqual(zero_pred["predicted_label"], 0)
            self.assertEqual(diag_pred["predicted_label"], 1)

    def test_reject_schema_version_and_shape_mismatch(self):
        model = TinyMlpPipeline.create(seed=42)
        with tempfile.TemporaryDirectory() as tmpdir:
            artifact_path = Path(tmpdir) / "mlp_pipeline.json"
            save_pipeline(model, artifact_path)

            payload = json.loads(artifact_path.read_text(encoding="utf-8"))
            bad_version = copy.deepcopy(payload)
            bad_version["schema_version"] = "2.0.0"
            bad_version_path = Path(tmpdir) / "bad_version.json"
            bad_version_path.write_text(json.dumps(bad_version), encoding="utf-8")
            with self.assertRaises(ValueError):
                load_pipeline(bad_version_path)

            bad_weights = copy.deepcopy(payload)
            bad_weights["weights"]["w1"] = [[0.0]]
            bad_weights_path = Path(tmpdir) / "bad_weights.json"
            bad_weights_path.write_text(json.dumps(bad_weights), encoding="utf-8")
            with self.assertRaises(ValueError):
                load_pipeline(bad_weights_path)

    def test_reject_pickle_format(self):
        model = TinyMlpPipeline.create(seed=42)
        with tempfile.TemporaryDirectory() as tmpdir:
            pkl_path = Path(tmpdir) / "unsafe_model.pkl"
            with self.assertRaises(ValueError):
                save_pipeline(model, pkl_path)
            with self.assertRaises(ValueError):
                load_pipeline(pkl_path)

    def test_reject_invalid_inference_input_and_group_leakage(self):
        model = TinyMlpPipeline.create(seed=42)
        with self.assertRaises(ValueError):
            predict_image(model, [[0, 0, 0], [0, 0, 0], [0, 0, 0]])

        records = load_and_validate_fixture(FIXTURE_PATH)
        splits = split_by_group(records)
        splits["validation"][0]["group_id"] = splits["train"][0]["group_id"]
        with self.assertRaises(ValueError):
            validate_split_separation(splits)


if __name__ == "__main__":
    unittest.main()
