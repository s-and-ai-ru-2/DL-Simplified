import json
import tempfile
import unittest
from pathlib import Path
from pipeline import MODEL, load_model, predict, save_model


class SavedPipelineTests(unittest.TestCase):
    def setUp(self):
        self.records = json.loads((Path(__file__).parent / "fixture.json").read_text())["records"]

    def test_predictions_survive_json_round_trip(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "model.json"
            before = [predict(MODEL, r) for r in self.records]
            save_model(path, MODEL)
            after = [predict(load_model(path), r) for r in self.records]
        self.assertEqual(before, after)

    def test_schema_version_mismatch_fails(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "bad.json"
            bad = dict(MODEL, schema_version=2)
            path.write_text(json.dumps(bad))
            with self.assertRaises(ValueError):
                load_model(path)

    def test_invalid_shape_fails(self):
        bad = dict(self.records[0], pixels=[[0]])
        with self.assertRaises(ValueError):
            predict(MODEL, bad)


if __name__ == "__main__":
    unittest.main()
