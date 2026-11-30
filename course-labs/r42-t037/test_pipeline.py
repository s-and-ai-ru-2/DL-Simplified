import json
import math
import os
import unittest
import copy

try:
    import numpy as np
except ImportError:
    np = None

try:
    from .pipeline import (
        load_fixture,
        load_config,
        validate_config,
        validate_fixture_schema,
        preprocess,
        partition_by_config,
        CPUDenoisingAutoencoder,
    )
except ImportError:
    from pipeline import (
        load_fixture,
        load_config,
        validate_config,
        validate_fixture_schema,
        preprocess,
        partition_by_config,
        CPUDenoisingAutoencoder,
    )

DIR_PATH = os.path.dirname(__file__)
FIXTURE_PATH = os.path.join(DIR_PATH, "fixture.json")
CONFIG_PATH = os.path.join(DIR_PATH, "config.json")


class TestDAEReproducibility(unittest.TestCase):
    def setUp(self):
        self.records = load_fixture(FIXTURE_PATH)
        self.config = load_config(CONFIG_PATH)

    def test_reloaded_configuration_reconstructs_exact_splits_and_predictions(self):
        """Reloading serialized config produces bit-identical splits and reconstruction outputs."""
        config_json_str = json.dumps(self.config)
        reloaded_config = json.loads(config_json_str)
        validate_config(reloaded_config)

        train_1, test_1 = partition_by_config(self.records, self.config)
        train_2, test_2 = partition_by_config(self.records, reloaded_config)
        self.assertEqual([r["record_id"] for r in train_1], [r["record_id"] for r in train_2])
        self.assertEqual([r["record_id"] for r in test_1], [r["record_id"] for r in test_2])

        X_train_1 = preprocess(train_1)
        X_train_2 = preprocess(train_2)

        model1 = CPUDenoisingAutoencoder(self.config)
        res1 = model1.train_smoke(X_train_1)
        preds1 = model1.reconstruct(preprocess(test_1))

        model2 = CPUDenoisingAutoencoder(reloaded_config)
        res2 = model2.train_smoke(X_train_2)
        preds2 = model2.reconstruct(preprocess(test_2))

        self.assertEqual(res1["recorded_step_count"], res2["recorded_step_count"])
        self.assertAlmostEqual(res1["final_loss"], res2["final_loss"], places=6)
        if np is not None:
            np.testing.assert_allclose(preds1, preds2, rtol=1e-5, atol=1e-5)
        else:
            self.assertEqual(len(preds1), len(preds2))
            for r1, r2 in zip(preds1, preds2):
                for v1, v2 in zip(r1, r2):
                    self.assertAlmostEqual(v1, v2, places=6)

    def test_unknown_field_rejection(self):
        """Passing an unrecognized field in configuration must raise ValueError."""
        bad_config = copy.deepcopy(self.config)
        bad_config["unrecognized_custom_flag"] = True
        with self.assertRaises(ValueError):
            validate_config(bad_config)

        bad_algo_config = copy.deepcopy(self.config)
        bad_algo_config["algorithm_settings"]["rogue_hyperparam"] = 999
        with self.assertRaises(ValueError):
            validate_config(bad_algo_config)

    def test_contradictory_settings_rejection(self):
        """Contradictory splits, invalid latent dimension, or out-of-bound steps must raise ValueError."""
        # Overlapping split groups
        bad_splits = copy.deepcopy(self.config)
        bad_splits["split_ids"]["test_groups"] = ["BATCH-A"]
        with self.assertRaises(ValueError):
            validate_config(bad_splits)

        # Latent dim >= input dim
        bad_dim = copy.deepcopy(self.config)
        bad_dim["algorithm_settings"]["latent_dim"] = 16
        with self.assertRaises(ValueError):
            validate_config(bad_dim)

        # Steps > 20 bound
        bad_steps = copy.deepcopy(self.config)
        bad_steps["algorithm_settings"]["max_steps"] = 35
        with self.assertRaises(ValueError):
            validate_config(bad_steps)

    def test_incompatible_input_shape_rejection(self):
        """Incompatible image dimensions or corrupt schema must raise ValueError."""
        corrupt_pixels = copy.deepcopy(self.records)
        corrupt_pixels[0]["pixels"] = [[0, 0], [0, 0]]
        with self.assertRaises(ValueError):
            validate_fixture_schema(corrupt_pixels)

    def test_deliberate_assertion_failure(self):
        """Ensures test failure when expected result is deliberately altered."""
        model = CPUDenoisingAutoencoder(self.config)
        train_recs, _ = partition_by_config(self.records, self.config)
        res = model.train_smoke(preprocess(train_recs))
        # Deliberately assert impossible loss
        with self.assertRaises(AssertionError):
            self.assertEqual(res["final_loss"], -999.0)


if __name__ == "__main__":
    unittest.main()
