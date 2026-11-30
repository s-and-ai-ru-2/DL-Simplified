import json
import math
import random
from typing import Dict, List, Tuple, Any

try:
    import numpy as np
except ImportError:
    np = None

ALLOWED_TOP_KEYS = {"schema_version", "seed", "feature_ordering", "split_ids", "algorithm_settings"}
ALLOWED_SPLIT_KEYS = {"train_groups", "test_groups"}
ALLOWED_ALGO_KEYS = {"model_type", "input_dim", "latent_dim", "noise_factor", "learning_rate", "max_steps"}


def validate_config(config: Dict[str, Any]) -> None:
    """Strictly validates configuration: rejects unknown keys and contradictory settings."""
    if not isinstance(config, dict):
        raise ValueError("Configuration must be a dictionary.")

    # 1. Reject unknown top-level keys
    unknown_top = set(config.keys()) - ALLOWED_TOP_KEYS
    if unknown_top:
        raise ValueError(f"Unknown configuration key(s) detected: {unknown_top}")
    
    missing_top = ALLOWED_TOP_KEYS - set(config.keys())
    if missing_top:
        raise ValueError(f"Missing required configuration key(s): {missing_top}")

    if config["schema_version"] != "1.0.0":
        raise ValueError(f"Unsupported schema_version: {config['schema_version']}")

    if not isinstance(config["seed"], int):
        raise ValueError(f"Seed must be an integer, got {config['seed']}")

    if not isinstance(config["feature_ordering"], list) or len(config["feature_ordering"]) != 16:
        raise ValueError("feature_ordering must list exactly 16 pixel features.")

    # 2. Validate split_ids
    splits = config["split_ids"]
    if not isinstance(splits, dict):
        raise ValueError("split_ids must be a dictionary.")
    unknown_splits = set(splits.keys()) - ALLOWED_SPLIT_KEYS
    if unknown_splits:
        raise ValueError(f"Unknown split_ids key(s): {unknown_splits}")
    
    train_groups = set(splits.get("train_groups", []))
    test_groups = set(splits.get("test_groups", []))
    if not train_groups or not test_groups:
        raise ValueError("Both train_groups and test_groups must be non-empty.")
    # Contradictory check: groups must not overlap
    if not train_groups.isdisjoint(test_groups):
        raise ValueError(f"Contradictory split setting: overlapping groups found {train_groups & test_groups}")

    # 3. Validate algorithm_settings
    algo = config["algorithm_settings"]
    if not isinstance(algo, dict):
        raise ValueError("algorithm_settings must be a dictionary.")
    unknown_algo = set(algo.keys()) - ALLOWED_ALGO_KEYS
    if unknown_algo:
        raise ValueError(f"Unknown algorithm_settings key(s): {unknown_algo}")

    if algo["model_type"] != "linear_autoencoder":
        raise ValueError(f"Unsupported model_type: {algo['model_type']}")

    input_dim = algo.get("input_dim")
    latent_dim = algo.get("latent_dim")
    if input_dim != 16:
        raise ValueError(f"input_dim must be 16, got {input_dim}")
    # Contradictory check: latent_dim must strictly bottleneck input_dim
    if latent_dim >= input_dim or latent_dim <= 0:
        raise ValueError(f"Contradictory setting: latent_dim ({latent_dim}) must be > 0 and < input_dim ({input_dim})")

    noise = algo.get("noise_factor", 0.0)
    if not (0.0 <= noise <= 1.0):
        raise ValueError(f"noise_factor must be in range [0.0, 1.0], got {noise}")

    steps = algo.get("max_steps", 0)
    if not (1 <= steps <= 20):
        raise ValueError(f"Smoke test bounds violated: max_steps ({steps}) must be between 1 and 20.")


def validate_fixture_schema(records: List[Dict[str, Any]]) -> None:
    """Validates 4x4 image records."""
    if not isinstance(records, list) or len(records) == 0:
        raise ValueError("Fixture records must be a non-empty list.")
    
    seen_ids = set()
    for item in records:
        for field in ("record_id", "group_id", "pixels", "label"):
            if field not in item:
                raise ValueError(f"Missing required field '{field}' in record {item}")
        
        rec_id = item["record_id"]
        if rec_id in seen_ids:
            raise ValueError(f"Duplicate record_id '{rec_id}' detected.")
        seen_ids.add(rec_id)
        
        pixels = item["pixels"]
        if not isinstance(pixels, list) or len(pixels) != 4 or not all(isinstance(r, list) and len(r) == 4 for r in pixels):
            raise ValueError(f"Incompatible input shape in record {rec_id}. Expected 4x4.")
            
        for row in pixels:
            for val in row:
                if not isinstance(val, (int, float)) or not (0 <= val <= 255):
                    raise ValueError(f"Pixel value {val} out of range [0, 255].")


def load_fixture(fixture_path: str) -> List[Dict[str, Any]]:
    with open(fixture_path, "r", encoding="utf-8") as f:
        records = json.load(f)
    validate_fixture_schema(records)
    return records


def load_config(config_path: str) -> Dict[str, Any]:
    with open(config_path, "r", encoding="utf-8") as f:
        config = json.load(f)
    validate_config(config)
    return config


def preprocess(records: List[Dict[str, Any]]) -> Any:
    """Flattens 4x4 images to normalized vectors [0.0, 1.0]."""
    X_list = [[val / 255.0 for row in item["pixels"] for val in row] for item in records]
    if np is not None:
        return np.array(X_list, dtype=np.float32)
    return X_list


def partition_by_config(
    records: List[Dict[str, Any]], config: Dict[str, Any]
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Splits records according to config partition IDs."""
    train_groups = set(config["split_ids"]["train_groups"])
    test_groups = set(config["split_ids"]["test_groups"])
    train_recs = [r for r in records if r["group_id"] in train_groups]
    test_recs = [r for r in records if r["group_id"] in test_groups]
    return train_recs, test_recs


class CPUDenoisingAutoencoder:
    """Deterministic, lightweight linear autoencoder for CPU smoke testing."""
    def __init__(self, config: Dict[str, Any]):
        validate_config(config)
        self.config = config
        self.seed = config["seed"]
        algo = config["algorithm_settings"]
        self.input_dim = algo["input_dim"]
        self.latent_dim = algo["latent_dim"]
        self.noise_factor = algo["noise_factor"]
        self.lr = algo["learning_rate"]
        self.max_steps = algo["max_steps"]

        if np is not None:
            rng = np.random.RandomState(self.seed)
            self.W_enc = rng.normal(0, 0.05, (self.input_dim, self.latent_dim)).astype(np.float32)
            self.W_dec = rng.normal(0, 0.05, (self.latent_dim, self.input_dim)).astype(np.float32)
            self.b_enc = np.zeros(self.latent_dim, dtype=np.float32)
            self.b_dec = np.zeros(self.input_dim, dtype=np.float32)
        else:
            rng = random.Random(self.seed)
            self.W_enc = [
                [rng.gauss(0.0, 0.05) for _ in range(self.latent_dim)]
                for _ in range(self.input_dim)
            ]
            self.W_dec = [
                [rng.gauss(0.0, 0.05) for _ in range(self.input_dim)]
                for _ in range(self.latent_dim)
            ]
            self.b_enc = [0.0] * self.latent_dim
            self.b_dec = [0.0] * self.input_dim

    def add_noise(self, X: Any, seed_offset: int = 0) -> Any:
        if np is not None:
            rng = np.random.RandomState(self.seed + seed_offset)
            noise = rng.normal(0, self.noise_factor, X.shape).astype(np.float32)
            return np.clip(X + noise, 0.0, 1.0)
        rng = random.Random(self.seed + seed_offset)
        return [
            [max(0.0, min(1.0, val + rng.gauss(0.0, self.noise_factor))) for val in row]
            for row in X
        ]

    def forward(self, X: Any) -> Tuple[Any, Any]:
        """Returns latent bottleneck representation and reconstructed output."""
        if np is not None:
            latent = np.dot(X, self.W_enc) + self.b_enc
            recon = np.dot(latent, self.W_dec) + self.b_dec
            return latent, recon
        latent = [
            [
                sum(row[i] * self.W_enc[i][j] for i in range(self.input_dim)) + self.b_enc[j]
                for j in range(self.latent_dim)
            ]
            for row in X
        ]
        recon = [
            [
                sum(lat_row[j] * self.W_dec[j][k] for j in range(self.latent_dim)) + self.b_dec[k]
                for k in range(self.input_dim)
            ]
            for lat_row in latent
        ]
        return latent, recon

    def train_smoke(self, X: Any) -> Dict[str, Any]:
        """Runs bounded update steps and returns loss progression."""
        X_noisy = self.add_noise(X, seed_offset=1)
        n_samples = len(X)
        losses = []

        for step in range(self.max_steps):
            latent, recon = self.forward(X_noisy)
            if np is not None:
                diff = recon - X
                mse = float(np.mean(diff ** 2))
            else:
                diff = [
                    [recon[n][k] - X[n][k] for k in range(self.input_dim)]
                    for n in range(n_samples)
                ]
                mse = sum(d * d for row in diff for d in row) / max(n_samples * self.input_dim, 1)

            if not math.isfinite(mse):
                raise ValueError(f"Non-finite loss encountered at step {step}: {mse}")
            losses.append(mse)

            if np is not None:
                grad_recon = (2.0 / (n_samples * self.input_dim)) * diff
                grad_W_dec = np.dot(latent.T, grad_recon)
                grad_b_dec = np.sum(grad_recon, axis=0)

                grad_latent = np.dot(grad_recon, self.W_dec.T)
                grad_W_enc = np.dot(X_noisy.T, grad_latent)
                grad_b_enc = np.sum(grad_latent, axis=0)

                self.W_dec -= self.lr * grad_W_dec
                self.b_dec -= self.lr * grad_b_dec
                self.W_enc -= self.lr * grad_W_enc
                self.b_enc -= self.lr * grad_b_enc
            else:
                scale = 2.0 / (n_samples * self.input_dim)
                grad_recon = [[scale * diff[n][k] for k in range(self.input_dim)] for n in range(n_samples)]
                grad_latent = [
                    [
                        sum(grad_recon[n][k] * self.W_dec[j][k] for k in range(self.input_dim))
                        for j in range(self.latent_dim)
                    ]
                    for n in range(n_samples)
                ]
                for j in range(self.latent_dim):
                    for k in range(self.input_dim):
                        g = sum(latent[n][j] * grad_recon[n][k] for n in range(n_samples))
                        self.W_dec[j][k] -= self.lr * g
                for k in range(self.input_dim):
                    self.b_dec[k] -= self.lr * sum(grad_recon[n][k] for n in range(n_samples))
                for i in range(self.input_dim):
                    for j in range(self.latent_dim):
                        g = sum(X_noisy[n][i] * grad_latent[n][j] for n in range(n_samples))
                        self.W_enc[i][j] -= self.lr * g
                for j in range(self.latent_dim):
                    self.b_enc[j] -= self.lr * sum(grad_latent[n][j] for n in range(n_samples))

        return {
            "recorded_step_count": self.max_steps,
            "final_loss": losses[-1],
            "losses": losses
        }

    def reconstruct(self, X: Any) -> Any:
        _, recon = self.forward(X)
        return recon
