import json
import math
import os
from typing import Dict, List, Tuple, Any

try:
    import numpy as np
except ImportError:
    np = None

SUPPORTED_SCHEMA_VERSION = "1.0.0"


def validate_image_record(record: Dict[str, Any]) -> None:
    """Validates individual record structure and shape constraints."""
    if not isinstance(record, dict):
        raise ValueError("Image record must be a dictionary.")

    for field in ("record_id", "group_id", "pixels", "label"):
        if field not in record:
            raise ValueError(f"Missing required field '{field}' in record: {record}")

    pixels = record["pixels"]
    if not isinstance(pixels, list) or len(pixels) != 4 or not all(isinstance(r, list) and len(r) == 4 for r in pixels):
        raise ValueError(f"Invalid image shape in record '{record.get('record_id')}'. Expected 4x4 matrix.")

    for row in pixels:
        for val in row:
            if not isinstance(val, (int, float)) or not (0 <= val <= 255):
                raise ValueError(f"Pixel value {val} out of bounds [0, 255].")


def load_fixture(filepath: str) -> List[Dict[str, Any]]:
    with open(filepath, "r", encoding="utf-8") as f:
        records = json.load(f)
    if not isinstance(records, list) or len(records) == 0:
        raise ValueError("Fixture records must be a non-empty list.")
    seen_ids = set()
    for r in records:
        validate_image_record(r)
        if r["record_id"] in seen_ids:
            raise ValueError(f"Duplicate record_id: {r['record_id']}")
        seen_ids.add(r["record_id"])
    return records


def split_by_group(
    records: List[Dict[str, Any]], test_groups: List[str]
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    test_set = [r for r in records if r["group_id"] in test_groups]
    train_set = [r for r in records if r["group_id"] not in test_groups]
    return train_set, test_set


class ColourisationAutoencoderModel:
    """
    Lightweight CPU autoencoder mapping 16 grayscale inputs to simulated 2-channel colour representations.
    Provides safe JSON-based serialization without pickle.
    """
    def __init__(self, in_features: int = 16, latent_dim: int = 4, out_features: int = 16, seed: int = 42):
        self.schema_version = SUPPORTED_SCHEMA_VERSION
        self.in_features = in_features
        self.latent_dim = latent_dim
        self.out_features = out_features
        self.seed = seed

        if np is not None:
            rng = np.random.RandomState(seed)
            self.W_enc = rng.normal(0, 0.05, (in_features, latent_dim)).tolist()
            self.W_dec = rng.normal(0, 0.05, (latent_dim, out_features)).tolist()
            self.b_enc = [0.0] * latent_dim
            self.b_dec = [0.0] * out_features
        else:
            self.W_enc = [[0.01 * ((i + j) % 3) for j in range(latent_dim)] for i in range(in_features)]
            self.W_dec = [[0.01 * ((i - j) % 3) for j in range(out_features)] for i in range(latent_dim)]
            self.b_enc = [0.0] * latent_dim
            self.b_dec = [0.0] * out_features

    def forward_single(self, flat_pixels: List[float]) -> List[float]:
        # Latent encode
        latent = []
        for j in range(self.latent_dim):
            val = sum(flat_pixels[i] * self.W_enc[i][j] for i in range(self.in_features)) + self.b_enc[j]
            latent.append(max(0.0, val))  # ReLU

        # Decode
        reconstruction = []
        for k in range(self.out_features):
            val = sum(latent[j] * self.W_dec[j][k] for j in range(self.latent_dim)) + self.b_dec[k]
            reconstruction.append(round(1.0 / (1.0 + math.exp(-max(min(val, 15.0), -15.0))), 6))
        return reconstruction

    def predict(self, record: Dict[str, Any]) -> Dict[str, Any]:
        """Exposed prediction function with rigorous schema validation."""
        validate_image_record(record)
        flat = [val / 255.0 for row in record["pixels"] for val in row]
        out_pixels = self.forward_single(flat)
        return {
            "record_id": record["record_id"],
            "predicted_colour_map": out_pixels,
            "status": "SUCCESS"
        }

    def save_parameters(self, filepath: str) -> None:
        """Saves model configuration and weights as standard JSON. Never uses pickle."""
        payload = {
            "schema_version": self.schema_version,
            "model_type": "ColourisationAutoencoderModel",
            "in_features": self.in_features,
            "latent_dim": self.latent_dim,
            "out_features": self.out_features,
            "seed": self.seed,
            "parameters": {
                "W_enc": self.W_enc,
                "W_dec": self.W_dec,
                "b_enc": self.b_enc,
                "b_dec": self.b_dec
            }
        }
        with open(filepath, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2)

    @classmethod
    def load_parameters(cls, filepath: str) -> "ColourisationAutoencoderModel":
        """Reloads model configuration and parameters, verifying schema version."""
        with open(filepath, "r", encoding="utf-8") as f:
            payload = json.load(f)

        if not isinstance(payload, dict):
            raise ValueError("Invalid serialized model format: root must be a JSON object.")

        version = payload.get("schema_version")
        if version != SUPPORTED_SCHEMA_VERSION:
            raise ValueError(
                f"Schema version mismatch: serialized model has '{version}', but runtime requires '{SUPPORTED_SCHEMA_VERSION}'."
            )

        model = cls(
            in_features=payload["in_features"],
            latent_dim=payload["latent_dim"],
            out_features=payload["out_features"],
            seed=payload["seed"]
        )
        params = payload["parameters"]
        model.W_enc = params["W_enc"]
        model.W_dec = params["W_dec"]
        model.b_enc = params["b_enc"]
        model.b_dec = params["b_dec"]
        return model
