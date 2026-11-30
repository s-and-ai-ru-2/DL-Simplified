import json
import math
from typing import Dict, List, Tuple, Any

try:
    import numpy as np
except ImportError:
    np = None


def validate_record_schema(record: Dict[str, Any]) -> None:
    """Validates individual record schema and checks for shape mismatches or missing fields."""
    if not isinstance(record, dict):
        raise ValueError("Record must be a dictionary.")

    for field in ("record_id", "group_id", "pixels", "label"):
        if field not in record:
            raise ValueError(f"Missing required field '{field}' in record: {record}")

    if record["label"] not in (0, 1):
        raise ValueError(f"Invalid label {record['label']}. Expected 0 or 1.")

    pixels = record["pixels"]
    if not isinstance(pixels, list) or len(pixels) != 4 or not all(isinstance(r, list) and len(r) == 4 for r in pixels):
        raise ValueError(f"Shape mismatch in record '{record.get('record_id')}': expected 4x4 image.")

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
        validate_record_schema(r)
        if r["record_id"] in seen_ids:
            raise ValueError(f"Duplicate record_id: {r['record_id']}")
        seen_ids.add(r["record_id"])
    return records


def split_by_group(
    records: List[Dict[str, Any]], test_groups: List[str]
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Splits records by group_id ensuring patient isolation."""
    test_set = [r for r in records if r["group_id"] in test_groups]
    train_set = [r for r in records if r["group_id"] not in test_groups]
    return train_set, test_set


class CXRSmokeClassifier:
    """Deterministic CPU model for verifying interface robustness."""
    def __init__(self, seed: int = 42):
        self.seed = seed
        # Fixed weights for 16-dimensional flat vector
        if np is not None:
            rng = np.random.RandomState(seed)
            self.weights = rng.normal(0, 0.1, (16, 1)).astype(np.float32)
            self.bias = 0.0
        else:
            self.weights = [0.05 * ((i % 3) - 1) for i in range(16)]
            self.bias = 0.0

    def predict_record(self, record: Dict[str, Any]) -> Dict[str, Any]:
        """Validates record and computes deterministic prediction score."""
        validate_record_schema(record)
        flat = [val / 255.0 for row in record["pixels"] for val in row]

        if np is not None:
            score = float(np.dot(np.array(flat, dtype=np.float32), self.weights) + self.bias)
        else:
            score = sum(w * x for w, x in zip(self.weights, flat)) + self.bias

        prob = 1.0 / (1.0 + math.exp(-max(min(score, 15.0), -15.0)))
        pred_label = 1 if prob >= 0.5 else 0

        return {
            "record_id": record["record_id"],
            "probability": round(prob, 6),
            "predicted_label": pred_label
        }

    def predict_batch(self, records: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """Processes a list of records in input order."""
        return [self.predict_record(r) for r in records]
