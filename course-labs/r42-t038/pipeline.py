import json
import math
from typing import Dict, List, Tuple, Any

try:
    import numpy as np
except ImportError:
    np = None


def validate_schema(records: List[Dict[str, Any]]) -> None:
    """Validates the audio waveform schema."""
    if not isinstance(records, list) or len(records) == 0:
        raise ValueError("Records must be a non-empty list.")

    seen_ids = set()
    for item in records:
        for field in ("record_id", "group_id", "sample_rate", "samples", "label"):
            if field not in item:
                raise ValueError(f"Missing required field '{field}' in record {item}")

        rec_id = item["record_id"]
        if rec_id in seen_ids:
            raise ValueError(f"Duplicate record_id '{rec_id}' detected.")
        seen_ids.add(rec_id)

        if item["sample_rate"] != 8000:
            raise ValueError(f"Invalid sample_rate {item['sample_rate']}. Expected 8000.")

        if item["label"] not in (0, 1):
            raise ValueError(f"Invalid label {item['label']}. Expected 0 or 1.")

        samples = item["samples"]
        if not isinstance(samples, list) or len(samples) != 8:
            raise ValueError(f"Expected exactly 8 audio samples, got {len(samples)}.")

        for s in samples:
            if not isinstance(s, (int, float)) or not (-1.0 <= s <= 1.0):
                raise ValueError(f"Audio sample value {s} outside [-1.0, 1.0].")


def load_fixture(filepath: str) -> List[Dict[str, Any]]:
    with open(filepath, "r", encoding="utf-8") as f:
        data = json.load(f)
    validate_schema(data)
    return data


def partition_by_group(
    records: List[Dict[str, Any]], test_groups: List[str]
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Splits audio samples by group_id ensuring artist/album isolation."""
    test_set = [r for r in records if r["group_id"] in test_groups]
    train_set = [r for r in records if r["group_id"] not in test_groups]
    return train_set, test_set


class AudioSmokeClassifier:
    """Deterministic 1D audio feature classifier for CPU smoke testing."""
    def __init__(self, seed: int = 42):
        self.seed = seed
        # Energy detector: alternating wave has high energy, zero wave has 0 energy
        self.threshold = 0.5

    def predict_single(self, waveform: List[float]) -> int:
        # Compute mean square energy
        energy = sum(x * x for x in waveform) / len(waveform)
        return 1 if energy > self.threshold else 0

    def predict_batch(self, records: List[Dict[str, Any]], inject_error_on: str = None) -> Dict[str, int]:
        """Generates predictions, optionally injecting one deliberate error for testability."""
        preds = {}
        for r in records:
            pred = self.predict_single(r["samples"])
            if inject_error_on and r["record_id"] == inject_error_on:
                pred = 1 - pred  # Deliberately flip prediction
            preds[r["record_id"]] = pred
        return preds


def generate_error_analysis_report(
    records: List[Dict[str, Any]],
    predictions: Dict[str, int],
    injected_record_id: str = None
) -> Dict[str, Any]:
    """Produces structured error-analysis report with reason categorization."""
    error_rows = []
    reason_counts = {}

    for r in records:
        rec_id = r["record_id"]
        expected = r["label"]
        pred = predictions.get(rec_id)
        if pred is None:
            raise KeyError(f"Missing prediction for record_id '{rec_id}'")

        if pred != expected:
            if rec_id == injected_record_id:
                reason = "injected_synthetic_anomaly"
            elif expected == 0 and pred == 1:
                reason = "false_high_frequency_trigger"
            else:
                reason = "energy_threshold_underflow"

            error_rows.append({
                "record_id": rec_id,
                "expected": expected,
                "predicted": pred,
                "reason_category": reason
            })
            reason_counts[reason] = reason_counts.get(reason, 0) + 1

    total_samples = len(records)
    total_errors = len(error_rows)
    error_rate = total_errors / max(total_samples, 1)

    return {
        "summary": {
            "total_samples": total_samples,
            "total_errors": total_errors,
            "error_rate": error_rate,
            "reason_breakdown": reason_counts
        },
        "error_details": error_rows
    }
