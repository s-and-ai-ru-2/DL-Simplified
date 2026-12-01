"""Saved-pipeline interface for R42-T050 (MNIST - MLP from scratch in NumPy)."""

import json
import math
import random
import tempfile
from pathlib import Path
from typing import Any, Dict, List

MAX_SAMPLES = 32
SCHEMA_VERSION = "1.0.0"
ARTIFACT_FORMAT = "json_mlp_v1"
INPUT_SHAPE = [4, 4]
INPUT_DIM = 16
HIDDEN_DIM = 4
ALLOWED_ARTIFACT_KEYS = {
    "schema_version",
    "format",
    "data_origin",
    "seed",
    "input_shape",
    "hidden_dim",
    "weights",
}


def validate_pixels(pixels: Any) -> List[float]:
    """Validate a 4x4 grayscale pixel grid and flatten to normalized [0, 1] floats."""
    if not isinstance(pixels, list) or len(pixels) != 4 or any(
        not isinstance(row, list) or len(row) != 4 for row in pixels
    ):
        raise ValueError("Incompatible input shape: expected 4x4 grayscale grid.")

    flat: List[float] = []
    for row in pixels:
        for val in row:
            if isinstance(val, bool) or not isinstance(val, (int, float)) or not (0 <= val <= 255):
                raise ValueError(f"Pixel value out of [0, 255] range: {val}")
            flat.append(float(val) / 255.0)
    return flat


def load_and_validate_fixture(fixture_path: str | Path) -> List[Dict[str, Any]]:
    """Load synthetic 4x4 image fixture and validate all fields."""
    with open(fixture_path, "r", encoding="utf-8") as f:
        payload = json.load(f)

    records = payload.get("records", [])
    if not records or len(records) > MAX_SAMPLES:
        raise ValueError(f"Sample count must be between 1 and {MAX_SAMPLES}, got {len(records)}.")

    seen_ids = set()
    for rec in records:
        for key in ("record_id", "group_id", "pixels", "label"):
            if key not in rec:
                raise ValueError(f"Missing required field '{key}' in record.")
        rid = rec["record_id"]
        if not isinstance(rid, str) or not rid:
            raise ValueError(f"Invalid record_id: {rid}")
        if rid in seen_ids:
            raise ValueError(f"Duplicate record_id: {rid}")
        seen_ids.add(rid)
        validate_pixels(rec["pixels"])
        if isinstance(rec["label"], bool) or rec["label"] not in (0, 1):
            raise ValueError(f"Label must be binary (0 or 1), got {rec['label']}.")

    return records


def validate_split_separation(splits: Dict[str, List[Dict[str, Any]]]) -> None:
    """Ensure train, validation, and test splits are non-empty and group-disjoint."""
    for name in ("train", "validation", "test"):
        if not splits.get(name):
            raise ValueError(f"Split '{name}' must not be empty.")

    train_groups = {r["group_id"] for r in splits["train"]}
    val_groups = {r["group_id"] for r in splits["validation"]}
    test_groups = {r["group_id"] for r in splits["test"]}
    if (train_groups & val_groups) or (train_groups & test_groups) or (val_groups & test_groups):
        raise ValueError("Data leakage detected: overlapping group_ids across splits.")


def split_by_group(records: List[Dict[str, Any]]) -> Dict[str, List[Dict[str, Any]]]:
    """Partition records into explicit, group-disjoint train, validation, and test splits."""
    splits: Dict[str, List[Dict[str, Any]]] = {"train": [], "validation": [], "test": []}
    for rec in records:
        gid = rec["group_id"]
        if gid.startswith("grp_train"):
            splits["train"].append(rec)
        elif gid.startswith("grp_val"):
            splits["validation"].append(rec)
        elif gid.startswith("grp_test"):
            splits["test"].append(rec)
        else:
            raise ValueError(f"Unrecognized group_id prefix: {gid}")

    validate_split_separation(splits)
    return splits


class TinyMlpPipeline:
    """Bounded pure-Python 2-layer MLP (16 -> 4 -> 1) with JSON serialization."""

    def __init__(
        self,
        w1: List[List[float]],
        b1: List[float],
        w2: List[float],
        b2: float,
        seed: int = 42,
    ):
        self.w1 = w1
        self.b1 = b1
        self.w2 = w2
        self.b2 = b2
        self.seed = seed

    @classmethod
    def create(cls, seed: int = 42) -> "TinyMlpPipeline":
        """Initialize deterministic MLP weights for CPU-only verification."""
        rng = random.Random(seed)
        w1 = [[rng.uniform(-0.2, 0.2) for _ in range(INPUT_DIM)] for _ in range(HIDDEN_DIM)]
        b1 = [0.1 for _ in range(HIDDEN_DIM)]
        w2 = [rng.uniform(-0.2, 0.2) for _ in range(HIDDEN_DIM)]
        b2 = 0.0
        return cls(w1=w1, b1=b1, w2=w2, b2=b2, seed=seed)

    @staticmethod
    def _sigmoid(z: float) -> float:
        z = max(-20.0, min(20.0, z))
        return 1.0 / (1.0 + math.exp(-z))

    def _forward_flat(self, x: List[float]) -> tuple[List[float], float]:
        hidden = [
            max(0.0, sum(self.w1[h][j] * x[j] for j in range(INPUT_DIM)) + self.b1[h])
            for h in range(HIDDEN_DIM)
        ]
        logit = sum(self.w2[h] * hidden[h] for h in range(HIDDEN_DIM)) + self.b2
        return hidden, self._sigmoid(logit)

    def fit(self, train_records: List[Dict[str, Any]], steps: int = 20, lr: float = 0.5) -> None:
        """Train deterministically on train_records only for bounded CPU batch steps."""
        if not train_records:
            raise ValueError("train_records must be non-empty.")
        if steps < 1 or steps > 20:
            raise ValueError(f"Bounded steps must be in [1, 20], got {steps}.")

        n = float(len(train_records))
        for _ in range(steps):
            grad_w1 = [[0.0 for _ in range(INPUT_DIM)] for _ in range(HIDDEN_DIM)]
            grad_b1 = [0.0 for _ in range(HIDDEN_DIM)]
            grad_w2 = [0.0 for _ in range(HIDDEN_DIM)]
            grad_b2 = 0.0

            for rec in train_records:
                x = validate_pixels(rec["pixels"])
                y = float(rec["label"])
                hidden, prob = self._forward_flat(x)
                d_logit = (prob - y) / n

                for h in range(HIDDEN_DIM):
                    grad_w2[h] += d_logit * hidden[h]
                grad_b2 += d_logit

                for h in range(HIDDEN_DIM):
                    if hidden[h] > 0.0:
                        d_hidden = d_logit * self.w2[h]
                        for j in range(INPUT_DIM):
                            grad_w1[h][j] += d_hidden * x[j]
                        grad_b1[h] += d_hidden

            for h in range(HIDDEN_DIM):
                self.w2[h] -= lr * grad_w2[h]
                self.b1[h] -= lr * grad_b1[h]
                for j in range(INPUT_DIM):
                    self.w1[h][j] -= lr * grad_w1[h][j]
            self.b2 -= lr * grad_b2

    def to_dict(self) -> Dict[str, Any]:
        """Serialize pipeline configuration and weights to a JSON-safe dictionary."""
        return {
            "schema_version": SCHEMA_VERSION,
            "format": ARTIFACT_FORMAT,
            "data_origin": "synthetic_cpu_smoke_fixture",
            "seed": self.seed,
            "input_shape": list(INPUT_SHAPE),
            "hidden_dim": HIDDEN_DIM,
            "weights": {
                "w1": [list(row) for row in self.w1],
                "b1": list(self.b1),
                "w2": list(self.w2),
                "b2": float(self.b2),
            },
        }


def _reject_unsafe_path(path: Path) -> None:
    if path.suffix.lower() in {".pkl", ".pickle"}:
        raise ValueError("Unsafe serialization format: pickle files are forbidden; use JSON.")


def validate_saved_artifact(payload: Any) -> Dict[str, Any]:
    """Enforce strict schema, version, and parameter shape checks on loaded JSON."""
    if not isinstance(payload, dict):
        raise ValueError("Saved pipeline artifact must be a JSON object.")

    unknown = set(payload.keys()) - ALLOWED_ARTIFACT_KEYS
    if unknown:
        raise ValueError(f"Unknown artifact fields: {sorted(unknown)}")
    missing = ALLOWED_ARTIFACT_KEYS - set(payload.keys())
    if missing:
        raise ValueError(f"Missing artifact fields: {sorted(missing)}")

    if payload["schema_version"] != SCHEMA_VERSION:
        raise ValueError(
            f"Schema version mismatch: expected {SCHEMA_VERSION}, got {payload['schema_version']}."
        )
    if payload["format"] != ARTIFACT_FORMAT:
        raise ValueError(f"Unsupported artifact format: {payload['format']}")
    if payload["input_shape"] != INPUT_SHAPE:
        raise ValueError(f"Incompatible input_shape: {payload['input_shape']}")
    if payload["hidden_dim"] != HIDDEN_DIM:
        raise ValueError(f"Incompatible hidden_dim: {payload['hidden_dim']}")
    if isinstance(payload["seed"], bool) or not isinstance(payload["seed"], int):
        raise ValueError("seed must be an integer.")

    weights = payload["weights"]
    if not isinstance(weights, dict) or set(weights.keys()) != {"w1", "b1", "w2", "b2"}:
        raise ValueError("Invalid weights payload.")

    w1, b1, w2, b2 = weights["w1"], weights["b1"], weights["w2"], weights["b2"]
    if not isinstance(w1, list) or len(w1) != HIDDEN_DIM or any(
        not isinstance(row, list) or len(row) != INPUT_DIM for row in w1
    ):
        raise ValueError(f"w1 must have shape ({HIDDEN_DIM}, {INPUT_DIM}).")
    if not isinstance(b1, list) or len(b1) != HIDDEN_DIM:
        raise ValueError(f"b1 must have length {HIDDEN_DIM}.")
    if not isinstance(w2, list) or len(w2) != HIDDEN_DIM:
        raise ValueError(f"w2 must have length {HIDDEN_DIM}.")
    if isinstance(b2, bool) or not isinstance(b2, (int, float)) or not math.isfinite(b2):
        raise ValueError("b2 must be a finite number.")

    for val in [v for row in w1 for v in row] + b1 + w2:
        if isinstance(val, bool) or not isinstance(val, (int, float)) or not math.isfinite(val):
            raise ValueError("All weights must be finite numbers.")

    return payload


def save_pipeline(model: TinyMlpPipeline, path: str | Path) -> Path:
    """Save pipeline parameters and schema metadata to JSON (never pickle)."""
    out_path = Path(path)
    _reject_unsafe_path(out_path)
    payload = validate_saved_artifact(model.to_dict())
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return out_path


def load_pipeline(path: str | Path) -> TinyMlpPipeline:
    """Load and validate a saved JSON pipeline artifact without training data."""
    in_path = Path(path)
    _reject_unsafe_path(in_path)
    payload = validate_saved_artifact(json.loads(in_path.read_text(encoding="utf-8")))
    weights = payload["weights"]
    return TinyMlpPipeline(
        w1=[[float(v) for v in row] for row in weights["w1"]],
        b1=[float(v) for v in weights["b1"]],
        w2=[float(v) for v in weights["w2"]],
        b2=float(weights["b2"]),
        seed=payload["seed"],
    )


def predict_image(model: TinyMlpPipeline, pixels: List[List[int]]) -> Dict[str, Any]:
    """Run schema-validated inference on a single 4x4 grayscale image."""
    flat = validate_pixels(pixels)
    _, prob = model._forward_flat(flat)
    return {
        "probability": prob,
        "predicted_label": 1 if prob >= 0.5 else 0,
    }


def run_saved_pipeline_check(
    fixture_path: str | Path,
    artifact_path: str | Path | None = None,
    seed: int = 42,
    tolerance: float = 1e-9,
) -> Dict[str, Any]:
    """Fit on train split, save to JSON, reload in isolation, and verify prediction parity."""
    records = load_and_validate_fixture(fixture_path)
    splits = split_by_group(records)

    model = TinyMlpPipeline.create(seed=seed)
    model.fit(splits["train"], steps=20, lr=0.5)

    eval_records = splits["validation"] + splits["test"]
    before_preds = {
        rec["record_id"]: predict_image(model, rec["pixels"]) for rec in eval_records
    }

    if artifact_path is None:
        with tempfile.TemporaryDirectory() as tmpdir:
            saved_path = save_pipeline(model, Path(tmpdir) / "pipeline_artifact.json")
            reloaded = load_pipeline(saved_path)
    else:
        saved_path = save_pipeline(model, artifact_path)
        reloaded = load_pipeline(saved_path)

    after_preds = {
        rec["record_id"]: predict_image(reloaded, rec["pixels"]) for rec in eval_records
    }

    max_abs_diff = 0.0
    for rid in before_preds:
        diff = abs(before_preds[rid]["probability"] - after_preds[rid]["probability"])
        max_abs_diff = max(max_abs_diff, diff)
        if diff > tolerance or before_preds[rid]["predicted_label"] != after_preds[rid]["predicted_label"]:
            raise AssertionError(f"Reloaded prediction mismatch for {rid}: diff={diff}")

    return {
        "purpose": "PIPELINE_VERIFICATION_ONLY",
        "notice": "Synthetic 4x4 grayscale fixture verification only; not real-world MNIST performance.",
        "seed": seed,
        "schema_version": SCHEMA_VERSION,
        "format": ARTIFACT_FORMAT,
        "tolerance": tolerance,
        "max_abs_diff": max_abs_diff,
        "split_counts": {k: len(v) for k, v in splits.items()},
        "before_predictions": before_preds,
        "after_predictions": after_preds,
    }
