import json
import math
import random
from pathlib import Path
from typing import Any, Dict, List, Tuple

MAX_SAMPLES = 32
MAX_EPOCHS = 1
MAX_STEPS = 20


def load_and_validate_fixture(fixture_path: str | Path) -> List[Dict[str, Any]]:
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
        if rid in seen_ids:
            raise ValueError(f"Duplicate record_id detected: {rid}")
        seen_ids.add(rid)

        pixels = rec["pixels"]
        if len(pixels) != 4 or any(len(row) != 4 for row in pixels):
            raise ValueError(f"Record {rid} must be a 4x4 grid.")

        for row in pixels:
            for val in row:
                if not isinstance(val, (int, float)) or not (0 <= val <= 255):
                    raise ValueError(f"Invalid pixel intensity {val} in record {rid}.")

        if rec["label"] not in (0, 1):
            raise ValueError(f"Label must be binary (0 or 1), got {rec['label']}.")

    return records


def split_by_group(
    records: List[Dict[str, Any]],
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], List[Dict[str, Any]]]:
    train, val, test = [], [], []
    for rec in records:
        gid = rec["group_id"]
        if gid.startswith("grp_train"):
            train.append(rec)
        elif gid.startswith("grp_val"):
            val.append(rec)
        elif gid.startswith("grp_test"):
            test.append(rec)
        else:
            raise ValueError(f"Unrecognized group_id prefix: {gid}")

    train_groups = {r["group_id"] for r in train}
    val_groups = {r["group_id"] for r in val}
    test_groups = {r["group_id"] for r in test}
    if (train_groups & val_groups) or (train_groups & test_groups) or (val_groups & test_groups):
        raise ValueError("Data leakage detected: overlapping group_ids across splits.")

    return train, val, test


class TinyCpuConvBaseline:
    def __init__(self, seed: int = 42, lr: float = 0.05):
        self.model_label = "TinyCpuConvBaseline (naive-synthetic-pipeline-verification-only)"
        rng = random.Random(seed)
        self.kernel = [[rng.uniform(-0.1, 0.1) for _ in range(2)] for _ in range(2)]
        self.bias = 0.0
        self.lr = lr

    @staticmethod
    def _sigmoid(z: float) -> float:
        z = max(-20.0, min(20.0, z))
        return 1.0 / (1.0 + math.exp(-z))

    def forward_one(self, pixels: List[List[float]]) -> float:
        norm = [[p / 255.0 for p in row] for row in pixels]
        conv_vals = []
        for i in range(3):
            for j in range(3):
                acc = 0.0
                for ki in range(2):
                    for kj in range(2):
                        acc += norm[i + ki][j + kj] * self.kernel[ki][kj]
                conv_vals.append(max(0.0, acc))
        pooled = sum(conv_vals) / len(conv_vals)
        return self._sigmoid(pooled + self.bias)

    def predict_proba(self, records: List[Dict[str, Any]]) -> List[float]:
        return [self.forward_one(r["pixels"]) for r in records]

    def train_bounded(
        self, train_records: List[Dict[str, Any]], epochs: int = 1, max_steps: int = 20
    ) -> Dict[str, Any]:
        if epochs > MAX_EPOCHS or max_steps > MAX_STEPS:
            raise ValueError("Training bounds exceeded.")

        steps = 0
        final_loss = 0.0
        for _ in range(epochs):
            for rec in train_records:
                if steps >= max_steps:
                    break
                prob = self.forward_one(rec["pixels"])
                y = float(rec["label"])
                eps = 1e-7
                loss = -(y * math.log(prob + eps) + (1.0 - y) * math.log(1.0 - prob + eps))
                if not math.isfinite(loss):
                    raise RuntimeError("Non-finite loss encountered.")
                final_loss = loss

                grad = prob - y
                self.bias -= self.lr * grad
                for ki in range(2):
                    for kj in range(2):
                        self.kernel[ki][kj] -= self.lr * grad * 0.1
                steps += 1

        return {
            "model_label": self.model_label,
            "steps_executed": steps,
            "final_train_loss": round(final_loss, 6),
        }


def run_smoke_pipeline(fixture_path: str | Path, seed: int = 42) -> Dict[str, Any]:
    records = load_and_validate_fixture(fixture_path)
    train, val, test = split_by_group(records)

    model = TinyCpuConvBaseline(seed=seed)
    train_metrics = model.train_bounded(train, epochs=1, max_steps=20)
    val_preds = model.predict_proba(val)
    test_preds = model.predict_proba(test)

    if any(not math.isfinite(p) for p in val_preds + test_preds):
        raise RuntimeError("Non-finite predictions generated.")

    return {
        "purpose": "PIPELINE_VERIFICATION_ONLY",
        "seed": seed,
        "split_counts": {"train": len(train), "val": len(val), "test": len(test)},
        "train_metrics": train_metrics,
        "val_predictions": [round(p, 6) for p in val_preds],
        "test_predictions": [round(p, 6) for p in test_preds],
        "test_prediction_shape": [len(test_preds)],
    }
