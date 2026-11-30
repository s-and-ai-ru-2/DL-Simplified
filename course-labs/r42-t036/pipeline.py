import json
import math
from typing import Dict, List, Tuple, Any

try:
    import numpy as np
except ImportError:
    np = None


def validate_schema(records: List[Dict[str, Any]]) -> bool:
    """Validates the fixture against required data contract."""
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
        
        if item["label"] not in (0, 1):
            raise ValueError(f"Invalid label {item['label']}. Expected 0 or 1.")
            
        pixels = item["pixels"]
        if not isinstance(pixels, list) or len(pixels) != 4 or not all(isinstance(row, list) and len(row) == 4 for row in pixels):
            raise ValueError(f"Invalid pixel dimensions in record {rec_id}. Expected 4x4.")
            
        for row in pixels:
            for val in row:
                if not isinstance(val, (int, float)) or not (0 <= val <= 255):
                    raise ValueError(f"Pixel value {val} out of range [0, 255].")
    return True


def load_fixture(fixture_path: str) -> List[Dict[str, Any]]:
    """Loads and validates the synthetic fixture JSON file."""
    with open(fixture_path, "r", encoding="utf-8") as f:
        records = json.load(f)
    validate_schema(records)
    return records


def preprocess(records: List[Dict[str, Any]]) -> Tuple[Any, Any]:
    """Flattens 4x4 images to normalized vectors [0.0, 1.0] and extracts labels."""
    X_list = []
    y_list = []
    for item in records:
        flat = [val / 255.0 for row in item["pixels"] for val in row]
        X_list.append(flat)
        y_list.append([float(item["label"])])
    
    if np is not None:
        return np.array(X_list, dtype=np.float32), np.array(y_list, dtype=np.float32)
    return X_list, y_list


def split_by_group(
    records: List[Dict[str, Any]], test_groups: List[str]
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Explicitly splits records by group_id ensuring no group leakage."""
    test_set = [r for r in records if r["group_id"] in test_groups]
    train_set = [r for r in records if r["group_id"] not in test_groups]
    return train_set, test_set


class CPUSmokeModel:
    """Deterministic, lightweight CPU logistic baseline for interface smoke testing."""
    def __init__(self, input_dim: int = 16, seed: int = 42):
        self.input_dim = input_dim
        self.seed = seed
        if np is not None:
            rng = np.random.RandomState(seed)
            self.weights = rng.normal(0, 0.01, (input_dim, 1)).astype(np.float32)
            self.bias = 0.0
        else:
            self.weights = [0.01 * ((i % 5) - 2) for i in range(input_dim)]
            self.bias = 0.0

    def forward(self, X: Any) -> Any:
        if np is not None:
            linear = np.dot(X, self.weights) + self.bias
            # Numerically stable sigmoid
            return 1.0 / (1.0 + np.exp(-np.clip(linear, -15.0, 15.0)))
        else:
            probs = []
            for row in X:
                dot = sum(w * x for w, x in zip(self.weights, row)) + self.bias
                clipped = max(min(dot, 15.0), -15.0)
                prob = 1.0 / (1.0 + math.exp(-clipped))
                probs.append([prob])
            return probs

    def compute_loss(self, y_pred: Any, y_true: Any) -> float:
        eps = 1e-7
        if np is not None:
            loss = -np.mean(y_true * np.log(y_pred + eps) + (1.0 - y_true) * np.log(1.0 - y_pred + eps))
            return float(loss)
        else:
            total = 0.0
            n = len(y_pred)
            for p, y in zip(y_pred, y_true):
                val = y[0] * math.log(p[0] + eps) + (1.0 - y[0]) * math.log(1.0 - p[0] + eps)
                total += val
            return -total / max(n, 1)

    def train_smoke_step(self, X: Any, y: Any, max_steps: int = 20, lr: float = 0.1) -> Dict[str, Any]:
        """Bounded training step loop: executes at most max_steps iterations."""
        if max_steps > 20:
            raise ValueError(f"Smoke test bounds violated: max_steps ({max_steps}) must be <= 20.")
            
        losses = []
        n_samples = len(X)
        for step in range(max_steps):
            y_pred = self.forward(X)
            loss = self.compute_loss(y_pred, y)
            if not math.isfinite(loss):
                raise ValueError(f"Non-finite loss encountered at step {step}: {loss}")
            losses.append(loss)
            
            # Gradient descent update
            if np is not None:
                error = y_pred - y
                grad_w = np.dot(X.T, error) / n_samples
                grad_b = float(np.mean(error))
                self.weights -= lr * grad_w
                self.bias -= lr * grad_b
            else:
                for j in range(self.input_dim):
                    grad_wj = sum((y_pred[i][0] - y[i][0]) * X[i][j] for i in range(n_samples)) / n_samples
                    self.weights[j] -= lr * grad_wj
                grad_b = sum((y_pred[i][0] - y[i][0]) for i in range(n_samples)) / n_samples
                self.bias -= lr * grad_b

        return {
            "recorded_step_count": max_steps,
            "final_loss": losses[-1],
            "losses": losses,
            "model_type": "Deterministic CPU Logistic Baseline"
        }

    def predict(self, X: Any) -> Any:
        return self.forward(X)
