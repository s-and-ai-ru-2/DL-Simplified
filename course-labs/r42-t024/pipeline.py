import json
from pathlib import Path
from typing import Any, Dict, List, Sequence, Union


def _safe_div(num: int, den: int, zero_division: Union[float, str] = 0.0) -> float:
    if den == 0:
        if zero_division == "raise":
            raise ZeroDivisionError("Zero denominator encountered in metric calculation.")
        return float(zero_division)
    return num / den


def compute_binary_metrics(
    y_true: Sequence[int],
    y_pred: Sequence[int],
    zero_division: Union[float, str] = 0.0,
) -> Dict[str, float]:
    """
    Compute binary precision, recall, F1, and accuracy for positive class 1,
    plus macro-averaged precision/recall across classes {0, 1}.
    Explicitly handles zero denominators via zero_division (0.0 or 'raise').
    """
    if len(y_true) != len(y_pred):
        raise ValueError(f"Length mismatch: y_true ({len(y_true)}) != y_pred ({len(y_pred)}).")
    if not y_true:
        raise ValueError("Cannot compute metrics on empty sequences.")

    for val in list(y_true) + list(y_pred):
        if isinstance(val, bool) or not isinstance(val, int) or val not in (0, 1):
            raise ValueError(f"Labels and predictions must be integer 0 or 1, got {repr(val)}.")

    tp = sum(1 for t, p in zip(y_true, y_pred) if t == 1 and p == 1)
    fp = sum(1 for t, p in zip(y_true, y_pred) if t == 0 and p == 1)
    fn = sum(1 for t, p in zip(y_true, y_pred) if t == 1 and p == 0)
    tn = sum(1 for t, p in zip(y_true, y_pred) if t == 0 and p == 0)

    precision_1 = _safe_div(tp, tp + fp, zero_division)
    recall_1 = _safe_div(tp, tp + fn, zero_division)
    f1_1 = (
        _safe_div(2 * tp, 2 * tp + fp + fn, zero_division)
        if (tp + fp + fn) > 0
        else (_safe_div(0, 0, zero_division))
    )

    precision_0 = _safe_div(tn, tn + fn, zero_division)
    recall_0 = _safe_div(tn, tn + fp, zero_division)

    return {
        "precision": precision_1,
        "recall": recall_1,
        "f1": f1_1,
        "macro_precision": 0.5 * (precision_0 + precision_1),
        "macro_recall": 0.5 * (recall_0 + recall_1),
        "accuracy": (tp + tn) / len(y_true),
    }


def evaluate_records(
    records: Sequence[Dict[str, Any]],
    predictions: Sequence[int],
    zero_division: Union[float, str] = 0.0,
) -> Dict[str, float]:
    y_true = [rec["label"] for rec in records]
    return compute_binary_metrics(y_true, predictions, zero_division=zero_division)


def load_fixture(path: Path = None) -> List[Dict[str, Any]]:
    if path is None:
        path = Path(__file__).parent / "fixture.json"
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)
