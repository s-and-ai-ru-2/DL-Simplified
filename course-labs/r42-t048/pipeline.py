"""Error-analysis pipeline for R42-T048 (Data augmentation study - small image set)."""

import json
import random
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

MAX_SAMPLES = 32
DEFAULT_INJECTED_ERROR = {"syn_006": 0}


def load_and_validate_fixture(fixture_path: str | Path) -> List[Dict[str, Any]]:
    """Load synthetic 4x4 image fixture and enforce schema and value bounds."""
    with open(fixture_path, "r", encoding="utf-8") as f:
        payload = json.load(f)

    records = payload.get("records", [])
    if not records or len(records) > MAX_SAMPLES:
        raise ValueError(
            f"Sample count must be between 1 and {MAX_SAMPLES}, got {len(records)}."
        )

    seen_ids = set()
    for rec in records:
        for key in ("record_id", "group_id", "pixels", "label"):
            if key not in rec:
                raise ValueError(f"Missing required field '{key}' in record.")

        rid = rec["record_id"]
        if not isinstance(rid, str) or not rid:
            raise ValueError(f"Invalid record_id: {rid}")
        if rid in seen_ids:
            raise ValueError(f"Duplicate record_id detected: {rid}")
        seen_ids.add(rid)

        pixels = rec["pixels"]
        if not isinstance(pixels, list) or len(pixels) != 4 or any(
            not isinstance(row, list) or len(row) != 4 for row in pixels
        ):
            raise ValueError(f"Record {rid} must be a 4x4 grid.")

        for row in pixels:
            for val in row:
                if isinstance(val, bool) or not isinstance(val, (int, float)) or not (0 <= val <= 255):
                    raise ValueError(f"Invalid pixel intensity {val} in record {rid}.")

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


def split_by_group(
    records: List[Dict[str, Any]],
) -> Dict[str, List[Dict[str, Any]]]:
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


def predict_baseline_label(pixels: List[List[int]], threshold: float = 127.5) -> int:
    """Deterministic CPU-only baseline classifying white-diagonal 4x4 fixtures."""
    diag_mean = sum(pixels[i][i] for i in range(4)) / 4.0
    return 1 if diag_mean >= threshold else 0


def classify_error_reason(expected: int, predicted: int) -> str:
    """Map a label mismatch to an explicit, deterministic error reason category."""
    if expected == 0 and predicted == 1:
        return "false_positive_background_leak"
    if expected == 1 and predicted == 0:
        return "false_negative_missed_signal"
    raise ValueError(f"No error category for expected={expected}, predicted={predicted}.")


def build_error_report(
    records_with_splits: List[Tuple[str, Dict[str, Any]]],
    predictions_by_id: Dict[str, int],
) -> Dict[str, Any]:
    """Build an ID-stable error report containing only misclassified records."""
    known_ids = {rec["record_id"] for _, rec in records_with_splits}
    unknown_ids = set(predictions_by_id.keys()) - known_ids
    if unknown_ids:
        raise ValueError(f"Predictions reference unknown record_id(s): {sorted(unknown_ids)}")

    error_rows: List[Dict[str, Any]] = []
    reason_counts: Dict[str, int] = {}
    correct_count = 0

    for split_name, rec in records_with_splits:
        rid = rec["record_id"]
        if rid not in predictions_by_id:
            raise ValueError(f"Missing prediction for record_id: {rid}")
        pred = predictions_by_id[rid]
        if isinstance(pred, bool) or pred not in (0, 1):
            raise ValueError(f"Predicted label must be 0 or 1, got {pred} for {rid}.")

        expected = rec["label"]
        if pred == expected:
            correct_count += 1
            continue

        reason = classify_error_reason(expected, pred)
        reason_counts[reason] = reason_counts.get(reason, 0) + 1
        error_rows.append(
            {
                "record_id": rid,
                "group_id": rec["group_id"],
                "split": split_name,
                "expected": expected,
                "predicted": pred,
                "reason_category": reason,
            }
        )

    return {
        "total_evaluated": len(records_with_splits),
        "correct_count": correct_count,
        "error_count": len(error_rows),
        "reason_counts": reason_counts,
        "errors": error_rows,
    }


def run_error_analysis(
    fixture_path: str | Path,
    seed: int = 42,
    injected_overrides: Optional[Dict[str, int]] = None,
) -> Dict[str, Any]:
    """Run offline CPU-only error analysis on the synthetic 4x4 fixture."""
    random.seed(seed)
    records = load_and_validate_fixture(fixture_path)
    splits = split_by_group(records)

    overrides = DEFAULT_INJECTED_ERROR if injected_overrides is None else injected_overrides
    known_ids = {r["record_id"] for r in records}
    unknown_overrides = set(overrides.keys()) - known_ids
    if unknown_overrides:
        raise ValueError(f"Injected override references unknown record_id(s): {sorted(unknown_overrides)}")

    records_with_splits: List[Tuple[str, Dict[str, Any]]] = []
    predictions_by_id: Dict[str, int] = {}
    for split_name in ("train", "validation", "test"):
        for rec in splits[split_name]:
            rid = rec["record_id"]
            records_with_splits.append((split_name, rec))
            pred = overrides[rid] if rid in overrides else predict_baseline_label(rec["pixels"])
            predictions_by_id[rid] = pred

    error_report = build_error_report(records_with_splits, predictions_by_id)

    return {
        "purpose": "PIPELINE_VERIFICATION_ONLY",
        "notice": "Synthetic 4x4 grayscale fixture verification only; not real-world data augmentation performance.",
        "seed": seed,
        "split_counts": {k: len(v) for k, v in splits.items()},
        "injected_overrides": dict(overrides),
        "error_report": error_report,
    }
