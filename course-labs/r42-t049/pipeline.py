"""Input perturbation robustness test for R42-T049 (MobileNet vs ResNet on CIFAR-10)."""

import copy
import json
import random
from pathlib import Path
from typing import Any, Dict, List

MAX_SAMPLES = 32
REQUIRED_FIELDS = ("record_id", "group_id", "pixels", "label")


def validate_records(records: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Validate schema, pixel shape/range, label domain, and unique record IDs."""
    if not records or len(records) > MAX_SAMPLES:
        raise ValueError(
            f"Sample count must be between 1 and {MAX_SAMPLES}, got {len(records)}."
        )

    seen_ids = set()
    for rec in records:
        if not isinstance(rec, dict):
            raise ValueError("Each record must be a dictionary.")
        for key in REQUIRED_FIELDS:
            if key not in rec:
                raise ValueError(f"Missing required field '{key}' in record.")

        rid = rec["record_id"]
        if not isinstance(rid, str) or not rid:
            raise ValueError(f"Invalid record_id: {rid}")
        if rid in seen_ids:
            raise ValueError(f"Duplicate record_id detected: {rid}")
        seen_ids.add(rid)

        gid = rec["group_id"]
        if not isinstance(gid, str) or not gid:
            raise ValueError(f"Invalid group_id in record {rid}.")

        pixels = rec["pixels"]
        if not isinstance(pixels, list) or len(pixels) != 4 or any(
            not isinstance(row, list) or len(row) != 4 for row in pixels
        ):
            raise ValueError(f"Shape mismatch: record {rid} must be a 4x4 grid.")

        for row in pixels:
            for val in row:
                if isinstance(val, bool) or not isinstance(val, (int, float)) or not (0 <= val <= 255):
                    raise ValueError(f"Unsupported pixel intensity {val} in record {rid}.")

        if isinstance(rec["label"], bool) or rec["label"] not in (0, 1):
            raise ValueError(f"Unseen or unsupported label {rec['label']} in record {rid}.")

    return records


def load_and_validate_fixture(fixture_path: str | Path) -> List[Dict[str, Any]]:
    """Load synthetic 4x4 image fixture and validate all records."""
    with open(fixture_path, "r", encoding="utf-8") as f:
        payload = json.load(f)
    return validate_records(payload.get("records", []))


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


def predict_mobilenet_smoke(pixels: List[List[int]]) -> int:
    """Deterministic depthwise-style diagonal smoke baseline (synthetic verification only)."""
    diag_mean = sum(pixels[i][i] for i in range(4)) / 4.0
    return 1 if diag_mean >= 127.5 else 0


def predict_resnet_smoke(pixels: List[List[int]]) -> int:
    """Deterministic residual-style diagonal-vs-offdiag smoke baseline (synthetic verification only)."""
    diag_sum = sum(pixels[i][i] for i in range(4))
    total_sum = sum(sum(row) for row in pixels)
    residual_score = (diag_sum / 4.0) - ((total_sum - diag_sum) / 12.0)
    return 1 if residual_score >= 127.5 else 0


def predict_records_by_id(records: List[Dict[str, Any]]) -> Dict[str, Dict[str, Any]]:
    """Run ID-keyed predictions for both smoke baselines after strict validation."""
    validated = validate_records(records)
    splits = split_by_group(validated)

    split_lookup: Dict[str, str] = {}
    for split_name, split_records in splits.items():
        for rec in split_records:
            split_lookup[rec["record_id"]] = split_name

    results: Dict[str, Dict[str, Any]] = {}
    for rec in sorted(validated, key=lambda item: item["record_id"]):
        rid = rec["record_id"]
        results[rid] = {
            "group_id": rec["group_id"],
            "split": split_lookup[rid],
            "expected": rec["label"],
            "mobilenet_smoke_pred": predict_mobilenet_smoke(rec["pixels"]),
            "resnet_smoke_pred": predict_resnet_smoke(rec["pixels"]),
        }
    return results


def reorder_records(records: List[Dict[str, Any]], seed: int = 42) -> List[Dict[str, Any]]:
    """Apply a deterministic record-order permutation valid for independent image fixtures."""
    if len(records) < 2:
        return copy.deepcopy(records)
    reordered = copy.deepcopy(records)
    rng = random.Random(seed)
    rng.shuffle(reordered)
    if [r["record_id"] for r in reordered] == [r["record_id"] for r in records]:
        reordered.reverse()
    return reordered


def run_perturbation_check(fixture_path: str | Path, seed: int = 42) -> Dict[str, Any]:
    """Verify prediction invariance under record-order changes after ID alignment."""
    original_records = load_and_validate_fixture(fixture_path)
    splits = split_by_group(original_records)
    original_preds = predict_records_by_id(original_records)

    reordered_records = reorder_records(original_records, seed=seed)
    reordered_preds = predict_records_by_id(reordered_records)

    order_invariant = original_preds == reordered_preds
    if not order_invariant:
        raise AssertionError("Predictions changed after ID-aligned record reordering.")

    return {
        "purpose": "PIPELINE_VERIFICATION_ONLY",
        "notice": "Synthetic 4x4 grayscale fixture verification only; not CIFAR-10 performance or broad adversarial robustness.",
        "seed": seed,
        "split_counts": {k: len(v) for k, v in splits.items()},
        "original_order_ids": [r["record_id"] for r in original_records],
        "reordered_ids": [r["record_id"] for r in reordered_records],
        "order_invariant_after_id_alignment": order_invariant,
        "predictions_by_id": original_preds,
    }
