import json
import platform
import random
from pathlib import Path
from typing import Any, Dict, List

ALLOWED_CONFIG_KEYS = {
    "schema_version",
    "seed",
    "data_origin",
    "feature_ordering",
    "input_shape",
    "splits",
    "algorithm",
}

ALLOWED_ALGO_KEYS = {"name", "kernel_size", "threshold", "device"}


def validate_config(cfg: Dict[str, Any]) -> Dict[str, Any]:
    unknown = set(cfg.keys()) - ALLOWED_CONFIG_KEYS
    if unknown:
        raise ValueError(f"Unknown configuration fields: {sorted(unknown)}")

    if cfg.get("schema_version") != "1.0.0":
        raise ValueError("Unsupported or missing schema_version")

    if not isinstance(cfg.get("seed"), int):
        raise ValueError("seed must be an integer")

    if cfg.get("data_origin") != "synthetic_cpu_smoke_fixture":
        raise ValueError("data_origin must explicitly identify synthetic smoke fixture")

    if cfg.get("feature_ordering") != "row_major_4x4_grayscale":
        raise ValueError("Invalid feature_ordering")

    if cfg.get("input_shape") != [4, 4]:
        raise ValueError("input_shape must be [4, 4]")

    splits = cfg.get("splits")
    if not isinstance(splits, dict) or set(splits.keys()) != {"train", "validation", "test"}:
        raise ValueError("splits must contain train, validation, and test")

    train_ids = set(splits["train"])
    val_ids = set(splits["validation"])
    test_ids = set(splits["test"])
    if (train_ids & val_ids) or (train_ids & test_ids) or (val_ids & test_ids):
        raise ValueError("Contradictory split IDs: splits must be mutually exclusive")
    if not train_ids or not val_ids or not test_ids:
        raise ValueError("All splits must be non-empty")

    algo = cfg.get("algorithm")
    if not isinstance(algo, dict):
        raise ValueError("algorithm must be a dictionary")
    unknown_algo = set(algo.keys()) - ALLOWED_ALGO_KEYS
    if unknown_algo:
        raise ValueError(f"Unknown algorithm fields: {sorted(unknown_algo)}")
    if algo.get("device") != "cpu":
        raise ValueError("Contradictory device setting: must be cpu")
    if algo.get("kernel_size") != 4:
        raise ValueError("Contradictory kernel_size: must match 4x4 input")

    return cfg


def load_config(path: str | Path) -> Dict[str, Any]:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    return validate_config(data)


def save_config(cfg: Dict[str, Any], path: str | Path) -> None:
    validated = validate_config(cfg)
    Path(path).write_text(json.dumps(validated, indent=2), encoding="utf-8")


def load_fixture(path: str | Path) -> List[Dict[str, Any]]:
    records = json.loads(Path(path).read_text(encoding="utf-8"))
    seen_ids = set()
    for rec in records:
        if set(rec.keys()) != {"record_id", "group_id", "pixels", "label"}:
            raise ValueError(f"Invalid record schema in {rec}")
        if rec["record_id"] in seen_ids:
            raise ValueError(f"Duplicate record_id: {rec['record_id']}")
        seen_ids.add(rec["record_id"])
        pixels = rec["pixels"]
        if len(pixels) != 4 or any(len(row) != 4 for row in pixels):
            raise ValueError(f"Incompatible input shape for {rec['record_id']}")
    return records


def predict_single(pixels: List[List[int]], threshold: float) -> int:
    if len(pixels) != 4 or any(len(row) != 4 for row in pixels):
        raise ValueError("Incompatible input shape: expected 4x4")
    diag_sum = sum(pixels[i][i] for i in range(4))
    diag_mean = diag_sum / 4.0
    return 1 if diag_mean >= threshold else 0


def run_pipeline(config_path: str | Path, fixture_path: str | Path) -> Dict[str, Any]:
    cfg = load_config(config_path)
    records = load_fixture(fixture_path)
    random.seed(cfg["seed"])

    by_id = {r["record_id"]: r for r in records}
    all_split_ids = (
        cfg["splits"]["train"] + cfg["splits"]["validation"] + cfg["splits"]["test"]
    )
    if set(all_split_ids) != set(by_id.keys()):
        raise ValueError("Split IDs do not match fixture record IDs")

    threshold = float(cfg["algorithm"]["threshold"])
    results: Dict[str, List[Dict[str, Any]]] = {}

    for split_name in ("train", "validation", "test"):
        split_outputs = []
        for rec_id in cfg["splits"][split_name]:
            rec = by_id[rec_id]
            pred = predict_single(rec["pixels"], threshold)
            split_outputs.append(
                {
                    "record_id": rec["record_id"],
                    "group_id": rec["group_id"],
                    "expected_label": rec["label"],
                    "predicted_label": pred,
                }
            )
        results[split_name] = split_outputs

    return {
        "verification_notice": "Pipeline verification on synthetic 4x4 fixture only; not real-world or clinical performance.",
        "schema_version": cfg["schema_version"],
        "seed": cfg["seed"],
        "environment": {
            "python_version": platform.python_version(),
            "platform": platform.platform(),
            "dependencies": "standard-library-only",
        },
        "splits": results,
    }
