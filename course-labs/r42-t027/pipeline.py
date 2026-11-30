"""Strict JSON configuration and reproducible split contract."""
import json

CONFIG = {"schema_version": 1, "seed": 42, "feature_order": ["text"],
          "splits": {"train": ["t1", "t2", "t3", "t4"], "validation": ["t5"], "test": ["t6"]},
          "algorithm": {"name": "majority_baseline", "tie_break": 0}}
TOP_KEYS = set(CONFIG)


def validate_config(config, records):
    if not isinstance(config, dict) or set(config) != TOP_KEYS:
        raise ValueError("configuration must contain exactly the supported fields")
    if config["schema_version"] != 1 or not isinstance(config["seed"], int):
        raise ValueError("unsupported schema version or invalid seed")
    if config["feature_order"] != ["text"]:
        raise ValueError("feature_order must be ['text']")
    if config["algorithm"] != {"name": "majority_baseline", "tie_break": 0}:
        raise ValueError("unsupported or contradictory algorithm settings")
    splits = config["splits"]
    if not isinstance(splits, dict) or set(splits) != {"train", "validation", "test"}:
        raise ValueError("splits must define train, validation and test")
    ids = [r.get("record_id") for r in records]
    assigned = sum((list(splits[k]) for k in ("train", "validation", "test")), [])
    if len(assigned) != len(set(assigned)) or set(assigned) != set(ids):
        raise ValueError("split IDs must partition the fixture exactly once")
    return config


def dump_config(config):
    return json.dumps(config, sort_keys=True, separators=(",", ":"))


def load_config(serialized, records):
    return validate_config(json.loads(serialized), records)
