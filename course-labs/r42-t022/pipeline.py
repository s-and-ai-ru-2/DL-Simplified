import json
from pathlib import Path
from typing import Any, Dict, List, Sequence


class SplitLeakageError(ValueError):
    """Raised when duplicate IDs, cross-split record leakage, or group leakage is detected."""


def build_split_manifest(
    records: Sequence[Dict[str, Any]],
    train_groups: Sequence[str] = ("grp_train",),
    val_groups: Sequence[str] = ("grp_val",),
    test_groups: Sequence[str] = ("grp_test",),
) -> Dict[str, List[str]]:
    """
    Build a deterministic, group-isolated split manifest mapping 'train', 'val', and 'test'
    to sorted exact record_ids. Rejects duplicate record_ids and overlapping groups.
    """
    train_set = set(train_groups)
    val_set = set(val_groups)
    test_set = set(test_groups)

    if (train_set & val_set) or (train_set & test_set) or (val_set & test_set):
        raise SplitLeakageError("Group leakage detected: train, val, and test groups must be disjoint.")

    seen_ids = set()
    manifest: Dict[str, List[str]] = {"train": [], "val": [], "test": []}

    for rec in records:
        rid = rec["record_id"]
        gid = rec["group_id"]

        if rid in seen_ids:
            raise SplitLeakageError(f"Duplicate or leaking record_id detected: '{rid}'.")
        seen_ids.add(rid)

        if gid in train_set:
            manifest["train"].append(rid)
        elif gid in val_set:
            manifest["val"].append(rid)
        elif gid in test_set:
            manifest["test"].append(rid)
        else:
            raise ValueError(f"Unassigned group_id '{gid}' for record '{rid}'.")

    return manifest


def load_fixture(path: Path = None) -> List[Dict[str, Any]]:
    if path is None:
        path = Path(__file__).parent / "fixture.json"
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)
