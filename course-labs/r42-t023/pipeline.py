from collections import Counter
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence


class MajorityClassBaseline:
    def __init__(self):
        self.majority_label_: Optional[int] = None
        self.class_counts_: Dict[int, int] = {}
        self._train_ids: set = set()

    def fit(self, train_records: Sequence[Dict[str, Any]]) -> "MajorityClassBaseline":
        if not train_records:
            raise ValueError("Cannot fit MajorityClassBaseline on an empty training set.")

        counts: Counter = Counter()
        seen_ids = set()
        for rec in train_records:
            rid = rec["record_id"]
            if rid in seen_ids:
                raise ValueError(f"Duplicate training record_id '{rid}'.")
            seen_ids.add(rid)
            counts[int(rec["label"])] += 1

        self.majority_label_ = min(counts.keys(), key=lambda lbl: (-counts[lbl], lbl))
        self.class_counts_ = dict(sorted(counts.items()))
        self._train_ids = seen_ids
        return self

    def predict(self, records: Sequence[Dict[str, Any]]) -> List[int]:
        if self.majority_label_ is None:
            raise RuntimeError("Baseline must be fitted before calling predict().")
        return [self.majority_label_ for _ in records]

    def evaluate_accuracy(self, records: Sequence[Dict[str, Any]]) -> float:
        if not records:
            raise ValueError("Cannot evaluate accuracy on an empty record list.")
        for rec in records:
            if rec["record_id"] in self._train_ids:
                raise ValueError(
                    f"Split leakage detected: evaluation record '{rec['record_id']}' was in training set."
                )
        preds = self.predict(records)
        truths = [int(rec["label"]) for rec in records]
        return sum(int(p == y) for p, y in zip(preds, truths)) / len(truths)


def load_fixture(path: Path = None) -> List[Dict[str, Any]]:
    if path is None:
        path = Path(__file__).parent / "fixture.json"
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)
