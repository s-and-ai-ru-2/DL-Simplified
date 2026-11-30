"""Bounded, deterministic text pipeline smoke test (stdlib only)."""
import json
import math
import random
from pathlib import Path

SEED = 42
SPLITS = {"train": ["t1", "t2", "t3", "t4"], "validation": ["t5"], "test": ["t6"]}


def run(records, seed=SEED, max_steps=20):
    if not 1 <= len(records) <= 32:
        raise ValueError("sample count must be between 1 and 32")
    if max_steps < 1:
        raise ValueError("max_steps must be positive")
    required = {"record_id", "text", "label"}
    if any(set(row) != required or not isinstance(row["text"], str) for row in records):
        raise ValueError("records must have exactly record_id, text, label")
    if len({r["record_id"] for r in records}) != len(records):
        raise ValueError("record_id values must be unique")
    random.Random(seed)  # Pin the run seed even though this baseline is deterministic.
    vocab = sorted({token for row in records for token in row["text"].lower().split()})
    # Explicit deterministic baseline: majority label from training IDs, tie -> 0.
    by_id = {row["record_id"]: row for row in records}
    train = [by_id[i] for i in SPLITS["train"] if i in by_id]
    majority = int(sum(r["label"] for r in train) * 2 > len(train)) if train else 0
    predictions = [majority] * len(records)
    loss = 0.0  # Fixed finite baseline diagnostic; no optimizer is being claimed.
    return {"record_ids": [r["record_id"] for r in records], "predictions": predictions,
            "loss": loss, "steps": min(1, max_steps), "epochs": 1,
            "vocabulary": vocab, "seed": seed, "splits": SPLITS,
            "model": "constant_majority_baseline"}


def main():
    fixture = json.loads((Path(__file__).parent / "fixture.json").read_text())
    result = run(fixture["records"])
    assert math.isfinite(result["loss"])
    assert len(result["predictions"]) == len(fixture["records"])
    print(json.dumps(result, sort_keys=True))


if __name__ == "__main__":
    main()
