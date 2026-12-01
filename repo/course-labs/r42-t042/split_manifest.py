"""Deterministic split manifest for the SIMULATED text fixture (not a real corpus)."""
import csv, hashlib, json, sys
from pathlib import Path

HERE = Path(__file__).parent
REQUIRED = ["record_id", "text", "label"]
SEED = 42
RATIOS = (4, 1, 1)  # train, validation, test record counts per 6


def load(path=HERE / "fixture.csv"):
    with open(path, newline="") as f:
        reader = csv.DictReader(f)
        missing = [c for c in REQUIRED if c not in (reader.fieldnames or [])]
        if missing:
            raise ValueError(f"missing columns: {missing}")
        rows = list(reader)
    seen = set()
    for r in rows:
        if not r["record_id"] or not r["text"]:
            raise ValueError("empty record_id or text")
        if r["record_id"] in seen:
            raise ValueError(f"duplicate record_id {r['record_id']}")
        seen.add(r["record_id"])
        if r["label"] not in ("0", "1"):
            raise ValueError(f"bad label {r['label']!r} for {r['record_id']}")
    return rows


def _key(seed, unit):
    return hashlib.sha256(f"{seed}:{unit}".encode()).hexdigest()


def make_manifest(rows, seed=SEED, ratios=RATIOS):
    if len(ratios) != 3 or any(r <= 0 for r in ratios):
        raise ValueError("ratios must be 3 positive numbers")
    n = len(rows)
    if n < 3:
        raise ValueError("need at least 3 records")
    total = sum(ratios)
    n_val = max(1, round(n * ratios[1] / total))
    n_test = max(1, round(n * ratios[2] / total))
    targets = [n - n_val - n_test, n_val, n_test]
    has_time = all("timestamp" in r for r in rows)
    # isolation unit: group_id when present, otherwise the record itself
    units = {}
    for r in rows:
        units.setdefault(r.get("group_id") or r["record_id"], []).append(r)
    if has_time:
        order = sorted(units, key=lambda u: (min(x["timestamp"] for x in units[u]), u))
    else:
        order = sorted(units, key=lambda u: _key(seed, u))
    splits = {"train": [], "validation": [], "test": []}
    names = list(splits)
    i = 0
    for u in order:
        # move on once a split is full (greedy, keeps groups whole)
        while i < 2 and len(splits[names[i]]) >= targets[i]:
            i += 1
        splits[names[i]].extend(x["record_id"] for x in units[u])
    for k in splits:
        splits[k] = sorted(splits[k])
    return {"seed": seed, "simulated": True, "splits": splits}


def check_isolation(manifest, rows):
    s = manifest["splits"]
    all_ids = [i for v in s.values() for i in v]
    assert len(all_ids) == len(set(all_ids)), "record in more than one split"
    assert set(all_ids) == {r["record_id"] for r in rows}, "records lost or invented"
    where = {i: k for k, v in s.items() for i in v}
    seen = {}
    for r in rows:
        g = r.get("group_id")
        if g:
            assert seen.setdefault(g, where[r["record_id"]]) == where[r["record_id"]], f"group {g} leaks"


if __name__ == "__main__":
    rows = load()
    m = make_manifest(rows)
    check_isolation(m, rows)
    out = HERE / "manifest.json"
    out.write_text(json.dumps(m, indent=2) + "\n")
    print(json.dumps(m["splits"]))
