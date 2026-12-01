# R42-T043 — complete solution (all steps, one file)

## Steps 1, 7: repo inspection, branch, PR
I had no network in this sandbox, so I could not clone `s-and-ai-ru-2/DL-Simplified` or read its README/contribution layout. Place the files below under the repo root (the layout `course-labs/<task>/` matches your T041/T042 work), then check the README's contribution rules before committing.

```bash
git checkout -b R42-T043
# add the files below
python3 -m unittest discover -s course-labs/r42-t043 -p "test_*.py"
python3 course-labs/r42-t043/run_checks.py        # refreshes work/R42-T043/
git add course-labs/r42-t043 work/R42-T043
git commit -m "R42-T043: majority-class baseline on synthetic image fixture"
git push origin R42-T043
```
PR title: `R42-T043: Majority-class baseline, synthetic image fixture (Hansuman Lenka, 2601010144)`
PR body starts with `Closes #8` (check the issue number against the issue text), then: result (majority=0; train 0.667, val 1.0, test 0.0), the synthetic-data disclaimer, and a link to the checks log.
After review, remove `work/R42-T043/` from any later upstream branch (`git rm -r work/R42-T043`).

## Local run result (Python 3.12.3)
12 tests OK, exit 0; run_checks.py exit 0.

## Steps 2–6: files

### `course-labs/r42-t043/README.md`
````markdown
# R42-T043 — Oxford-IIIT Pets transfer learning: majority-class baseline

**Scope:** a bounded CPU smoke component, not a reproduction of the full project.
**Data is SYNTHETIC.** Six 4×4 grayscale images (3 all-zero = label 0, 3 with a 255 diagonal = label 1).
It is *not* the Oxford-IIIT Pet dataset; nothing here is a performance claim about it.

## Data contract
Fields: `record_id` (unique str), `group_id` (str), `pixels` (4×4 ints 0..255), `label` (0|1).
Split is an explicit group-disjoint manifest: train = g0, g3 (syn-000, 001, 005); val = g1 (syn-002); test = g2 (syn-003, 004).
Seed 0 is recorded, but nothing is random.

## Baseline
Majority class, fit on train labels only (ties → smallest label), predicted for every image, pixels ignored.

| split | accuracy |
|---|---|
| train | 0.667 |
| val | 1.000 |
| test | 0.000 |

Test is 0.0 because the test split contains only class 1 while train majority is 0. With 6 samples these numbers are
illustrative only; any real model must beat this floor on real data under its own split.

## Limits
Tiny, perfectly separable, synthetic; no transfer learning is performed. Any real-data extension must separately record
source, licence, access requirements and split design.

## Run
`python3 -m unittest discover -s course-labs/r42-t043 -p "test_*.py"` (12 tests, non-zero exit on failure)
`python3 course-labs/r42-t043/run_checks.py` writes inputs, expected-vs-actual, versions and log to `work/R42-T043/`.
````

### `course-labs/r42-t043/fixture.py`
```python
"""SYNTHETIC CPU smoke fixture for R42-T043 (Oxford-IIIT Pets transfer-learning slot).
NOT the Oxford-IIIT Pet dataset: no performance claim here transfers to it.
Schema: record_id (str, unique), group_id (str), pixels (4x4 ints 0..255), label (0|1).
"""
SEED = 0  # nothing is random: fixture and split are literal; seed recorded for the contract
SCHEMA = ("record_id", "group_id", "pixels", "label")
SIZE = 4
ZERO = [[0] * SIZE for _ in range(SIZE)]
DIAG = [[255 if r == c else 0 for c in range(SIZE)] for r in range(SIZE)]

RECORDS = [
    {"record_id": "syn-000", "group_id": "g0", "pixels": ZERO, "label": 0},
    {"record_id": "syn-001", "group_id": "g0", "pixels": ZERO, "label": 0},
    {"record_id": "syn-002", "group_id": "g1", "pixels": ZERO, "label": 0},
    {"record_id": "syn-003", "group_id": "g2", "pixels": DIAG, "label": 1},
    {"record_id": "syn-004", "group_id": "g2", "pixels": DIAG, "label": 1},
    {"record_id": "syn-005", "group_id": "g3", "pixels": DIAG, "label": 1},
]

# Explicit, group-disjoint split manifest (whole groups never straddle splits).
SPLIT_GROUPS = {"train": ["g0", "g3"], "val": ["g1"], "test": ["g2"]}


def validate(records):
    """Raise ValueError on any schema/contract violation."""
    seen = set()
    for rec in records:
        if tuple(rec) != SCHEMA:
            raise ValueError(f"bad fields: {tuple(rec)}")
        if not isinstance(rec["record_id"], str) or rec["record_id"] in seen:
            raise ValueError(f"missing/duplicate record_id: {rec['record_id']!r}")
        seen.add(rec["record_id"])
        if not isinstance(rec["group_id"], str) or not rec["group_id"]:
            raise ValueError("bad group_id")
        px = rec["pixels"]
        if len(px) != SIZE or any(len(row) != SIZE for row in px):
            raise ValueError("pixels must be 4x4")
        if any(type(v) is not int or not 0 <= v <= 255 for row in px for v in row):
            raise ValueError("pixel values must be ints in 0..255")
        if rec["label"] not in (0, 1) or type(rec["label"]) is not int:
            raise ValueError("label must be 0 or 1")


def split(records, split_groups=SPLIT_GROUPS):
    """Return {name: [records]}; reject group leakage and unassigned groups."""
    owner = {}
    for name, groups in split_groups.items():
        for g in groups:
            if g in owner:
                raise ValueError(f"group {g} in both {owner[g]} and {name}")
            owner[g] = name
    out = {name: [] for name in split_groups}
    for rec in records:
        if rec["group_id"] not in owner:
            raise ValueError(f"unassigned group {rec['group_id']}")
        out[owner[rec["group_id"]]].append(rec)
    return out
```

### `course-labs/r42-t043/baseline.py`
```python
"""Majority-class baseline: fit on TRAIN labels only, predict that label for every image."""
from collections import Counter


def fit_majority(train_records):
    if not train_records:
        raise ValueError("cannot fit on empty training set")
    counts = Counter(r["label"] for r in train_records)
    top = max(counts.values())
    return min(l for l, c in counts.items() if c == top)  # ties -> smallest label


def predict(majority, records):
    return [majority for _ in records]


def accuracy(majority, records):
    if not records:
        raise ValueError("cannot score empty split")
    return sum(p == r["label"] for p, r in zip(predict(majority, records), records)) / len(records)
```

### `course-labs/r42-t043/test_baseline.py`
```python
import copy
import unittest

import baseline
import fixture


class FixtureTests(unittest.TestCase):
    def test_fixture_valid_and_shape(self):
        fixture.validate(fixture.RECORDS)
        self.assertEqual(len(fixture.RECORDS), 6)
        self.assertEqual([r["label"] for r in fixture.RECORDS], [0, 0, 0, 1, 1, 1])
        for r in fixture.RECORDS:
            flat = [v for row in r["pixels"] for v in row]
            self.assertEqual(sum(v == 255 for v in flat), 4 * r["label"])  # diagonal only

    def test_duplicate_id_rejected(self):
        recs = copy.deepcopy(fixture.RECORDS)
        recs[1]["record_id"] = recs[0]["record_id"]
        with self.assertRaises(ValueError):
            fixture.validate(recs)

    def test_bad_pixels_rejected(self):
        recs = copy.deepcopy(fixture.RECORDS)
        recs[0]["pixels"] = [[0] * 3 for _ in range(4)]
        with self.assertRaises(ValueError):
            fixture.validate(recs)
        recs = copy.deepcopy(fixture.RECORDS)
        recs[0]["pixels"][0][0] = 256
        with self.assertRaises(ValueError):
            fixture.validate(recs)

    def test_bad_label_and_missing_field_rejected(self):
        recs = copy.deepcopy(fixture.RECORDS)
        recs[0]["label"] = 2
        with self.assertRaises(ValueError):
            fixture.validate(recs)
        recs = copy.deepcopy(fixture.RECORDS)
        del recs[0]["group_id"]
        with self.assertRaises(ValueError):
            fixture.validate(recs)


class SplitTests(unittest.TestCase):
    def test_split_disjoint_and_complete(self):
        s = fixture.split(fixture.RECORDS)
        ids = [r["record_id"] for part in s.values() for r in part]
        self.assertEqual(sorted(ids), sorted(r["record_id"] for r in fixture.RECORDS))
        groups = {k: {r["group_id"] for r in v} for k, v in s.items()}
        self.assertFalse(groups["train"] & groups["val"] or groups["train"] & groups["test"]
                         or groups["val"] & groups["test"])

    def test_group_leakage_rejected(self):
        with self.assertRaises(ValueError):
            fixture.split(fixture.RECORDS, {"train": ["g0", "g1"], "val": ["g1"], "test": ["g2", "g3"]})

    def test_unassigned_group_rejected(self):
        with self.assertRaises(ValueError):
            fixture.split(fixture.RECORDS, {"train": ["g0"], "val": ["g1"], "test": ["g2"]})


class BaselineTests(unittest.TestCase):
    def setUp(self):
        self.s = fixture.split(fixture.RECORDS)
        self.maj = baseline.fit_majority(self.s["train"])

    def test_majority_is_zero_from_train_only(self):
        self.assertEqual(self.maj, 0)  # train labels [0,0,1]

    def test_concrete_accuracies(self):
        self.assertEqual(baseline.accuracy(self.maj, self.s["train"]), 2 / 3)
        self.assertEqual(baseline.accuracy(self.maj, self.s["val"]), 1.0)
        self.assertEqual(baseline.accuracy(self.maj, self.s["test"]), 0.0)  # honest: test is all class 1

    def test_tie_breaks_to_smallest_label(self):
        self.assertEqual(baseline.fit_majority([fixture.RECORDS[0], fixture.RECORDS[3]]), 0)

    def test_empty_inputs_fail(self):
        with self.assertRaises(ValueError):
            baseline.fit_majority([])
        with self.assertRaises(ValueError):
            baseline.accuracy(0, [])

    def test_predictions_ignore_pixels(self):
        self.assertEqual(baseline.predict(self.maj, self.s["test"]), [0, 0])


if __name__ == "__main__":
    unittest.main()
```

### `course-labs/r42-t043/run_checks.py`
```python
"""Check runner: saves inputs, expected vs actual, tool versions to work/R42-T043/.
Exits non-zero if any assertion or the unittest run fails."""
import json, os, platform, subprocess, sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import baseline, fixture

OUT = os.path.join(HERE, "..", "..", "work", "R42-T043")
os.makedirs(OUT, exist_ok=True)
s = fixture.split(fixture.RECORDS)
maj = baseline.fit_majority(s["train"])
expected = {"majority": 0, "train_acc": 2 / 3, "val_acc": 1.0, "test_acc": 0.0}
actual = {"majority": maj, **{f"{k}_acc": baseline.accuracy(maj, s[k]) for k in ("train", "val", "test")}}
json.dump({"records": fixture.RECORDS, "split_groups": fixture.SPLIT_GROUPS, "seed": fixture.SEED},
          open(os.path.join(OUT, "inputs.json"), "w"), indent=1)
json.dump({"expected": expected, "actual": actual}, open(os.path.join(OUT, "expected_vs_actual.json"), "w"), indent=1)
r = subprocess.run([sys.executable, "-m", "unittest", "discover", "-s", HERE, "-p", "test_*.py"],
                   capture_output=True, text=True)
open(os.path.join(OUT, "unittest.log"), "w").write(r.stdout + r.stderr + f"\nexit code: {r.returncode}\n")
open(os.path.join(OUT, "versions.txt"), "w").write(f"python {platform.python_version()}\n{platform.platform()}\n")
print(r.stderr.strip().splitlines()[-1], "| actual:", actual)
sys.exit(0 if (actual == expected and r.returncode == 0) else 1)
```

### `work/R42-T043/inputs.json`
```json
{
 "records": [
  {
   "record_id": "syn-000",
   "group_id": "g0",
   "pixels": [
    [
     0,
     0,
     0,
     0
    ],
    [
     0,
     0,
     0,
     0
    ],
    [
     0,
     0,
     0,
     0
    ],
    [
     0,
     0,
     0,
     0
    ]
   ],
   "label": 0
  },
  {
   "record_id": "syn-001",
   "group_id": "g0",
   "pixels": [
    [
     0,
     0,
     0,
     0
    ],
    [
     0,
     0,
     0,
     0
    ],
    [
     0,
     0,
     0,
     0
    ],
    [
     0,
     0,
     0,
     0
    ]
   ],
   "label": 0
  },
  {
   "record_id": "syn-002",
   "group_id": "g1",
   "pixels": [
    [
     0,
     0,
     0,
     0
    ],
    [
     0,
     0,
     0,
     0
    ],
    [
     0,
     0,
     0,
     0
    ],
    [
     0,
     0,
     0,
     0
    ]
   ],
   "label": 0
  },
  {
   "record_id": "syn-003",
   "group_id": "g2",
   "pixels": [
    [
     255,
     0,
     0,
     0
    ],
    [
     0,
     255,
     0,
     0
    ],
    [
     0,
     0,
     255,
     0
    ],
    [
     0,
     0,
     0,
     255
    ]
   ],
   "label": 1
  },
  {
   "record_id": "syn-004",
   "group_id": "g2",
   "pixels": [
    [
     255,
     0,
     0,
     0
    ],
    [
     0,
     255,
     0,
     0
    ],
    [
     0,
     0,
     255,
     0
    ],
    [
     0,
     0,
     0,
     255
    ]
   ],
   "label": 1
  },
  {
   "record_id": "syn-005",
   "group_id": "g3",
   "pixels": [
    [
     255,
     0,
     0,
     0
    ],
    [
     0,
     255,
     0,
     0
    ],
    [
     0,
     0,
     255,
     0
    ],
    [
     0,
     0,
     0,
     255
    ]
   ],
   "label": 1
  }
 ],
 "split_groups": {
  "train": [
   "g0",
   "g3"
  ],
  "val": [
   "g1"
  ],
  "test": [
   "g2"
  ]
 },
 "seed": 0
}
```

### `work/R42-T043/expected_vs_actual.json`
```json
{
 "expected": {
  "majority": 0,
  "train_acc": 0.6666666666666666,
  "val_acc": 1.0,
  "test_acc": 0.0
 },
 "actual": {
  "majority": 0,
  "train_acc": 0.6666666666666666,
  "val_acc": 1.0,
  "test_acc": 0.0
 }
}
```

### `work/R42-T043/unittest.log`
```text
............
----------------------------------------------------------------------
Ran 12 tests in 0.001s

OK

exit code: 0
```

### `work/R42-T043/versions.txt`
```text
python 3.12.3
Linux-6.18.44-fc-v880-x86_64-with-glibc2.39
```
