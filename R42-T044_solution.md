# R42-T044 — complete solution (all steps, one file)

## Steps 1, 7: repo inspection, branch, PR
No network in this sandbox, so I could not clone `s-and-ai-ru-2/DL-Simplified` or read its README/contribution layout. Put the files below under the repo root and check the README's contribution rules before committing.

```bash
git checkout -b R42-T044
# add the files below
python3 -m unittest discover -s course-labs/r42-t044 -p "test_*.py"
python3 course-labs/r42-t044/run_checks.py        # refreshes work/R42-T044/
git add course-labs/r42-t044 work/R42-T044
git commit -m "R42-T044: evaluation metrics with explicit averaging on synthetic image fixture"
git push origin R42-T044
```
PR title: `R42-T044: Evaluation metrics, averaging and zero-denominator rule (Hansuman Lenka, 2601010144)`
PR body starts with `Closes #9` (verify against the issue text), then: the result (always-0 on test: accuracy 0.5, macro-F1 0.333, class-1 precision 0.0 by the zero-denominator rule), the synthetic-data disclaimer, and a link to the checks log.
Remove `work/R42-T044/` from any later upstream branch (`git rm -r work/R42-T044`).

## Local run result (Python 3.12.3)
10 tests OK, exit 0; run_checks.py exit 0.

## Steps 2–6: files

### `course-labs/r42-t044/README.md`
````markdown
# R42-T044 — SVHN house numbers CNN: evaluation with explicit averaging

**Scope:** a bounded CPU smoke component, not a reproduction of the full project.
**Data is SYNTHETIC** (six 4×4 images; 3 all-zero = label 0, 3 with a 255 diagonal = label 1). It is *not* SVHN, and no
result here is a performance claim about SVHN or any CNN. No CNN is trained.

## Data contract
`record_id` (unique str), `group_id` (str), `pixels` (4×4 ints 0..255), `label` (0|1).
Group-disjoint split: train = g0 (syn-000, 003), val = g1 (syn-001, 004), test = g2 (syn-002, 005). Seed 0; nothing random.

## Evaluation definitions (`metrics.py`)
- Labels fixed to (0, 1): a class missing from the data still gets a row.
- Per class (one-vs-rest): precision = tp/(tp+fp), recall = tp/(tp+fn), F1 = 2tp/(2tp+fp+fn).
- **Zero denominator → 0.0** (like scikit-learn `zero_division=0`); never NaN, never an exception.
- **Macro**: unweighted mean over both labels, zero-support classes included. **Weighted**: by true-class support.
  **Micro**: pooled tp/fp/fn; equals accuracy for single-label data.
- Invalid input (empty, length mismatch, label outside {0,1}) raises `ValueError`.
- Cross-check: F1 recomputed by an independent route (harmonic mean of precision/recall from raw counts, no confusion
  matrix) and compared exhaustively over all binary vectors of length 1..4.

## Concrete result (test split, always-0 predictor: y=[0,1], pred=[0,0])
Class 1 has no predicted positives → precision 0.0 by the rule above. Class 0: P 0.5, R 1.0, F1 0.667.
Accuracy 0.5, micro-F1 0.5, macro-F1 0.333, weighted-F1 0.333. The corner-pixel rule scores 1.0 everywhere (trivially separable).

## Limits
Six samples, synthetic, perfectly separable. The zero-denominator convention is a choice: macro-F1 would differ under
"skip undefined classes". Real-data extension must separately record source, licence, access and split design.

## Run
`python3 -m unittest discover -s course-labs/r42-t044 -p "test_*.py"`; `python3 course-labs/r42-t044/run_checks.py`
(writes inputs, expected-vs-actual, versions, log to `work/R42-T044/`; non-zero exit on failure).
````

### `course-labs/r42-t044/fixture.py`
```python
"""SYNTHETIC CPU smoke fixture for R42-T044 (SVHN house-numbers CNN slot).
NOT SVHN: no performance claim here transfers to it.
Schema: record_id (str, unique), group_id (str), pixels (4x4 ints 0..255), label (0|1).
"""
SEED = 0  # nothing is random: fixture, split and predictors are literal/deterministic
SCHEMA = ("record_id", "group_id", "pixels", "label")
SIZE = 4
ZERO = [[0] * SIZE for _ in range(SIZE)]
DIAG = [[255 if r == c else 0 for c in range(SIZE)] for r in range(SIZE)]

RECORDS = [
    {"record_id": "syn-000", "group_id": "g0", "pixels": ZERO, "label": 0},
    {"record_id": "syn-001", "group_id": "g1", "pixels": ZERO, "label": 0},
    {"record_id": "syn-002", "group_id": "g2", "pixels": ZERO, "label": 0},
    {"record_id": "syn-003", "group_id": "g0", "pixels": DIAG, "label": 1},
    {"record_id": "syn-004", "group_id": "g1", "pixels": DIAG, "label": 1},
    {"record_id": "syn-005", "group_id": "g2", "pixels": DIAG, "label": 1},
]
# Explicit group-disjoint split; each split holds one image of each class.
SPLIT_GROUPS = {"train": ["g0"], "val": ["g1"], "test": ["g2"]}


def validate(records):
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
        if type(rec["label"]) is not int or rec["label"] not in (0, 1):
            raise ValueError("label must be 0 or 1")


def split(records, split_groups=SPLIT_GROUPS):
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

### `course-labs/r42-t044/metrics.py`
```python
"""Evaluation for the binary image fixture, with explicit definitions.

LABELS = (0, 1) is fixed, so a class absent from y_true/y_pred still gets a row.
Per-class (one-vs-rest) with tp, fp, fn:
  precision = tp/(tp+fp)   recall = tp/(tp+fn)   f1 = 2tp/(2tp+fp+fn)
ZERO-DENOMINATOR RULE: any metric whose denominator is 0 is defined as 0.0
(same as scikit-learn zero_division=0). No NaN, no exception.
Averaging:
  macro    = unweighted mean over BOTH labels (zero-support classes count, as 0.0)
  weighted = mean weighted by true-class support (all 0.0 if there are no samples -> rejected earlier)
  micro    = pooled tp/fp/fn over classes; for single-label data equals accuracy
"""
LABELS = (0, 1)


def _check(y_true, y_pred):
    if len(y_true) != len(y_pred):
        raise ValueError("length mismatch")
    if not y_true:
        raise ValueError("empty input")
    if any(v not in LABELS for v in list(y_true) + list(y_pred)):
        raise ValueError("labels must be in (0, 1)")


def _div(num, den):
    return num / den if den else 0.0


def confusion(y_true, y_pred):
    """cm[t][p] = count of true label t predicted as p."""
    _check(y_true, y_pred)
    cm = {t: {p: 0 for p in LABELS} for t in LABELS}
    for t, p in zip(y_true, y_pred):
        cm[t][p] += 1
    return cm


def per_class(y_true, y_pred):
    cm = confusion(y_true, y_pred)
    out = {}
    for c in LABELS:
        tp = cm[c][c]
        fp = sum(cm[t][c] for t in LABELS if t != c)
        fn = sum(cm[c][p] for p in LABELS if p != c)
        out[c] = {"tp": tp, "fp": fp, "fn": fn, "support": tp + fn,
                  "precision": _div(tp, tp + fp), "recall": _div(tp, tp + fn),
                  "f1": _div(2 * tp, 2 * tp + fp + fn)}
    return out


def evaluate(y_true, y_pred):
    pc = per_class(y_true, y_pred)
    n = len(y_true)
    res = {"accuracy": sum(t == p for t, p in zip(y_true, y_pred)) / n, "per_class": pc}
    for m in ("precision", "recall", "f1"):
        res[f"macro_{m}"] = sum(pc[c][m] for c in LABELS) / len(LABELS)
        res[f"weighted_{m}"] = sum(pc[c][m] * pc[c]["support"] for c in LABELS) / n
    tp = sum(pc[c]["tp"] for c in LABELS)
    fp = sum(pc[c]["fp"] for c in LABELS)
    fn = sum(pc[c]["fn"] for c in LABELS)
    res["micro_precision"], res["micro_recall"] = _div(tp, tp + fp), _div(tp, tp + fn)
    res["micro_f1"] = _div(2 * tp, 2 * tp + fp + fn)
    return res


def crosscheck_f1(y_true, y_pred, c):
    """Independent route: F1 of class c from raw list comprehensions, no confusion matrix."""
    _check(y_true, y_pred)
    tp = sum(1 for t, p in zip(y_true, y_pred) if t == c and p == c)
    fp = sum(1 for t, p in zip(y_true, y_pred) if t != c and p == c)
    fn = sum(1 for t, p in zip(y_true, y_pred) if t == c and p != c)
    pr = tp / (tp + fp) if tp + fp else 0.0
    rc = tp / (tp + fn) if tp + fn else 0.0
    return 2 * pr * rc / (pr + rc) if pr + rc else 0.0  # harmonic-mean form
```

### `course-labs/r42-t044/predictors.py`
```python
"""Deterministic toy predictors used only to exercise the metrics."""
def corner_rule(records):          # 1 if top-left pixel is white: perfect on this fixture
    return [1 if r["pixels"][0][0] == 255 else 0 for r in records]

def always_zero(records):          # no positive predictions -> zero-denominator precision for class 1
    return [0 for _ in records]
```

### `course-labs/r42-t044/test_metrics.py`
```python
import copy
import unittest

import fixture
import metrics
import predictors


class FixtureTests(unittest.TestCase):
    def test_valid_and_split(self):
        fixture.validate(fixture.RECORDS)
        s = fixture.split(fixture.RECORDS)
        for part in s.values():
            self.assertEqual(sorted(r["label"] for r in part), [0, 1])
        gs = [{r["group_id"] for r in p} for p in s.values()]
        self.assertFalse(gs[0] & gs[1] or gs[0] & gs[2] or gs[1] & gs[2])

    def test_failures(self):
        r = copy.deepcopy(fixture.RECORDS); r[1]["record_id"] = r[0]["record_id"]
        with self.assertRaises(ValueError): fixture.validate(r)
        r = copy.deepcopy(fixture.RECORDS); r[0]["pixels"][0][0] = 300
        with self.assertRaises(ValueError): fixture.validate(r)
        with self.assertRaises(ValueError):
            fixture.split(fixture.RECORDS, {"train": ["g0", "g1"], "val": ["g1"], "test": ["g2"]})
        with self.assertRaises(ValueError):
            fixture.split(fixture.RECORDS, {"train": ["g0"], "val": ["g1"], "test": []})


class PerfectPredictor(unittest.TestCase):
    def test_all_ones_on_test(self):
        test = fixture.split(fixture.RECORDS)["test"]
        y = [r["label"] for r in test]
        res = metrics.evaluate(y, predictors.corner_rule(test))
        for k in ("accuracy", "macro_f1", "weighted_f1", "micro_f1", "macro_precision", "macro_recall"):
            self.assertEqual(res[k], 1.0)


class ZeroDenominator(unittest.TestCase):
    """always_zero on test: y=[0,1], pred=[0,0]. Class 1 has tp+fp = 0."""
    def setUp(self):
        test = fixture.split(fixture.RECORDS)["test"]
        self.y = [r["label"] for r in test]
        self.res = metrics.evaluate(self.y, predictors.always_zero(test))

    def test_class1_precision_defined_as_zero(self):
        c1 = self.res["per_class"][1]
        self.assertEqual((c1["tp"], c1["fp"], c1["fn"]), (0, 0, 1))
        self.assertEqual(c1["precision"], 0.0)
        self.assertEqual(c1["recall"], 0.0)
        self.assertEqual(c1["f1"], 0.0)

    def test_class0_values(self):
        c0 = self.res["per_class"][0]
        self.assertEqual((c0["precision"], c0["recall"]), (0.5, 1.0))
        self.assertAlmostEqual(c0["f1"], 2 / 3)

    def test_averages(self):
        self.assertAlmostEqual(self.res["macro_f1"], 1 / 3)      # (2/3 + 0)/2
        self.assertAlmostEqual(self.res["weighted_f1"], 1 / 3)   # supports 1,1
        self.assertEqual(self.res["micro_f1"], 0.5)
        self.assertEqual(self.res["accuracy"], 0.5)
        self.assertEqual(self.res["macro_precision"], 0.25)

    def test_absent_class_counts_in_macro(self):
        # y_true has only class 0, perfect preds: class 1 has all-zero denominators -> 0.0 in macro
        res = metrics.evaluate([0, 0], [0, 0])
        self.assertEqual(res["per_class"][1]["f1"], 0.0)
        self.assertEqual(res["macro_f1"], 0.5)
        self.assertEqual(res["weighted_f1"], 1.0)
        self.assertEqual(res["accuracy"], 1.0)


class CrossCheck(unittest.TestCase):
    def test_f1_two_routes_agree_exhaustively(self):
        import itertools
        for n in (1, 2, 3, 4):
            for yt in itertools.product((0, 1), repeat=n):
                for yp in itertools.product((0, 1), repeat=n):
                    pc = metrics.per_class(list(yt), list(yp))
                    for c in (0, 1):
                        self.assertAlmostEqual(pc[c]["f1"], metrics.crosscheck_f1(list(yt), list(yp), c))

    def test_micro_equals_accuracy(self):
        yt, yp = [0, 1, 1, 0, 1], [0, 0, 1, 1, 1]
        res = metrics.evaluate(yt, yp)
        self.assertAlmostEqual(res["micro_f1"], res["accuracy"])


class FailureCases(unittest.TestCase):
    def test_bad_inputs(self):
        for yt, yp in (([], []), ([0, 1], [0]), ([0, 2], [0, 1]), ([0, 1], [0, None])):
            with self.assertRaises(ValueError):
                metrics.evaluate(yt, yp)


if __name__ == "__main__":
    unittest.main()
```

### `course-labs/r42-t044/run_checks.py`
```python
"""Saves inputs, expected vs actual and tool versions to work/R42-T044/; exits non-zero on any mismatch."""
import json, os, platform, subprocess, sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import fixture, metrics, predictors

OUT = os.path.join(HERE, "..", "..", "work", "R42-T044")
os.makedirs(OUT, exist_ok=True)
test = fixture.split(fixture.RECORDS)["test"]
y = [r["label"] for r in test]
a = metrics.evaluate(y, predictors.always_zero(test))
actual = {"y_true": y, "y_pred": predictors.always_zero(test), "accuracy": a["accuracy"],
          "macro_f1": a["macro_f1"], "weighted_f1": a["weighted_f1"], "micro_f1": a["micro_f1"],
          "class1_precision": a["per_class"][1]["precision"]}
expected = {"y_true": [0, 1], "y_pred": [0, 0], "accuracy": 0.5, "macro_f1": 1 / 3,
            "weighted_f1": 1 / 3, "micro_f1": 0.5, "class1_precision": 0.0}
ok = all(abs(actual[k] - expected[k]) < 1e-12 if isinstance(expected[k], float) else actual[k] == expected[k]
         for k in expected)
json.dump({"records": fixture.RECORDS, "split_groups": fixture.SPLIT_GROUPS, "seed": fixture.SEED},
          open(os.path.join(OUT, "inputs.json"), "w"), indent=1)
json.dump({"expected": expected, "actual": actual, "match": ok},
          open(os.path.join(OUT, "expected_vs_actual.json"), "w"), indent=1)
r = subprocess.run([sys.executable, "-m", "unittest", "discover", "-s", HERE, "-p", "test_*.py"],
                   capture_output=True, text=True)
open(os.path.join(OUT, "unittest.log"), "w").write(r.stdout + r.stderr + f"\nexit code: {r.returncode}\n")
open(os.path.join(OUT, "versions.txt"), "w").write(f"python {platform.python_version()}\n{platform.platform()}\n")
print(r.stderr.strip().splitlines()[-1], "| match:", ok)
sys.exit(0 if ok and r.returncode == 0 else 1)
```

### `work/R42-T044/inputs.json`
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
   "record_id": "syn-002",
   "group_id": "g2",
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
   "group_id": "g0",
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
   "group_id": "g1",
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
  }
 ],
 "split_groups": {
  "train": [
   "g0"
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

### `work/R42-T044/expected_vs_actual.json`
```json
{
 "expected": {
  "y_true": [
   0,
   1
  ],
  "y_pred": [
   0,
   0
  ],
  "accuracy": 0.5,
  "macro_f1": 0.3333333333333333,
  "weighted_f1": 0.3333333333333333,
  "micro_f1": 0.5,
  "class1_precision": 0.0
 },
 "actual": {
  "y_true": [
   0,
   1
  ],
  "y_pred": [
   0,
   0
  ],
  "accuracy": 0.5,
  "macro_f1": 0.3333333333333333,
  "weighted_f1": 0.3333333333333333,
  "micro_f1": 0.5,
  "class1_precision": 0.0
 },
 "match": true
}
```

### `work/R42-T044/unittest.log`
```text
..........
----------------------------------------------------------------------
Ran 10 tests in 0.006s

OK

exit code: 0
```

### `work/R42-T044/versions.txt`
```text
python 3.12.3
Linux-6.18.44-fc-v880-x86_64-with-glibc2.39
```
