#!/usr/bin/env python3
"""R42-T045 - Garbage classification (transfer learning): CPU smoke fixture.

Single-file deliverable. This one file contains the fixture, its schema, the
preprocessing function, the unit tests, the documentation (this docstring), the
PR description (PR_BODY) and an evidence generator for work/R42-T045/.

Run the checks:
    python3 -m unittest discover -s course-labs/r42-t045 -p "test_*.py"
Write evidence (inputs, expected vs actual, tool versions) and exit non-zero
on any mismatch:
    python3 course-labs/r42-t045/test_garbage_fixture.py --evidence work/R42-T045
Print the PR description:
    python3 course-labs/r42-t045/test_garbage_fixture.py --pr-body

=============================================================================
DATA CONTRACT
=============================================================================
** SIMULATED DATA. ** The six images below are hand-written 4x4 synthetic
grayscale arrays. They are NOT the named real garbage-classification dataset
and must never be cited in any performance claim about it.

Record schema (exactly these four keys):
    record_id : str   unique across the fixture
    group_id  : str   declared group; all records of a group stay in one split
    pixels    : 4x4 nested list of ints, each in 0..255 (raw 8-bit grayscale)
    label     : int   0 = all-zero image, 1 = white main diagonal (255)

Preprocessing (to_float01):
    input  : 2-D array-like, shape exactly (4, 4), finite real numbers
             (bool rejected) with every value in [0, 255]
    output : numpy float32, shape (4, 4, 1) (explicit trailing channel axis),
             values = pixels / 255, so within [0.0, 1.0]
    rejects: wrong rank/shape, ragged input, non-numeric, bool, NaN/inf,
             values < 0 or > 255  -> ValueError

Splits (declared explicitly, by group, no group crosses splits):
    train = g0 (r0, r3)   val = g1 (r1, r4)   test = g2 (r2, r5)
Each split holds one record of each label.

LIMITS
- Six tiny images: proves plumbing and validation only. No transfer learning
  model is trained; no accuracy/performance result exists or is claimed.
- Fixture pixels are all valid; invalid inputs are exercised by the tests.
- The pinned upstream source / README / contribution layout were NOT available
  in this workspace (not a git repo, no network remote). A local repo was
  created; layout follows the task: course-labs/r42-t045/ and work/R42-T045/.
- No PR could be opened (no organisation fork reachable); PR_BODY is the text
  to paste. work/R42-T045/ is committed in its own commit so it can be dropped
  from a later upstream branch (git rm -r work/R42-T045).

OPTIONAL REAL-DATA EXTENSION (not done here). Before using any real dataset,
record separately: source URL, licence, access requirements (login/terms),
and a leakage-safe split design (group-aware, fixed seed, documented counts).
=============================================================================
"""
import argparse
import json
import platform
import sys
import unittest

import numpy as np

SEED = 42
DATASET_LABEL = "SYNTHETIC smoke fixture (4x4 grayscale) - NOT the real garbage dataset"
IMG_SHAPE = (4, 4)
SCHEMA_KEYS = ("record_id", "group_id", "pixels", "label")

_ZERO = [[0, 0, 0, 0],
         [0, 0, 0, 0],
         [0, 0, 0, 0],
         [0, 0, 0, 0]]
_DIAG = [[255, 0, 0, 0],
         [0, 255, 0, 0],
         [0, 0, 255, 0],
         [0, 0, 0, 255]]


def _copy(m):
    return [row[:] for row in m]


FIXTURE = [
    {"record_id": "r0", "group_id": "g0", "pixels": _copy(_ZERO), "label": 0},
    {"record_id": "r1", "group_id": "g1", "pixels": _copy(_ZERO), "label": 0},
    {"record_id": "r2", "group_id": "g2", "pixels": _copy(_ZERO), "label": 0},
    {"record_id": "r3", "group_id": "g0", "pixels": _copy(_DIAG), "label": 1},
    {"record_id": "r4", "group_id": "g1", "pixels": _copy(_DIAG), "label": 1},
    {"record_id": "r5", "group_id": "g2", "pixels": _copy(_DIAG), "label": 1},
]

SPLITS = {"train": ["g0"], "val": ["g1"], "test": ["g2"]}


def to_float01(pixels, expected_shape=IMG_SHAPE):
    """Validate raw 0..255 pixels and return float32 (H, W, 1) scaled to 0..1."""
    try:
        arr = np.asarray(pixels)
    except ValueError as exc:  # ragged nested sequence
        raise ValueError(f"invalid pixel structure: {exc}") from exc
    if arr.dtype == object or arr.dtype.kind not in "iuf":
        raise ValueError(f"pixels must be real numbers, got dtype {arr.dtype}")
    if arr.ndim != 2 or arr.shape != tuple(expected_shape):
        raise ValueError(f"expected shape {tuple(expected_shape)}, got {arr.shape}")
    arr = arr.astype(np.float64)
    if not np.all(np.isfinite(arr)):
        raise ValueError("pixels contain NaN or inf")
    if arr.min() < 0 or arr.max() > 255:
        raise ValueError(f"pixel out of range 0..255: min={arr.min()}, max={arr.max()}")
    return (arr / 255.0).astype(np.float32)[..., np.newaxis]


def split_records(split):
    groups = set(SPLITS[split])
    return [r for r in FIXTURE if r["group_id"] in groups]


class TestSchema(unittest.TestCase):
    def test_label_marks_simulated(self):
        self.assertIn("SYNTHETIC", DATASET_LABEL)
        self.assertIn("NOT the real", DATASET_LABEL)

    def test_six_records_with_exact_keys(self):
        self.assertEqual(len(FIXTURE), 6)
        for r in FIXTURE:
            self.assertEqual(tuple(r.keys()), SCHEMA_KEYS)

    def test_unique_record_ids_and_declared_groups(self):
        ids = [r["record_id"] for r in FIXTURE]
        self.assertEqual(len(set(ids)), len(ids))
        self.assertTrue(all(r["group_id"] for r in FIXTURE))
        declared = {g for gs in SPLITS.values() for g in gs}
        self.assertEqual({r["group_id"] for r in FIXTURE}, declared)

    def test_labels_and_content(self):
        self.assertEqual([r["label"] for r in FIXTURE], [0, 0, 0, 1, 1, 1])
        for r in FIXTURE:
            a = np.array(r["pixels"])
            self.assertEqual(a.shape, IMG_SHAPE)
            if r["label"] == 0:
                self.assertEqual(int(a.sum()), 0)
            else:
                self.assertTrue(np.array_equal(a, 255 * np.eye(4, dtype=int)))


class TestPreprocess(unittest.TestCase):
    def test_dtype_shape_range(self):
        for r in FIXTURE:
            x = to_float01(r["pixels"])
            self.assertEqual(x.dtype, np.float32)
            self.assertEqual(x.shape, (4, 4, 1))
            self.assertGreaterEqual(float(x.min()), 0.0)
            self.assertLessEqual(float(x.max()), 1.0)

    def test_concrete_values(self):
        z = to_float01(FIXTURE[0]["pixels"])
        d = to_float01(FIXTURE[3]["pixels"])
        self.assertTrue(np.all(z == 0.0))
        self.assertTrue(np.array_equal(d[..., 0], np.eye(4, dtype=np.float32)))
        self.assertEqual(float(to_float01([[51] * 4] * 4)[0, 0, 0]), np.float32(0.2))

    def test_input_not_mutated(self):
        px = _copy(_DIAG)
        to_float01(px)
        self.assertEqual(px, _DIAG)

    def test_seeded_random_valid_in_range(self):
        rng = np.random.default_rng(SEED)
        raw = rng.integers(0, 256, size=(4, 4))
        x = to_float01(raw)
        self.assertTrue(np.allclose(x[..., 0] * 255, raw, atol=1e-4))

    def test_reject_bad_dimensions(self):
        bad = [
            [[0] * 3] * 4,                  # 4x3
            [[0] * 4] * 5,                  # 5x4
            [0] * 16,                       # 1-D
            np.zeros((4, 4, 1)),            # already has channel axis
            np.zeros((2, 4, 4)),            # 3-D
            [[0, 0, 0, 0], [0, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0]],  # ragged
            [],
        ]
        for b in bad:
            with self.subTest(shape=getattr(b, "shape", None)):
                with self.assertRaises(ValueError):
                    to_float01(b)

    def test_reject_out_of_range_and_non_finite(self):
        for v in (-1, 256, 255.5, 1000, float("nan"), float("inf"), -float("inf")):
            px = _copy(_ZERO)
            px[1][2] = v
            with self.subTest(value=v):
                with self.assertRaises(ValueError):
                    to_float01(px)

    def test_reject_non_numeric(self):
        for bad in ([["a"] * 4] * 4, [[None] * 4] * 4, np.ones((4, 4), dtype=bool)):
            with self.assertRaises(ValueError):
                to_float01(bad)


class TestSplits(unittest.TestCase):
    def test_splits_disjoint_by_group_and_record(self):
        names = list(SPLITS)
        for i, a in enumerate(names):
            for b in names[i + 1:]:
                self.assertFalse(set(SPLITS[a]) & set(SPLITS[b]), (a, b))
                ra = {r["record_id"] for r in split_records(a)}
                rb = {r["record_id"] for r in split_records(b)}
                self.assertFalse(ra & rb, (a, b))

    def test_splits_cover_everything_with_both_labels(self):
        seen = []
        for s in SPLITS:
            recs = split_records(s)
            self.assertEqual(sorted(r["label"] for r in recs), [0, 1], s)
            seen += [r["record_id"] for r in recs]
        self.assertEqual(sorted(seen), sorted(r["record_id"] for r in FIXTURE))


# --------------------------------------------------------------------------
# Evidence / expected-vs-actual check (exits non-zero on mismatch)
# --------------------------------------------------------------------------
def expected_vs_actual():
    rows = []
    for r in FIXTURE:
        x = to_float01(r["pixels"])
        rows.append({
            "record_id": r["record_id"],
            "expected": {"dtype": "float32", "shape": [4, 4, 1], "min": 0.0,
                         "max": float(r["label"]), "sum": 4.0 * r["label"]},
            "actual": {"dtype": str(x.dtype), "shape": list(x.shape),
                       "min": float(x.min()), "max": float(x.max()),
                       "sum": float(x.sum())},
        })
    failures = {}
    for bad_name, bad in {"ragged": [[0, 0], [0]], "shape_4x3": [[0] * 3] * 4,
                          "neg": [[-1] * 4] * 4, "over255": [[256] * 4] * 4}.items():
        try:
            to_float01(bad)
            failures[bad_name] = {"expected": "ValueError", "actual": "no error"}
        except ValueError:
            failures[bad_name] = {"expected": "ValueError", "actual": "ValueError"}
    return rows, failures


def write_evidence(outdir):
    import os
    os.makedirs(outdir, exist_ok=True)
    rows, failures = expected_vs_actual()
    ok = all(r["expected"] == r["actual"] for r in rows) and all(
        f["expected"] == f["actual"] for f in failures.values())
    with open(os.path.join(outdir, "inputs.json"), "w") as f:
        json.dump({"label": DATASET_LABEL, "seed": SEED, "fixture": FIXTURE,
                   "splits": SPLITS}, f, indent=2)
    with open(os.path.join(outdir, "expected_vs_actual.json"), "w") as f:
        json.dump({"valid_records": rows, "invalid_inputs": failures,
                   "all_match": ok}, f, indent=2)
    with open(os.path.join(outdir, "tool_versions.txt"), "w") as f:
        f.write(f"python {platform.python_version()}\nnumpy {np.__version__}\n"
                f"platform {platform.platform()}\n")
    return ok


PR_BODY = """\
# R42-T045: synthetic 4x4 grayscale smoke fixture + float32 preprocessing

**Simulated data.** Six hand-written 4x4 images (3 all-zero label 0, 3 white
diagonal label 1). Not the real garbage-classification dataset; no
performance claim is made.

## What changed
- course-labs/r42-t045/test_garbage_fixture.py (single file): fixture, schema
  (record_id, group_id, pixels, label), `to_float01` (float32, 0..1, explicit
  channel axis -> (4,4,1); rejects bad shape, ragged, non-numeric, NaN/inf,
  out-of-range), unit tests, data-contract docs.
- Group-based train/val/test split (g0/g1/g2), asserted disjoint.
- work/R42-T045/: inputs, expected vs actual, tool versions (separate commit;
  drop it from any later upstream branch).

## Checks
python3 -m unittest discover -s course-labs/r42-t045 -p "test_*.py"
python3 course-labs/r42-t045/test_garbage_fixture.py --evidence work/R42-T045

## Limits
No model trained; pinned upstream README/contribution layout was unavailable
locally; optional real-data extension must record source, licence, access
requirements and split design separately.
"""


if __name__ == "__main__":
    if "--pr-body" in sys.argv:
        print(PR_BODY)
        sys.exit(0)
    if "--evidence" in sys.argv:
        ap = argparse.ArgumentParser()
        ap.add_argument("--evidence", required=True)
        out = ap.parse_args().evidence
        sys.exit(0 if write_evidence(out) else 1)
    unittest.main()
