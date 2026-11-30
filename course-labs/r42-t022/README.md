# R42-T022: Deterministic Split Manifest — Learning-rate Finder Experiment (Fashion-MNIST)

> **Disclaimer:** The `fixture.json` dataset in this directory is a **synthetic 6-record 4x4 grayscale fixture** created strictly for offline CPU pipeline verification and split-isolation testing. It is **not** the real Fashion-MNIST dataset and must not be used to claim real-world or model accuracy performance.

## Data Contract & Split Policy
- **Input Schema:** List of dictionaries with keys `record_id` (`str`), `group_id` (`str`), `pixels` (`4x4` int matrix in `[0, 255]`), and `label` (`0` or `1`).
- **Group Isolation:** `build_split_manifest()` assigns records deterministically by `group_id` (`grp_train` -> `train`, `grp_val` -> `val`, `grp_test` -> `test`) and writes exact `record_id` lists for each split.
- **Leakage Guard:** Raises `SplitLeakageError` if any `record_id` is duplicated across records or if `train_groups`, `val_groups`, and `test_groups` overlap.

## Environment & Versions
- **Python:** 3.13.15 (CPU-only, standard-library-only implementation)

## Verification Command
Run: `python3 -m unittest discover -s course-labs/r42-t022 -p "test_*.py"`
