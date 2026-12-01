# R42-T050: MNIST – MLP from Scratch in NumPy (Saved-Pipeline Interface)

> **Disclaimer:** All results produced by this module are **synthetic pipeline verification outputs only**. They do not represent real-world MNIST digit classification performance or production readiness.

## Overview
- **Task:** Train a bounded pure-Python 2-layer MLP (`16 -> 4 -> 1`, CPU-only, standard library only) on the `train` split, save configuration and weights to JSON (`json_mlp_v1`, `schema_version: "1.0.0"`), reload without training data or credentials, and verify prediction parity within `1e-9`.
- **Serialization Safety:** Strictly JSON only; `.pkl` / `.pickle` artifacts and schema/version/shape mismatches are rejected with `ValueError`.

## Synthetic Data Contract (`fixture.json`)
Six `4x4` grayscale synthetic images (3 all-zero images labelled `0`; 3 white-diagonal `255` images labelled `1`):
- `record_id` (`str`): Unique identifier (`syn_001` to `syn_006`).
- `group_id` (`str`): Disjoint split group identifier (`grp_train_*`, `grp_val_*`, `grp_test_*`).
- `pixels` (`list[list[int]]`): `4x4` integer grid in `[0, 255]`.
- `label` (`int`): Binary class (`0` or `1`).

## Running Checks
```bash
python3 -m unittest discover -s course-labs/r42-t050 -p "test_*.py"
```

## Optional Real-Data Extension
Extending this saved-pipeline interface to the full **MNIST – MLP from scratch in NumPy** project requires separately recording:
1. **Source & Licence:** Canonical MNIST dataset source (e.g., Yann LeCun / IDX archive) and explicit licence terms, plus exact `numpy` version if used.
2. **Access Requirements:** Local IDX archive placement or mirror checksum verification outside version control.
3. **Split Design:** Partitioning the 60,000 training images into disjoint train/validation subsets while keeping the 10,000 official test images isolated until final evaluation, and storing preprocessing normalization constants inside the saved JSON/NPZ artifact.
