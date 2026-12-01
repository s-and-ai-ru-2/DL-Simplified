# R42-T046: Weather Images - CNN (Bounded CPU Smoke Run)

> **Disclaimer:** All results produced by this module are **synthetic pipeline verification outputs only**. They do not represent real-world weather classification performance or clinical/production validity.

## Overview
- **Model:** TinyCpuConvBaseline (deterministic 2x2 single-channel convolution + ReLU + global average pool + sigmoid head, Python standard library only).
- **Execution Bounds:** <= 32 samples, fixed seed (42), <= 1 epoch, <= 20 gradient steps, offline CPU-only.

## Synthetic Data Contract (fixture.json)
Six 4x4 grayscale synthetic images (3 all-zero images labelled 0; 3 white-diagonal 255 images labelled 1):
- record_id (str): Unique identifier (syn_001 to syn_006).
- group_id (str): Explicit split group identifier (grp_train_*, grp_val_*, grp_test_*).
- pixels (list[list[int]]): 4x4 integer grid in [0, 255].
- label (int): Binary class (0 or 1).

## Running Checks
    python3 -m unittest discover -s course-labs/r42-t046 -p "test_*.py"

## Optional Real-Data Extension
Extending this pipeline to the named real **Weather images - CNN** dataset requires:
1. **Source & License:** Document the upstream dataset URL (e.g., Kaggle Multi-class Weather Dataset) and verify its Creative Commons / dataset license.
2. **Access Requirements:** Configure offline/local archive placement or Kaggle API credentials outside version control.
3. **Split Design:** Replace synthetic group IDs with stratified, leakage-free train/validation/test splits across weather classes and capture sessions, plus image resizing/normalization transforms.
