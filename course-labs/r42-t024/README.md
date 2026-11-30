# R42-T024: Evaluation Metric Verification — GTSRB Traffic Signs (CNN)

> **Disclaimer:** The `fixture.json` dataset in this directory is a **synthetic 6-record 4x4 grayscale fixture** created strictly for offline CPU pipeline verification and metric contract testing. It is **not** the real GTSRB traffic signs dataset and must not be used to claim real-world or model accuracy performance.

## Metric Contract & Zero-Denominator Policy
- **Averaging Definition:** `compute_binary_metrics()` reports positive-class (`label=1`) `precision`, `recall`, and `f1` alongside unweighted `macro_precision`, `macro_recall` across `{0, 1}`, and overall `accuracy`.
- **Zero-Denominator Behavior:** When `TP + FP == 0` or `TP + FN == 0`, `_safe_div()` returns `0.0` by default (`zero_division=0.0`) or raises `ZeroDivisionError` when `zero_division="raise"`.
- **Reference Cross-Check:** Verified on `y_true = [1, 1, 0, 0]`, `y_pred = [1, 0, 1, 0]`, yielding `precision = 0.5`, `recall = 0.5`, and `f1 = 0.5`.

## Environment & Versions
- **Python:** 3.13.15 (CPU-only, standard-library-only implementation)

## Verification Command
Run: `python3 -m unittest discover -s course-labs/r42-t024 -p "test_*.py"`
