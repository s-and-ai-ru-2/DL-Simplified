# R42-T023: Minimal Majority-Class Baseline — Indian Currency Notes (CNN)

> **Disclaimer:** The `fixture.json` dataset in this directory is a **synthetic 6-record 4x4 grayscale fixture** created strictly for offline CPU pipeline verification and baseline contract testing. It is **not** the real Indian currency notes dataset and must not be used to claim real-world or model accuracy performance.

## Baseline Contract
- **Model:** `MajorityClassBaseline` — fits exclusively on `train` records (`record_id`, `group_id`, `pixels`, `label`) and predicts the most frequent training class (breaking ties deterministically by smallest integer class label).
- **Leakage Guard:** `evaluate_accuracy()` rejects any evaluation batch containing a `record_id` seen during `fit()`.
- **Held-Out Fixture Result:** On the balanced 6-record synthetic fixture (`grp_train`, `grp_val`, `grp_test`), majority-class accuracy is `0.50` (`1/2` on validation and `1/2` on test).

## Environment & Versions
- **Python:** 3.13.15 (CPU-only, standard-library-only implementation)

## Verification Command
Run: `python3 -m unittest discover -s course-labs/r42-t023 -p "test_*.py"`
