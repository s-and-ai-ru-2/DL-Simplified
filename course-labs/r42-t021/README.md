# R42-T021: Data Contract Validator — DCGAN – MNIST Digits

> **Disclaimer:** The `fixture.json` dataset in this directory is a **synthetic 6-record 4×4 grayscale fixture** created strictly for offline CPU pipeline verification and schema contract testing. It is **not** the real MNIST dataset and must not be used as evidence of real-world or model generation performance.

## Data Contract
- **`record_id` (`str`):** Required non-empty unique identifier across records.
- **`group_id` (`str`):** Required non-empty split/group identifier (e.g., `grp_a`, `grp_b`, `grp_c`).
- **`pixels` (`List[List[int]]`):** 4×4 matrix of integer grayscale intensities in `[0, 255]`.
- **`label` (`int`):** Binary class integer (`0` for all-zero images, `1` for white-diagonal images).
- **Failure Policy:** `validate_records()` inspects every record without silently dropping records and raises `SchemaValidationError` listing `(record_id, field, reason)` for every violation.

## Environment & Versions
- **Python:** 3.13.15 (CPU-only, standard-library-only implementation)

## Verification Command
Run: `python3 -m unittest discover -s course-labs/r42-t021 -p "test_*.py"`
