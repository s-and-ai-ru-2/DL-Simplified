# R42-T048: Data Augmentation Study – Small Image Set (Error-Analysis Report)

> **Disclaimer:** All results produced by this module are **synthetic pipeline verification outputs only**. They do not represent real-world image augmentation performance or clinical/production validity.

## Overview
- **Task:** Generate a deterministic, ID-stable error-analysis report on a 6-record `4x4` grayscale fixture with one deliberately injected wrong prediction (`syn_006`: expected `1`, predicted `0`).
- **Runtime:** Offline, CPU-only, Python standard library only, fixed seed (`42`).

## Synthetic Data Contract (`fixture.json`)
Six `4x4` grayscale synthetic images (3 all-zero images labelled `0`; 3 white-diagonal `255` images labelled `1`):
- `record_id` (`str`): Unique identifier (`syn_001` to `syn_006`).
- `group_id` (`str`): Disjoint split group identifier (`grp_train_*`, `grp_val_*`, `grp_test_*`).
- `pixels` (`list[list[int]]`): `4x4` integer grid in `[0, 255]`.
- `label` (`int`): Binary class (`0` or `1`).

## Error Report Contract
- `total_evaluated`, `correct_count`, `error_count`: Exact counts satisfying `correct_count + error_count == total_evaluated`.
- `reason_counts`: Aggregated counts by `reason_category` (`false_negative_missed_signal` or `false_positive_background_leak`), matching `len(errors)`.
- `errors`: Detailed rows containing only misclassified records (`record_id`, `group_id`, `split`, `expected`, `predicted`, `reason_category`); correct predictions are omitted.

## Running Checks
```bash
python3 -m unittest discover -s course-labs/r42-t048 -p "test_*.py"
```

## Optional Real-Data Extension
Extending this error-analysis interface to a real **Data augmentation study** image dataset requires separately recording:
1. **Source & Licence:** Upstream dataset URL/version and explicit license terms.
2. **Access Requirements:** Local archive placement or authenticated download configuration outside version control.
3. **Split Design:** Group-disjoint train/validation/test partitioning applied *before* any training-only augmentation to prevent augmented-duplicate leakage into validation/test splits.
