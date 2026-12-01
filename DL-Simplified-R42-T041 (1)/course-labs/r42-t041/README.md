# R42-T041: Hand gesture images (CNN) - schema validator

**Student:** Hansuman Lenka (2601010144) | **Branch:** `student/2601010144`

## What this is
A small, bounded component: a schema validator for the image input fields
`record_id`, `group_id`, `pixels`, `label`. For every problem it reports the
**record ID, the field and the reason**. No record is ever silently dropped:
`valid_count + number of invalid records == total`.

## IMPORTANT: simulated data
`fixture.py` holds **six hand-made synthetic 4x4 grayscale images** (a CPU smoke
fixture). It is **not** the named real hand gesture dataset. Nothing here supports
any performance claim about that dataset.

| record_id | group_id | split | image | label |
|---|---|---|---|---|
| r1 | g1 | train | all zeros | 0 |
| r2 | g1 | train | white diagonal (255) | 1 |
| r3 | g2 | validation | all zeros | 0 |
| r4 | g2 | validation | white diagonal (255) | 1 |
| r5 | g3 | test | all zeros | 0 |
| r6 | g3 | test | white diagonal (255) | 1 |

Declared group IDs: `g1`, `g2`, `g3`. Each group belongs to exactly one split, so
train / validation / test separation is explicit (no group is shared).

## Data contract
| field | rule |
|---|---|
| `record_id` | non-empty string, unique across records |
| `group_id` | non-empty string, must be one of the declared group IDs |
| `pixels` | list of exactly 16 ints (4x4, row-major), each 0-255 (bools rejected) |
| `label` | int 0 or 1 (bools rejected) |

A record that is not a dict, or is missing a field, is also reported.

## Files
- `fixture.py` - synthetic data, declared groups, split map
- `validator.py` - `validate_records(records, declared_group_ids)`
- `test_validator.py` - 16 unit tests (fixed seed 42, CPU only)
- `save_evidence.py` - writes inputs, expected vs actual and tool versions to `work/R42-T041/`

## Run the checks
From the repository root:
```
python3 -m unittest discover -s course-labs/r42-t041 -p "test_*.py"
python3 course-labs/r42-t041/save_evidence.py
```
Both exit non-zero if an assertion/check fails.

## Result
16 tests pass. Saved evidence (inputs, expected vs actual, Python version, test
output, non-zero-exit check) is in `work/R42-T041/`.

## Limits
- Checks structure and value ranges only; it does not check image content or that
  the label matches the picture.
- Only 4x4 grayscale, flat 16-value pixel lists.
- Optional real-data extension: would need its own recorded source, licence, access
  requirements and split design. Not included here.
- `work/R42-T041/` is local evidence; remove it from any later upstream branch.
