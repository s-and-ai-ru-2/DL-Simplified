# R42-T047: Reproducible Configuration — Yoga Pose Images (CNN)

## Scope & Simulation Notice
This component provides a deterministic, CPU-only configuration and smoke pipeline for **Yoga pose images – CNN**.
- **Synthetic Data Notice:** All results produced here come from a synthetic 6-record `4x4` grayscale smoke fixture (`fixture.json`) used strictly for pipeline and configuration verification. It is **not** the real Yoga pose dataset and does not represent real-world or clinical performance.

## Data Contract (`fixture.json`)
Each record adheres strictly to:
- `record_id` (`str`): Unique identifier (`rec_001` through `rec_006`).
- `group_id` (`str`): Group identifier (`grp_a`, `grp_b`, `grp_c`) used to prevent leakage across splits.
- `pixels` (`list[list[int]]`): `4x4` row-major grayscale grid (`0` background; `255` main diagonal for positive class).
- `label` (`int`): `0` (all-zero image) or `1` (white diagonal image).

## Configuration Contract (`config.json`)
- `schema_version`: `"1.0.0"`
- `seed`: `42`
- `data_origin`: `"synthetic_cpu_smoke_fixture"`
- `feature_ordering`: `"row_major_4x4_grayscale"`
- `input_shape`: `[4, 4]`
- `splits`: Explicit disjoint `train`, `validation`, and `test` record ID lists.
- `algorithm`: CPU-only diagonal kernel smoke check (`kernel_size=4`, `threshold=127.5`, `device="cpu"`).
- Unknown top-level/algorithm fields, overlapping splits, non-CPU devices, and non-`4x4` inputs are rejected with `ValueError`.

## Verification
Run `python3 -m unittest discover -s course-labs/r42-t047 -p "test_*.py"`.

## Optional Real-Data Extension Guidelines
If extending this component to a real Yoga pose image dataset, record separately before training:
1. **Source & Provenance:** Exact dataset repository/URL and version snapshot.
2. **Licence & Terms:** Usage licence and redistribution restrictions.
3. **Access Requirements:** Authentication, IRB/ethics approvals, or consent constraints.
4. **Split Design:** Subject/group-disjoint train/validation/test partitioning rules and preprocessing pipeline.
