# R42-T042 – deterministic split manifest (Sign-language MNIST CNN, pipeline fixture)

**SIMULATED DATA.** `fixture.csv` is a 6-record fictional text fixture (t1..t6). It is *not*
Sign-language MNIST; no performance claims can be made from it.

## Data contract
`record_id` (unique str), `text` (non-empty str), `label` (0/1) – see `schema.json`.
Optional `group_id` keeps a group in one split; optional `timestamp` (all rows) makes the split chronological.

## Method
Per-record key = sha256(`seed:record_id`) sorted ascending (seed 42; no RNG, so it is stable across Python versions).
Targets for 6 records: 4 train / 1 validation / 1 test. IDs in each split are written to `manifest.json`.

| split | record IDs |
|---|---|
| train | t1, t2, t3, t6 |
| validation | t5 |
| test | t4 |

## Limits
Tiny fixture: no label stratification is possible for a 1-record val/test split. Real-data extension
(e.g. Sign-language MNIST) must separately record source, licence, access and split design.

## Run
`python3 -m unittest discover -s course-labs/r42-t042 -p "test_*.py"` or `bash work/R42-T042/run_checks.sh`
