# R42-T044 verification evidence

- Input: `inputs.json`; six synthetic image records and the issue's truth/prediction vectors.
- Expected: binary positive-class precision=0.5, recall=0.5; undefined denominators return 0.0.
- Actual confusion counts and metric values: `results.json`.
- Tool: Python 3.9.6; standard-library `unittest`; CPU only; no network or external dataset.
- Command: `python3 -m unittest discover -s course-labs/r42-t044 -p "test_*.py"`
- Actual test result: 5 tests passed; exit status 0.
- Failure-path probe: changing the expected precision in a temporary test copy caused a failure and nonzero exit (`mutation-probe.txt`). Checked-in files were not modified by the probe.

These values verify metric wiring only; they are not SVHN evaluation results.
