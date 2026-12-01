# R42-T041 verification evidence

- Input: `inputs.json` (six synthetic 4×4 records from the fixture).
- Expected valid-fixture result: zero validation issues.
- Actual valid-fixture result: zero validation issues (`results.json`).
- Tool: Python 3.9.6; standard-library `unittest`; CPU only; no network or external data.
- Command: `python3 -m unittest discover -s course-labs/r42-t041 -p "test_*.py"`
- Actual test result: 7 tests passed; exit status 0.
- Failure-path probe: a temporary copy of one expected fixture label was changed deliberately; the unit test runner reported a failure and exited nonzero. The checked-in test files were not modified by this probe.

This is pipeline verification on simulated data only. It does not measure model performance on Hand Gesture Images or any other real dataset.
