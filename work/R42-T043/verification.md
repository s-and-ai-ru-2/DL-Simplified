# R42-T043 verification evidence

- Input: `inputs.json`; six synthetic images with unique IDs and group IDs.
- Expected: training-only majority class 0 (2–2 tie, smaller label wins); test ID `synthetic-1-3`; held-out accuracy 0.0.
- Actual model parameters, predictions, and metric: `results.json`.
- Tool: Python 3.9.6; standard-library `unittest`; CPU only; no network or external dataset.
- Command: `python3 -m unittest discover -s course-labs/r42-t043 -p "test_*.py"`
- Actual test result: 5 tests passed; exit status 0.
- Failure-path probe: a temporary copy with expected held-out accuracy changed failed and exited nonzero (`mutation-probe.txt`). The checked-in tests were left intact.

The observed score verifies wiring only and makes no claim about Oxford-IIIT Pets.
