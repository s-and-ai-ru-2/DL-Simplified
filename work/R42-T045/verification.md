# R42-T045 verification evidence

- Input: `inputs.json`; six synthetic images with unique record and group IDs.
- Expected transform: float32, shape `[4, 4, 1]`, channel axis 2, values scaled to [0, 1].
- Actual tensor values and metadata: `results.json`.
- Tool: Python 3.9.6; standard-library `unittest` and `array('f')`; CPU only; no network or external data.
- Command: `python3 -m unittest discover -s course-labs/r42-t045 -p "test_*.py"`
- Actual test result: 8 tests passed; exit status 0.
- Failure-path probes: wrong expected pixel values fail with nonzero exit (`mutation-probe.txt`); duplicate record placement and shared-group contamination are rejected by tests.

This verifies the transformation contract only; it is not a Garbage Classification model result.
