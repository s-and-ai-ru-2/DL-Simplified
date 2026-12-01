# R42-T042 verification evidence

- Input: `inputs.json`; six fictional records t1…t6 from the issue fixture.
- Expected manifest: train `[t2, t6, t1]`, validation `[t3, t5]`, test `[t4]` with seed 42.
- Actual manifest: recorded in `results.json`; it exactly matches the expected IDs and passes manifest validation.
- Tool: Python 3.9.6; standard-library `unittest`; CPU only; no network or external corpus.
- Command: `python3 -m unittest discover -s course-labs/r42-t042 -p "test_*.py"`
- Actual test result: 6 tests passed; exit status 0.
- Failure-path probe: a temporary test copy with one expected record ID changed failed and exited nonzero (`mutation-probe.txt`). Checked-in tests were not altered by the probe.

The fixture is a split-pipeline check only; it is not a real corpus or model result.
