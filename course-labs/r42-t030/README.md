# R42-T030: saved pipeline interface

The small interface stores a versioned deterministic image rule as JSON and validates records at prediction time. The fixture contains six simulated 4×4 grayscale records with stable IDs and group IDs; it is not the addition-task dataset, and the rule is only a CPU interface demonstration. Reloaded predictions must match exactly. No training data or credentials are needed at inference. The loader accepts JSON only and never unpickles data. Run `python3 -m unittest discover -s course-labs/r42-t030 -p "test_*.py"`.
