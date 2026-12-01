# R42-T044: binary classification metric verification

This component independently defines the image-fixture evaluation metric. It uses **binary averaging for the positive class 1**. Precision is TP/(TP+FP), recall is TP/(TP+FN), and an undefined denominator returns 0.0 (`zero_division=0.0`). The returned confusion counts make the calculation inspectable. Macro/micro averaging is not implied or silently selected.

The exact issue example `truth=[1, 1, 0, 0]`, `prediction=[1, 0, 1, 0]` yields TP=1, FP=1, FN=1, TN=1 and precision=recall=0.5. Tests also cover both zero-denominator cases.

The accompanying fixture contains six synthetic 4×4 grayscale images: three all-zero records labelled 0 and three white-diagonal records (255) labelled 1, with unique record/group IDs. The vector example is a metric contract check; there is no model training or dataset split in this task. All results are simulated pipeline verification, not a result on SVHN or any real-world/clinical performance claim.

Run from the repository root:

```sh
python3 -m unittest discover -s course-labs/r42-t044 -p "test_*.py"
```

The check is offline, CPU-only, deterministic, and bounded. Any real-data extension must separately record its source, licence, access requirements, and split design.
