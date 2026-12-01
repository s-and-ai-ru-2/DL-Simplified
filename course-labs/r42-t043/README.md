# R42-T043: majority-class baseline

This task implements the simplest honest image-classification baseline: predict the majority label observed in training. The only learned parameter is selected from training labels; ties deterministically choose the smaller integer label. Predictions and accuracy are evaluated only on the explicit held-out test IDs.

The fixture is six synthetic 4×4 grayscale images: three all-zero images labelled 0 and three white-diagonal images (255) labelled 1, each with a unique record and group ID. The fixed split is:

- Train: `synthetic-0-1`, `synthetic-0-2`, `synthetic-1-1`, `synthetic-1-2`
- Validation: `synthetic-0-3`
- Test: `synthetic-1-3`

Training labels tie 2–2, so the documented tie-break selects class 0. The held-out test contains one label-1 image and receives prediction 0 (accuracy 0.0). This number is a pipeline smoke result on simulated data only, not evidence about Oxford-IIIT Pets or any real-world or clinical performance.

Run from the repository root:

```sh
python3 -m unittest discover -s course-labs/r42-t043 -p "test_*.py"
```

The check is deterministic, bounded, offline, and CPU-only. Any real-data extension must separately state source, licence, access requirements, and split design.
