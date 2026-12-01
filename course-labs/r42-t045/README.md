# R42-T045: explicit grayscale preprocessing

The public transform is stateless: it accepts one 4×4 grayscale image, rejects wrong dimensions, booleans, non-numeric, non-finite, and out-of-range pixels, then scales each value by 255 into a 32-bit float tensor. The tensor reports HWC shape `(4, 4, 1)`, dtype `float32`, and channel axis 2. Python's standard-library `array('f')` provides the 32-bit storage; no model-fitting or dataset-fitting step exists in the transform API.

`preprocess_splits` takes explicit train/validation/test record IDs, requires a disjoint complete partition, and rejects any group ID crossing those boundaries before transforming. A held-out record cannot be used to fit preprocessing because there is no `fit` method or fit-data parameter. The tests deliberately create both record overlap and shared-group contamination and assert rejection.

The six-record fixture is synthetic: three all-zero 4×4 images labelled 0 and three white-diagonal images (255) labelled 1, all with unique IDs and group IDs. It verifies pipeline values only and makes no claim about Garbage Classification or real-world/clinical performance.

Run from the repository root:

```sh
python3 -m unittest discover -s course-labs/r42-t045 -p "test_*.py"
```

The check is deterministic, bounded, offline, and CPU-only. Any real-data extension must separately document source, licence, access requirements, and split design.
