# R42-T041: image input contract validation

This bounded CPU-only example validates the image record fields `record_id`, `group_id`, `pixels`, and `label`. Each issue includes the affected record ID, field, and reason; invalid records are reported rather than discarded.

The fixture contains six **synthetic** 4×4 grayscale images: three all-zero images labelled 0 and three white-diagonal images (255) labelled 1. IDs and group IDs are unique. This fixture verifies a data pipeline contract only. It is not the Hand Gesture Images dataset and says nothing about real-world or clinical performance.

The contract requires non-empty string IDs, integer labels 0/1, and a 4×4 list of finite numeric pixels in [0, 255]. The optional real-data path is intentionally out of scope; before adding one, document the dataset source, licence, access requirements, and split design separately.

Run from the repository root:

```sh
python3 -m unittest discover -s course-labs/r42-t041 -p "test_*.py"
```

Expected result: all tests pass and the test runner reports a nonzero test count. The test runner exits nonzero when an assertion fails.
