# R42-T042: deterministic split manifest

This component creates an explicit train/validation/test manifest for six fictional text records. It stores the exact record IDs in each split, validates complete coverage and disjointness, and uses a stable SHA-256 ordering with a fixed seed so reruns are reproducible. Shared `group_id` and `user_id` records remain together. If timestamps are supplied for every record, records are assigned in chronological order and partial timestamps are rejected.

The fixture is exactly IDs `t1`…`t6`, texts `red apple`, `green apple`, `blue sky`, `dark sky`, `red fruit`, `blue cloud`, and labels `1, 1, 0, 0, 1, 0`. These are simulated records for pipeline verification, not a real language corpus or performance result. The fixture has no group, user, or time fields, so the saved baseline split is record-level.

Run from the repository root:

```sh
python3 -m unittest discover -s course-labs/r42-t042 -p "test_*.py"
```

Expected: nonzero tests pass; test failures make the command exit nonzero. This task does not train a model. Any real-data extension must separately document source, licence, access requirements, and a split design that prevents leakage.
