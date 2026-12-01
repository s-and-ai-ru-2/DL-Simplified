import copy
import unittest

from fixture import make_fixture
from splitter import split_records, validate_manifest


class SplitterTests(unittest.TestCase):
    def test_fixed_fixture_has_exact_deterministic_manifest(self):
        records = make_fixture()
        manifest = split_records(records, seed=42)
        self.assertEqual(manifest, {
            "seed": 42,
            "ratios": [0.5, 0.25, 0.25],
            "train": ["t2", "t6", "t1"],
            "validation": ["t3", "t5"],
            "test": ["t4"],
        })
        self.assertEqual(split_records(records, seed=42), manifest)
        self.assertTrue(validate_manifest(records, manifest))

    def test_manifest_sets_are_disjoint_and_complete(self):
        records = make_fixture()
        manifest = split_records(records)
        flattened = manifest["train"] + manifest["validation"] + manifest["test"]
        self.assertEqual(len(flattened), len(set(flattened)))
        self.assertEqual(set(flattened), {record["record_id"] for record in records})

    def test_manifest_rejects_an_id_placed_in_two_splits(self):
        records = make_fixture()
        manifest = split_records(records)
        manifest["test"].append(manifest["train"][0])
        with self.assertRaisesRegex(ValueError, "more than one split"):
            validate_manifest(records, manifest)

    def test_shared_group_or_user_cannot_cross_splits(self):
        records = make_fixture()
        records[0]["group_id"] = "same-group"
        records[1]["group_id"] = "same-group"
        manifest = split_records(records)
        validate_manifest(records, manifest)
        split_by_id = {record_id: split for split in ("train", "validation", "test")
                       for record_id in manifest[split]}
        self.assertEqual(split_by_id["t1"], split_by_id["t2"])

        broken = copy.deepcopy(manifest)
        for split in ("train", "validation", "test"):
            broken[split] = [record_id for record_id in broken[split] if record_id not in ("t1", "t2")]
        broken["train"].append("t1")
        broken["validation"].append("t2")
        with self.assertRaisesRegex(ValueError, "crosses split boundaries"):
            validate_manifest(records, broken)

    def test_time_records_remain_chronological(self):
        records = [dict(record, timestamp=f"2026-01-0{index + 1}T00:00:00Z")
                   for index, record in enumerate(make_fixture())]
        manifest = split_records(records)
        validate_manifest(records, manifest)
        by_id = {record["record_id"]: record["timestamp"] for record in records}
        times = [by_id[record_id] for split in ("train", "validation", "test")
                 for record_id in manifest[split]]
        self.assertEqual(times, sorted(times))

    def test_bad_ids_and_text_are_rejected(self):
        records = make_fixture()
        records[1]["record_id"] = records[0]["record_id"]
        with self.assertRaisesRegex(ValueError, "unique"):
            split_records(records)
        records = make_fixture()
        records[0]["text"] = 4
        with self.assertRaisesRegex(ValueError, "text must be a string"):
            split_records(records)


if __name__ == "__main__":
    unittest.main()
