"""Unit tests for the R42-T041 schema validator. CPU only, fixed seed."""
import copy
import random
import unittest

from fixture import DECLARED_GROUP_IDS, FIXTURE, GROUP_SPLITS, NUM_PIXELS
from validator import validate_records

SEED = 42


def failures_for(records):
    return validate_records(records, DECLARED_GROUP_IDS)["failures"]


class TestFixture(unittest.TestCase):
    def test_fixture_shape(self):
        self.assertEqual(len(FIXTURE), 6)
        self.assertEqual(sum(1 for r in FIXTURE if r["label"] == 0), 3)
        self.assertEqual(sum(1 for r in FIXTURE if r["label"] == 1), 3)
        self.assertEqual(len({r["record_id"] for r in FIXTURE}), 6)

    def test_fixture_pixels(self):
        for r in FIXTURE:
            self.assertEqual(len(r["pixels"]), NUM_PIXELS)
            if r["label"] == 0:
                self.assertEqual(set(r["pixels"]), {0})
            else:
                diag = [r["pixels"][i * 4 + i] for i in range(4)]
                self.assertEqual(diag, [255] * 4)
                self.assertEqual(sum(1 for p in r["pixels"] if p == 255), 4)

    def test_split_separation_is_explicit(self):
        splits = {}
        for r in FIXTURE:
            splits.setdefault(r["group_id"], set()).add(GROUP_SPLITS[r["group_id"]])
        # Each group sits in exactly one split, and all three splits are used.
        for group, group_splits in splits.items():
            self.assertEqual(len(group_splits), 1, group)
        self.assertEqual(set(GROUP_SPLITS.values()), {"train", "validation", "test"})


class TestValidatorPasses(unittest.TestCase):
    def test_good_fixture_has_no_failures(self):
        report = validate_records(FIXTURE, DECLARED_GROUP_IDS)
        self.assertEqual(report["failures"], [])
        self.assertEqual(report["total"], 6)
        self.assertEqual(report["valid_count"], 6)


class TestValidatorFailures(unittest.TestCase):
    def setUp(self):
        self.records = copy.deepcopy(FIXTURE)

    def test_missing_label(self):
        del self.records[0]["label"]
        f = failures_for(self.records)
        self.assertEqual([(x.record_id, x.field, x.reason) for x in f],
                         [("r1", "label", "missing field")])

    def test_missing_pixels(self):
        del self.records[1]["pixels"]
        f = failures_for(self.records)
        self.assertEqual([(x.record_id, x.field) for x in f], [("r2", "pixels")])

    def test_wrong_pixel_count(self):
        self.records[2]["pixels"] = [0] * 15
        f = failures_for(self.records)
        self.assertEqual(len(f), 1)
        self.assertEqual((f[0].record_id, f[0].field), ("r3", "pixels"))
        self.assertIn("expected 16", f[0].reason)

    def test_pixel_out_of_range(self):
        self.records[3]["pixels"][5] = 300
        f = failures_for(self.records)
        self.assertEqual(len(f), 1)
        self.assertEqual((f[0].record_id, f[0].field), ("r4", "pixels"))
        self.assertIn("outside 0-255", f[0].reason)

    def test_non_int_pixel(self):
        self.records[4]["pixels"][0] = "255"
        f = failures_for(self.records)
        self.assertEqual((f[0].record_id, f[0].field), ("r5", "pixels"))

    def test_bad_label_value(self):
        self.records[5]["label"] = 2
        f = failures_for(self.records)
        self.assertEqual((f[0].record_id, f[0].field), ("r6", "label"))

    def test_boolean_label_rejected(self):
        self.records[0]["label"] = True
        f = failures_for(self.records)
        self.assertEqual((f[0].record_id, f[0].field), ("r1", "label"))

    def test_undeclared_group(self):
        self.records[0]["group_id"] = "g99"
        f = failures_for(self.records)
        self.assertEqual((f[0].record_id, f[0].field), ("r1", "group_id"))
        self.assertIn("undeclared", f[0].reason)

    def test_duplicate_record_id_reports_both(self):
        self.records[1]["record_id"] = "r1"
        f = failures_for(self.records)
        self.assertEqual(len(f), 2)
        self.assertTrue(all(x.field == "record_id" and x.record_id == "r1" for x in f))

    def test_non_dict_record_is_reported_not_dropped(self):
        self.records.append("not a record")
        report = validate_records(self.records, DECLARED_GROUP_IDS)
        self.assertEqual(report["total"], 7)
        self.assertEqual(report["valid_count"], 6)
        self.assertEqual(len(report["failures"]), 1)
        self.assertEqual(report["failures"][0].record_id, "<index 6>")

    def test_no_record_silently_dropped(self):
        # Seeded random corruption: every corrupted record must be reported.
        rng = random.Random(SEED)
        records = copy.deepcopy(FIXTURE)
        corrupted = rng.sample(range(len(records)), 3)
        for i in corrupted:
            records[i]["label"] = 9
        report = validate_records(records, DECLARED_GROUP_IDS)
        reported = {x.record_id for x in report["failures"]}
        self.assertEqual(reported, {records[i]["record_id"] for i in corrupted})
        self.assertEqual(report["valid_count"] + len(reported), report["total"])

    def test_multiple_failures_on_one_record_all_listed(self):
        self.records[0]["label"] = 7
        self.records[0]["group_id"] = "nope"
        fields = sorted(x.field for x in failures_for(self.records))
        self.assertEqual(fields, ["group_id", "label"])


if __name__ == "__main__":
    unittest.main()
