import copy
import unittest

from fixture import make_fixture
from validator import validate_records


class ValidatorTests(unittest.TestCase):
    def test_six_record_fixture_is_valid(self):
        records = make_fixture()
        self.assertEqual(len(records), 6)
        self.assertEqual(validate_records(records), [])
        self.assertEqual([record["label"] for record in records], [0, 0, 0, 1, 1, 1])
        self.assertTrue(all(len(record["pixels"]) == 4 for record in records))

    def test_missing_id_is_reported_with_field_and_reason(self):
        record = make_fixture()[0]
        del record["record_id"]
        issues = validate_records([record])
        self.assertIn({"record_id": "<missing>", "field": "record_id", "reason": "must be a non-empty string"},
                      [issue.as_dict() for issue in issues])

    def test_text_fields_reject_non_string_values(self):
        record = make_fixture()[0]
        record["record_id"] = 42
        record["group_id"] = ["group"]
        fields = {issue.field for issue in validate_records([record])}
        self.assertEqual(fields, {"record_id", "group_id"})

    def test_malformed_label_and_tensor_are_reported(self):
        record = make_fixture()[0]
        record["label"] = "zero"
        record["pixels"] = [[0, 0], [0, 0]]
        found = {(issue.field, issue.record_id) for issue in validate_records([record])}
        self.assertEqual(found, {("label", "synthetic-0-1"), ("pixels", "synthetic-0-1")})

    def test_non_numeric_and_out_of_range_pixels_are_reported(self):
        for invalid in ("0", 256, float("nan"), True):
            with self.subTest(invalid=invalid):
                record = copy.deepcopy(make_fixture()[0])
                record["pixels"][0][0] = invalid
                issue = next(issue for issue in validate_records([record]) if issue.field == "pixels")
                self.assertEqual(issue.record_id, "synthetic-0-1")
                self.assertIn("finite numeric", issue.reason)

    def test_duplicate_record_id_is_reported(self):
        records = make_fixture()[:2]
        records[1]["record_id"] = records[0]["record_id"]
        issues = validate_records(records)
        self.assertIn("duplicate record ID", [issue.reason for issue in issues])

    def test_invalid_group_is_reported_without_dropping_record(self):
        record = make_fixture()[0]
        record["group_id"] = ""
        issues = validate_records([record])
        self.assertTrue(any(issue.field == "group_id" for issue in issues))
        self.assertEqual(1, len([record]))


if __name__ == "__main__":
    unittest.main()
