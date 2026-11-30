import random
import unittest
from pipeline import SplitLeakageError, build_split_manifest, load_fixture


class TestFashionMNISTSplitManifest(unittest.TestCase):
    def setUp(self):
        random.seed(42)
        self.records = load_fixture()

    def test_deterministic_disjoint_manifest(self):
        manifest_run1 = build_split_manifest(self.records)
        manifest_run2 = build_split_manifest(self.records)

        expected = {
            "train": ["fm_01", "fm_02"],
            "val": ["fm_03", "fm_04"],
            "test": ["fm_05", "fm_06"],
        }
        self.assertEqual(manifest_run1, expected)
        self.assertEqual(manifest_run1, manifest_run2)

        train_ids = set(manifest_run1["train"])
        val_ids = set(manifest_run1["val"])
        test_ids = set(manifest_run1["test"])
        self.assertTrue(train_ids.isdisjoint(val_ids))
        self.assertTrue(train_ids.isdisjoint(test_ids))
        self.assertTrue(val_ids.isdisjoint(test_ids))

    def test_overlapping_ids_and_groups_rejected(self):
        # 1. Duplicate record_id across splits
        leaked_records = list(self.records) + [
            {
                "record_id": "fm_01",
                "group_id": "grp_test",
                "pixels": [[0] * 4 for _ in range(4)],
                "label": 0,
            }
        ]
        with self.assertRaises(SplitLeakageError):
            build_split_manifest(leaked_records)

        # 2. Overlapping group_id between train and val
        with self.assertRaises(SplitLeakageError):
            build_split_manifest(
                self.records,
                train_groups=("grp_train", "grp_val"),
                val_groups=("grp_val",),
                test_groups=("grp_test",),
            )


if __name__ == "__main__":
    unittest.main()
