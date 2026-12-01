import copy
import unittest

from fixture import make_fixture
from preprocess import Float32Tensor, preprocess_splits, transform_image


class PreprocessingTests(unittest.TestCase):
    def test_fixture_contract_is_six_synthetic_images(self):
        records = make_fixture()
        self.assertEqual(len(records), 6)
        self.assertEqual(len({record["record_id"] for record in records}), 6)
        self.assertEqual(len({record["group_id"] for record in records}), 6)
        self.assertEqual([record["label"] for record in records], [0, 0, 0, 1, 1, 1])

    def test_values_dtype_shape_and_channel_axis_are_explicit(self):
        tensor = transform_image(make_fixture()[3]["pixels"])
        self.assertIsInstance(tensor, Float32Tensor)
        self.assertEqual(tensor.shape, (4, 4, 1))
        self.assertEqual(tensor.dtype, "float32")
        self.assertEqual(tensor.channel_axis, 2)
        self.assertEqual(tensor.values.typecode, "f")
        self.assertEqual(tensor.values.itemsize, 4)
        self.assertEqual(len(tensor.values), 16)
        for row in range(4):
            for column in range(4):
                self.assertEqual(tensor.at(row, column, 0), 1.0 if row == column else 0.0)

    def test_minimum_and_midpoint_values_scale_to_zero_and_half(self):
        pixels = [[0, 127.5, 255, 0] for _ in range(4)]
        tensor = transform_image(pixels)
        self.assertEqual(tensor.at(0, 0), 0.0)
        self.assertEqual(tensor.at(0, 1), 0.5)
        self.assertEqual(tensor.at(0, 2), 1.0)
        self.assertTrue(all(0.0 <= value <= 1.0 for value in tensor.values))

    def test_wrong_dimensions_and_non_numeric_values_fail(self):
        with self.assertRaisesRegex(ValueError, "exactly 4 rows"):
            transform_image([[0] * 4 for _ in range(3)])
        with self.assertRaisesRegex(ValueError, "exactly 4 columns"):
            transform_image([[0] * 3 for _ in range(4)])
        pixels = [[0] * 4 for _ in range(4)]
        pixels[0][0] = "zero"
        with self.assertRaisesRegex(ValueError, "must be numeric"):
            transform_image(pixels)

    def test_out_of_range_non_finite_and_boolean_pixels_fail(self):
        for value in (-1, 256, float("inf"), float("nan")):
            with self.subTest(value=value):
                pixels = [[0] * 4 for _ in range(4)]
                pixels[0][0] = value
                with self.assertRaisesRegex(ValueError, "within \[0, 255\]"):
                    transform_image(pixels)

        pixels = [[0] * 4 for _ in range(4)]
        pixels[0][0] = True
        with self.assertRaisesRegex(ValueError, "must be numeric"):
            transform_image(pixels)

    def test_public_transform_is_stateless_and_has_no_fit_interface(self):
        with self.assertRaises(TypeError):
            transform_image([[0] * 4 for _ in range(4)], fit_data=make_fixture())
        self.assertFalse(hasattr(transform_image, "fit"))

    def test_fixed_splits_transform_all_records_without_leakage(self):
        records = make_fixture()
        transformed = preprocess_splits(
            records,
            ["synthetic-0-1", "synthetic-0-2"],
            ["synthetic-0-3", "synthetic-1-1"],
            ["synthetic-1-2", "synthetic-1-3"],
        )
        self.assertEqual({key: [row["record_id"] for row in value] for key, value in transformed.items()}, {
            "train": ["synthetic-0-1", "synthetic-0-2"],
            "validation": ["synthetic-0-3", "synthetic-1-1"],
            "test": ["synthetic-1-2", "synthetic-1-3"],
        })
        self.assertTrue(all(isinstance(row["pixels"], Float32Tensor)
                            for split in transformed.values() for row in split))

    def test_record_overlap_and_group_contamination_are_rejected(self):
        records = make_fixture()
        with self.assertRaisesRegex(ValueError, "record IDs must be disjoint"):
            preprocess_splits(records, ["synthetic-0-1"], ["synthetic-0-1"],
                              [record["record_id"] for record in records[1:]])
        contaminated = copy.deepcopy(records)
        contaminated[1]["group_id"] = contaminated[0]["group_id"]
        with self.assertRaisesRegex(ValueError, "group_id contamination"):
            preprocess_splits(contaminated, ["synthetic-0-1"], ["synthetic-0-2"],
                              [record["record_id"] for record in contaminated[2:]])


if __name__ == "__main__":
    unittest.main()
