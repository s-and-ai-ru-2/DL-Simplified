import copy
import unittest

from baseline import accuracy, evaluate, fit_majority_class, fixed_split, predict
from fixture import make_fixture


class BaselineTests(unittest.TestCase):
    def test_fixture_is_six_declared_synthetic_images(self):
        records = make_fixture()
        self.assertEqual(len(records), 6)
        self.assertEqual([record["label"] for record in records], [0, 0, 0, 1, 1, 1])
        self.assertEqual(len({record["record_id"] for record in records}), 6)
        self.assertEqual(len({record["group_id"] for record in records}), 6)

    def test_train_validation_test_ids_are_fixed_disjoint_and_complete(self):
        records = make_fixture()
        training, validation, test = fixed_split(records)
        id_sets = [{record["record_id"] for record in part} for part in (training, validation, test)]
        self.assertEqual(sum(map(len, id_sets)), 6)
        self.assertFalse(id_sets[0] & id_sets[1] or id_sets[0] & id_sets[2] or id_sets[1] & id_sets[2])
        self.assertEqual(set.union(*id_sets), {record["record_id"] for record in records})

    def test_fit_uses_training_labels_only_with_documented_tie_break(self):
        records = make_fixture()
        training, _, test = fixed_split(records)
        model = fit_majority_class(training)
        self.assertEqual(model, {"class": 0, "training_counts": {0: 2, 1: 2}})
        changed_held_out = copy.deepcopy(test)
        for record in changed_held_out:
            record["label"] = 99
        self.assertEqual(fit_majority_class(training), model)

    def test_predictions_and_accuracy_use_fixed_test_records(self):
        result = evaluate(make_fixture())
        self.assertEqual(result["test_ids"], ["synthetic-1-3"])
        self.assertEqual(result["test_truth"], [1])
        self.assertEqual(result["test_predictions"], [0])
        self.assertEqual(result["test_accuracy"], 0.0)
        self.assertEqual(predict(result["model"], make_fixture()[-1:]), [0])

    def test_invalid_training_data_and_metric_lengths_fail(self):
        with self.assertRaisesRegex(ValueError, "must not be empty"):
            fit_majority_class([])
        with self.assertRaisesRegex(ValueError, "same nonzero length"):
            accuracy([1], [])


if __name__ == "__main__":
    unittest.main()
