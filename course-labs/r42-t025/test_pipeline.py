import random
import unittest
from pipeline import ContaminationError, WhitespaceVocabPipeline, load_fixture


class TestWhitespaceVocabPipeline(unittest.TestCase):
    def setUp(self):
        random.seed(42)
        self.records = load_fixture()
        self.train_split = self.records[:4]  # t1..t4
        self.val_split = self.records[4:5]   # t5 ("red fruit")
        self.test_split = self.records[5:6]  # t6 ("blue cloud")

    def test_exact_values_dtype_and_shape(self):
        pipe = WhitespaceVocabPipeline(max_len=3)
        pipe.fit(self.train_split)

        x_train, y_train = pipe.transform(self.train_split, allow_train_ids=True)

        expected_x = [
            [2, 3, 0],  # "red apple"
            [4, 3, 0],  # "green apple"
            [5, 6, 0],  # "blue sky"
            [7, 6, 0],  # "dark sky"
        ]
        expected_y = [1, 1, 0, 0]

        self.assertEqual(x_train.shape, (4, 3))
        self.assertEqual(x_train.dtype, "int64")
        self.assertEqual(y_train.shape, (4,))
        self.assertEqual(y_train.dtype, "int64")
        self.assertEqual(x_train.tolist(), expected_x)
        self.assertEqual(y_train.tolist(), expected_y)

    def test_unseen_tokens_map_to_unk_and_vocab_immutable(self):
        pipe = WhitespaceVocabPipeline(max_len=3)
        pipe.fit(self.train_split)
        vocab_before = dict(pipe.vocab)

        x_val, y_val = pipe.transform(self.val_split)
        x_test, y_test = pipe.transform(self.test_split)

        self.assertEqual(x_val.tolist(), [[2, 1, 0]])
        self.assertEqual(y_val.tolist(), [1])
        self.assertEqual(x_test.tolist(), [[5, 1, 0]])
        self.assertEqual(y_test.tolist(), [0])

        self.assertEqual(dict(pipe.vocab), vocab_before)
        self.assertNotIn("fruit", pipe.vocab)
        self.assertNotIn("cloud", pipe.vocab)

        with self.assertRaises(TypeError):
            pipe.vocab["fruit"] = 99

    def test_contamination_rejected(self):
        pipe = WhitespaceVocabPipeline(max_len=3)
        pipe.fit(self.train_split)

        contaminated_test = [
            {"record_id": "t6", "text": "blue cloud", "label": 0},
            {"record_id": "t1", "text": "red apple", "label": 1},
        ]
        with self.assertRaises(ContaminationError):
            pipe.transform(contaminated_test)


if __name__ == "__main__":
    unittest.main()
