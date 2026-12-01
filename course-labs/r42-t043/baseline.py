"""Training-only majority classifier and fixed held-out evaluation."""

from collections import Counter


TRAIN_IDS = ("synthetic-0-1", "synthetic-0-2", "synthetic-1-1", "synthetic-1-2")
VALIDATION_IDS = ("synthetic-0-3",)
TEST_IDS = ("synthetic-1-3",)


def fixed_split(records):
    by_id = {record["record_id"]: record for record in records}
    all_ids = set(by_id)
    split_ids = (set(TRAIN_IDS), set(VALIDATION_IDS), set(TEST_IDS))
    if any(not ids <= all_ids for ids in split_ids) or set.union(*split_ids) != all_ids:
        raise ValueError("fixture IDs do not match the fixed train/validation/test split")
    if any(split_ids[i] & split_ids[j] for i in range(3) for j in range(i + 1, 3)):
        raise ValueError("split record IDs must be disjoint")
    return tuple([by_id[record_id] for record_id in ids] for ids in
                 (TRAIN_IDS, VALIDATION_IDS, TEST_IDS))


def fit_majority_class(training_records):
    """Fit the sole parameter from training labels; ties choose the lower label."""
    if not training_records:
        raise ValueError("training split must not be empty")
    labels = [record.get("label") for record in training_records]
    if any(isinstance(label, bool) or not isinstance(label, int) for label in labels):
        raise ValueError("training labels must be integers")
    counts = Counter(labels)
    chosen = min(counts, key=lambda label: (-counts[label], label))
    return {"class": chosen, "training_counts": dict(sorted(counts.items()))}


def predict(model, records):
    return [model["class"] for _ in records]


def accuracy(truth, predictions):
    if not truth or len(truth) != len(predictions):
        raise ValueError("truth and predictions must have the same nonzero length")
    return sum(actual == predicted for actual, predicted in zip(truth, predictions)) / len(truth)


def evaluate(records):
    training, validation, test = fixed_split(records)
    model = fit_majority_class(training)
    test_predictions = predict(model, test)
    test_truth = [record["label"] for record in test]
    return {
        "model": model,
        "train_ids": [record["record_id"] for record in training],
        "validation_ids": [record["record_id"] for record in validation],
        "test_ids": [record["record_id"] for record in test],
        "test_truth": test_truth,
        "test_predictions": test_predictions,
        "test_accuracy": accuracy(test_truth, test_predictions),
    }
