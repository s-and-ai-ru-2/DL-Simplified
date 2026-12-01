"""Binary classification metrics with explicit averaging and zero behavior."""


def classification_metrics(truth, predictions, positive_label=1, averaging="binary"):
    """Compute positive-class precision/recall; undefined denominators map to 0.0."""
    if averaging != "binary":
        raise ValueError("only averaging='binary' is supported")
    if not truth or len(truth) != len(predictions):
        raise ValueError("truth and predictions must have the same nonzero length")
    if any(label not in (0, 1) or isinstance(label, bool) for label in list(truth) + list(predictions)):
        raise ValueError("truth and predictions must contain only integer labels 0 or 1")
    true_positive = sum(actual == positive_label and predicted == positive_label
                        for actual, predicted in zip(truth, predictions))
    false_positive = sum(actual != positive_label and predicted == positive_label
                         for actual, predicted in zip(truth, predictions))
    false_negative = sum(actual == positive_label and predicted != positive_label
                         for actual, predicted in zip(truth, predictions))
    true_negative = len(truth) - true_positive - false_positive - false_negative
    precision = true_positive / (true_positive + false_positive) if true_positive + false_positive else 0.0
    recall = true_positive / (true_positive + false_negative) if true_positive + false_negative else 0.0
    return {
        "averaging": "binary",
        "positive_label": positive_label,
        "zero_division": 0.0,
        "true_positive": true_positive,
        "false_positive": false_positive,
        "false_negative": false_negative,
        "true_negative": true_negative,
        "precision": precision,
        "recall": recall,
    }
