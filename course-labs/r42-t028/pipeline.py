"""Create a small, ID-stable error-analysis report for synthetic images."""


def build_report(records, predictions):
    if len(records) != len(predictions):
        raise ValueError("one prediction is required per record")
    rows = []
    for record, predicted in zip(records, predictions):
        if set(record) != {"record_id", "group_id", "pixels", "label"}:
            raise ValueError("image record schema mismatch")
        if len(record["pixels"]) != 4 or any(len(row) != 4 for row in record["pixels"]):
            raise ValueError("pixels must be a 4x4 grayscale image")
        if predicted not in (0, 1):
            raise ValueError("prediction must be binary")
        if predicted != record["label"]:
            rows.append({"record_id": record["record_id"], "expected": record["label"],
                         "predicted": predicted, "reason_category": "injected_demo_error"})
    return {"errors": rows, "error_count": len(rows)}
