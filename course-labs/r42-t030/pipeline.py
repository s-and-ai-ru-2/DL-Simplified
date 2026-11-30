"""Safe JSON save/load interface for a tiny deterministic image pipeline."""
import json

MODEL = {"schema_version": 1, "input_shape": [4, 4], "threshold": 1,
         "diagonal_indices": [[0, 0], [1, 1], [2, 2], [3, 3]]}


def validate_image(record):
    if not isinstance(record, dict) or set(record) != {"record_id", "group_id", "pixels", "label"}:
        raise ValueError("record must contain record_id, group_id, pixels and label")
    pixels = record["pixels"]
    if not isinstance(pixels, list) or len(pixels) != 4 or any(not isinstance(row, list) or len(row) != 4 for row in pixels):
        raise ValueError("pixels must have shape 4x4")
    if any(type(p) is not int or p not in (0, 255) for row in pixels for p in row):
        raise ValueError("pixels must contain integer grayscale values 0 or 255")
    return pixels


def predict(model, record):
    if model != MODEL:
        raise ValueError("unsupported model schema or parameters")
    pixels = validate_image(record)
    return int(sum(pixels[i][j] == 255 for i, j in model["diagonal_indices"]) >= model["threshold"])


def save_model(path, model=MODEL):
    if model != MODEL:
        raise ValueError("unsupported model schema or parameters")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(model, f, sort_keys=True, separators=(",", ":"))


def load_model(path):
    with open(path, encoding="utf-8") as f:
        model = json.load(f)
    if model.get("schema_version") != 1 or model != MODEL:
        raise ValueError("unsupported model schema or parameters")
    return model
