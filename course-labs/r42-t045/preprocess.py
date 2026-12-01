"""Stateless uint8-like grayscale scaling to float32 with a channel axis."""

from array import array
from dataclasses import dataclass
import math


@dataclass(frozen=True)
class Float32Tensor:
    """Flat float32 storage plus explicit HWC shape metadata."""
    values: array
    shape: tuple
    dtype: str = "float32"
    channel_axis: int = 2

    def at(self, row, column, channel=0):
        if channel != 0:
            raise IndexError("grayscale tensor has only channel 0")
        height, width, _ = self.shape
        return self.values[row * width + column]


def transform_image(pixels):
    """Scale one exact 4x4 grayscale image; this stateless API has no fit step."""
    if not isinstance(pixels, (list, tuple)) or len(pixels) != 4:
        raise ValueError("pixels must have exactly 4 rows")
    normalized = []
    for row_index, row in enumerate(pixels):
        if not isinstance(row, (list, tuple)) or len(row) != 4:
            raise ValueError("each pixel row must have exactly 4 columns")
        for column_index, value in enumerate(row):
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise ValueError(f"pixel ({row_index}, {column_index}) must be numeric")
            if not math.isfinite(value) or value < 0 or value > 255:
                raise ValueError(f"pixel ({row_index}, {column_index}) must be finite and within [0, 255]")
            normalized.append(value / 255.0)
    storage = array("f", normalized)
    if storage.itemsize != 4:
        raise RuntimeError("platform C float is not 32 bits; float32 output is unavailable")
    return Float32Tensor(storage, (4, 4, 1))


def preprocess_splits(records, train_ids, validation_ids, test_ids):
    """Transform disjoint explicit splits and reject record/group contamination."""
    by_id = {}
    for record in records:
        if not isinstance(record, dict):
            raise ValueError("each record must be an object")
        record_id = record.get("record_id")
        if not isinstance(record_id, str) or not record_id:
            raise ValueError("record_id must be a non-empty string")
        if record_id in by_id:
            raise ValueError("record IDs must be unique")
        by_id[record_id] = record

    split_ids = {"train": train_ids, "validation": validation_ids, "test": test_ids}
    id_to_split = {}
    for split_name, ids in split_ids.items():
        for record_id in ids:
            if record_id in id_to_split:
                raise ValueError("record IDs must be disjoint across train/validation/test")
            if record_id not in by_id:
                raise ValueError("split contains an unknown record ID")
            id_to_split[record_id] = split_name
    if set(id_to_split) != set(by_id):
        raise ValueError("splits must cover every record exactly once")

    group_splits = {}
    for record_id, split_name in id_to_split.items():
        group_id = by_id[record_id].get("group_id")
        if group_id is None:
            continue
        previous = group_splits.setdefault(str(group_id), split_name)
        if previous != split_name:
            raise ValueError("group_id contamination across train/validation/test")

    transformed = {}
    for split_name, ids in split_ids.items():
        transformed[split_name] = [
            {"record_id": record_id, "pixels": transform_image(by_id[record_id]["pixels"]),
             "label": by_id[record_id].get("label")}
            for record_id in ids
        ]
    return transformed
