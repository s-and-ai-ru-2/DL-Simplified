"""Deterministic record-level train/validation/test split manifests."""

import hashlib
import math


SPLITS = ("train", "validation", "test")
DEFAULT_RATIOS = (0.5, 0.25, 0.25)


def _target_counts(count, ratios):
    if len(ratios) != 3 or any(not isinstance(value, (int, float)) or value < 0 for value in ratios):
        raise ValueError("ratios must contain three nonnegative numbers")
    if not math.isclose(sum(ratios), 1.0, abs_tol=1e-9):
        raise ValueError("ratios must sum to 1")
    raw = [count * ratio for ratio in ratios]
    targets = [int(value) for value in raw]
    for index in sorted(range(3), key=lambda i: (raw[i] - targets[i], -i), reverse=True)[:count - sum(targets)]:
        targets[index] += 1
    return targets


def _components(records):
    """Join records sharing a group_id or user_id so they stay in one split."""
    parent = list(range(len(records)))

    def find(index):
        while parent[index] != index:
            parent[index] = parent[parent[index]]
            index = parent[index]
        return index

    owners = {}
    for index, record in enumerate(records):
        for field in ("group_id", "user_id"):
            value = record.get(field)
            if value is None:
                continue
            key = (field, str(value))
            if key in owners:
                parent[find(index)] = find(owners[key])
            else:
                owners[key] = index
    components = {}
    for index, record in enumerate(records):
        components.setdefault(find(index), []).append(record)
    return list(components.values())


def _validate_records(records):
    ids = []
    for record in records:
        if not isinstance(record, dict):
            raise ValueError("each record must be an object")
        record_id = record.get("record_id")
        if not isinstance(record_id, str) or not record_id.strip():
            raise ValueError("record_id must be a non-empty string")
        if record_id in ids:
            raise ValueError("record IDs must be unique")
        if not isinstance(record.get("text"), str):
            raise ValueError("text must be a string")
        ids.append(record_id)
    if not records:
        raise ValueError("records must not be empty")


def split_records(records, seed=42, ratios=DEFAULT_RATIOS):
    """Return exact IDs for each split; shared groups/users and time stay isolated."""
    _validate_records(records)
    targets = _target_counts(len(records), ratios)
    components = _components(records)
    has_time = any("timestamp" in record for record in records)
    if has_time and not all(isinstance(record.get("timestamp"), str) and record["timestamp"] for record in records):
        raise ValueError("timestamp must be present as a non-empty string on every record")

    if has_time:
        components.sort(key=lambda group: (min(record["timestamp"] for record in group),
                                           min(record["record_id"] for record in group)))
        buckets = [[], [], []]
        assigned = 0
        split_index = 0
        boundaries = (targets[0], targets[0] + targets[1])
        for group in components:
            while split_index < 2 and assigned >= boundaries[split_index]:
                split_index += 1
            buckets[split_index].extend(record["record_id"] for record in group)
            assigned += len(group)
    else:
        components.sort(key=lambda group: hashlib.sha256(
            (str(seed) + ":" + "\0".join(sorted(record["record_id"] for record in group))).encode("utf-8")
        ).hexdigest())
        buckets = [[], [], []]
        cursor = 0
        split_index = 0
        boundaries = (targets[0], targets[0] + targets[1])
        for group in components:
            while split_index < 2 and cursor >= boundaries[split_index]:
                split_index += 1
            buckets[split_index].extend(record["record_id"] for record in group)
            cursor += len(group)

    return {"seed": seed, "ratios": list(ratios), **dict(zip(SPLITS, buckets))}


def validate_manifest(records, manifest):
    """Raise ValueError if IDs leak, go missing, or violate group/time isolation."""
    _validate_records(records)
    if not isinstance(manifest, dict):
        raise ValueError("manifest must be an object")
    id_to_split = {}
    for split in SPLITS:
        ids = manifest.get(split)
        if not isinstance(ids, list):
            raise ValueError("manifest must include list-valued train, validation, and test splits")
        for record_id in ids:
            if record_id in id_to_split:
                raise ValueError("record ID appears in more than one split")
            id_to_split[record_id] = split
    expected = {record["record_id"] for record in records}
    if set(id_to_split) != expected:
        raise ValueError("manifest must contain every record ID exactly once")

    identities = {}
    for record in records:
        split = id_to_split[record["record_id"]]
        for field in ("group_id", "user_id"):
            value = record.get(field)
            if value is not None:
                key = (field, str(value))
                previous = identities.setdefault(key, split)
                if previous != split:
                    raise ValueError("shared group_id or user_id crosses split boundaries")

    if any("timestamp" in record for record in records):
        split_order = {name: index for index, name in enumerate(SPLITS)}
        chronological = sorted(records, key=lambda record: record["timestamp"])
        seen_splits = [split_order[id_to_split[record["record_id"]]] for record in chronological]
        if seen_splits != sorted(seen_splits):
            raise ValueError("time-based split must be chronological")
    return True
