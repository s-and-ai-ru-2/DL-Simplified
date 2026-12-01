"""Schema validator for hand gesture image records (R42-T041).

Checks the fields record_id, group_id, pixels, label. Every problem is
reported as a Failure(record_id, field, reason). Records are never silently
dropped: validate_records() returns one report covering every input record.
"""
from collections import Counter, namedtuple

from fixture import NUM_PIXELS

Failure = namedtuple("Failure", ["record_id", "field", "reason"])

REQUIRED_FIELDS = ("record_id", "group_id", "pixels", "label")
VALID_LABELS = (0, 1)


def _is_int(value):
    # bool is a subclass of int in Python; reject it explicitly.
    return isinstance(value, int) and not isinstance(value, bool)


def _display_id(record, index):
    if isinstance(record, dict):
        rid = record.get("record_id")
        if isinstance(rid, str) and rid.strip():
            return rid
    return "<index %d>" % index


def validate_records(records, declared_group_ids):
    """Validate every record. Returns a dict:
        total, valid_count, valid_ids, failures (list of Failure).
    Every input record is accounted for: valid_count + invalid_count == total.
    """
    failures = []
    valid_ids = []

    id_counts = Counter(
        r["record_id"]
        for r in records
        if isinstance(r, dict) and isinstance(r.get("record_id"), str) and r["record_id"].strip()
    )

    for index, record in enumerate(records):
        rid = _display_id(record, index)
        before = len(failures)

        if not isinstance(record, dict):
            failures.append(Failure(rid, "record", "record is not a dict"))
            continue

        # Missing fields
        for field in REQUIRED_FIELDS:
            if field not in record:
                failures.append(Failure(rid, field, "missing field"))

        # record_id
        if "record_id" in record:
            value = record["record_id"]
            if not isinstance(value, str) or not value.strip():
                failures.append(Failure(rid, "record_id", "must be a non-empty string"))
            elif id_counts[value] > 1:
                failures.append(Failure(rid, "record_id", "duplicate record_id"))

        # group_id
        if "group_id" in record:
            value = record["group_id"]
            if not isinstance(value, str) or not value.strip():
                failures.append(Failure(rid, "group_id", "must be a non-empty string"))
            elif value not in declared_group_ids:
                failures.append(Failure(rid, "group_id", "undeclared group_id %r" % value))

        # pixels
        if "pixels" in record:
            value = record["pixels"]
            if not isinstance(value, (list, tuple)):
                failures.append(Failure(rid, "pixels", "must be a list of %d ints" % NUM_PIXELS))
            elif len(value) != NUM_PIXELS:
                failures.append(
                    Failure(rid, "pixels", "expected %d values, got %d" % (NUM_PIXELS, len(value)))
                )
            else:
                for pos, px in enumerate(value):
                    if not _is_int(px):
                        failures.append(Failure(rid, "pixels", "value at index %d is not an int" % pos))
                        break
                    if px < 0 or px > 255:
                        failures.append(
                            Failure(rid, "pixels", "value %d at index %d outside 0-255" % (px, pos))
                        )
                        break

        # label
        if "label" in record:
            value = record["label"]
            if not _is_int(value) or value not in VALID_LABELS:
                failures.append(Failure(rid, "label", "must be 0 or 1, got %r" % (value,)))

        if len(failures) == before:
            valid_ids.append(rid)

    return {
        "total": len(records),
        "valid_count": len(valid_ids),
        "valid_ids": valid_ids,
        "failures": failures,
    }
