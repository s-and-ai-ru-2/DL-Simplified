"""Validation for the record_id/group_id/pixels/label image contract."""

from dataclasses import dataclass
import math


@dataclass(frozen=True)
class ValidationIssue:
    record_id: str
    field: str
    reason: str

    def as_dict(self):
        return {"record_id": self.record_id, "field": self.field, "reason": self.reason}


def validate_records(records):
    """Return every contract problem, retaining the ID and field for each one."""
    issues = []
    seen_ids = set()
    for index, record in enumerate(records):
        if not isinstance(record, dict):
            issues.append(ValidationIssue(f"<record-{index}>", "record", "must be an object"))
            continue

        raw_id = record.get("record_id")
        record_id = raw_id if isinstance(raw_id, str) and raw_id.strip() else "<missing>"
        if record_id == "<missing>":
            issues.append(ValidationIssue(record_id, "record_id", "must be a non-empty string"))
        elif record_id in seen_ids:
            issues.append(ValidationIssue(record_id, "record_id", "duplicate record ID"))
        else:
            seen_ids.add(record_id)

        group_id = record.get("group_id")
        if not isinstance(group_id, str) or not group_id.strip():
            issues.append(ValidationIssue(record_id, "group_id", "must be a non-empty string"))

        label = record.get("label")
        if isinstance(label, bool) or not isinstance(label, int) or label not in (0, 1):
            issues.append(ValidationIssue(record_id, "label", "must be integer class 0 or 1"))

        pixels = record.get("pixels")
        if not isinstance(pixels, list) or len(pixels) != 4:
            issues.append(ValidationIssue(record_id, "pixels", "must be a 4x4 list of grayscale values"))
            continue
        malformed = False
        for row in pixels:
            if not isinstance(row, list) or len(row) != 4:
                malformed = True
                break
            for value in row:
                if isinstance(value, bool) or not isinstance(value, (int, float)):
                    malformed = True
                    break
                if not math.isfinite(value) or value < 0 or value > 255:
                    malformed = True
                    break
            if malformed:
                break
        if malformed:
            issues.append(ValidationIssue(record_id, "pixels", "must contain finite numeric grayscale values in [0, 255]"))
    return issues
