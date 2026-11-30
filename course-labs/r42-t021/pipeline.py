from dataclasses import dataclass
import json
from pathlib import Path
from typing import Any, Dict, List, Sequence


@dataclass(frozen=True)
class ValidationFailure:
    record_id: str
    field: str
    reason: str


class SchemaValidationError(ValueError):
    """Raised when one or more schema validation failures occur."""

    def __init__(self, failures: List[ValidationFailure]):
        self.failures = failures
        summary = "; ".join(
            f"[{f.record_id}] {f.field}: {f.reason}" for f in failures
        )
        super().__init__(f"Schema validation failed ({len(failures)} error(s)): {summary}")


def validate_records(
    records: Sequence[Dict[str, Any]],
    expected_shape: tuple = (4, 4),
    raise_on_error: bool = True,
) -> List[ValidationFailure]:
    """
    Validate image input records for fields: record_id, group_id, pixels, label.
    Reports record_id, field, and reason for every failure without silently dropping records.
    """
    failures: List[ValidationFailure] = []
    seen_ids = set()
    rows_expected, cols_expected = expected_shape

    for idx, rec in enumerate(records):
        if not isinstance(rec, dict):
            failures.append(
                ValidationFailure(f"<index:{idx}>", "<record>", "Record must be a dictionary.")
            )
            continue

        raw_id = rec.get("record_id")
        if not isinstance(raw_id, str) or not raw_id.strip():
            rid_display = f"<missing_id@{idx}>"
            failures.append(
                ValidationFailure(rid_display, "record_id", "Missing or empty string record_id.")
            )
        else:
            rid_display = raw_id
            if raw_id in seen_ids:
                failures.append(
                    ValidationFailure(rid_display, "record_id", f"Duplicate record_id '{raw_id}'.")
                )
            seen_ids.add(raw_id)

        gid = rec.get("group_id")
        if not isinstance(gid, str) or not gid.strip():
            failures.append(
                ValidationFailure(rid_display, "group_id", "Missing or empty string group_id.")
            )

        pixels = rec.get("pixels")
        if (
            not isinstance(pixels, list)
            or len(pixels) != rows_expected
            or any(not isinstance(row, list) or len(row) != cols_expected for row in pixels)
        ):
            failures.append(
                ValidationFailure(
                    rid_display,
                    "pixels",
                    f"Expected {rows_expected}x{cols_expected} 2D list of pixel intensities.",
                )
            )
        else:
            bad_pixel = False
            for row in pixels:
                for val in row:
                    if isinstance(val, bool) or not isinstance(val, int) or not (0 <= val <= 255):
                        bad_pixel = True
                        break
                if bad_pixel:
                    break
            if bad_pixel:
                failures.append(
                    ValidationFailure(
                        rid_display,
                        "pixels",
                        "All pixel values must be integers in range [0, 255].",
                    )
                )

        label = rec.get("label")
        if isinstance(label, bool) or not isinstance(label, int) or label not in (0, 1):
            failures.append(
                ValidationFailure(
                    rid_display,
                    "label",
                    f"Label must be integer 0 or 1, got {repr(label)}.",
                )
            )

    if failures and raise_on_error:
        raise SchemaValidationError(failures)
    return failures


def load_fixture(path: Path = None) -> List[Dict[str, Any]]:
    if path is None:
        path = Path(__file__).parent / "fixture.json"
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)
