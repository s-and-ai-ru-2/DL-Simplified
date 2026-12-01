"""Save inputs, expected vs actual results and tool versions to work/R42-T041/."""
import copy
import json
import os
import platform
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from fixture import DECLARED_GROUP_IDS, FIXTURE  # noqa: E402
from validator import validate_records  # noqa: E402

OUT = os.path.join(HERE, "..", "..", "work", "R42-T041")
os.makedirs(OUT, exist_ok=True)


def case(name, records, expected_failures):
    report = validate_records(records, DECLARED_GROUP_IDS)
    actual = [list(f) for f in report["failures"]]
    return {
        "case": name,
        "input": records,
        "expected_failures": expected_failures,
        "actual_failures": actual,
        "valid_count": report["valid_count"],
        "total": report["total"],
        "match": actual == expected_failures,
    }


bad_label = copy.deepcopy(FIXTURE); del bad_label[0]["label"]
short_pix = copy.deepcopy(FIXTURE); short_pix[2]["pixels"] = [0] * 15
big_pix = copy.deepcopy(FIXTURE); big_pix[3]["pixels"][5] = 300
dup_id = copy.deepcopy(FIXTURE); dup_id[1]["record_id"] = "r1"

cases = [
    case("good fixture", FIXTURE, []),
    case("missing label", bad_label, [["r1", "label", "missing field"]]),
    case("15 pixels", short_pix, [["r3", "pixels", "expected 16 values, got 15"]]),
    case("pixel 300", big_pix, [["r4", "pixels", "value 300 at index 5 outside 0-255"]]),
    case("duplicate id", dup_id, [["r1", "record_id", "duplicate record_id"],
                                  ["r1", "record_id", "duplicate record_id"]]),
]

with open(os.path.join(OUT, "inputs_expected_actual.json"), "w") as fh:
    json.dump(cases, fh, indent=2)

with open(os.path.join(OUT, "tool_versions.txt"), "w") as fh:
    fh.write("python: %s\nplatform: %s\nseed used in tests: 42\n" % (sys.version.split()[0], platform.platform()))

ok = all(c["match"] for c in cases)
print("evidence saved; all expected == actual:", ok)
sys.exit(0 if ok else 1)
