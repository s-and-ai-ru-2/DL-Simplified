"""Literal synthetic fixture for R42-T041.

SIMULATED DATA: six 4x4 grayscale images made by hand for a CPU smoke test.
This is NOT the real hand gesture dataset and must not be used for any
performance claim about it.

Each record: record_id, group_id, pixels (16 ints, row-major 4x4, 0-255), label (0/1).
"""

IMAGE_SIZE = 4
NUM_PIXELS = IMAGE_SIZE * IMAGE_SIZE

# Declared group IDs and the split each group belongs to (explicit separation:
# a group is never shared between train / validation / test).
GROUP_SPLITS = {
    "g1": "train",
    "g2": "validation",
    "g3": "test",
}
DECLARED_GROUP_IDS = set(GROUP_SPLITS)

ALL_ZERO = [0] * NUM_PIXELS
# White (255) main diagonal, rest 0.
DIAGONAL = [255 if r == c else 0 for r in range(IMAGE_SIZE) for c in range(IMAGE_SIZE)]

FIXTURE = [
    {"record_id": "r1", "group_id": "g1", "pixels": list(ALL_ZERO), "label": 0},
    {"record_id": "r2", "group_id": "g1", "pixels": list(DIAGONAL), "label": 1},
    {"record_id": "r3", "group_id": "g2", "pixels": list(ALL_ZERO), "label": 0},
    {"record_id": "r4", "group_id": "g2", "pixels": list(DIAGONAL), "label": 1},
    {"record_id": "r5", "group_id": "g3", "pixels": list(ALL_ZERO), "label": 0},
    {"record_id": "r6", "group_id": "g3", "pixels": list(DIAGONAL), "label": 1},
]
