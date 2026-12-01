"""Six fictional grayscale images for pipeline verification only."""


def make_fixture():
    """Return three black and three diagonal 4x4 images with unique IDs."""
    records = []
    for label in (0, 1):
        for index in range(3):
            pixels = [[0 for _ in range(4)] for _ in range(4)]
            if label == 1:
                for diagonal in range(4):
                    pixels[diagonal][diagonal] = 255
            records.append({
                "record_id": f"synthetic-{label}-{index + 1}",
                "group_id": f"synthetic-group-{label}-{index + 1}",
                "pixels": pixels,
                "label": label,
            })
    return records
