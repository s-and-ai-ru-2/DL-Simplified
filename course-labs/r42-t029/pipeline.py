"""Image-interface order robustness check with stable record IDs."""


def predict(records):
    result = {}
    for record in records:
        if not isinstance(record, dict) or set(record) != {"record_id", "group_id", "pixels", "label"}:
            raise ValueError("record schema mismatch")
        pixels = record["pixels"]
        if len(pixels) != 4 or any(len(row) != 4 for row in pixels):
            raise ValueError("pixels must be 4x4")
        if any(pixel not in (0, 255) for row in pixels for pixel in row):
            raise ValueError("pixels must be grayscale values 0 or 255 for this fixture")
        rid = record["record_id"]
        if rid in result:
            raise ValueError("record IDs must be unique")
        result[rid] = int(any(pixels[i][i] == 255 for i in range(4)))
    return result
