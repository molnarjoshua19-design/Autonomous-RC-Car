import numpy as np


# --------------------------------------------------
# CONFIGURATION
# --------------------------------------------------

DEFAULT_ROWS = {
    "near": 0.83,
    "middle": 0.58,
    "far": 0.33
}

MIN_SEGMENT_WIDTH = 5


# --------------------------------------------------
# FIND CONTINUOUS DRIVABLE SEGMENTS
# --------------------------------------------------

def find_segments(mask, row, min_width=MIN_SEGMENT_WIDTH):

    height, width = mask.shape

    if row < 0 or row >= height:
        return []

    pixels = np.flatnonzero(mask[row] > 0)

    if len(pixels) == 0:
        return []

    # Split pixels wherever a gap exists
    split_indices = np.where(np.diff(pixels) > 1)[0] + 1

    groups = np.split(pixels, split_indices)

    segments = []

    for group in groups:

        if len(group) < min_width:
            continue

        left = int(group[0])
        right = int(group[-1])

        segments.append({
            "left": left,
            "right": right,
            "center": (left + right) / 2,
            "width": right - left + 1,
            "left_clipped": left == 0,
            "right_clipped": right == width - 1
        })

    return segments


# --------------------------------------------------
# SELECT MOST LIKELY TRACK SEGMENT
# --------------------------------------------------

def select_segment(segments, reference_center, image_width):

    if not segments:
        return None

    best_segment = None
    best_score = -np.inf

    for segment in segments:

        distance = abs(
            segment["center"] - reference_center
        )

        distance_score = 1.0 - min(
            distance / image_width,
            1.0
        )

        width_score = segment["width"] / image_width

        contains_reference = (
            segment["left"]
            <= reference_center
            <= segment["right"]
        )

        containment_score = (
            1.0 if contains_reference else 0.0
        )

        score = (
            0.50 * distance_score
            + 0.30 * width_score
            + 0.20 * containment_score
        )

        if score > best_score:

            best_score = score
            best_segment = segment.copy()

            best_segment["confidence"] = float(score)

    return best_segment


# --------------------------------------------------
# DETECT TRACK AT ONE IMAGE ROW
# --------------------------------------------------

def find_track_center(
    mask,
    row,
    reference_center=None,
    min_width=MIN_SEGMENT_WIDTH
):

    height, width = mask.shape

    image_center = width / 2

    if reference_center is None:
        reference_center = image_center

    segments = find_segments(
        mask,
        row,
        min_width
    )

    selected = select_segment(
        segments,
        reference_center,
        width
    )

    if selected is None:
        return None

    center = selected["center"]

    error = (
        center - image_center
    ) / (width / 2)

    return {
        "row": row,
        "left": selected["left"],
        "right": selected["right"],
        "center": center,
        "error": float(error),
        "width": selected["width"],
        "confidence": selected["confidence"],
        "left_clipped": selected["left_clipped"],
        "right_clipped": selected["right_clipped"],
        "segment_count": len(segments)
    }


# --------------------------------------------------
# DETECT TRACK AT MULTIPLE LOOK-AHEAD DISTANCES
# --------------------------------------------------

def detect_track(
    mask,
    row_positions=None,
    min_width=MIN_SEGMENT_WIDTH
):

    height, width = mask.shape

    if row_positions is None:
        row_positions = DEFAULT_ROWS

    results = {}

    reference_center = width / 2

    # Process from bottom to top
    ordered_rows = sorted(
        row_positions.items(),
        key=lambda item: item[1],
        reverse=True
    )

    for name, position in ordered_rows:

        row = int(height * position)

        row = int(np.clip(row, 0, height - 1))

        detection = find_track_center(
            mask,
            row,
            reference_center,
            min_width
        )

        results[name] = detection

        # Use current center as reference
        # for the next look-ahead point
        if detection is not None:

            reference_center = detection["center"]

    return results