import numpy as np


def find_track_center(mask, row):
    """
    Find the left boundary, right boundary,
    and center of the drivable region.

    mask: Binary segmentation mask
          0 = background
          1 = drivable track

    row: Image row to examine
    """

    height, width = mask.shape

    if row < 0 or row >= height:
        return None

    # Find all drivable pixels in this row
    road_pixels = np.where(mask[row] > 0)[0]

    if len(road_pixels) == 0:
        return None

    # Identify boundaries
    left_boundary = road_pixels[0]
    right_boundary = road_pixels[-1]

    # Calculate center
    track_center = (
        left_boundary + right_boundary
    ) / 2

    # Image center
    image_center = width / 2

    # Normalized steering error
    error = (
        track_center - image_center
    ) / (width / 2)

    return {
        "row": row,
        "left": left_boundary,
        "right": right_boundary,
        "center": track_center,
        "error": error
    }


def detect_track(mask):
    """
    Calculate track centers at three distances.
    """

    height, width = mask.shape

    rows = {
        "near": int(height * 0.83),
        "middle": int(height * 0.58),
        "far": int(height * 0.33)
    }

    results = {}

    for name, row in rows.items():
        results[name] = find_track_center(mask, row)

    return results