import cv2
import numpy as np

from perception.track_detection_v2 import detect_track as detect_track_v2


def fill_enclosed_holes(mask, max_hole_area_ratio=0.02):
    """
    Fill small enclosed holes inside the drivable region.

    Background regions connected to an image border
    are preserved.

    Parameters
    ----------
    mask : np.ndarray
        Binary drivable area segmentation mask.

    max_hole_area_ratio : float
        Maximum hole area relative to the entire image.

    Returns
    -------
    np.ndarray
        Binary mask with small enclosed holes filled.
    """

    binary = (mask > 0).astype(np.uint8)

    height, width = binary.shape

    max_hole_area = int(
        height * width * max_hole_area_ratio
    )

    # Invert mask so background regions become foreground
    background = 1 - binary

    # Identify connected background regions
    num_labels, labels, stats, _ = (
        cv2.connectedComponentsWithStats(
            background,
            connectivity=8
        )
    )

    # Identify background regions touching image borders
    border_labels = set(
        np.concatenate([
            labels[0, :],
            labels[-1, :],
            labels[:, 0],
            labels[:, -1]
        ]).tolist()
    )

    filled_mask = binary.copy()

    for label in range(1, num_labels):

        area = stats[label, cv2.CC_STAT_AREA]

        # Preserve background connected to image borders
        if label in border_labels:
            continue

        # Preserve large enclosed regions
        if area > max_hole_area:
            continue

        # Fill small enclosed segmentation holes
        filled_mask[labels == label] = 1

    return filled_mask


def detect_track(mask, max_hole_area_ratio=0.02):
    """
    Track Detection V3.

    1. Fill small enclosed segmentation holes.
    2. Apply V2 contiguous segment selection.
    3. Return near, middle, and far track centers.
    """

    processed_mask = fill_enclosed_holes(
        mask,
        max_hole_area_ratio=max_hole_area_ratio
    )

    return detect_track_v2(processed_mask)