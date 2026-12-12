import cv2
import numpy as np


# --------------------------------------------------
# CONFIGURATION
# --------------------------------------------------

OPEN_KERNEL_SIZE = 3
CLOSE_KERNEL_SIZE = 3

MIN_COMPONENT_AREA = 100
BOTTOM_REGION_FRACTION = 0.20


# --------------------------------------------------
# MORPHOLOGICAL FILTERING
# --------------------------------------------------

def morphological_filter(mask):

    mask = (mask > 127).astype(np.uint8) * 255

    open_kernel = np.ones(
        (OPEN_KERNEL_SIZE, OPEN_KERNEL_SIZE),
        dtype=np.uint8
    )

    close_kernel = np.ones(
        (CLOSE_KERNEL_SIZE, CLOSE_KERNEL_SIZE),
        dtype=np.uint8
    )

    # Remove small isolated regions
    filtered = cv2.morphologyEx(
        mask,
        cv2.MORPH_OPEN,
        open_kernel
    )

    # Fill small holes
    filtered = cv2.morphologyEx(
        filtered,
        cv2.MORPH_CLOSE,
        close_kernel
    )

    return filtered


# --------------------------------------------------
# CONNECTED COMPONENT ANALYSIS
# --------------------------------------------------

def remove_small_components(mask):

    num_labels, labels, stats, centroids = (
        cv2.connectedComponentsWithStats(
            mask,
            connectivity=8
        )
    )

    filtered = np.zeros_like(mask)

    # Label 0 represents the background
    for label in range(1, num_labels):

        area = stats[label, cv2.CC_STAT_AREA]

        if area >= MIN_COMPONENT_AREA:

            filtered[labels == label] = 255

    return filtered


# --------------------------------------------------
# SELECT MAIN DRIVABLE REGION
# --------------------------------------------------

def select_drivable_region(mask):

    height, width = mask.shape

    num_labels, labels, stats, centroids = (
        cv2.connectedComponentsWithStats(
            mask,
            connectivity=8
        )
    )

    bottom_start = int(
        height * (1 - BOTTOM_REGION_FRACTION)
    )

    best_label = None
    best_score = -1

    for label in range(1, num_labels):

        area = stats[label, cv2.CC_STAT_AREA]

        if area < MIN_COMPONENT_AREA:
            continue

        component = labels == label

        # Count pixels near the bottom of the image
        bottom_pixels = np.count_nonzero(
            component[bottom_start:, :]
        )

        # Reject regions that are not near the vehicle
        if bottom_pixels == 0:
            continue

        # Component centroid
        center_x = centroids[label][0]

        # Distance from horizontal image center
        center_distance = abs(
            center_x - width / 2
        ) / (width / 2)

        center_score = 1 - center_distance

        # Normalize component measurements
        area_score = area / (height * width)

        bottom_score = bottom_pixels / (
            (height - bottom_start) * width
        )

        # Prioritize regions close to the vehicle
        score = (
            0.30 * area_score
            + 0.60 * bottom_score
            + 0.10 * center_score
        )

        if score > best_score:

            best_score = score
            best_label = label

    filtered = np.zeros_like(mask)

    if best_label is not None:

        filtered[labels == best_label] = 255

    return filtered


# --------------------------------------------------
# COMPLETE POST-PROCESSING PIPELINE
# --------------------------------------------------

def process_mask(mask, select_main=True):

    filtered = morphological_filter(mask)

    filtered = remove_small_components(filtered)

    if select_main:

        filtered = select_drivable_region(filtered)

    return filtered