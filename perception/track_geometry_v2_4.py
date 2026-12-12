"""Adaptive, measurement-first track geometry for Steering Controller V2.4."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping

import cv2
import numpy as np

from perception.track_geometry_v2 import _main_component, _segments, _select_segment


@dataclass(frozen=True)
class GeometryV24Parameters:
    num_rows: int = 32
    top_fraction: float = .16
    bottom_fraction: float = .96
    min_width_px: int = 12
    min_width_fraction: float = .08
    max_width_fraction: float = .98
    edge_clipping_tolerance: int = 3
    minimum_width_support: int = 3
    local_consistency_limit: float = .22
    allow_temporal_support: bool = True
    max_history_age_seconds: float = .15
    min_vertical_coverage: float = .18


def load_width_calibration(value: Mapping[str, Any] | str | None) -> dict[str, Any] | None:
    if value is None:
        return None
    if isinstance(value, str):
        import json
        with open(value) as stream:
            value = json.load(stream)
    return dict(value)


def expected_width(calibration: Mapping[str, Any] | None, row: float, height: int) -> tuple[float, float, int] | None:
    if not calibration:
        return None
    rows = np.asarray(calibration.get("rows", []), dtype=float)
    medians = np.asarray(calibration.get("median_width_px", []), dtype=float)
    deviations = np.asarray(calibration.get("width_mad_px", []), dtype=float)
    counts = np.asarray(calibration.get("sample_count", []), dtype=float)
    if len(rows) < 2 or len(medians) != len(rows):
        return None
    if row < rows.min() or row > rows.max():
        return None
    width = float(np.interp(row, rows, medians))
    mad = float(np.interp(row, rows, deviations)) if len(deviations) == len(rows) else 0.0
    count = int(round(np.interp(row, rows, counts))) if len(counts) == len(rows) else 0
    return width, mad, count


def _local_filter(points: list[dict[str, Any]], limit: float) -> list[dict[str, Any]]:
    if len(points) < 3:
        return points
    ordered = sorted(points, key=lambda item: item["row"])
    keep = [True] * len(ordered)
    for index in range(1, len(ordered) - 1):
        before, current, after = ordered[index - 1], ordered[index], ordered[index + 1]
        expected = (before["center"] + after["center"]) / 2.0
        if abs(current["center"] - expected) > limit * 320 and abs(after["center"] - before["center"]) < limit * 320:
            keep[index] = False
    return [item for item, accepted in zip(ordered, keep) if accepted]


def detect_geometry_v24(mask: np.ndarray, calibration: Mapping[str, Any] | None = None,
                        parameters: GeometryV24Parameters | None = None) -> dict[str, Any]:
    params = parameters or GeometryV24Parameters()
    if mask.ndim != 2:
        raise ValueError(f"geometry mask must be 2-D, got {mask.shape}")
    height, width = mask.shape
    component = _main_component(mask)
    minimum_width = max(params.min_width_px, int(width * params.min_width_fraction))
    rows: list[dict[str, Any]] = []
    candidates: list[dict[str, Any]] = []
    row_values = np.linspace(height * params.top_fraction, height * params.bottom_fraction, params.num_rows).round().astype(int)
    reference = width / 2.0
    for row_value in row_values:
        row = int(np.clip(row_value, 0, height - 1))
        segments = _segments(component[row], minimum_width)
        selected = _select_segment(segments, reference, width)
        item: dict[str, Any] = {"row": row, "valid": False, "measurement_type": "REJECTED",
                                "reasons": [], "segment_count": len(segments), "left": None,
                                "right": None, "center": None, "width": None,
                                "left_clipped": False, "right_clipped": False, "reliability": 0.0}
        item["z"] = (height - 1 - row) / max(1, height - 1)
        if selected is None:
            item["reasons"] = ["missing_segmentation"]
            rows.append(item)
            continue
        item.update(selected)
        edge = params.edge_clipping_tolerance
        left_clipped = selected["left"] <= edge
        right_clipped = selected["right"] >= width - 1 - edge
        item["left_clipped"], item["right_clipped"] = left_clipped, right_clipped
        if selected["width"] > width * params.max_width_fraction:
            item["reasons"].append("implausibly_wide")
        if left_clipped and right_clipped:
            item["reasons"].append("both_boundaries_clipped")
        else:
            calibrated = expected_width(calibration, row, height)
            if not item["reasons"] and not left_clipped and not right_clipped:
                item["center"] = (selected["left"] + selected["right"]) / 2.0
                item["measurement_type"] = "DIRECT"
                item["valid"] = True
                item["reliability"] = 1.0
            elif calibrated is not None and len(item["reasons"]) == 0:
                width_expected, mad, samples = calibrated
                if samples < params.minimum_width_support:
                    item["reasons"].append("unsupported_width_calibration")
                else:
                    item["width"] = width_expected
                    if left_clipped:
                        item["center"] = selected["right"] - width_expected / 2.0
                        item["measurement_type"] = "ESTIMATED_LEFT"
                    else:
                        item["center"] = selected["left"] + width_expected / 2.0
                        item["measurement_type"] = "ESTIMATED_RIGHT"
                    if -width * .25 <= item["center"] <= width * 1.25:
                        item["valid"] = True
                        item["reliability"] = float(np.clip(.45 / (1.0 + mad / max(width_expected, 1.0)) * min(1.0, samples / 12.0), .2, .65))
                    else:
                        item["measurement_type"] = "REJECTED"
                        item["reasons"].append("estimated_center_implausible")
        if not item["valid"] and not item["reasons"]:
            item["reasons"].append("unreliable_boundary_measurement")
        if item["valid"]:
            reference = float(item["center"])
            candidates.append(item)
        rows.append(item)
    filtered = _local_filter(candidates, params.local_consistency_limit)
    accepted_ids = {id(item) for item in filtered}
    for item in candidates:
        if id(item) not in accepted_ids:
            item["valid"] = False
            item["measurement_type"] = "REJECTED"
            item["reliability"] = 0.0
            item["reasons"].append("local_inconsistency")
    valid = [item for item in filtered if item["valid"]]
    points = np.asarray([[(item["center"] - width / 2) / (width / 2), (height - 1 - item["row"]) / (height - 1)] for item in valid], dtype=float)
    if not len(points):
        points = np.empty((0, 2), dtype=float)
    return {"rows": rows, "valid_points": points, "rejected_points": np.empty((0, 2), dtype=float),
            "fit": {"degree": None, "coefficients": None, "residual": None, "reliable": False,
                    "candidate_point_count": len(candidates), "valid_point_count": len(valid),
                    "direct_point_count": sum(item["measurement_type"] == "DIRECT" for item in valid),
                    "estimated_point_count": sum(item["measurement_type"] != "DIRECT" for item in valid)},
            "lookahead": {}, "curve_points": [], "component_mask": component,
            "image_size": {"width": width, "height": height}, "measurement_only": True,
            "valid_measurements": valid, "width_calibration": calibration}
