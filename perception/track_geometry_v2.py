"""Multi-row track geometry for Steering Controller V2 and V2.1.

V2 requires two visible boundaries at every fitting row. V2.1 additionally
allows a single clipped boundary to be completed from a robust nearby width
estimate. Fully clipped rows are always rejected. Coordinates use image pixels
for detections and normalized image coordinates for fitting.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import cv2
import numpy as np


@dataclass(frozen=True)
class GeometryParameters:
    num_rows: int = 20
    top_fraction: float = 0.22
    bottom_fraction: float = 0.96
    min_width_px: int = 12
    min_width_fraction: float = 0.08
    max_width_fraction: float = 0.98
    min_points: int = 5
    min_vertical_coverage: float = 0.42
    max_fit_residual: float = 0.085
    outlier_sigma: float = 2.8
    allow_estimated_boundaries: bool = False
    estimated_boundary_weight: float = 0.45
    edge_clipping_tolerance: int = 0
    adaptive_fit: bool = False
    quadratic_min_points: int = 6
    quadratic_min_coverage: float = 0.45
    max_quadratic_coefficient: float = 4.0
    adaptive_lookahead: bool = False
    measurement_only: bool = False
    local_consistency_limit: float = .22


def _segments(row: np.ndarray, min_width: int) -> list[dict[str, Any]]:
    pixels = np.flatnonzero(row > 0)
    if not len(pixels):
        return []
    groups = np.split(pixels, np.where(np.diff(pixels) > 1)[0] + 1)
    return [{"left": int(g[0]), "right": int(g[-1]), "width": int(g[-1] - g[0] + 1),
             "center": float((g[0] + g[-1]) / 2.0)} for g in groups if len(g) >= min_width]


def _main_component(mask: np.ndarray) -> np.ndarray:
    binary = (mask > 0).astype(np.uint8)
    count, labels, stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=8)
    if count <= 1:
        return binary
    height, width = binary.shape
    bottom = max(1, int(height * .12))
    scores: list[tuple[float, int]] = []
    for label in range(1, count):
        area = float(stats[label, cv2.CC_STAT_AREA])
        x, y, w, h = (int(stats[label, i]) for i in range(4))
        bottom_overlap = max(0, y + h - (height - bottom))
        center_distance = abs((x + w / 2.0) - width / 2.0) / width
        scores.append((area * (1.0 + 3.0 * float(bottom_overlap > 0)) * (1.0 - .35 * center_distance), label))
    selected = max(scores)[1]
    return (labels == selected).astype(np.uint8)


def _select_segment(segments: list[dict[str, Any]], reference: float, width: int) -> dict[str, Any] | None:
    if not segments:
        return None

    def score(item: dict[str, Any]) -> float:
        contains = item["left"] <= reference <= item["right"]
        return (2.0 if contains else 0.0) + item["width"] / width - abs(item["center"] - reference) / width

    return dict(max(segments, key=score))


def _width_model(samples: list[tuple[float, float]]) -> tuple[float, float] | None:
    if not samples:
        return None
    values = np.asarray(samples, dtype=float)
    widths = values[:, 1]
    median = float(np.median(widths))
    mad = float(np.median(np.abs(widths - median)))
    keep = np.abs(widths - median) <= max(20.0, 3.0 * max(mad, 1.0))
    values = values[keep]
    if len(values) >= 2 and np.ptp(values[:, 0]) > .05:
        coefficients = np.polyfit(values[:, 0], values[:, 1], 1)
        return float(coefficients[0]), float(coefficients[1])
    return 0.0, median


def _fit(points: np.ndarray, params: GeometryParameters, qualities: np.ndarray) -> dict[str, Any]:
    candidate_count = len(points)
    if candidate_count < 2:
        return {"degree": None, "coefficients": None, "residual": None, "inlier_indices": [],
                "reliable": False, "reason": "missing_or_insufficient_segmentation", "candidate_point_count": candidate_count}
    z = points[:, 1]
    x = points[:, 0]
    coverage_available = float(np.ptp(z)) if len(z) else 0.0
    use_quadratic = candidate_count >= (params.quadratic_min_points if params.adaptive_fit else params.min_points)
    use_quadratic = use_quadratic and (not params.adaptive_fit or coverage_available >= params.quadratic_min_coverage)
    degree = 2 if use_quadratic else 1
    coefficients = np.polyfit(z, x, degree, w=qualities)
    residuals = x - np.polyval(coefficients, z)
    abs_residuals = np.abs(residuals)
    median = float(np.median(abs_residuals))
    mad = float(np.median(np.abs(abs_residuals - median)))
    cutoff = max(.025, median + params.outlier_sigma * max(mad, .008))
    inliers = abs_residuals <= cutoff
    minimum_inliers = max(3, params.min_points if degree == 2 else 3)
    if int(inliers.sum()) >= minimum_inliers and not np.all(inliers):
        coefficients = np.polyfit(z[inliers], x[inliers], degree, w=qualities[inliers])
        residuals = x[inliers] - np.polyval(coefficients, z[inliers])
        inlier_indices = np.flatnonzero(inliers).tolist()
    else:
        inlier_indices = np.arange(candidate_count).tolist()
    residual = float(np.sqrt(np.mean(residuals ** 2))) if len(residuals) else None
    if degree == 2 and ((params.adaptive_fit and abs(float(coefficients[0])) > params.max_quadratic_coefficient) or residual is None or residual > params.max_fit_residual or len(inlier_indices) < params.min_points):
        if len(inlier_indices) >= 3:
            coefficients = np.polyfit(z[inlier_indices], x[inlier_indices], 1, w=qualities[inlier_indices])
            degree = 1
            residual_values = x[inlier_indices] - np.polyval(coefficients, z[inlier_indices])
            residual = float(np.sqrt(np.mean(residual_values ** 2)))
        else:
            degree = None
    coverage = float(z[inlier_indices].max() - z[inlier_indices].min()) if inlier_indices else 0.0
    reliable = (degree is not None and len(inlier_indices) >= params.min_points and
                coverage >= params.min_vertical_coverage and residual is not None and
                residual <= params.max_fit_residual)
    reason = None if reliable else (
        "insufficient_vertical_coverage" if coverage < params.min_vertical_coverage else
        "fit_residual_high" if residual is not None and residual > params.max_fit_residual else
        "unreliable_curve_fit")
    return {"degree": degree, "coefficients": None if degree is None else coefficients.tolist(),
            "residual": residual, "inlier_indices": inlier_indices, "vertical_coverage": coverage,
            "reliable": reliable, "reason": reason, "candidate_point_count": candidate_count}


def _local_measurement_indices(points: np.ndarray, params: GeometryParameters) -> set[int]:
    """Reject isolated center measurements without imposing a global curve shape."""
    if len(points) < 3:
        return set(range(len(points)))
    order = np.argsort(points[:, 1])
    accepted: set[int] = set(range(len(points)))
    for position in range(1, len(order) - 1):
        index = int(order[position])
        previous = points[order[position - 1], 0]
        current = points[index, 0]
        following = points[order[position + 1], 0]
        neighbor_gap = abs(float(following - previous))
        local_error = abs(float(current - (previous + following) / 2.0))
        if local_error > params.local_consistency_limit and neighbor_gap < params.local_consistency_limit:
            accepted.discard(index)
    return accepted


def _observed_lookahead(points: np.ndarray, lookahead_fractions: tuple[float, float, float] = (.15, .50, .85)) -> dict[str, dict[str, float]]:
    if len(points) == 0:
        return {}
    z_min, z_max = float(points[:, 1].min()), float(points[:, 1].max())
    span = max(0.0, z_max - z_min)
    result: dict[str, dict[str, float]] = {}
    for name, fraction in zip(("near", "middle", "far"), lookahead_fractions):
        target_z = z_min + float(fraction) * span
        window = max(.04, .25 * span)
        distances = np.abs(points[:, 1] - target_z)
        selected = distances <= window
        if not np.any(selected):
            selected[np.argmin(distances)] = True
        weights = 1.0 / np.maximum(distances[selected], .01)
        x_value = float(np.average(points[selected, 0], weights=weights))
        z_value = float(np.average(points[selected, 1], weights=weights))
        result[name] = {"x": x_value, "z": z_value, "fraction": float(fraction)}
    return result


def detect_geometry(mask: np.ndarray, parameters: GeometryParameters | None = None) -> dict[str, Any]:
    params = parameters or GeometryParameters()
    if mask.ndim != 2:
        raise ValueError(f"geometry mask must be 2-D, got {mask.shape}")
    height, width = mask.shape
    component = _main_component(mask)
    rows: list[dict[str, Any]] = []
    valid_points: list[tuple[float, float]] = []
    valid_row_indices: list[int] = []
    point_qualities: list[float] = []
    rejected_points: list[tuple[float, float]] = []
    minimum_width = max(params.min_width_px, int(width * params.min_width_fraction))
    row_values = np.linspace(height * params.top_fraction, height * params.bottom_fraction, params.num_rows).round().astype(int)

    # Estimate perspective width only from rows whose two boundaries are visible.
    direct_width_samples: list[tuple[float, float]] = []
    for row_value in row_values:
        row = int(np.clip(row_value, 0, height - 1))
        for candidate in _segments(component[row], minimum_width):
            edge = max(0, int(params.edge_clipping_tolerance))
            if (candidate["left"] > edge and candidate["right"] < width - 1 - edge and
                    candidate["width"] <= width * params.max_width_fraction):
                z = (height - 1 - row) / max(1, height - 1)
                direct_width_samples.append((z, float(candidate["width"])))
                break
    width_model = _width_model(direct_width_samples)
    reference = width / 2.0
    for row_value in row_values:
        row = int(np.clip(row_value, 0, height - 1))
        segments = _segments(component[row], minimum_width)
        selected = _select_segment(segments, reference, width)
        reasons: list[str] = []
        measurement_type = "rejected"
        estimated = False
        if selected is None:
            reasons.append("missing_segmentation")
        else:
            left, right = selected["left"], selected["right"]
            selected["row"] = row
            edge = max(0, int(params.edge_clipping_tolerance))
            selected["left_clipped"] = left <= edge
            selected["right_clipped"] = right >= width - 1 - edge
            both_clipped = selected["left_clipped"] and selected["right_clipped"]
            if selected["width"] > width * params.max_width_fraction and both_clipped:
                reasons.append("both_boundaries_clipped")
            elif selected["width"] > width * params.max_width_fraction:
                reasons.append("implausibly_wide")
            if both_clipped and "both_boundaries_clipped" not in reasons:
                reasons.append("both_boundaries_clipped")
            elif selected["left_clipped"] or selected["right_clipped"]:
                reasons.append("boundary_clipped")
            if not reasons:
                measurement_type = "direct"
            elif params.allow_estimated_boundaries and len(reasons) == 1 and reasons[0] == "boundary_clipped" and width_model is not None:
                z = (height - 1 - row) / max(1, height - 1)
                estimated_width = max(float(minimum_width), min(float(width - 1), width_model[0] * z + width_model[1]))
                if selected["left_clipped"]:
                    selected["center"] = selected["right"] - estimated_width / 2.0
                else:
                    selected["center"] = selected["left"] + estimated_width / 2.0
                selected["estimated_width"] = estimated_width
                selected["width"] = estimated_width
                estimated = True
                measurement_type = "estimated"
                reasons = ["boundary_clipped", "estimated_from_width_model"]
        item = {"row": row, "valid": measurement_type != "rejected", "measurement_type": measurement_type,
                "estimated": estimated, "reasons": reasons, "segment_count": len(segments),
                "left": None, "right": None, "center": None, "width": None,
                "left_clipped": False, "right_clipped": False}
        if selected is not None:
            item.update(selected)
        if item["valid"]:
            reference = float(item["center"])
            valid_points.append(((item["center"] - width / 2.0) / (width / 2.0), (height - 1 - row) / max(1, height - 1)))
            valid_row_indices.append(len(rows))
            point_qualities.append(params.estimated_boundary_weight if estimated else 1.0)
        else:
            rejected_points.append(((item["center"] - width / 2.0) / (width / 2.0), (height - 1 - row) / max(1, height - 1)) if item["center"] is not None else (0.0, (height - 1 - row) / max(1, height - 1)))
        rows.append(item)
    points = np.asarray(valid_points, dtype=np.float64).reshape((-1, 2)) if valid_points else np.empty((0, 2), dtype=np.float64)
    qualities = np.asarray(point_qualities, dtype=np.float64) if point_qualities else np.empty((0,), dtype=np.float64)
    fit = _fit(points, params, qualities)
    fit_inlier_set = set(fit.get("inlier_indices", []))
    measurement_set = _local_measurement_indices(points, params) if params.measurement_only else fit_inlier_set
    inlier_set = measurement_set
    inlier_row_indices = {valid_row_indices[index] for index in inlier_set if index < len(valid_row_indices)}
    for index, item in enumerate(rows):
        if item["valid"] and index not in inlier_row_indices:
            item["valid"] = False
            item["measurement_type"] = "rejected"
            item["reasons"] = list(item["reasons"]) + (["local_inconsistency"] if params.measurement_only else ["curve_fit_outlier"])
    direct_count = sum(1 for index in inlier_set if index < len(point_qualities) and point_qualities[index] >= .99)
    estimated_count = len(inlier_set) - direct_count
    fit["candidate_point_count"] = len(points)
    fit["fit_inlier_count"] = len(fit_inlier_set)
    fit["valid_point_count"] = len(inlier_set)
    fit["direct_point_count"] = direct_count
    fit["estimated_point_count"] = estimated_count
    fit["boundary_reliability"] = float(np.mean(qualities[sorted(inlier_set)])) if inlier_set else 0.0
    curve_points: list[tuple[int, int]] = []
    lookahead: dict[str, dict[str, float]] = {}
    if fit.get("coefficients") is not None and inlier_set:
        coeff = np.asarray(fit["coefficients"], dtype=float)
        valid_z = points[sorted(inlier_set), 1]
        lo, hi = float(valid_z.min()), float(valid_z.max())
        for z_value in np.linspace(lo, hi, 40):
            x_value = float(np.polyval(coeff, z_value))
            curve_points.append((int(round(width / 2 + x_value * width / 2)), int(round(height - 1 - z_value * (height - 1)))))
        if params.adaptive_lookahead:
            requests = (("near", lo + .15 * (hi - lo)), ("middle", lo + .50 * (hi - lo)), ("far", lo + .85 * (hi - lo)))
        else:
            requests = (("near", .16), ("far", .62))
        for name, requested in requests:
            z_value = float(np.clip(requested, lo, hi)); x_value = float(np.polyval(coeff, z_value))
            lookahead[name] = {"x": x_value, "z": z_value, "pixel_x": width / 2 + x_value * width / 2, "pixel_y": height - 1 - z_value * (height - 1)}
    if params.measurement_only:
        observed = _observed_lookahead(points[sorted(inlier_set)]) if inlier_set else {}
        for name, item in observed.items():
            item["pixel_x"] = width / 2 + item["x"] * width / 2
            item["pixel_y"] = height - 1 - item["z"] * (height - 1)
        lookahead = observed
    return {"rows": rows, "valid_points": points[sorted(inlier_set)] if inlier_set else np.empty((0, 2)),
            "rejected_points": np.asarray(rejected_points, dtype=np.float64), "fit": fit,
            "curve_points": curve_points, "lookahead": lookahead, "image_size": {"width": width, "height": height},
            "component_mask": component, "width_model": width_model, "measurement_only": params.measurement_only}
