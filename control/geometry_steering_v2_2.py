"""Lookahead-based Steering Controller V2.2.

The fitted centerline is used only to interpolate the reliable observed region.
Steering is calculated from normalized image-space displacements between the
near, middle, and far lookahead points, avoiding polynomial derivatives.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np


class GeometrySteeringControllerV2_2:
    def __init__(self, k_lateral: float = 1.0, k_heading: float = .8,
                 k_curvature: float = .5, minimum_confidence: float = .55,
                 maximum_residual: float = .085, minimum_separation: float = .07) -> None:
        self.k_lateral = float(k_lateral)
        self.k_heading = float(k_heading)
        self.k_curvature = float(k_curvature)
        self.minimum_confidence = float(minimum_confidence)
        self.maximum_residual = float(maximum_residual)
        self.minimum_separation = float(minimum_separation)
        self._previous: tuple[float, float, float] | None = None
        for value in (self.k_lateral, self.k_heading, self.k_curvature, self.minimum_confidence, self.maximum_residual, self.minimum_separation):
            if not math.isfinite(value):
                raise ValueError("geometry V2.2 parameters must be finite")

    def reset(self) -> None:
        self._previous = None

    def calculate(self, geometry: dict[str, Any]) -> dict[str, Any]:
        fit = geometry.get("fit", {})
        points = np.asarray(geometry.get("valid_points", []), dtype=float)
        candidate_count = int(fit.get("candidate_point_count", len(points)))
        valid_count = int(fit.get("valid_point_count", len(points)))
        coverage = float(fit.get("vertical_coverage", 0.0) or 0.0)
        residual = fit.get("residual")
        residual_value = float(residual) if residual is not None else float("inf")
        boundary = float(fit.get("boundary_reliability", 0.0) or 0.0)
        point_score = min(1.0, valid_count / 10.0)
        coverage_score = min(1.0, coverage / .75)
        residual_score = max(0.0, 1.0 - residual_value / self.maximum_residual) if math.isfinite(residual_value) else 0.0
        lookahead = geometry.get("lookahead", {})
        missing = [name for name in ("near", "middle", "far") if name not in lookahead]
        separation = self._separations(lookahead)
        temporal_score = 1.0
        current = tuple(float(lookahead.get(name, {}).get("x", 0.0)) for name in ("near", "middle", "far"))
        if self._previous is not None:
            temporal_score = float(math.exp(-np.linalg.norm(np.asarray(current) - np.asarray(self._previous)) / .18))
        self._previous = current if valid_count else None
        overall = float(np.clip(.25 * point_score + .20 * coverage_score + .20 * boundary + .20 * residual_score + .15 * temporal_score, 0.0, 1.0))
        confidence = {"candidate_point_count": candidate_count, "valid_point_count": valid_count,
                      "direct_point_count": fit.get("direct_point_count", 0), "estimated_point_count": fit.get("estimated_point_count", 0),
                      "point_score": point_score, "vertical_coverage": coverage, "coverage_score": coverage_score,
                      "boundary_reliability": boundary, "fit_residual": residual, "fit_residual_score": residual_score,
                      "temporal_consistency": temporal_score, "lookahead_separation": separation}
        if missing or fit.get("degree") is None or not fit.get("reliable", False):
            return self._invalid(overall, confidence, str(fit.get("reason") or "unreliable_curve_fit"))
        if separation["near_middle"] < self.minimum_separation or separation["middle_far"] < self.minimum_separation:
            return self._invalid(overall, confidence, "insufficient_lookahead_separation")
        if residual_value > self.maximum_residual or overall < self.minimum_confidence:
            return self._invalid(overall, confidence, "geometry_confidence_below_threshold")

        near, middle, far = (lookahead[name] for name in ("near", "middle", "far"))
        lateral = float(np.clip(near["x"], -1.0, 1.0))
        heading_angle = math.atan2(far["x"] - near["x"], separation["near_far"])
        heading = float(np.clip(heading_angle / (math.pi / 4.0), -1.0, 1.0))
        first_angle = math.atan2(middle["x"] - near["x"], separation["near_middle"])
        second_angle = math.atan2(far["x"] - middle["x"], separation["middle_far"])
        curvature = None
        if int(fit.get("degree", 1)) == 2:
            curvature = float(np.clip((second_angle - first_angle) / (math.pi / 4.0), -1.0, 1.0))
        contributions = {"lateral": self.k_lateral * lateral, "heading": self.k_heading * heading,
                        "curvature": None if curvature is None else self.k_curvature * curvature}
        raw = float(np.clip(sum(value for value in contributions.values() if value is not None), -1.0, 1.0))
        return {"steering": raw, "valid": True, "invalid_reason": None, "overall_confidence": overall,
                "confidence_components": confidence, "lateral_error": lateral, "heading_error": heading,
                "curvature_error": curvature, "contributions": contributions, "steering_raw": raw,
                "fit_degree": fit.get("degree"), "fit_mode": "quadratic" if fit.get("degree") == 2 else "linear",
                "image_curvature_coefficient": None, "lookahead": lookahead, "points": points.tolist()}

    @staticmethod
    def _separations(lookahead: dict[str, Any]) -> dict[str, float]:
        values = {name: float(lookahead[name]["z"]) for name in ("near", "middle", "far") if name in lookahead}
        if len(values) != 3:
            return {"near_middle": 0.0, "middle_far": 0.0, "near_far": 0.0}
        return {"near_middle": values["middle"] - values["near"], "middle_far": values["far"] - values["middle"], "near_far": values["far"] - values["near"]}

    @staticmethod
    def _invalid(overall: float, confidence: dict[str, Any], reason: str) -> dict[str, Any]:
        return {"steering": None, "valid": False, "invalid_reason": reason, "overall_confidence": overall,
                "confidence_components": confidence, "lateral_error": None, "heading_error": None,
                "curvature_error": None, "contributions": {"lateral": None, "heading": None, "curvature": None},
                "steering_raw": None, "fit_degree": None, "fit_mode": None,
                "image_curvature_coefficient": None, "lookahead": {}, "points": []}
