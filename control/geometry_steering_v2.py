"""Visualization-first geometry steering controller.

The curvature value is a normalized image-space curve coefficient, not a
physical road-curvature measurement.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np


class GeometrySteeringControllerV2:
    def __init__(self, k_lateral: float = 1.0, k_heading: float = 1.5,
                 k_curvature: float = 1.0, minimum_confidence: float = .55,
                 maximum_residual: float = .085) -> None:
        self.k_lateral = float(k_lateral)
        self.k_heading = float(k_heading)
        self.k_curvature = float(k_curvature)
        self.minimum_confidence = float(minimum_confidence)
        self.maximum_residual = float(maximum_residual)
        self._previous: tuple[float, float] | None = None
        for value in (self.k_lateral, self.k_heading, self.k_curvature, self.minimum_confidence, self.maximum_residual):
            if not math.isfinite(value):
                raise ValueError("geometry controller parameters must be finite")

    def reset(self) -> None:
        self._previous = None

    def calculate(self, geometry: dict[str, Any]) -> dict[str, Any]:
        fit = geometry.get("fit", {})
        points = np.asarray(geometry.get("valid_points", []), dtype=float)
        count = int(fit.get("valid_point_count", len(points)))
        candidate_count = int(fit.get("candidate_point_count", count))
        coverage = float(fit.get("vertical_coverage", 0.0) or 0.0)
        residual = fit.get("residual")
        residual_value = float(residual) if residual is not None else float("inf")
        boundary = float(fit.get("boundary_reliability", 0.0) or 0.0)
        point_score = min(1.0, count / 10.0)
        coverage_score = min(1.0, coverage / .75)
        residual_score = max(0.0, 1.0 - residual_value / self.maximum_residual) if math.isfinite(residual_value) else 0.0
        temporal_score = 1.0
        lookahead = geometry.get("lookahead", {})
        current = (float(lookahead.get("near", {}).get("x", 0.0)), float(lookahead.get("far", {}).get("x", 0.0)))
        if self._previous is not None:
            temporal_score = float(math.exp(-np.linalg.norm(np.asarray(current) - np.asarray(self._previous)) / .18))
        self._previous = current if count else None
        overall = float(np.clip(.25 * point_score + .20 * coverage_score + .20 * boundary + .20 * residual_score + .15 * temporal_score, 0.0, 1.0))
        degree = fit.get("degree")
        coefficients = fit.get("coefficients")
        if degree is None or coefficients is None or count < 5 or not bool(fit.get("reliable", False)):
            reason = str(fit.get("reason") or "insufficient_or_unreliable_geometry")
            if candidate_count == 0:
                reason = "missing_or_insufficient_segmentation"
            return self._invalid(overall, point_score, coverage_score, boundary, residual_score, temporal_score, reason, candidate_count, count, fit)
        coeff = np.asarray(coefficients, dtype=float)
        z = float(lookahead.get("near", {}).get("z", .16))
        if degree == 2:
            x = float(np.polyval(coeff, z)); slope = float(2.0 * coeff[0] * z + coeff[1]); curvature = float(coeff[0])
        else:
            x = float(np.polyval(coeff, z)); slope = float(coeff[0]); curvature = 0.0
        lateral = float(np.clip(x, -1.0, 1.0))
        heading = float(np.clip(math.atan(slope) / (math.pi / 4.0), -1.0, 1.0))
        curvature_component = float(np.clip(math.tanh(curvature * 2.5), -1.0, 1.0))
        contributions = {"lateral": self.k_lateral * lateral, "heading": self.k_heading * heading, "curvature": self.k_curvature * curvature_component}
        raw = float(np.clip(sum(contributions.values()), -1.0, 1.0))
        valid = bool(overall >= self.minimum_confidence and residual_value <= self.maximum_residual and coverage > 0)
        return {"steering": raw if valid else None, "valid": valid, "invalid_reason": None if valid else "geometry_confidence_below_threshold",
                "overall_confidence": overall, "confidence_components": {"candidate_point_count": candidate_count, "valid_point_count": count, "direct_point_count": fit.get("direct_point_count"), "estimated_point_count": fit.get("estimated_point_count"), "point_score": point_score, "vertical_coverage": coverage, "coverage_score": coverage_score, "boundary_reliability": boundary, "fit_residual": residual, "fit_residual_score": residual_score, "temporal_consistency": temporal_score},
                "lateral_error": lateral, "heading_error": heading, "curvature_error": curvature_component,
                "contributions": contributions, "steering_raw": raw, "fit_degree": degree, "fit_mode": "quadratic" if degree == 2 else "linear", "image_curvature_coefficient": curvature,
                "points": points.tolist()}

    @staticmethod
    def _invalid(overall: float, point_score: float, coverage_score: float, boundary: float, residual_score: float, temporal: float, reason: str, candidate_count: int, valid_count: int, fit: dict[str, Any]) -> dict[str, Any]:
        return {"steering": None, "valid": False, "invalid_reason": reason, "overall_confidence": overall,
                "confidence_components": {"candidate_point_count": candidate_count, "valid_point_count": valid_count, "direct_point_count": fit.get("direct_point_count", 0), "estimated_point_count": fit.get("estimated_point_count", 0), "point_score": point_score, "vertical_coverage": fit.get("vertical_coverage", 0.0), "coverage_score": coverage_score, "boundary_reliability": boundary, "fit_residual": fit.get("residual"), "fit_residual_score": residual_score, "temporal_consistency": temporal},
                "lateral_error": None, "heading_error": None, "curvature_error": None, "contributions": {"lateral": None, "heading": None, "curvature": None}, "steering_raw": None, "fit_degree": None, "fit_mode": None, "image_curvature_coefficient": None, "points": []}

