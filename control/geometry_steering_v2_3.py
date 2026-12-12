"""Measurement-only image-space steering controller V2.3.

V2.3 uses observed centerline points and local lookahead averaging. Polynomial
fit success is diagnostic only and never gates steering validity.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np


class GeometrySteeringControllerV2_3:
    def __init__(self, k_theta: float = 1.0, theta_max_degrees: float = 30.0,
                 minimum_confidence: float = .55, minimum_points: int = 3) -> None:
        self.k_theta = float(k_theta)
        self.theta_max = math.radians(float(theta_max_degrees))
        self.minimum_confidence = float(minimum_confidence)
        self.minimum_points = int(minimum_points)
        self._previous_target: tuple[float, float] | None = None
        if not math.isfinite(self.k_theta) or not math.isfinite(self.theta_max) or self.theta_max <= 0:
            raise ValueError("V2.3 angle parameters must be finite and positive")

    def reset(self) -> None:
        self._previous_target = None

    def calculate(self, geometry: dict[str, Any]) -> dict[str, Any]:
        fit = geometry.get("fit", {})
        points = np.asarray(geometry.get("valid_points", []), dtype=float)
        candidate_count = int(fit.get("candidate_point_count", len(points)))
        valid_count = len(points)
        direct_count = sum(1 for item in geometry.get("rows", []) if item.get("valid") and item.get("measurement_type") == "direct")
        estimated_count = sum(1 for item in geometry.get("rows", []) if item.get("valid") and item.get("measurement_type") == "estimated")
        coverage = float(points[:, 1].max() - points[:, 1].min()) if len(points) else 0.0
        boundary_reliability = float((direct_count + .45 * estimated_count) / max(1, valid_count))
        point_score = min(1.0, valid_count / 8.0)
        coverage_score = min(1.0, coverage / .55)
        lookahead = geometry.get("lookahead", {})
        missing = [name for name in ("near", "middle", "far") if name not in lookahead]
        temporal_score = 1.0
        target = lookahead.get("far")
        current_target = None if target is None else (float(target["x"]), float(target["z"]))
        if self._previous_target is not None and current_target is not None:
            temporal_score = float(math.exp(-np.linalg.norm(np.asarray(current_target) - np.asarray(self._previous_target)) / .22))
        if current_target is not None:
            self._previous_target = current_target
        else:
            self._previous_target = None
        confidence = float(np.clip(.35 * point_score + .25 * coverage_score + .25 * boundary_reliability + .15 * temporal_score, 0.0, 1.0))
        confidence_components = {"candidate_point_count": candidate_count, "valid_point_count": valid_count,
                                "direct_point_count": direct_count, "estimated_point_count": estimated_count,
                                "point_score": point_score, "vertical_coverage": coverage,
                                "coverage_score": coverage_score, "boundary_reliability": boundary_reliability,
                                "temporal_consistency": temporal_score, "fit_reliable_diagnostic": bool(fit.get("reliable", False)),
                                "fit_residual_diagnostic": fit.get("residual")}
        if valid_count < self.minimum_points:
            return self._invalid(confidence, confidence_components, "insufficient_reliable_centerline_points")
        if coverage < .18:
            return self._invalid(confidence, confidence_components, "insufficient_vertical_coverage")
        if missing:
            return self._invalid(confidence, confidence_components, "missing_lookahead_region")
        if confidence < self.minimum_confidence:
            return self._invalid(confidence, confidence_components, "geometry_confidence_below_threshold")

        near, middle, far = (lookahead[name] for name in ("near", "middle", "far"))
        image_size = geometry.get("image_size", {})
        width = float(image_size.get("width", 320)); height = float(image_size.get("height", 240))
        vehicle_x = width / 2.0
        vehicle_y = height - 1.0
        target_x = float(np.average([near["pixel_x"], middle["pixel_x"], far["pixel_x"]], weights=[.2, .3, .5]))
        target_y = float(np.average([near["pixel_y"], middle["pixel_y"], far["pixel_y"]], weights=[.2, .3, .5]))
        theta = math.atan2(target_x - vehicle_x, vehicle_y - target_y)
        steering = float(np.clip(self.k_theta * theta / self.theta_max, -1.0, 1.0))
        return {"steering": steering, "valid": True, "invalid_reason": None,
                "overall_confidence": confidence, "confidence_components": confidence_components,
                "vehicle_reference": {"x": vehicle_x, "y": vehicle_y},
                "weighted_target": {"x": target_x, "y": target_y}, "theta_radians": theta,
                "theta_degrees": math.degrees(theta), "lateral_error": near["x"],
                "heading_error": None, "curvature_error": None,
                "contributions": {"lateral": None, "heading": None, "curvature": None,
                                   "theta": self.k_theta * theta / self.theta_max},
                "steering_raw": steering, "fit_mode": "measurement_only",
                "fit_degree": fit.get("degree"), "lookahead": lookahead, "points": points.tolist()}

    @staticmethod
    def _invalid(confidence: float, components: dict[str, Any], reason: str) -> dict[str, Any]:
        return {"steering": None, "valid": False, "invalid_reason": reason,
                "overall_confidence": confidence, "confidence_components": components,
                "vehicle_reference": None, "weighted_target": None, "theta_radians": None,
                "theta_degrees": None, "lateral_error": None, "heading_error": None,
                "curvature_error": None, "contributions": {"lateral": None, "heading": None, "curvature": None, "theta": None},
                "steering_raw": None, "fit_mode": "measurement_only", "fit_degree": None,
                "lookahead": {}, "points": []}
