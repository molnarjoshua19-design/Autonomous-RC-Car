"""Reliability-weighted, temporal measurement steering for Geometry V2.4."""

from __future__ import annotations

import math
from typing import Any

import numpy as np


class GeometrySteeringControllerV2_4:
    def __init__(self, k_theta: float = 1.0, theta_max_degrees: float = 30.0,
                 minimum_confidence: float = .55, minimum_points: int = 2,
                 max_history_age_seconds: float = .15,
                 min_vertical_coverage: float = .18) -> None:
        self.k_theta = float(k_theta); self.theta_max = math.radians(float(theta_max_degrees))
        self.minimum_confidence = float(minimum_confidence); self.minimum_points = int(minimum_points)
        self.max_history_age_seconds = float(max_history_age_seconds)
        self.min_vertical_coverage = float(min_vertical_coverage)
        self._history: list[dict[str, Any]] = []
        self._last_timestamp: float | None = None
        if not math.isfinite(self.k_theta) or not math.isfinite(self.theta_max) or self.theta_max <= 0:
            raise ValueError("V2.4 angle parameters must be finite and positive")

    def reset(self) -> None:
        self._history = []; self._last_timestamp = None

    def calculate(self, geometry: dict[str, Any], timestamp: float | None = None) -> dict[str, Any]:
        now = float(timestamp) if timestamp is not None else None
        if self._last_timestamp is not None and now is not None and now <= self._last_timestamp:
            self.reset()
        current: list[dict[str, Any]] = []
        malformed = 0
        for item in geometry.get("valid_measurements", []):
            if not item.get("valid"):
                continue
            normalized = self._normalize_measurement(item, geometry, "current")
            if normalized is None:
                malformed += 1
            else:
                current.append(normalized)
        if not current:
            self.reset()
            reason = "malformed_target_measurement" if malformed else "missing_or_insufficient_segmentation"
            return self._invalid(0.0, reason, 0, 0, 0.0)
        temporal: list[dict[str, Any]] = []
        age = None if self._last_timestamp is None or now is None else max(0.0, now - self._last_timestamp)
        if age is not None and age <= self.max_history_age_seconds and len(current) >= 1 and self._history:
            current_z = np.asarray([self._z(item, geometry) for item in current])
            current_x = np.asarray([float(item["center"]) for item in current])
            history_sorted = sorted(self._history, key=lambda item: item["z"])
            shift = float(np.median(current_x - np.interp(current_z, [item["z"] for item in history_sorted], [item["center"] for item in history_sorted]))) if len(self._history) >= 2 else 0.0
            for previous in self._history:
                if not any(abs(previous["z"] - self._z(item, geometry)) < .06 for item in current):
                    recovered = dict(previous); recovered["center"] = previous["center"] + shift
                    recovered["row"] = float(geometry.get("image_size", {}).get("height", 240)) - 1.0 - recovered["z"] * (float(geometry.get("image_size", {}).get("height", 240)) - 1.0)
                    recovered["source"] = "TEMPORAL_SUPPORTED"; recovered["measurement_type"] = "TEMPORAL_SUPPORTED"; recovered["reliability"] = .40 * max(0.0, 1.0 - age / self.max_history_age_seconds)
                    temporal.append(recovered)
        all_points = sorted(current + temporal, key=lambda item: item["z"])
        if now is not None:
            self._history = [{"center": float(item["center"]), "row": float(item["row"]), "z": self._z(item, geometry), "reliability": float(item["reliability"]), "measurement_type": str(item["measurement_type"]), "source": "history"} for item in current]
            self._last_timestamp = now
        coverage = float(max(item["z"] for item in all_points) - min(item["z"] for item in all_points))
        confidence = self._confidence(current, temporal, coverage)
        if len(current) + len(temporal) < self.minimum_points:
            return self._invalid(confidence, "insufficient_reliable_centerline_points", len(current), len(temporal), coverage)
        if coverage < self.min_vertical_coverage:
            return self._invalid(confidence, "insufficient_vertical_coverage", len(current), len(temporal), coverage)
        targets = self._targets(all_points)
        if len(targets) < 2:
            return self._invalid(confidence, "insufficient_independent_target_points", len(current), len(temporal), coverage)
        if confidence < self.minimum_confidence:
            return self._invalid(confidence, "geometry_confidence_below_threshold", len(current), len(temporal), coverage)
        base_weights = {"near": .2, "middle": .3, "far": .5}
        effective = {name: base_weights[name] * float(item["reliability"]) for name, item in targets.items()}
        total = sum(effective.values())
        weights = {name: value / total for name, value in effective.items()}
        target_x = float(sum(weights[name] * item["center"] for name, item in targets.items()))
        target_y = float(sum(weights[name] * item["row"] for name, item in targets.items()))
        image = geometry.get("image_size", {}); width = float(image.get("width", 320)); height = float(image.get("height", 240))
        vehicle_x, vehicle_y = width / 2.0, height - 1.0
        theta = math.atan2(target_x - vehicle_x, vehicle_y - target_y)
        raw = float(np.clip(self.k_theta * theta / self.theta_max, -1.0, 1.0))
        return {"steering": raw, "valid": True, "invalid_reason": None, "overall_confidence": confidence,
                "confidence_components": {"candidate_point_count": geometry.get("fit", {}).get("candidate_point_count", len(current)), "valid_point_count": len(current), "temporal_point_count": len(temporal), "direct_point_count": sum(item.get("measurement_type") == "DIRECT" for item in current), "estimated_point_count": sum(item.get("measurement_type") != "DIRECT" for item in current), "vertical_coverage": coverage, "mean_reliability": float(np.mean([item["reliability"] for item in all_points])), "temporal_age_seconds": age},
                "vehicle_reference": {"x": vehicle_x, "y": vehicle_y}, "weighted_target": {"x": target_x, "y": target_y},
                "theta_degrees": math.degrees(theta), "theta_radians": theta, "steering_raw": raw,
                "contributions": {"theta": self.k_theta * theta / self.theta_max, "lateral": None, "heading": None, "curvature": None},
                "lookahead": {name: self._target_record(item) for name, item in targets.items()},
                "lookahead_weights": weights, "measurement_points": all_points, "temporal_recovery_count": len(temporal), "fit_mode": "measurement_only", "fit_degree": None}

    @staticmethod
    def _z(item: dict[str, Any], geometry: dict[str, Any]) -> float:
        height = float(geometry.get("image_size", {}).get("height", 240))
        return (height - 1.0 - float(item["row"])) / max(1.0, height - 1.0)

    @staticmethod
    def _confidence(current: list[dict[str, Any]], temporal: list[dict[str, Any]], coverage: float) -> float:
        direct = sum(item.get("measurement_type") == "DIRECT" for item in current)
        mean_quality = np.mean([float(item.get("reliability", .0)) for item in current + temporal]) if current or temporal else 0.0
        visual = min(1.0, len(current) / 8.0)
        return float(np.clip(.35 * visual + .25 * min(1.0, coverage / .55) + .25 * mean_quality + .15 * min(1.0, direct / 4.0), 0.0, 1.0))

    @staticmethod
    def _targets(points: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
        if not points:
            return {}
        z_values = np.asarray([item["z"] for item in points], dtype=float); lo, hi = float(z_values.min()), float(z_values.max())
        result: dict[str, dict[str, Any]] = {}; used: set[int] = set()
        for name, fraction in (("near", .15), ("middle", .50), ("far", .85)):
            target = lo + fraction * (hi - lo)
            candidates = sorted(enumerate(points), key=lambda pair: abs(pair[1]["z"] - target))
            selected = next(((index, item) for index, item in candidates if index not in used), None)
            if selected is not None:
                used.add(selected[0]); result[name] = selected[1]
        return {name: item for name, item in result.items() if item.get("reliability", 0.0) > 0}

    @staticmethod
    def _normalize_measurement(item: dict[str, Any], geometry: dict[str, Any], source: str) -> dict[str, Any] | None:
        try:
            center = float(item["center"]); row = float(item["row"]); reliability = float(item["reliability"])
            measurement_type = str(item["measurement_type"])
            height = float(geometry.get("image_size", {}).get("height", 240))
            if not all(math.isfinite(value) for value in (center, row, reliability)) or not measurement_type or not 0 <= reliability <= 1:
                return None
            return {**item, "center": center, "row": row, "z": (height - 1.0 - row) / max(1.0, height - 1.0), "reliability": reliability, "measurement_type": measurement_type, "source": source}
        except (KeyError, TypeError, ValueError):
            return None

    @staticmethod
    def _target_record(item: dict[str, Any]) -> dict[str, Any]:
        return {"x": float(item["center"]), "z": float(item["z"]), "pixel_x": float(item["center"]), "pixel_y": float(item["row"]), "row": float(item["row"]), "reliability": float(item["reliability"]), "measurement_type": str(item["measurement_type"]), "source": str(item.get("source", "current"))}

    @staticmethod
    def _invalid(confidence: float, reason: str, current_count: int,
                 temporal_count: int, coverage: float) -> dict[str, Any]:
        return {"steering": None, "valid": False, "invalid_reason": reason, "overall_confidence": confidence,
                "confidence_components": {"valid_point_count": current_count, "temporal_point_count": temporal_count,
                                           "vertical_coverage": float(coverage)},
                "vehicle_reference": None, "weighted_target": None, "theta_degrees": None, "theta_radians": None,
                "steering_raw": None, "contributions": {"theta": None, "lateral": None, "heading": None, "curvature": None},
                "lookahead": {}, "lookahead_weights": {}, "measurement_points": [], "temporal_recovery_count": temporal_count,
                "fit_mode": "measurement_only", "fit_degree": None}
